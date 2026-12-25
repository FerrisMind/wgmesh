//! Stable least-significant-digit radix sort of `(key, value)` pairs by `u32` key.
//!
//! Four 8-bit passes each encode five dispatches (histogram, bin reduction, bin scan, per-block
//! prefix, scatter) into one command encoder. Pass 0 reads the caller input and writes `keys_b`,
//! pass 1 writes `keys_a`, pass 2 writes `keys_b` and pass 3 writes `keys_a`, so the sorted
//! result always lands in `keys_a`/`values_a`.

use bytemuck::{Pod, Zeroable};
use wgmesh_core::ErrorDetail;
use wgmesh_core::{Result, WgMeshError};

use super::{validate_len, workgroup_count};
use crate::error::{capture_gpu_errors, submit_encoder};
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const RADIX_HIST_WGSL: &str = include_str!("../../shaders/radix_hist.wgsl");
const RADIX_REDUCE_BINS_WGSL: &str = include_str!("../../shaders/radix_reduce_bins.wgsl");
const RADIX_SCAN_BINS_WGSL: &str = include_str!("../../shaders/radix_scan_bins.wgsl");
const RADIX_BLOCK_PREFIX_WGSL: &str = include_str!("../../shaders/radix_block_prefix.wgsl");
const RADIX_SCATTER_WGSL: &str = include_str!("../../shaders/radix_scatter.wgsl");

/// Number of 8-bit digits in a `u32` key.
const RADIX_PASSES: u32 = 4;
/// Number of bins in one radix digit.
const RADIX_BINS: u32 = 256;
/// Workgroups needed to cover all bins in reduce/scan/prefix dispatches.
const BIN_BLOCKS: u32 = RADIX_BINS / super::WORKGROUP_SIZE;

/// Uniform control block shared by all radix sort shaders.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct RadixParams {
    n: u32,
    blocks: u32,
    shift: u32,
    _pad: u32,
}

/// Bit shift of the 8-bit digit processed by `pass`.
fn shift_for_pass(pass: u32) -> u32 {
    pass * 8
}

/// A pair of buffers holding `(key, value)` arrays for composed primitives (hash table, CSR).
#[allow(dead_code)] // used by hash_table/csr primitives in later tasks
pub(crate) struct PairBuffers {
    pub(crate) keys: wgpu::Buffer,
    pub(crate) values: wgpu::Buffer,
}

/// Ping-pong scratch for one radix sort; results land in `keys_a`/`values_a`.
pub(crate) struct RadixScratch {
    pub(crate) keys_a: wgpu::Buffer,
    pub(crate) values_a: wgpu::Buffer,
    pub(crate) keys_b: wgpu::Buffer,
    pub(crate) values_b: wgpu::Buffer,
    pub(crate) hist: wgpu::Buffer,
    pub(crate) bin_totals: wgpu::Buffer,
    pub(crate) bin_offsets: wgpu::Buffer,
    pub(crate) hist_offsets: wgpu::Buffer,
    pub(crate) params_bufs: [wgpu::Buffer; 4],
    pub(crate) n: u32,
}

impl RadixScratch {
    /// Acquire all scratch buffers for sorting `n` pairs.
    ///
    /// # Errors
    /// `LimitExceeded` per [`BufferPool::acquire`].
    pub(crate) fn new(pool: &mut BufferPool, n: u32) -> Result<Self> {
        let blocks = workgroup_count(n);
        let item_bytes = u64::from(n) * 4;
        let bin_bytes = u64::from(RADIX_BINS) * 4;
        let hist_bytes = u64::from(blocks) * u64::from(RADIX_BINS) * 4;

        let mut tracked: Vec<(BufferKind, wgpu::Buffer)> = Vec::new();
        let result = (|| -> Result<Self> {
            let keys_a = acquire_tracked(pool, BufferKind::Storage, item_bytes, &mut tracked)?;
            let values_a = acquire_tracked(pool, BufferKind::Storage, item_bytes, &mut tracked)?;
            let keys_b = acquire_tracked(pool, BufferKind::Storage, item_bytes, &mut tracked)?;
            let values_b = acquire_tracked(pool, BufferKind::Storage, item_bytes, &mut tracked)?;
            let hist = acquire_tracked(pool, BufferKind::Storage, hist_bytes, &mut tracked)?;
            let bin_totals = acquire_tracked(pool, BufferKind::Storage, bin_bytes, &mut tracked)?;
            let bin_offsets = acquire_tracked(pool, BufferKind::Storage, bin_bytes, &mut tracked)?;
            let hist_offsets =
                acquire_tracked(pool, BufferKind::Storage, hist_bytes, &mut tracked)?;

            let params_bufs = [
                uniform_tracked(
                    pool,
                    &RadixParams {
                        n,
                        blocks,
                        shift: shift_for_pass(0),
                        _pad: 0,
                    },
                    &mut tracked,
                )?,
                uniform_tracked(
                    pool,
                    &RadixParams {
                        n,
                        blocks,
                        shift: shift_for_pass(1),
                        _pad: 0,
                    },
                    &mut tracked,
                )?,
                uniform_tracked(
                    pool,
                    &RadixParams {
                        n,
                        blocks,
                        shift: shift_for_pass(2),
                        _pad: 0,
                    },
                    &mut tracked,
                )?,
                uniform_tracked(
                    pool,
                    &RadixParams {
                        n,
                        blocks,
                        shift: shift_for_pass(3),
                        _pad: 0,
                    },
                    &mut tracked,
                )?,
            ];

            Ok(Self {
                keys_a,
                values_a,
                keys_b,
                values_b,
                hist,
                bin_totals,
                bin_offsets,
                hist_offsets,
                params_bufs,
                n,
            })
        })();

        if result.is_err() {
            for (kind, buffer) in tracked {
                pool.release(kind, buffer);
            }
        }
        result
    }

    /// Append cloned handles for all scratch buffers to an external tracking list.
    pub(crate) fn track(&self, tracked: &mut Vec<(BufferKind, wgpu::Buffer)>) {
        tracked.push((BufferKind::Storage, self.keys_a.clone()));
        tracked.push((BufferKind::Storage, self.values_a.clone()));
        tracked.push((BufferKind::Storage, self.keys_b.clone()));
        tracked.push((BufferKind::Storage, self.values_b.clone()));
        tracked.push((BufferKind::Storage, self.hist.clone()));
        tracked.push((BufferKind::Storage, self.bin_totals.clone()));
        tracked.push((BufferKind::Storage, self.bin_offsets.clone()));
        tracked.push((BufferKind::Storage, self.hist_offsets.clone()));
        for params in &self.params_bufs {
            tracked.push((BufferKind::Uniform, params.clone()));
        }
    }

    /// Return every scratch buffer to `pool`.
    pub(crate) fn release(self, pool: &mut BufferPool) {
        pool.release(BufferKind::Storage, self.keys_a);
        pool.release(BufferKind::Storage, self.values_a);
        pool.release(BufferKind::Storage, self.keys_b);
        pool.release(BufferKind::Storage, self.values_b);
        pool.release(BufferKind::Storage, self.hist);
        pool.release(BufferKind::Storage, self.bin_totals);
        pool.release(BufferKind::Storage, self.bin_offsets);
        pool.release(BufferKind::Storage, self.hist_offsets);
        for params in self.params_bufs {
            pool.release(BufferKind::Uniform, params);
        }
    }
}

/// Stable LSD radix sort of `(key, value)` pairs by `u32` key (8-bit, 4 passes).
///
/// Equal keys preserve the original relative order of values.
///
/// # Errors
/// - `InvalidInput` if `keys.len() != values.len()` or length exceeds `u32::MAX`.
/// - `LimitExceeded` if blocks exceed `max_compute_workgroups_per_dimension` or buffers exceed
///   device limits.
pub fn radix_sort_pairs_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    keys: &[u32],
    values: &[u32],
) -> Result<(Vec<u32>, Vec<u32>)> {
    if keys.len() != values.len() {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "keys length {} does not match values length {}",
            keys.len(),
            values.len()
        ))));
    }
    let n = validate_len(keys.len())?;
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let _ = validate_blocks(ctx, n)?;

    let device = ctx.device()?;
    let queue = ctx.queue()?;
    let keys_in = pool.upload(keys)?;
    let values_in = match pool.upload(values) {
        Ok(buffer) => buffer,
        Err(err) => {
            pool.release(BufferKind::Storage, keys_in);
            return Err(err);
        }
    };
    let mut scratch = match RadixScratch::new(pool, n) {
        Ok(scratch) => scratch,
        Err(err) => {
            pool.release(BufferKind::Storage, keys_in);
            pool.release(BufferKind::Storage, values_in);
            return Err(err);
        }
    };

    let result = (|| -> Result<(Vec<u32>, Vec<u32>)> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-radix-sort-pairs"),
        });
        encode_radix_sort_pairs(ctx, cache, &mut encoder, &keys_in, &values_in, &mut scratch)?;
        submit_encoder(device, queue, encoder)?;
        pool.readback_pair::<u32>(&scratch.keys_a, keys.len(), &scratch.values_a, values.len())
    })();

    pool.release(BufferKind::Storage, keys_in);
    pool.release(BufferKind::Storage, values_in);
    scratch.release(pool);
    result
}

/// Encode all four LSD passes into `encoder` (no submit/readback).
///
/// Input `keys_in`/`values_in` are not mutated; the sorted output lands in
/// `scratch.keys_a`/`scratch.values_a`.
///
/// # Errors
/// `LimitExceeded` if the number of workgroups exceeds device limits; GPU errors mapped per
/// [`PipelineCache`].
pub(crate) fn encode_radix_sort_pairs(
    ctx: &GpuContext,
    cache: &mut PipelineCache,
    encoder: &mut wgpu::CommandEncoder,
    keys_in: &wgpu::Buffer,
    values_in: &wgpu::Buffer,
    scratch: &mut RadixScratch,
) -> Result<()> {
    if scratch.n == 0 {
        return Ok(());
    }
    let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("wgmesh-radix-sort"),
        timestamp_writes: None,
    });
    encode_radix_sort_pairs_in_pass(ctx, cache, &mut compute, keys_in, values_in, scratch)
}

/// Encode all four LSD passes into an existing compute pass.
///
/// Input `keys_in`/`values_in` are not mutated; the sorted output lands in
/// `scratch.keys_a`/`scratch.values_a`.
///
/// # Errors
/// `LimitExceeded` if the number of workgroups exceeds device limits; GPU errors mapped per
/// [`PipelineCache`].
pub(crate) fn encode_radix_sort_pairs_in_pass(
    ctx: &GpuContext,
    cache: &mut PipelineCache,
    compute: &mut wgpu::ComputePass<'_>,
    keys_in: &wgpu::Buffer,
    values_in: &wgpu::Buffer,
    scratch: &mut RadixScratch,
) -> Result<()> {
    let final_keys = scratch.keys_a.clone();
    let final_values = scratch.values_a.clone();
    encode_radix_sort_pairs_in_pass_to(
        ctx,
        cache,
        compute,
        keys_in,
        values_in,
        &final_keys,
        &final_values,
        scratch,
    )
}

/// Encode all four LSD passes into an existing compute pass with an explicit final destination.
///
/// Input `keys_in`/`values_in` are not mutated; the last pass writes the sorted pairs directly
/// into `final_keys`/`final_values`, making the caller-side copy unnecessary.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_radix_sort_pairs_in_pass_to(
    ctx: &GpuContext,
    cache: &mut PipelineCache,
    compute: &mut wgpu::ComputePass<'_>,
    keys_in: &wgpu::Buffer,
    values_in: &wgpu::Buffer,
    final_keys: &wgpu::Buffer,
    final_values: &wgpu::Buffer,
    scratch: &mut RadixScratch,
) -> Result<()> {
    if scratch.n == 0 {
        return Ok(());
    }
    let blocks = validate_blocks(ctx, scratch.n)?;
    let device = ctx.device()?;

    let hist_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage(2),
    ];
    let hist_layout = cache.bind_group_layout(&hist_specs)?;
    let hist_pipeline = cache.compute_pipeline(RADIX_HIST_WGSL, "main", &hist_specs)?;

    let reduce_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage(2),
    ];
    let reduce_layout = cache.bind_group_layout(&reduce_specs)?;
    let reduce_pipeline = cache.compute_pipeline(RADIX_REDUCE_BINS_WGSL, "main", &reduce_specs)?;

    let scan_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage(2),
    ];
    let scan_layout = cache.bind_group_layout(&scan_specs)?;
    let scan_pipeline = cache.compute_pipeline(RADIX_SCAN_BINS_WGSL, "main", &scan_specs)?;

    let prefix_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage_read_only(2),
        BindingSpec::storage(3),
    ];
    let prefix_layout = cache.bind_group_layout(&prefix_specs)?;
    let prefix_pipeline = cache.compute_pipeline(RADIX_BLOCK_PREFIX_WGSL, "main", &prefix_specs)?;

    let scatter_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage_read_only(2),
        BindingSpec::storage(3),
        BindingSpec::storage(4),
        BindingSpec::storage_read_only(5),
    ];
    let scatter_layout = cache.bind_group_layout(&scatter_specs)?;
    let scatter_pipeline = cache.compute_pipeline(RADIX_SCATTER_WGSL, "main", &scatter_specs)?;

    for (params, stage) in scratch.params_bufs.iter().zip(0..RADIX_PASSES) {
        let (src_keys, src_values, dst_keys, dst_values) = match stage {
            0 => (keys_in, values_in, &scratch.keys_b, &scratch.values_b),
            1 => (
                &scratch.keys_b,
                &scratch.values_b,
                &scratch.keys_a,
                &scratch.values_a,
            ),
            2 => (
                &scratch.keys_a,
                &scratch.values_a,
                &scratch.keys_b,
                &scratch.values_b,
            ),
            _ => (&scratch.keys_b, &scratch.values_b, final_keys, final_values),
        };

        let hist_group = create_bind_group(
            device,
            "wgmesh-radix-hist",
            &hist_layout,
            &[
                (0, params.as_entire_binding()),
                (1, src_keys.as_entire_binding()),
                (2, scratch.hist.as_entire_binding()),
            ],
        )?;
        let reduce_group = create_bind_group(
            device,
            "wgmesh-radix-reduce-bins",
            &reduce_layout,
            &[
                (0, params.as_entire_binding()),
                (1, scratch.hist.as_entire_binding()),
                (2, scratch.bin_totals.as_entire_binding()),
            ],
        )?;
        let scan_group = create_bind_group(
            device,
            "wgmesh-radix-scan-bins",
            &scan_layout,
            &[
                (0, params.as_entire_binding()),
                (1, scratch.bin_totals.as_entire_binding()),
                (2, scratch.bin_offsets.as_entire_binding()),
            ],
        )?;
        let prefix_group = create_bind_group(
            device,
            "wgmesh-radix-block-prefix",
            &prefix_layout,
            &[
                (0, params.as_entire_binding()),
                (1, scratch.hist.as_entire_binding()),
                (2, scratch.bin_offsets.as_entire_binding()),
                (3, scratch.hist_offsets.as_entire_binding()),
            ],
        )?;
        let scatter_group = create_bind_group(
            device,
            "wgmesh-radix-scatter",
            &scatter_layout,
            &[
                (0, params.as_entire_binding()),
                (1, src_keys.as_entire_binding()),
                (2, src_values.as_entire_binding()),
                (3, dst_keys.as_entire_binding()),
                (4, dst_values.as_entire_binding()),
                (5, scratch.hist_offsets.as_entire_binding()),
            ],
        )?;

        compute.set_pipeline(&hist_pipeline);
        compute.set_bind_group(0, &hist_group, &[]);
        compute.dispatch_workgroups(blocks, 1, 1);
        compute.set_pipeline(&reduce_pipeline);
        compute.set_bind_group(0, &reduce_group, &[]);
        compute.dispatch_workgroups(BIN_BLOCKS, 1, 1);
        compute.set_pipeline(&scan_pipeline);
        compute.set_bind_group(0, &scan_group, &[]);
        compute.dispatch_workgroups(1, 1, 1);
        compute.set_pipeline(&prefix_pipeline);
        compute.set_bind_group(0, &prefix_group, &[]);
        compute.dispatch_workgroups(BIN_BLOCKS, 1, 1);
        compute.set_pipeline(&scatter_pipeline);
        compute.set_bind_group(0, &scatter_group, &[]);
        compute.dispatch_workgroups(blocks, 1, 1);
    }
    Ok(())
}

fn validate_blocks(ctx: &GpuContext, n: u32) -> Result<u32> {
    let blocks = workgroup_count(n);
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    if blocks > max {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "radix sort requires {blocks} workgroups, exceeding max_compute_workgroups_per_dimension {max}"
        ))));
    }
    Ok(blocks)
}

fn acquire_tracked(
    pool: &mut BufferPool,
    kind: BufferKind,
    bytes: u64,
    tracked: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<wgpu::Buffer> {
    let buffer = pool.acquire(kind, bytes)?;
    tracked.push((kind, buffer.clone()));
    Ok(buffer)
}

fn uniform_tracked<T: Pod>(
    pool: &mut BufferPool,
    params: &T,
    tracked: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<wgpu::Buffer> {
    let buffer = pool.upload_uniform(params)?;
    tracked.push((BufferKind::Uniform, buffer.clone()));
    Ok(buffer)
}

fn create_bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    bindings: &[(u32, wgpu::BindingResource<'_>)],
) -> Result<wgpu::BindGroup> {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = bindings
        .iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: resource.clone(),
        })
        .collect();
    capture_gpu_errors(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        })
    })
}

#[cfg(test)]
mod tests;
