//! Stable lexicographic sorting of two-word `(hi, lo)` keys with payload.
//!
//! WGSL has no `u64`, so composed mesh kernels represent 64-bit order keys as
//! two `u32` words. [`stable_sort_pairs_lex_u32`] orders such entries by `hi`
//! first and `lo` second using two consecutive stable LSD radix passes over
//! [`radix_sort_pairs_u32`]: the first pass sorts by `lo` while carrying the
//! original index, and the second pass sorts the reordered `hi` words while
//! carrying those indices. Equal `(hi, lo)` keys keep their original relative
//! order, matching a stable sort over a packed key.

use wgmesh_core::ErrorDetail;
use wgmesh_core::{Result, WgMeshError};

use super::dispatch::checked_blocks;
use super::params::IndexParams;
use super::storage::PassStats;
use crate::error::capture_gpu_errors;
use crate::primitives::radix_sort_pairs::{
    RadixScratch, encode_radix_sort_pairs, radix_sort_pairs_u32,
};
use crate::primitives::validate_len;
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

/// Sorted `(hi, lo)` keys and their reordered payload.
pub type SortedLexPairs = (Vec<(u32, u32)>, Vec<u32>);

/// Stable lexicographic sort of `(hi, lo)` keys with a parallel `u32` payload.
///
/// Returns the keys and payload in sorted order. Equal `(hi, lo)` keys preserve
/// the original payload order. No `u64` packed key is formed.
///
/// # Errors
///
/// - `InvalidInput` when `keys.len() != payload.len()` or the length exceeds
///   `u32::MAX`.
/// - `BackendUnsupported` when `ctx` is a CPU context, including for empty
///   inputs.
/// - `LimitExceeded` or validation errors propagated from the radix sort
///   primitive.
pub fn stable_sort_pairs_lex_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    keys: &[(u32, u32)],
    payload: &[u32],
) -> Result<SortedLexPairs> {
    if keys.len() != payload.len() {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "keys length {} does not match payload length {}",
            keys.len(),
            payload.len()
        ))));
    }
    let count = validate_len(keys.len())?;
    let _ = ctx.device()?;
    if count == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let lo_keys: Vec<u32> = keys.iter().map(|&(_, lo)| lo).collect();
    let indices: Vec<u32> = (0..count).collect();
    let (_, order_by_lo) = radix_sort_pairs_u32(ctx, pool, cache, &lo_keys, &indices)?;

    let hi_keys: Vec<u32> = order_by_lo
        .iter()
        .map(|&index| keys[index as usize].0)
        .collect();
    let (_, order) = radix_sort_pairs_u32(ctx, pool, cache, &hi_keys, &order_by_lo)?;

    let mut sorted_keys = Vec::with_capacity(keys.len());
    let mut sorted_payload = Vec::with_capacity(payload.len());
    for &index in &order {
        let index = index as usize;
        sorted_keys.push(keys[index]);
        sorted_payload.push(payload[index]);
    }
    Ok((sorted_keys, sorted_payload))
}

#[allow(dead_code)] // used by the lex helper (later remesh task)
const SORT_WGSL: &str = include_str!("../shaders/mesh_bvh_sort.wgsl");

/// GPU-resident stable sort result for one `u32` key and `u32` payload.
pub(crate) struct GpuSortedPairs {
    /// Sorted keys (ascending).
    pub(crate) keys: wgpu::Buffer,
    /// Payload reordered with the keys.
    pub(crate) values: wgpu::Buffer,
    /// Logical element count.
    #[allow(dead_code)]
    pub(crate) len: u32,
}

#[allow(dead_code)] // used by later composition tasks
impl GpuSortedPairs {
    /// Return both result buffers to `pool`.
    pub(crate) fn release(self, pool: &mut BufferPool) {
        pool.release(BufferKind::Storage, self.keys);
        pool.release(BufferKind::Storage, self.values);
    }
}

/// GPU-resident stable lexicographic sort result for two-word `(hi, lo)` keys
/// and `u32` payload.
#[allow(dead_code)] // used by the remesh task
pub(crate) struct GpuSortedLexPairs {
    /// Sorted high key words.
    pub(crate) hi: wgpu::Buffer,
    /// Low key words reordered with `hi`.
    pub(crate) lo: wgpu::Buffer,
    /// Payload reordered with the keys.
    pub(crate) payload: wgpu::Buffer,
    /// Logical element count.
    #[allow(dead_code)]
    pub(crate) len: u32,
}

#[allow(dead_code)] // used by later composition tasks
impl GpuSortedLexPairs {
    /// Return all result buffers to `pool`.
    pub(crate) fn release(self, pool: &mut BufferPool) {
        pool.release(BufferKind::Storage, self.hi);
        pool.release(BufferKind::Storage, self.lo);
        pool.release(BufferKind::Storage, self.payload);
    }
}

fn acquire_tracked(
    pool: &mut BufferPool,
    bytes: u64,
    tracked: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<wgpu::Buffer> {
    let buffer = pool.acquire(BufferKind::Storage, bytes)?;
    tracked.push((BufferKind::Storage, buffer.clone()));
    Ok(buffer)
}

fn release_tracked(pool: &mut BufferPool, tracked: Vec<(BufferKind, wgpu::Buffer)>) {
    for (kind, buffer) in tracked {
        pool.release(kind, buffer);
    }
}

#[allow(dead_code)] // used by the lex helper
fn upload_uniform_tracked<T: bytemuck::Pod>(
    pool: &mut BufferPool,
    params: &T,
    tracked: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<wgpu::Buffer> {
    let buffer = pool.upload_uniform(params)?;
    tracked.push((BufferKind::Uniform, buffer.clone()));
    Ok(buffer)
}

#[allow(dead_code)] // used by the lex helper
fn encode_sort_kernel(
    ctx: &GpuContext,
    cache: &mut PipelineCache,
    encoder: &mut wgpu::CommandEncoder,
    entry: &str,
    specs: &[BindingSpec],
    entries: &[(u32, &wgpu::Buffer)],
    blocks: u32,
) -> Result<()> {
    let device = ctx.device()?;
    let layout = cache.bind_group_layout(specs)?;
    let pipeline = cache.compute_pipeline(SORT_WGSL, entry, specs)?;
    let bind_entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let group = capture_gpu_errors(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgmesh-bvh-sort"),
            layout: &layout,
            entries: &bind_entries,
        })
    })?;
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("wgmesh-bvh-sort-pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(blocks, 1, 1);
    Ok(())
}

/// Stable GPU-resident sort of `(key, payload)` `u32` pairs by `key`.
///
/// Reads `keys_in`/`values_in` (each at least `count` `u32` elements) and
/// returns newly acquired sorted buffers. The command buffer is submitted but
/// not polled, so callers must submit any prior work producing the inputs
/// first; later submissions on the same queue observe the sorted result.
/// Every radix dispatch is preflighted with [`checked_blocks`]; `count == 0`
/// returns empty buffers without dispatching. Scratch buffers are returned to
/// `pool` on success and error.
///
/// # Errors
///
/// - `InvalidInput` when an input buffer is smaller than `count * 4` bytes.
/// - `BackendUnsupported` for a CPU context.
/// - `LimitExceeded` when workgroups or buffer sizes exceed device limits.
pub(crate) fn stable_sort_pairs_u32_gpu(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    keys_in: &wgpu::Buffer,
    values_in: &wgpu::Buffer,
    count: u32,
    passes: &mut PassStats,
) -> Result<GpuSortedPairs> {
    let device = ctx.device()?;
    let queue = ctx.queue()?;
    let limits = ctx.limits()?;
    let bytes = u64::from(count) * 4;
    if keys_in.size() < bytes || values_in.size() < bytes {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "sort inputs must hold {bytes} bytes for {count} elements"
        ))));
    }
    let _ = checked_blocks(count, limits)?;
    if count == 0 {
        let keys = pool.acquire(BufferKind::Storage, 4)?;
        let values = match pool.acquire(BufferKind::Storage, 4) {
            Ok(buffer) => buffer,
            Err(err) => {
                pool.release(BufferKind::Storage, keys);
                return Err(err);
            }
        };
        return Ok(GpuSortedPairs {
            keys,
            values,
            len: 0,
        });
    }

    let mut tracked: Vec<(BufferKind, wgpu::Buffer)> = Vec::new();
    let result = (|| -> Result<()> {
        let keys_out = acquire_tracked(pool, bytes, &mut tracked)?;
        let values_out = acquire_tracked(pool, bytes, &mut tracked)?;
        let mut scratch = RadixScratch::new(pool, count)?;
        let encode_result = (|| -> Result<()> {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-bvh-sort-pairs"),
            });
            encode_radix_sort_pairs(ctx, cache, &mut encoder, keys_in, values_in, &mut scratch)?;
            encoder.copy_buffer_to_buffer(&scratch.keys_a, 0, &keys_out, 0, bytes);
            encoder.copy_buffer_to_buffer(&scratch.values_a, 0, &values_out, 0, bytes);
            let _ = queue.submit([encoder.finish()]);
            Ok(())
        })();
        scratch.release(pool);
        encode_result
    })();

    match result {
        Ok(()) => {
            passes.record(4 * 5);
            let mut iter = tracked.into_iter();
            let keys = iter
                .next()
                .map(|(_, buffer)| buffer)
                .expect("keys output tracked");
            let values = iter
                .next()
                .map(|(_, buffer)| buffer)
                .expect("values output tracked");
            for (kind, buffer) in iter {
                pool.release(kind, buffer);
            }
            Ok(GpuSortedPairs {
                keys,
                values,
                len: count,
            })
        }
        Err(err) => {
            release_tracked(pool, tracked);
            Err(err)
        }
    }
}

/// Stable GPU-resident lexicographic sort of `(hi, lo)` `u32` pairs carrying a
/// `u32` payload.
///
/// Two stable LSD radix passes order `lo` then the reordered `hi`, matching a
/// stable sort by the packed key `(hi, lo)` without forming a `u64`: first
/// `lo` with an ascending index payload, gather `hi` into `lo` order, then
/// `hi` while carrying the permutation, and finally gather `lo`/payload into
/// the final order. Inputs hold at least `count` `u32` elements. The command
/// buffer is submitted but not polled; callers must submit prior work first.
/// Every helper/radix dispatch is preflighted with [`checked_blocks`];
/// `count == 0` returns empty buffers without dispatching. Scratch buffers
/// are returned to `pool` on success and error.
///
/// # Errors
///
/// - `InvalidInput` when an input buffer is smaller than `count * 4` bytes.
/// - `BackendUnsupported` for a CPU context.
/// - `LimitExceeded` when workgroups or buffer sizes exceed device limits.
#[allow(dead_code)] // used by the remesh task
#[allow(clippy::too_many_arguments)] // mirrors the radix/scan helper style
pub(crate) fn stable_sort_pairs_lex_u32_gpu(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    hi_in: &wgpu::Buffer,
    lo_in: &wgpu::Buffer,
    payload_in: &wgpu::Buffer,
    count: u32,
    passes: &mut PassStats,
) -> Result<GpuSortedLexPairs> {
    let device = ctx.device()?;
    let queue = ctx.queue()?;
    let limits = ctx.limits()?;
    let bytes = u64::from(count) * 4;
    if hi_in.size() < bytes || lo_in.size() < bytes || payload_in.size() < bytes {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "lex sort inputs must hold {bytes} bytes for {count} elements"
        ))));
    }
    let blocks = checked_blocks(count, limits)?;
    if count == 0 {
        let hi = pool.acquire(BufferKind::Storage, 4)?;
        let lo = match pool.acquire(BufferKind::Storage, 4) {
            Ok(buffer) => buffer,
            Err(err) => {
                pool.release(BufferKind::Storage, hi);
                return Err(err);
            }
        };
        let payload = match pool.acquire(BufferKind::Storage, 4) {
            Ok(buffer) => buffer,
            Err(err) => {
                pool.release(BufferKind::Storage, hi);
                pool.release(BufferKind::Storage, lo);
                return Err(err);
            }
        };
        return Ok(GpuSortedLexPairs {
            hi,
            lo,
            payload,
            len: 0,
        });
    }

    let mut tracked: Vec<(BufferKind, wgpu::Buffer)> = Vec::new();
    let result = (|| -> Result<()> {
        // Outputs are acquired first so they are the first three tracked entries.
        let hi_out = acquire_tracked(pool, bytes, &mut tracked)?;
        let lo_out = acquire_tracked(pool, bytes, &mut tracked)?;
        let payload_out = acquire_tracked(pool, bytes, &mut tracked)?;
        let identity = acquire_tracked(pool, bytes, &mut tracked)?;
        let hi_b = acquire_tracked(pool, bytes, &mut tracked)?;
        let params = upload_uniform_tracked(pool, &IndexParams::new(count), &mut tracked)?;
        let mut scratch = RadixScratch::new(pool, count)?;
        let encode_result = (|| -> Result<()> {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-bvh-sort-lex-pairs"),
            });
            encode_sort_kernel(
                ctx,
                cache,
                &mut encoder,
                "iota",
                &[BindingSpec::uniform(0), BindingSpec::storage(4)],
                &[(0, &params), (4, &identity)],
                blocks,
            )?;
            encode_radix_sort_pairs(ctx, cache, &mut encoder, lo_in, &identity, &mut scratch)?;
            let order_by_lo = scratch.values_a.clone();
            encode_sort_kernel(
                ctx,
                cache,
                &mut encoder,
                "gather_single",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage_read_only(3),
                    BindingSpec::storage(4),
                ],
                &[(0, &params), (1, hi_in), (3, &order_by_lo), (4, &hi_b)],
                blocks,
            )?;
            encode_radix_sort_pairs(ctx, cache, &mut encoder, &hi_b, &order_by_lo, &mut scratch)?;
            let final_order = scratch.values_a.clone();
            let sorted_hi = scratch.keys_a.clone();
            encoder.copy_buffer_to_buffer(&sorted_hi, 0, &hi_out, 0, bytes);
            encode_sort_kernel(
                ctx,
                cache,
                &mut encoder,
                "gather_pair",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage_read_only(3),
                    BindingSpec::storage(4),
                    BindingSpec::storage(5),
                ],
                &[
                    (0, &params),
                    (1, lo_in),
                    (2, payload_in),
                    (3, &final_order),
                    (4, &lo_out),
                    (5, &payload_out),
                ],
                blocks,
            )?;
            let _ = queue.submit([encoder.finish()]);
            Ok(())
        })();
        scratch.release(pool);
        encode_result
    })();

    match result {
        Ok(()) => {
            passes
                .record(1)
                .record(4 * 5)
                .record(1)
                .record(4 * 5)
                .record(1);
            let mut iter = tracked.into_iter();
            let hi = iter
                .next()
                .map(|(_, buffer)| buffer)
                .expect("hi output tracked");
            let lo = iter
                .next()
                .map(|(_, buffer)| buffer)
                .expect("lo output tracked");
            let payload = iter
                .next()
                .map(|(_, buffer)| buffer)
                .expect("payload output tracked");
            for (kind, buffer) in iter {
                pool.release(kind, buffer);
            }
            Ok(GpuSortedLexPairs {
                hi,
                lo,
                payload,
                len: count,
            })
        }
        Err(err) => {
            release_tracked(pool, tracked);
            Err(err)
        }
    }
}
