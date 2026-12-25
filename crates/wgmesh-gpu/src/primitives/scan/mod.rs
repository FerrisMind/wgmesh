//! Prefix sum (exclusive and inclusive) of `u32` values on the GPU.
//!
//! The scan runs as three compute passes over a single encoded command buffer:
//! a per-workgroup Hillis-Steele scan, a single-workgroup scan of the block totals, and a final
//! pass that adds block offsets (and the original value for inclusive scans).

use bytemuck::{Pod, Zeroable};
use wgmesh_core::ErrorDetail;
use wgmesh_core::{Result, WgMeshError};

use super::{validate_len, workgroup_count};
use crate::error::{capture_gpu_errors, submit_encoder};
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const SCAN_WGSL: &str = include_str!("../../shaders/scan.wgsl");

/// Uniform control block shared by the scan shader entry points.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct ScanParams {
    n: u32,
    blocks: u32,
    inclusive: u32,
    _pad: u32,
}

impl ScanParams {
    /// Build scan parameters for `n` elements with the requested scan mode.
    pub(crate) fn new(n: u32, inclusive: bool) -> Self {
        Self {
            n,
            blocks: workgroup_count(n),
            inclusive: u32::from(inclusive),
            _pad: 0,
        }
    }
}

/// Scratch buffers for a scan of `n` elements (one `u32` per workgroup per buffer).
pub(crate) struct ScanScratch {
    pub(crate) block_sums: wgpu::Buffer,
    pub(crate) block_offsets: wgpu::Buffer,
}

impl ScanScratch {
    /// Acquire scratch buffers sized for `n` elements.
    ///
    /// # Errors
    /// `LimitExceeded` per [`BufferPool::acquire`].
    pub(crate) fn new(pool: &mut BufferPool, n: u32) -> Result<Self> {
        let bytes = u64::from(workgroup_count(n)) * 4;
        let block_sums = pool.acquire(BufferKind::Storage, bytes)?;
        match pool.acquire(BufferKind::Storage, bytes) {
            Ok(block_offsets) => Ok(Self {
                block_sums,
                block_offsets,
            }),
            Err(err) => {
                pool.release(BufferKind::Storage, block_sums);
                Err(err)
            }
        }
    }

    /// Return both scratch buffers to `pool`.
    pub(crate) fn release(self, pool: &mut BufferPool) {
        pool.release(BufferKind::Storage, self.block_sums);
        pool.release(BufferKind::Storage, self.block_offsets);
    }

    /// Append cloned handles for both scratch buffers to an external tracking list.
    pub(crate) fn track(&self, tracked: &mut Vec<(BufferKind, wgpu::Buffer)>) {
        tracked.push((BufferKind::Storage, self.block_sums.clone()));
        tracked.push((BufferKind::Storage, self.block_offsets.clone()));
    }
}

/// Exclusive prefix sum of `input` (u32). Empty input returns an empty vector without GPU work.
///
/// Sums are expected to fit in `u32`.
///
/// # Errors
/// `InvalidInput` if `input.len() > u32::MAX`; `LimitExceeded` if scratch sizes or dispatch counts
/// exceed device limits; GPU errors mapped per `BufferPool`/`PipelineCache`.
pub fn scan_exclusive_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    input: &[u32],
) -> Result<Vec<u32>> {
    scan_u32(ctx, pool, cache, input, false)
}

/// Inclusive prefix sum of `input` (u32). Empty input returns an empty vector without GPU work.
///
/// Sums are expected to fit in `u32`.
///
/// # Errors
/// Same as [`scan_exclusive_u32`].
pub fn scan_inclusive_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    input: &[u32],
) -> Result<Vec<u32>> {
    scan_u32(ctx, pool, cache, input, true)
}

fn scan_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    input: &[u32],
    inclusive: bool,
) -> Result<Vec<u32>> {
    let n = validate_len(input.len())?;
    if n == 0 {
        return Ok(Vec::new());
    }
    validate_blocks(ctx, n)?;
    let params = ScanParams::new(n, inclusive);

    let mut tracked: Vec<(BufferKind, wgpu::Buffer)> = Vec::new();
    let result = (|| -> Result<Vec<u32>> {
        let device = ctx.device()?;
        let queue = ctx.queue()?;
        let input_buf = pool.upload(input)?;
        tracked.push((BufferKind::Storage, input_buf.clone()));
        let output_buf = pool.acquire(BufferKind::Storage, u64::from(n) * 4)?;
        tracked.push((BufferKind::Storage, output_buf.clone()));
        let params_buf = pool.upload_uniform(&params)?;
        tracked.push((BufferKind::Uniform, params_buf.clone()));
        let scratch = ScanScratch::new(pool, n)?;
        scratch.track(&mut tracked);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-scan"),
        });
        encode_scan(
            ctx,
            cache,
            &mut encoder,
            &input_buf,
            &output_buf,
            n,
            &params_buf,
            &scratch,
        )?;
        submit_encoder(device, queue, encoder)?;
        pool.readback::<u32>(&output_buf, input.len())
    })();

    for (kind, buffer) in tracked {
        pool.release(kind, buffer);
    }
    result
}

fn validate_blocks(ctx: &GpuContext, n: u32) -> Result<u32> {
    let blocks = workgroup_count(n);
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    if blocks > max {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "scan requires {blocks} workgroups, exceeding max_compute_workgroups_per_dimension {max}"
        ))));
    }
    Ok(blocks)
}

/// Encode all scan passes into `encoder` (no submit/readback). `output` must have >= n u32 elements.
///
/// `params` must be a uniform buffer holding a `ScanParams` built with `ScanParams::new(n,
/// inclusive)` for the same `n`; it carries both the inclusive flag and the matching block count.
/// `n == 0` encodes nothing.
///
/// # Errors
/// `LimitExceeded` if the number of workgroups exceeds device limits; GPU errors mapped per
/// [`PipelineCache`].
#[allow(clippy::too_many_arguments)] // fixed signature shared by compact/csr callers
pub(crate) fn encode_scan(
    ctx: &GpuContext,
    cache: &mut PipelineCache,
    encoder: &mut wgpu::CommandEncoder,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    n: u32,
    params: &wgpu::Buffer,
    scratch: &ScanScratch,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("wgmesh-scan-pass"),
        timestamp_writes: None,
    });
    encode_scan_in_pass(ctx, cache, &mut pass, input, output, n, params, scratch)
}

/// Encodes the three scan dispatches into an existing compute pass so the
/// dependency barriers stay inline with the dispatch body.
///
/// # Errors
/// Same as [`encode_scan`].
#[allow(clippy::too_many_arguments)] // fixed signature shared by compact/csr callers
pub(crate) fn encode_scan_in_pass(
    ctx: &GpuContext,
    cache: &mut PipelineCache,
    pass: &mut wgpu::ComputePass<'_>,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    n: u32,
    params: &wgpu::Buffer,
    scratch: &ScanScratch,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let blocks = validate_blocks(ctx, n)?;
    let device = ctx.device()?;

    let block_scan_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage(2),
        BindingSpec::storage(4),
    ];
    let block_scan_layout = cache.bind_group_layout(&block_scan_specs)?;
    let block_scan_pipeline = cache.compute_pipeline(SCAN_WGSL, "block_scan", &block_scan_specs)?;
    let block_scan_group = capture_gpu_errors(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgmesh-scan-block"),
            layout: &block_scan_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scratch.block_sums.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: output.as_entire_binding(),
                },
            ],
        })
    })?;

    let block_sums_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage(2),
        BindingSpec::storage(3),
    ];
    let block_sums_layout = cache.bind_group_layout(&block_sums_specs)?;
    let block_sums_pipeline =
        cache.compute_pipeline(SCAN_WGSL, "scan_block_sums", &block_sums_specs)?;
    let block_sums_group = capture_gpu_errors(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgmesh-scan-block-sums"),
            layout: &block_sums_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scratch.block_sums.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scratch.block_offsets.as_entire_binding(),
                },
            ],
        })
    })?;

    let add_offsets_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage(3),
        BindingSpec::storage(4),
    ];
    let add_offsets_layout = cache.bind_group_layout(&add_offsets_specs)?;
    let add_offsets_pipeline =
        cache.compute_pipeline(SCAN_WGSL, "add_offsets", &add_offsets_specs)?;
    let add_offsets_group = capture_gpu_errors(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgmesh-scan-add-offsets"),
            layout: &add_offsets_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scratch.block_offsets.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: output.as_entire_binding(),
                },
            ],
        })
    })?;

    pass.set_pipeline(&block_scan_pipeline);
    pass.set_bind_group(0, &block_scan_group, &[]);
    pass.dispatch_workgroups(blocks, 1, 1);
    pass.set_pipeline(&block_sums_pipeline);
    pass.set_bind_group(0, &block_sums_group, &[]);
    pass.dispatch_workgroups(1, 1, 1);
    pass.set_pipeline(&add_offsets_pipeline);
    pass.set_bind_group(0, &add_offsets_group, &[]);
    pass.dispatch_workgroups(blocks, 1, 1);
    Ok(())
}

#[cfg(test)]
mod tests;
