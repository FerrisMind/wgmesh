//! Stable stream compaction of `u32` values.
//!
//! Mask entries are converted to 0/1 flags and prefix-summed with the scan primitive, then a
//! single scatter pass writes each selected value to its exclusive prefix offset. The output
//! preserves input order.

use bytemuck::{Pod, Zeroable};
use wgmesh_core::ErrorDetail;
use wgmesh_core::{Result, WgMeshError};

use super::scan::{ScanParams, ScanScratch, encode_scan_in_pass};
use super::{validate_len, workgroup_count};
use crate::error::{capture_gpu_errors, submit_encoder};
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const COMPACT_SCATTER_WGSL: &str = include_str!("../../shaders/compact_scatter.wgsl");

/// Uniform control block matching the scatter shader's `CompactParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CompactParams {
    n: u32,
    _pad: [u32; 3],
}

/// Convert a raw mask into 0/1 flags: zero stays 0, any non-zero value becomes 1.
fn flags(mask: &[u32]) -> Vec<u32> {
    mask.iter().map(|&m| u32::from(m != 0)).collect()
}

/// Stable compaction: keep `values[i]` where `mask[i] != 0`, preserving input order.
///
/// Empty input returns an empty vector without GPU work.
///
/// # Errors
/// - `InvalidInput` if `values.len() != mask.len()`, lengths exceed `u32::MAX`, or mask is empty
///   with non-empty values.
/// - `LimitExceeded` if scratch buffers or dispatch counts exceed device limits.
pub fn compact_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    values: &[u32],
    mask: &[u32],
) -> Result<Vec<u32>> {
    if values.len() != mask.len() {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "values length {} does not match mask length {}",
            values.len(),
            mask.len()
        ))));
    }
    let n = validate_len(values.len())?;
    let _ = validate_len(mask.len())?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let count = u32::try_from(mask.iter().filter(|&&m| m != 0).count())
        .map_err(|_| WgMeshError::InvalidInput(ErrorDetail::new("compaction count exceeds u32")))?;
    let blocks = workgroup_count(n);
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    if blocks > max {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "compact requires {blocks} workgroups, exceeding max_compute_workgroups_per_dimension {max}"
        ))));
    }

    let flags = flags(mask);
    let scan_params = ScanParams::new(n, false);
    let compact_params = CompactParams { n, _pad: [0; 3] };

    let scatter_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage_read_only(2),
        BindingSpec::storage_read_only(3),
        BindingSpec::storage(4),
    ];

    let mut tracked: Vec<(BufferKind, wgpu::Buffer)> = Vec::new();
    let result = (|| -> Result<Vec<u32>> {
        let device = ctx.device()?;
        let queue = ctx.queue()?;
        let flags_buf = pool.upload(&flags)?;
        tracked.push((BufferKind::Storage, flags_buf.clone()));
        let values_buf = pool.upload(values)?;
        tracked.push((BufferKind::Storage, values_buf.clone()));
        let prefix_buf = pool.acquire(BufferKind::Storage, u64::from(n) * 4)?;
        tracked.push((BufferKind::Storage, prefix_buf.clone()));
        let output_buf = pool.acquire(BufferKind::Storage, u64::from(n) * 4)?;
        tracked.push((BufferKind::Storage, output_buf.clone()));
        let scan_params_buf = pool.upload_uniform(&scan_params)?;
        tracked.push((BufferKind::Uniform, scan_params_buf.clone()));
        let compact_params_buf = pool.upload_uniform(&compact_params)?;
        tracked.push((BufferKind::Uniform, compact_params_buf.clone()));
        let scratch = ScanScratch::new(pool, n)?;
        scratch.track(&mut tracked);

        let scatter_layout = cache.bind_group_layout(&scatter_specs)?;
        let scatter_pipeline =
            cache.compute_pipeline(COMPACT_SCATTER_WGSL, "main", &scatter_specs)?;
        let scatter_group = capture_gpu_errors(device, || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wgmesh-compact-scatter"),
                layout: &scatter_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: compact_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: flags_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: prefix_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: values_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: output_buf.as_entire_binding(),
                    },
                ],
            })
        })?;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-compact"),
        });
        {
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgmesh-compact-pass"),
                timestamp_writes: None,
            });
            encode_scan_in_pass(
                ctx,
                cache,
                &mut compute,
                &flags_buf,
                &prefix_buf,
                n,
                &scan_params_buf,
                &scratch,
            )?;
            compute.set_pipeline(&scatter_pipeline);
            compute.set_bind_group(0, &scatter_group, &[]);
            compute.dispatch_workgroups(blocks, 1, 1);
        }
        submit_encoder(device, queue, encoder)?;
        pool.readback::<u32>(&output_buf, count as usize)
    })();

    for (kind, buffer) in tracked {
        pool.release(kind, buffer);
    }
    result
}

#[cfg(test)]
mod tests;
