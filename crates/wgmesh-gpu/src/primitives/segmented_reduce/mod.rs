//! Deterministic segmented reduction (sum) over contiguous segments.
//!
//! Each segment is reduced by one workgroup: every lane accumulates a strided partial in
//! sequence, writes it to shared memory, and a fixed binary tree (strides 32..1) combines the
//! partials. No atomics are used, so the addition order — and thus the result, including `f32`
//! rounding — is deterministic across runs.

use bytemuck::{Pod, Zeroable};
use wgmesh_core::ErrorDetail;
use wgmesh_core::{Result, WgMeshError};

use super::validate_len;
use crate::error::{capture_gpu_errors, submit_encoder};
use crate::mesh::dispatch::{DispatchGrid, grid_error};
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const SEGMENTED_REDUCE_U32_WGSL: &str = include_str!("../../shaders/segmented_reduce_u32.wgsl");
const SEGMENTED_REDUCE_F32_WGSL: &str = include_str!("../../shaders/segmented_reduce_f32.wgsl");

const BINDINGS: [BindingSpec; 4] = [
    BindingSpec::uniform(0),
    BindingSpec::storage_read_only(1),
    BindingSpec::storage_read_only(2),
    BindingSpec::storage(3),
];

/// Uniform control block shared by both segmented reduce shaders.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SegReduceParams {
    num_segments: u32,
    values_len: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Validate segment offsets and derive `(num_segments, values_len)` as `u32`.
///
/// # Errors
/// `InvalidInput` if `offsets` is empty, does not start at 0, is not non-decreasing, ends at a
/// value other than `values_len`, or if segment or value counts exceed `u32::MAX`.
pub(crate) fn validate_offsets(offsets: &[u32], values_len: usize) -> Result<(u32, u32)> {
    if offsets.is_empty() {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(
            "offsets must contain at least one element".to_owned(),
        )));
    }
    if offsets[0] != 0 {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(
            "offsets must start at 0".to_owned(),
        )));
    }
    if offsets.windows(2).any(|pair| pair[1] < pair[0]) {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(
            "offsets must be non-decreasing".to_owned(),
        )));
    }
    let last = offsets[offsets.len() - 1];
    if last as usize != values_len {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "offsets end at {last} but there are {values_len} values"
        ))));
    }
    let values_len_u32 = validate_len(values_len)?;
    let num_segments = u32::try_from(offsets.len() - 1).map_err(|_| {
        WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "segment count {} exceeds u32::MAX",
            offsets.len() - 1
        )))
    })?;
    Ok((num_segments, values_len_u32))
}

/// Deterministic segmented reduction (sum) over contiguous segments defined by `offsets`.
///
/// `offsets.len() == num_segments + 1`, `offsets[0] == 0`, non-decreasing, `offsets.last() == values.len()`.
/// Each segment is reduced by one workgroup: per-lane sequential partials in shared memory then a
/// fixed binary tree reduction.
///
/// # Errors
/// - `InvalidInput` if offsets are empty, not monotonic, start at non-zero, end != values.len(),
///   or lengths exceed `u32::MAX`.
/// - `LimitExceeded` if the segment count needs a workgroup grid that cannot be represented
///   within `max_compute_workgroups_per_dimension` per dimension.
/// - `BackendUnsupported` for a CPU context with at least one segment; GPU errors mapped per
///   [`BufferPool`]/[`PipelineCache`].
pub fn segmented_reduce_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    offsets: &[u32],
    values: &[u32],
) -> Result<Vec<u32>> {
    run(ctx, pool, cache, SEGMENTED_REDUCE_U32_WGSL, offsets, values)
}

/// Deterministic segmented sum for `f32` values. Same ordering guarantees as [`segmented_reduce_u32`].
///
/// # Errors
/// Same as [`segmented_reduce_u32`].
pub fn segmented_reduce_f32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    offsets: &[u32],
    values: &[f32],
) -> Result<Vec<f32>> {
    run(ctx, pool, cache, SEGMENTED_REDUCE_F32_WGSL, offsets, values)
}

fn run<T: Pod>(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    shader: &str,
    offsets: &[u32],
    values: &[T],
) -> Result<Vec<T>> {
    let (num_segments, values_len) = validate_offsets(offsets, values.len())?;
    if num_segments == 0 {
        return Ok(Vec::new());
    }
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    let grid = DispatchGrid::from_blocks(num_segments, max)
        .map_err(|e| grid_error("segmented reduce", e))?;
    let params = SegReduceParams {
        num_segments,
        values_len,
        _pad0: 0,
        _pad1: 0,
    };

    let mut owned: Vec<(BufferKind, wgpu::Buffer)> = Vec::with_capacity(4);
    let result = (|| -> Result<Vec<T>> {
        let offsets_buf = pool.upload(offsets)?;
        owned.push((BufferKind::Storage, offsets_buf.clone()));
        let values_buf = if values.is_empty() {
            pool.acquire(BufferKind::Storage, 4)?
        } else {
            pool.upload(values)?
        };
        owned.push((BufferKind::Storage, values_buf.clone()));
        let output_buf = pool.acquire(BufferKind::Storage, u64::from(num_segments) * 4)?;
        owned.push((BufferKind::Storage, output_buf.clone()));
        let params_buf = pool.upload_uniform(&params)?;
        owned.push((BufferKind::Uniform, params_buf.clone()));

        dispatch::<T>(
            ctx,
            pool,
            cache,
            shader,
            &offsets_buf,
            &values_buf,
            &output_buf,
            &params_buf,
            num_segments,
            grid,
        )
    })();

    for (kind, buffer) in owned {
        pool.release(kind, buffer);
    }
    result
}

#[allow(clippy::too_many_arguments)] // fixed argument set shared by u32/f32 callers
fn dispatch<T: Pod>(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    shader: &str,
    offsets_buf: &wgpu::Buffer,
    values_buf: &wgpu::Buffer,
    output_buf: &wgpu::Buffer,
    params_buf: &wgpu::Buffer,
    num_segments: u32,
    grid: DispatchGrid,
) -> Result<Vec<T>> {
    let device = ctx.device()?;
    let queue = ctx.queue()?;
    let layout = cache.bind_group_layout(&BINDINGS)?;
    let pipeline = cache.compute_pipeline(shader, "main", &BINDINGS)?;
    let bind_group = capture_gpu_errors(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgmesh-segmented-reduce"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: offsets_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: values_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output_buf.as_entire_binding(),
                },
            ],
        })
    })?;

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wgmesh-segmented-reduce"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgmesh-segmented-reduce-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(grid.x, grid.y, 1);
    }
    submit_encoder(device, queue, encoder)?;
    pool.readback::<T>(output_buf, num_segments as usize)
}

#[cfg(test)]
mod tests;
