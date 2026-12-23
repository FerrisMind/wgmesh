//! Parallel union-find primitive for undirected `u32` edges.
//!
//! Hooking links the larger root of each edge endpoint pair to the smaller root with `atomicMin`
//! until no edge changes, then a compression pass resolves every vertex to its component root.
//! The root of a component is its minimum vertex id, independent of scheduling order.

use bytemuck::{Pod, Zeroable};
use wgmesh_core::{Result, WgMeshError};

use super::{validate_len, workgroup_count};
use crate::error::capture_gpu_errors;
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const UNION_FIND_WGSL: &str = include_str!("../../shaders/union_find.wgsl");

/// Uniform control block shared by the union-find shader entry points.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct UnionFindParams {
    num_vertices: u32,
    num_edges: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Compute connected-component roots for `n_vertices` and undirected `edges`.
///
/// Roots are the minimum vertex id in each component (deterministic). Returns one root per vertex.
///
/// # Errors
/// - `InvalidInput` if any edge endpoint is `>= n_vertices`, `n_vertices == 0` with non-empty
///   edges, or lengths exceed `u32::MAX` (or an edge list that cannot be flattened into `u32`
///   indices).
/// - `LimitExceeded` if buffers or dispatch counts exceed device limits.
/// - `InternalError` if hooking does not converge within `n_vertices` rounds.
/// - GPU errors mapped per [`BufferPool`] and [`PipelineCache`].
pub fn union_find_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n_vertices: u32,
    edges: &[[u32; 2]],
) -> Result<Vec<u32>> {
    let num_edges = validate_edges(n_vertices, edges)?;
    if n_vertices == 0 {
        return Ok(Vec::new());
    }
    if num_edges == 0 {
        return Ok((0..n_vertices).collect());
    }
    validate_dispatch(ctx, n_vertices, num_edges)?;

    let initial: Vec<u32> = (0..n_vertices).collect();
    let mut edges_flat = Vec::with_capacity(edges.len() * 2);
    for edge in edges {
        edges_flat.extend_from_slice(edge);
    }
    let params = UnionFindParams {
        num_vertices: n_vertices,
        num_edges,
        _pad0: 0,
        _pad1: 0,
    };

    let mut owned: Vec<(BufferKind, wgpu::Buffer)> = Vec::with_capacity(5);
    let result = run_union_find(ctx, pool, cache, &initial, &edges_flat, &params, &mut owned);
    for (kind, buffer) in owned {
        pool.release(kind, buffer);
    }
    result
}

/// Validate edge endpoints and return the edge count.
///
/// # Errors
/// `InvalidInput` if the edge count or flattened edge list does not fit in `u32` indices, or if
/// any endpoint is `>= n_vertices`.
fn validate_edges(n_vertices: u32, edges: &[[u32; 2]]) -> Result<u32> {
    let num_edges = validate_len(edges.len())?;
    if edges.len() > (u32::MAX / 2) as usize {
        return Err(WgMeshError::InvalidInput(format!(
            "edge count {} exceeds u32 index range for flattened endpoints",
            edges.len()
        )));
    }
    for (index, &[u, v]) in edges.iter().enumerate() {
        if u >= n_vertices || v >= n_vertices {
            return Err(WgMeshError::InvalidInput(format!(
                "edge {index} ({u}, {v}) references a vertex >= n_vertices {n_vertices}"
            )));
        }
    }
    Ok(num_edges)
}

fn validate_dispatch(ctx: &GpuContext, n_vertices: u32, num_edges: u32) -> Result<()> {
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    for (label, items) in [("vertices", n_vertices), ("edges", num_edges)] {
        let blocks = workgroup_count(items);
        if blocks > max {
            return Err(WgMeshError::LimitExceeded(format!(
                "union-find {label} require {blocks} workgroups, exceeding \
                 max_compute_workgroups_per_dimension {max}"
            )));
        }
    }
    Ok(())
}

fn run_union_find(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    initial: &[u32],
    edges_flat: &[u32],
    params: &UnionFindParams,
    owned: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<Vec<u32>> {
    let device = ctx.device()?;
    let queue = ctx.queue()?;

    let parent_buf = pool.upload(initial)?;
    owned.push((BufferKind::Storage, parent_buf.clone()));
    let edges_buf = pool.upload(edges_flat)?;
    owned.push((BufferKind::Storage, edges_buf.clone()));
    let changed_buf = pool.upload(&[0u32])?;
    owned.push((BufferKind::Storage, changed_buf.clone()));
    let roots_buf = pool.acquire(BufferKind::Storage, u64::from(params.num_vertices) * 4)?;
    owned.push((BufferKind::Storage, roots_buf.clone()));
    let params_buf = pool.upload_uniform(params)?;
    owned.push((BufferKind::Uniform, params_buf.clone()));

    let hook_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage(2),
        BindingSpec::storage(3),
    ];
    let hook_layout = cache.bind_group_layout(&hook_specs)?;
    let hook_pipeline = cache.compute_pipeline(UNION_FIND_WGSL, "hook", &hook_specs)?;
    let hook_group = capture_gpu_errors(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgmesh-union-find-hook"),
            layout: &hook_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: edges_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: parent_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: changed_buf.as_entire_binding(),
                },
            ],
        })
    })?;

    let compress_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage(2),
    ];
    let compress_layout = cache.bind_group_layout(&compress_specs)?;
    let compress_pipeline = cache.compute_pipeline(UNION_FIND_WGSL, "compress", &compress_specs)?;
    let compress_group = capture_gpu_errors(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgmesh-union-find-compress"),
            layout: &compress_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: parent_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: roots_buf.as_entire_binding(),
                },
            ],
        })
    })?;

    let edge_blocks = workgroup_count(params.num_edges);
    let mut converged = false;
    for _round in 0..params.num_vertices {
        queue.write_buffer(&changed_buf, 0, bytemuck::bytes_of(&0u32));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-union-find-hook"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgmesh-union-find-hook-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&hook_pipeline);
            pass.set_bind_group(0, &hook_group, &[]);
            pass.dispatch_workgroups(edge_blocks, 1, 1);
        }
        let _ = queue.submit([encoder.finish()]);
        poll_device(device)?;
        let changed = pool.readback::<u32>(&changed_buf, 1)?[0];
        if changed == 0 {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(WgMeshError::InternalError(
            "union-find hook did not converge".to_owned(),
        ));
    }

    let vertex_blocks = workgroup_count(params.num_vertices);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wgmesh-union-find-compress"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgmesh-union-find-compress-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&compress_pipeline);
        pass.set_bind_group(0, &compress_group, &[]);
        pass.dispatch_workgroups(vertex_blocks, 1, 1);
    }
    let _ = queue.submit([encoder.finish()]);
    poll_device(device)?;
    pool.readback::<u32>(&roots_buf, params.num_vertices as usize)
}

fn poll_device(device: &wgpu::Device) -> Result<()> {
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map(|_| ())
        .map_err(|err| WgMeshError::BufferMapFailed(format!("device poll failed: {err}")))
}

#[cfg(test)]
mod tests;
