//! GPU structural cleanup pipelines: hole filling, non-manifold edge repair and
//! face orientation unification.
//!
//! All three operations start from the same GPU-resident valid-face
//! compaction (in-range, distinct-index faces in input order) and then compose
//! the Task 2 connectivity stages instead of round-tripping topology through
//! the CPU:
//!
//! - [`GpuExecutor::fill_holes`](crate::mesh::GpuExecutor::fill_holes) builds
//!   connectivity on the compacted mesh,
//!   reads the boundary-loop run offsets/edges through the boundary-loop stage,
//!   runs deterministic per-loop perimeter/centroid reductions and emits
//!   centroid fans in reference order (`{max, min, centroid}` per sorted boundary
//!   edge).
//! - [`GpuExecutor::repair_non_manifold_edges`](crate::mesh::GpuExecutor::repair_non_manifold_edges)
//!   derives corner-union pairs from
//!   the manifold edge adjacency, resolves them with the shared GPU
//!   `build_components` union-find (roots are minimum corner indices) and
//!   gathers new vertices and remapped faces on the GPU.
//! - [`GpuExecutor::unify_face_orientations`](crate::mesh::GpuExecutor::unify_face_orientations)
//!   derives the manifold-edge
//!   direction constraints and resolves per-face flip parity with bounded
//!   synchronous hook + compress rounds anchored at each component's minimum
//!   face id. Orientable components match CPU parity; non-orientable
//!   components follow the reference deterministic hook/compress tie-break,
//!   which may diverge from CPU BFS first-wins.
//!
//! Host interaction is limited to scalar control reads (valid face count,
//! connectivity counts, loop selection totals) and output sizing. No
//! `u64`/`f64`, no floating-point atomics and no CPU-side graph work are used.

use bytemuck::{Pod, Zeroable};
use wgmesh_core::ErrorDetail;
use wgmesh_core::{FillHolesOptions, Result, WgMeshError};

use super::connectivity::{GpuConnectivity, build_components, build_connectivity, read_counts};
use super::dispatch::{DispatchGrid, grid_error};
use super::storage::PassStats;
use super::wgsl::MESH_WORKGROUP_SIZE;
use super::{GpuMeshData, GpuOpResult};
use crate::error::{capture_gpu_errors, submit_encoder_labeled};
use crate::primitives::scan::{ScanParams, ScanScratch, encode_scan};
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const FILL_HOLES_WGSL: &str = include_str!("../shaders/mesh_fill_holes.wgsl");
const REPAIR_WGSL: &str = include_str!("../shaders/mesh_repair_nonmanifold.wgsl");
const UNIFY_WGSL: &str = include_str!("../shaders/mesh_unify_orientations.wgsl");

/// Uniform control block shared by the structural cleanup kernels.
///
/// Layout (16 bytes): `n`, `vertex_count`, `valid_count`, `max_perimeter`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct CleanupParams {
    n: u32,
    vertex_count: u32,
    valid_count: u32,
    max_perimeter: f32,
}

impl CleanupParams {
    const fn new(n: u32, vertex_count: u32, valid_count: u32) -> Self {
        Self {
            n,
            vertex_count,
            valid_count,
            max_perimeter: 0.0,
        }
    }
}

const BIND_MARK_SPECS: [BindingSpec; 3] = [
    BindingSpec::uniform(0),
    BindingSpec::storage_read_only(1),
    BindingSpec::storage(2),
];

const BIND_SCATTER_SPECS: [BindingSpec; 5] = [
    BindingSpec::uniform(0),
    BindingSpec::storage_read_only(1),
    BindingSpec::storage(2),
    BindingSpec::storage_read_only(3),
    BindingSpec::storage(4),
];

fn blocks_for(n: u32) -> u32 {
    n.div_ceil(MESH_WORKGROUP_SIZE)
}

fn validate_blocks(ctx: &GpuContext, n: u32, what: &str) -> Result<DispatchGrid> {
    let blocks = blocks_for(n);
    validate_workgroups(ctx, blocks, what)
}

fn validate_workgroups(ctx: &GpuContext, workgroups: u32, what: &str) -> Result<DispatchGrid> {
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    DispatchGrid::from_blocks(workgroups, max).map_err(|e| grid_error(&format!("mesh {what}"), e))
}

/// RAII tracker for pooled buffers acquired during one cleanup operation.
///
/// Every tracked buffer is returned to the pool when this guard drops, so
/// error returns and readback failures release their scratch and intermediate
/// resources instead of dropping them. Output buffers must be untracked before
/// they are moved into the result mesh.
struct Temps<'a> {
    pool: &'a mut BufferPool,
    items: Vec<(BufferKind, wgpu::Buffer)>,
}

impl<'a> Temps<'a> {
    fn new(pool: &'a mut BufferPool) -> Self {
        Self {
            pool,
            items: Vec::new(),
        }
    }

    fn pool(&mut self) -> &mut BufferPool {
        self.pool
    }

    fn track(&mut self, kind: BufferKind, buffer: &wgpu::Buffer) {
        self.items.push((kind, buffer.clone()));
    }

    fn untrack(&mut self, buffer: &wgpu::Buffer) {
        if let Some(index) = self.items.iter().position(|(_, tracked)| tracked == buffer) {
            self.items.swap_remove(index);
        }
    }

    fn storage(&mut self, bytes: u64) -> Result<wgpu::Buffer> {
        let buffer = self.pool.acquire(BufferKind::Storage, bytes)?;
        self.track(BufferKind::Storage, &buffer);
        Ok(buffer)
    }

    fn uniform<T: Pod>(&mut self, value: &T) -> Result<wgpu::Buffer> {
        let buffer = self.pool.upload_uniform(value)?;
        self.track(BufferKind::Uniform, &buffer);
        Ok(buffer)
    }

    fn scratch(&mut self, n: u32) -> Result<ScanScratch> {
        let scratch = ScanScratch::new(self.pool, n)?;
        self.track(BufferKind::Storage, &scratch.block_sums);
        self.track(BufferKind::Storage, &scratch.block_offsets);
        Ok(scratch)
    }
}

impl Drop for Temps<'_> {
    fn drop(&mut self) {
        for (kind, buffer) in self.items.drain(..) {
            self.pool.release(kind, buffer);
        }
    }
}

fn create_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    entries: &[(u32, &wgpu::Buffer)],
) -> Result<wgpu::BindGroup> {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: buffer.as_entire_binding(),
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

#[allow(clippy::too_many_arguments)] // pipeline encode helper threads context, cache, bindings and dispatch size
fn encode_kernel(
    ctx: &GpuContext,
    cache: &mut PipelineCache,
    encoder: &mut wgpu::CommandEncoder,
    source: &str,
    entry: &str,
    specs: &[BindingSpec],
    entries: &[(u32, &wgpu::Buffer)],
    grid: DispatchGrid,
) -> Result<()> {
    let device = ctx.device()?;
    let layout = cache.bind_group_layout(specs)?;
    let pipeline = cache.compute_pipeline(source, entry, specs)?;
    let group = create_group(device, "wgmesh-structural-kernel", &layout, entries)?;
    if grid.blocks == 0 {
        return Ok(());
    }
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgmesh-structural-kernel-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(grid.x, grid.y, 1);
    }
    Ok(())
}

fn copy_u32(
    encoder: &mut wgpu::CommandEncoder,
    src: &wgpu::Buffer,
    src_index: u32,
    dst: &wgpu::Buffer,
    dst_index: usize,
) {
    encoder.copy_buffer_to_buffer(src, u64::from(src_index) * 4, dst, dst_index as u64 * 4, 4);
}

/// Compaction result kept GPU-resident for downstream stages.
struct ValidFaces {
    faces: wgpu::Buffer,
    count: u32,
    passes: PassStats,
}

/// Compacts faces with in-range, distinct indices in input order.
///
/// `wgsl` must expose `mark_valid_faces` (bindings 0-2) and
/// `scatter_valid_faces` (bindings 0-4).
fn compact_valid_faces(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &GpuMeshData,
    wgsl: &str,
    what: &str,
) -> Result<ValidFaces> {
    let face_count = mesh.face_count();
    let vertex_count = mesh.vertex_count();
    let mut passes = PassStats::new();
    if face_count == 0 {
        let faces = pool.acquire(BufferKind::Storage, 4)?;
        return Ok(ValidFaces {
            faces,
            count: 0,
            passes,
        });
    }
    let blocks = validate_blocks(ctx, face_count, what)?;
    let device = ctx.device()?;
    let queue = ctx.queue()?;
    let mut temps = Temps::new(pool);
    let kept = temps.storage(u64::from(face_count) * 16)?;

    let result = (|| -> Result<u32> {
        let flags = temps.storage(u64::from(face_count) * 4)?;
        let prefix = temps.storage(u64::from(face_count) * 4)?;
        let ctrl = temps.storage(4)?;
        let scratch = temps.scratch(face_count)?;
        let scan_params = temps.uniform(&ScanParams::new(face_count, true))?;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-valid-face-compaction"),
        });
        let params = temps.uniform(&CleanupParams::new(face_count, vertex_count, 0))?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            wgsl,
            "mark_valid_faces",
            &BIND_MARK_SPECS,
            &[(0, &params), (1, mesh.faces()), (2, &flags)],
            blocks,
        )?;
        passes.record(1);

        encode_scan(
            ctx,
            cache,
            &mut encoder,
            &flags,
            &prefix,
            face_count,
            &scan_params,
            &scratch,
        )?;
        passes.record(3);
        copy_u32(&mut encoder, &prefix, face_count - 1, &ctrl, 0);

        let params = temps.uniform(&CleanupParams::new(face_count, vertex_count, 0))?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            wgsl,
            "scatter_valid_faces",
            &BIND_SCATTER_SPECS,
            &[
                (0, &params),
                (1, mesh.faces()),
                (2, &flags),
                (3, &prefix),
                (4, &kept),
            ],
            blocks,
        )?;
        passes.record(1);

        submit_encoder_labeled(device, queue, encoder, "cleanup compact valid faces")?;
        let readback = temps.pool().readback::<u32>(&ctrl, 1)?;
        Ok(readback[0])
    })();
    match result {
        Ok(count) => {
            temps.untrack(&kept);
            Ok(ValidFaces {
                faces: kept,
                count,
                passes,
            })
        }
        Err(err) => Err(err),
    }
}

/// Returns connectivity-owned pooled buffers once their work is submitted.
fn release_connectivity(pool: &mut BufferPool, connectivity: GpuConnectivity) {
    pool.release(BufferKind::Storage, connectivity.edges.edge_endpoints);
    pool.release(BufferKind::Storage, connectivity.edges.face2edge);
    pool.release(BufferKind::Storage, connectivity.edges.edge_prefix);
    pool.release(BufferKind::Storage, connectivity.edge_face_counts);
    pool.release(BufferKind::Storage, connectivity.edge2face.offsets);
    pool.release(BufferKind::Storage, connectivity.edge2face.indices);
    pool.release(BufferKind::Storage, connectivity.boundaries);
    pool.release(BufferKind::Storage, connectivity.boundary_prefix);
    pool.release(BufferKind::Storage, connectivity.vert2face.offsets);
    pool.release(BufferKind::Storage, connectivity.vert2face.indices);
    pool.release(BufferKind::Storage, connectivity.vert2edge.offsets);
    pool.release(BufferKind::Storage, connectivity.vert2edge.indices);
    pool.release(BufferKind::Storage, connectivity.vert_is_boundary);
    pool.release(BufferKind::Storage, connectivity.vert_is_manifold);
    pool.release(BufferKind::Storage, connectivity.vert2bound.offsets);
    pool.release(BufferKind::Storage, connectivity.vert2bound.indices);
    pool.release(BufferKind::Storage, connectivity.manifold_face_adj);
    pool.release(BufferKind::Storage, connectivity.manifold_face_prefix);
    pool.release(BufferKind::Storage, connectivity.manifold_bound_adj);
    pool.release(BufferKind::Storage, connectivity.manifold_bound_prefix);
    pool.release(BufferKind::Storage, connectivity.face_components.ids);
    pool.release(BufferKind::Storage, connectivity.boundary_components.ids);
    pool.release(BufferKind::Storage, connectivity.boundary_loops.offsets);
    pool.release(BufferKind::Storage, connectivity.boundary_loops.edges);
    pool.release(BufferKind::Storage, connectivity.counts);
}

impl super::GpuExecutor {
    /// Fills boundary loops whose perimeter is strictly below
    /// `options.max_hole_perimeter()` with a centroid fan.
    ///
    /// Valid faces (in-range, distinct indices) keep input order; malformed
    /// faces are dropped from the face list while all input vertices are kept.
    /// Each filled loop appends one centroid vertex (mean of boundary edge
    /// midpoints) in ascending loop component order and emits one triangle per
    /// boundary edge in sorted packed-edge order as `{max, min, centroid}`,
    /// matching the reference/CPU behavior. The output mesh is not compacted.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` when `options` is invalid (negative, NaN or infinite
    ///   perimeter limit).
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when buffers or dispatches exceed device limits.
    /// - Propagates GPU validation and readback errors.
    pub fn fill_holes(
        &mut self,
        mesh: &GpuMeshData,
        options: &FillHolesOptions,
    ) -> Result<GpuOpResult> {
        let ctx = self.context.clone();
        let _ = ctx.limits()?;
        options.validate()?;
        let pool = &mut self.pool;
        let cache = &mut self.cache;
        let vertex_count = mesh.vertex_count();
        if mesh.face_count() == 0 {
            let out = GpuMeshData::from_buffers(
                mesh.positions().clone(),
                mesh.faces().clone(),
                vertex_count,
                0,
            )?;
            return Ok(GpuOpResult::new(out, PassStats::new()));
        }

        let valid = compact_valid_faces(&ctx, pool, cache, mesh, FILL_HOLES_WGSL, "fill holes")?;
        let mut passes = valid.passes;
        if valid.count == 0 {
            let out = GpuMeshData::from_buffers(
                mesh.positions().clone(),
                mesh.faces().clone(),
                vertex_count,
                0,
            )?;
            pool.release(BufferKind::Storage, valid.faces);
            pool.release_memory()?;
            return Ok(GpuOpResult::new(out, passes));
        }

        let mut temps = Temps::new(pool);
        temps.track(BufferKind::Storage, &valid.faces);
        let mut connectivity: Option<GpuConnectivity> = None;
        let result = (|| -> Result<GpuOpResult> {
            let temp_mesh = GpuMeshData::from_buffers(
                mesh.positions().clone(),
                valid.faces.clone(),
                vertex_count,
                valid.count,
            )?;
            let conn = build_connectivity(&ctx, temps.pool(), cache, &temp_mesh)?;
            passes.merge(conn.passes);
            connectivity = Some(conn);
            let connectivity = connectivity.as_ref().expect("connectivity initialized");
            let counts = read_counts(temps.pool(), &connectivity.counts)?;
            let loop_count = counts.boundary_loop_count;
            let loop_edge_count = counts.boundary_loop_edge_count;

            let positions_capacity = u64::from(vertex_count) + u64::from(loop_count);
            let faces_capacity = u64::from(valid.count) + u64::from(loop_edge_count);
            if positions_capacity > u64::from(u32::MAX) || faces_capacity > u64::from(u32::MAX) {
                return Err(WgMeshError::LimitExceeded(ErrorDetail::new(
                    "hole-filled mesh element count exceeds u32 limits".to_owned(),
                )));
            }
            if loop_count > 0 {
                validate_workgroups(&ctx, loop_count, "hole loop reduction").and_then(|_| {
                    validate_blocks(&ctx, loop_count, "hole loop stages").map(|_| ())
                })?;
            }

            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let positions_out = temps.storage(positions_capacity.max(1) * 16)?;
            let faces_out = temps.storage(faces_capacity.max(1) * 16)?;
            let loop_edges_active = loop_count > 0 && loop_edge_count > 0;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-fill-holes"),
            });
            if vertex_count > 0 {
                encoder.copy_buffer_to_buffer(
                    mesh.positions(),
                    0,
                    &positions_out,
                    0,
                    u64::from(vertex_count) * 16,
                );
            }
            encoder.copy_buffer_to_buffer(
                &valid.faces,
                0,
                &faces_out,
                0,
                u64::from(valid.count) * 16,
            );

            let mut selected_count = 0u32;
            let mut fan_face_count = 0u32;
            if loop_edges_active {
                let ctrl = temps.storage(12)?;
                let loop_perimeter = temps.storage(u64::from(loop_count) * 4)?;
                let loop_centroid_sum = temps.storage(u64::from(loop_count) * 16)?;
                let loop_selected = temps.storage(u64::from(loop_count) * 4)?;
                let loop_contrib = temps.storage(u64::from(loop_count) * 4)?;
                let loop_selected_prefix = temps.storage(u64::from(loop_count) * 4)?;
                let loop_face_prefix = temps.storage(u64::from(loop_count) * 4)?;
                let selected_scratch = temps.scratch(loop_count)?;
                let contrib_scratch = temps.scratch(loop_count)?;
                let selected_scan_params = temps.uniform(&ScanParams::new(loop_count, true))?;
                let contrib_scan_params = temps.uniform(&ScanParams::new(loop_count, true))?;
                let blocks = validate_blocks(&ctx, loop_count, "hole loop stages")?;
                let loop_grid = validate_workgroups(&ctx, loop_count, "hole loop reduction")?;
                let make_params = || CleanupParams {
                    n: loop_count,
                    vertex_count,
                    valid_count: valid.count,
                    max_perimeter: options.max_hole_perimeter(),
                };

                let params = temps.uniform(&make_params())?;
                encode_kernel(
                    &ctx,
                    cache,
                    &mut encoder,
                    FILL_HOLES_WGSL,
                    "loop_sums",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(5),
                        BindingSpec::storage_read_only(6),
                        BindingSpec::storage_read_only(7),
                        BindingSpec::storage_read_only(8),
                        BindingSpec::storage(9),
                        BindingSpec::storage(10),
                    ],
                    &[
                        (0, &params),
                        (5, mesh.positions()),
                        (6, &connectivity.boundary_loops.offsets),
                        (7, &connectivity.boundary_loops.edges),
                        (8, &connectivity.edges.edge_endpoints),
                        (9, &loop_perimeter),
                        (10, &loop_centroid_sum),
                    ],
                    loop_grid,
                )?;
                passes.record(1);

                let params = temps.uniform(&make_params())?;
                encode_kernel(
                    &ctx,
                    cache,
                    &mut encoder,
                    FILL_HOLES_WGSL,
                    "loop_select",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(6),
                        BindingSpec::storage(9),
                        BindingSpec::storage(11),
                        BindingSpec::storage(12),
                    ],
                    &[
                        (0, &params),
                        (6, &connectivity.boundary_loops.offsets),
                        (9, &loop_perimeter),
                        (11, &loop_selected),
                        (12, &loop_contrib),
                    ],
                    blocks,
                )?;
                passes.record(1);

                encode_scan(
                    &ctx,
                    cache,
                    &mut encoder,
                    &loop_selected,
                    &loop_selected_prefix,
                    loop_count,
                    &selected_scan_params,
                    &selected_scratch,
                )?;
                passes.record(3);
                encode_scan(
                    &ctx,
                    cache,
                    &mut encoder,
                    &loop_contrib,
                    &loop_face_prefix,
                    loop_count,
                    &contrib_scan_params,
                    &contrib_scratch,
                )?;
                passes.record(3);
                copy_u32(
                    &mut encoder,
                    &loop_selected_prefix,
                    loop_count - 1,
                    &ctrl,
                    0,
                );
                copy_u32(&mut encoder, &loop_face_prefix, loop_count - 1, &ctrl, 1);

                let params = temps.uniform(&make_params())?;
                encode_kernel(
                    &ctx,
                    cache,
                    &mut encoder,
                    FILL_HOLES_WGSL,
                    "emit_centroids",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(6),
                        BindingSpec::storage(11),
                        BindingSpec::storage_read_only(13),
                        BindingSpec::storage(10),
                        BindingSpec::storage(15),
                    ],
                    &[
                        (0, &params),
                        (6, &connectivity.boundary_loops.offsets),
                        (11, &loop_selected),
                        (13, &loop_selected_prefix),
                        (10, &loop_centroid_sum),
                        (15, &positions_out),
                    ],
                    blocks,
                )?;
                passes.record(1);

                let params = temps.uniform(&make_params())?;
                encode_kernel(
                    &ctx,
                    cache,
                    &mut encoder,
                    FILL_HOLES_WGSL,
                    "emit_fan_faces",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(6),
                        BindingSpec::storage_read_only(7),
                        BindingSpec::storage_read_only(8),
                        BindingSpec::storage(11),
                        BindingSpec::storage(12),
                        BindingSpec::storage_read_only(13),
                        BindingSpec::storage_read_only(14),
                        BindingSpec::storage(16),
                    ],
                    &[
                        (0, &params),
                        (6, &connectivity.boundary_loops.offsets),
                        (7, &connectivity.boundary_loops.edges),
                        (8, &connectivity.edges.edge_endpoints),
                        (11, &loop_selected),
                        (12, &loop_contrib),
                        (13, &loop_selected_prefix),
                        (14, &loop_face_prefix),
                        (16, &faces_out),
                    ],
                    blocks,
                )?;
                passes.record(1);

                submit_encoder_labeled(device, queue, encoder, "cleanup fill holes")?;
                let ctrl_values = temps.pool().readback::<u32>(&ctrl, 2)?;
                selected_count = ctrl_values[0];
                fan_face_count = ctrl_values[1];
            } else {
                submit_encoder_labeled(device, queue, encoder, "cleanup fill holes empty")?;
            }

            let output_vertices = vertex_count.checked_add(selected_count).ok_or_else(|| {
                WgMeshError::LimitExceeded(ErrorDetail::new(
                    "hole vertex count overflow".to_owned(),
                ))
            })?;
            let output_faces = valid.count.checked_add(fan_face_count).ok_or_else(|| {
                WgMeshError::LimitExceeded(ErrorDetail::new("hole face count overflow".to_owned()))
            })?;
            temps.untrack(&positions_out);
            temps.untrack(&faces_out);
            let out =
                GpuMeshData::from_buffers(positions_out, faces_out, output_vertices, output_faces)?;
            Ok(GpuOpResult::new(out, passes))
        })();
        if let Some(conn) = connectivity.take() {
            release_connectivity(temps.pool(), conn);
        }
        drop(valid);
        drop(temps);
        let result = result?;
        self.pool.release_memory()?;
        Ok(result)
    }

    /// Splits corner vertices by manifold fans to repair non-manifold edges.
    ///
    /// Valid faces (in-range, distinct indices) are kept in input order;
    /// repeated-index faces are dropped. For every manifold edge the shared
    /// endpoint corners of its two incident faces are unioned; corner groups
    /// become output vertices ordered by ascending minimum corner index with
    /// positions copied from the group's minimum corner. Output faces keep
    /// input order with remapped corner indices, matching the CPU helper.
    ///
    /// # Errors
    ///
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when buffers or dispatches exceed device limits.
    /// - Propagates GPU validation and readback errors.
    pub fn repair_non_manifold_edges(&mut self, mesh: &GpuMeshData) -> Result<GpuOpResult> {
        let ctx = self.context.clone();
        let _ = ctx.limits()?;
        let pool = &mut self.pool;
        let cache = &mut self.cache;
        let vertex_count = mesh.vertex_count();
        if mesh.face_count() == 0 {
            let out =
                GpuMeshData::from_buffers(mesh.positions().clone(), mesh.faces().clone(), 0, 0)?;
            return Ok(GpuOpResult::new(out, PassStats::new()));
        }

        let valid = compact_valid_faces(&ctx, pool, cache, mesh, REPAIR_WGSL, "repair")?;
        let mut passes = valid.passes;
        if valid.count == 0 {
            let out =
                GpuMeshData::from_buffers(mesh.positions().clone(), mesh.faces().clone(), 0, 0)?;
            pool.release(BufferKind::Storage, valid.faces);
            pool.release_memory()?;
            return Ok(GpuOpResult::new(out, passes));
        }
        let mut temps = Temps::new(pool);
        temps.track(BufferKind::Storage, &valid.faces);
        let corner_count = valid.count.checked_mul(3).ok_or_else(|| {
            WgMeshError::LimitExceeded(ErrorDetail::new("corner count overflow".to_owned()))
        })?;
        if corner_count > u32::MAX / 2 {
            return Err(WgMeshError::LimitExceeded(ErrorDetail::new(
                "corner count exceeds pair packing limits".to_owned(),
            )));
        }

        let mut connectivity: Option<GpuConnectivity> = None;
        let result = (|| -> Result<GpuOpResult> {
            let temp_mesh = GpuMeshData::from_buffers(
                mesh.positions().clone(),
                valid.faces.clone(),
                vertex_count,
                valid.count,
            )?;
            let conn = build_connectivity(&ctx, temps.pool(), cache, &temp_mesh)?;
            passes.merge(conn.passes);
            connectivity = Some(conn);
            let connectivity = connectivity.as_ref().expect("connectivity initialized");
            let counts = read_counts(temps.pool(), &connectivity.counts)?;
            let pair_count = counts
                .manifold_face_adj_count
                .checked_mul(2)
                .ok_or_else(|| {
                    WgMeshError::LimitExceeded(ErrorDetail::new(
                        "corner pair count overflow".to_owned(),
                    ))
                })?;
            let pair_blocks = validate_blocks(&ctx, corner_count, "corner pairs")?;
            let corner_blocks = validate_blocks(&ctx, corner_count, "corner first")?;
            let valid_blocks = validate_blocks(&ctx, valid.count, "repair faces")?;
            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let pair_bytes = if pair_count == 0 {
                4
            } else {
                u64::from(pair_count) * 8
            };
            let pairs = temps.storage(pair_bytes)?;

            if pair_count > 0 {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgmesh-repair-corner-pairs"),
                });
                let params =
                    temps.uniform(&CleanupParams::new(corner_count, vertex_count, valid.count))?;
                encode_kernel(
                    &ctx,
                    cache,
                    &mut encoder,
                    REPAIR_WGSL,
                    "build_corner_pairs",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage(4),
                        BindingSpec::storage_read_only(7),
                        BindingSpec::storage_read_only(8),
                        BindingSpec::storage_read_only(9),
                        BindingSpec::storage_read_only(10),
                        BindingSpec::storage(11),
                    ],
                    &[
                        (0, &params),
                        (4, &valid.faces),
                        (7, &connectivity.manifold_face_prefix),
                        (8, &connectivity.edge2face.offsets),
                        (9, &connectivity.edge2face.indices),
                        (10, &connectivity.edges.edge_endpoints),
                        (11, &pairs),
                    ],
                    pair_blocks,
                )?;
                passes.record(1);
                submit_encoder_labeled(device, queue, encoder, "cleanup repair corner pairs")?;
            }

            let mut host_counts = [0u32; 16];
            host_counts[0] = pair_count;
            host_counts[1] = corner_count;
            let own_counts = temps.pool().upload(&host_counts)?;
            temps.track(BufferKind::Storage, &own_counts);
            let (components, comp_passes) = build_components(
                &ctx,
                temps.pool(),
                cache,
                corner_count,
                &pairs,
                pair_count,
                0,
                1,
                2,
                &own_counts,
            )?;
            temps.track(BufferKind::Storage, &components.ids);
            passes.merge(comp_passes);
            let new_vertex_count = temps.pool().readback::<u32>(&own_counts, 3)?[2];
            let new_vertex_blocks = validate_blocks(&ctx, new_vertex_count, "repair vertices")?;
            let out_positions = temps.storage(u64::from(new_vertex_count.max(1)) * 16)?;
            let out_faces = temps.storage(u64::from(valid.count) * 16)?;
            let first_corner = temps.storage(u64::from(corner_count) * 4)?;

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-repair-nonmanifold"),
            });
            let params =
                temps.uniform(&CleanupParams::new(corner_count, vertex_count, valid.count))?;
            encode_kernel(
                &ctx,
                cache,
                &mut encoder,
                REPAIR_WGSL,
                "fill_max_first_corner",
                &[BindingSpec::uniform(0), BindingSpec::storage(13)],
                &[(0, &params), (13, &first_corner)],
                corner_blocks,
            )?;
            passes.record(1);
            let params =
                temps.uniform(&CleanupParams::new(corner_count, vertex_count, valid.count))?;
            encode_kernel(
                &ctx,
                cache,
                &mut encoder,
                REPAIR_WGSL,
                "scatter_first_corner",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(12),
                    BindingSpec::storage(13),
                ],
                &[(0, &params), (12, &components.ids), (13, &first_corner)],
                corner_blocks,
            )?;
            passes.record(1);
            let params = temps.uniform(&CleanupParams::new(
                new_vertex_count,
                vertex_count,
                valid.count,
            ))?;
            encode_kernel(
                &ctx,
                cache,
                &mut encoder,
                REPAIR_WGSL,
                "gather_repair_vertices",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(4),
                    BindingSpec::storage_read_only(5),
                    BindingSpec::storage(13),
                    BindingSpec::storage(14),
                ],
                &[
                    (0, &params),
                    (4, &valid.faces),
                    (5, mesh.positions()),
                    (13, &first_corner),
                    (14, &out_positions),
                ],
                new_vertex_blocks,
            )?;
            passes.record(1);
            let params =
                temps.uniform(&CleanupParams::new(valid.count, vertex_count, valid.count))?;
            encode_kernel(
                &ctx,
                cache,
                &mut encoder,
                REPAIR_WGSL,
                "remap_faces",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(12),
                    BindingSpec::storage(15),
                ],
                &[(0, &params), (12, &components.ids), (15, &out_faces)],
                valid_blocks,
            )?;
            passes.record(1);
            submit_encoder_labeled(device, queue, encoder, "cleanup repair non-manifold")?;
            temps.untrack(&out_positions);
            temps.untrack(&out_faces);
            let out =
                GpuMeshData::from_buffers(out_positions, out_faces, new_vertex_count, valid.count)?;
            Ok(GpuOpResult::new(out, passes))
        })();
        if let Some(conn) = connectivity.take() {
            release_connectivity(temps.pool(), conn);
        }
        drop(valid);
        drop(temps);
        let result = result?;
        self.pool.release_memory()?;
        Ok(result)
    }

    /// Propagates orientation parity over manifold face adjacency and flips
    /// faces to consistent winding.
    ///
    /// Valid faces (in-range, distinct indices) keep input order; malformed
    /// faces are dropped. Each connected component is anchored at its
    /// minimum-index face (parity zero); vertices are not compacted.
    ///
    /// The reference behavior is authoritative: parity is resolved with the
    /// deterministic hook/compress `atomicMin` algorithm (`(root << 1) |
    /// parity`, minimum root then minimum parity). Orientable components have a
    /// unique parity relative to the minimum-index anchor, so they match the
    /// `wgmesh-cpu` edge-order BFS output exactly. Non-orientable components
    /// (for example a Möbius strip) admit conflicting constraints; the GPU
    /// follows the reference deterministic tie-break, which may differ from the CPU
    /// BFS first-wins assignment. The GPU intentionally does not reproduce CPU
    /// BFS.
    ///
    /// # Errors
    ///
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when buffers or dispatches exceed device limits.
    /// - Propagates GPU validation and readback errors.
    pub fn unify_face_orientations(&mut self, mesh: &GpuMeshData) -> Result<GpuOpResult> {
        let ctx = self.context.clone();
        let _ = ctx.limits()?;
        let pool = &mut self.pool;
        let cache = &mut self.cache;
        let vertex_count = mesh.vertex_count();
        if mesh.face_count() == 0 {
            let out = GpuMeshData::from_buffers(
                mesh.positions().clone(),
                mesh.faces().clone(),
                vertex_count,
                0,
            )?;
            return Ok(GpuOpResult::new(out, PassStats::new()));
        }

        let valid = compact_valid_faces(&ctx, pool, cache, mesh, UNIFY_WGSL, "unify")?;
        let mut passes = valid.passes;
        if valid.count == 0 {
            let out = GpuMeshData::from_buffers(
                mesh.positions().clone(),
                mesh.faces().clone(),
                vertex_count,
                0,
            )?;
            pool.release(BufferKind::Storage, valid.faces);
            pool.release_memory()?;
            return Ok(GpuOpResult::new(out, passes));
        }
        let mut temps = Temps::new(pool);
        temps.track(BufferKind::Storage, &valid.faces);
        let corner_count = valid.count.checked_mul(3).ok_or_else(|| {
            WgMeshError::LimitExceeded(ErrorDetail::new("corner count overflow".to_owned()))
        })?;
        if corner_count > u32::MAX / 2 {
            return Err(WgMeshError::LimitExceeded(ErrorDetail::new(
                "corner count exceeds parity packing limits".to_owned(),
            )));
        }

        let mut connectivity: Option<GpuConnectivity> = None;
        let result = (|| -> Result<GpuOpResult> {
            let temp_mesh = GpuMeshData::from_buffers(
                mesh.positions().clone(),
                valid.faces.clone(),
                vertex_count,
                valid.count,
            )?;
            let conn = build_connectivity(&ctx, temps.pool(), cache, &temp_mesh)?;
            passes.merge(conn.passes);
            connectivity = Some(conn);
            let connectivity = connectivity.as_ref().expect("connectivity initialized");
            let counts = read_counts(temps.pool(), &connectivity.counts)?;
            let manifold_count = counts.manifold_face_adj_count;

            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let faces_out = temps.storage(u64::from(valid.count) * 16)?;
            let valid_blocks = validate_blocks(&ctx, valid.count, "unify faces")?;
            let corner_blocks = validate_blocks(&ctx, corner_count, "unify edge scan")?;

            if manifold_count == 0 || valid.count <= 1 {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgmesh-unify-copy"),
                });
                encoder.copy_buffer_to_buffer(
                    &valid.faces,
                    0,
                    &faces_out,
                    0,
                    u64::from(valid.count) * 16,
                );
                submit_encoder_labeled(device, queue, encoder, "cleanup unify copy")?;
                temps.untrack(&faces_out);
                let out = GpuMeshData::from_buffers(
                    mesh.positions().clone(),
                    faces_out,
                    vertex_count,
                    valid.count,
                )?;
                return Ok(GpuOpResult::new(out, passes));
            }

            let rounds = (u32::BITS - (valid.count - 1).leading_zeros()) + 2;
            let hook_blocks = validate_blocks(&ctx, manifold_count, "unify constraints")?;
            let same_dir = temps.storage(u64::from(manifold_count) * 4)?;
            let roots_a = temps.storage(u64::from(valid.count) * 4)?;
            let parity_a = temps.storage(u64::from(valid.count) * 4)?;
            let roots_b = temps.storage(u64::from(valid.count) * 4)?;
            let parity_b = temps.storage(u64::from(valid.count) * 4)?;
            let work_packed = temps.storage(u64::from(valid.count) * 4)?;

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-unify-orientations"),
            });
            let params =
                temps.uniform(&CleanupParams::new(corner_count, vertex_count, valid.count))?;
            encode_kernel(
                &ctx,
                cache,
                &mut encoder,
                UNIFY_WGSL,
                "compute_same_dir",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(4),
                    BindingSpec::storage_read_only(6),
                    BindingSpec::storage_read_only(7),
                    BindingSpec::storage_read_only(8),
                    BindingSpec::storage_read_only(9),
                    BindingSpec::storage(10),
                ],
                &[
                    (0, &params),
                    (4, &valid.faces),
                    (6, &connectivity.manifold_face_prefix),
                    (7, &connectivity.edge2face.offsets),
                    (8, &connectivity.edge2face.indices),
                    (9, &connectivity.edges.edge_endpoints),
                    (10, &same_dir),
                ],
                corner_blocks,
            )?;
            passes.record(1);

            let params =
                temps.uniform(&CleanupParams::new(valid.count, vertex_count, valid.count))?;
            encode_kernel(
                &ctx,
                cache,
                &mut encoder,
                UNIFY_WGSL,
                "init_state",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(15),
                    BindingSpec::storage(16),
                ],
                &[(0, &params), (15, &roots_a), (16, &parity_a)],
                valid_blocks,
            )?;
            passes.record(1);

            let mut current_is_a = true;
            for _ in 0..rounds {
                let (roots_in, parity_in, roots_next, parity_next) = if current_is_a {
                    (&roots_a, &parity_a, &roots_b, &parity_b)
                } else {
                    (&roots_b, &parity_b, &roots_a, &parity_a)
                };
                let params =
                    temps.uniform(&CleanupParams::new(valid.count, vertex_count, valid.count))?;
                encode_kernel(
                    &ctx,
                    cache,
                    &mut encoder,
                    UNIFY_WGSL,
                    "init_work",
                    &[BindingSpec::uniform(0), BindingSpec::storage(14)],
                    &[(0, &params), (14, &work_packed)],
                    valid_blocks,
                )?;
                let hook_params = temps.uniform(&CleanupParams::new(
                    manifold_count,
                    vertex_count,
                    valid.count,
                ))?;
                encode_kernel(
                    &ctx,
                    cache,
                    &mut encoder,
                    UNIFY_WGSL,
                    "hook_roots",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(11),
                        BindingSpec::storage(10),
                        BindingSpec::storage_read_only(12),
                        BindingSpec::storage_read_only(13),
                        BindingSpec::storage(14),
                    ],
                    &[
                        (0, &hook_params),
                        (11, &connectivity.manifold_face_adj),
                        (10, &same_dir),
                        (12, roots_in),
                        (13, parity_in),
                        (14, &work_packed),
                    ],
                    hook_blocks,
                )?;
                encode_kernel(
                    &ctx,
                    cache,
                    &mut encoder,
                    UNIFY_WGSL,
                    "compress_roots",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage(14),
                        BindingSpec::storage_read_only(12),
                        BindingSpec::storage_read_only(13),
                        BindingSpec::storage(15),
                        BindingSpec::storage(16),
                    ],
                    &[
                        (0, &params),
                        (14, &work_packed),
                        (12, roots_in),
                        (13, parity_in),
                        (15, roots_next),
                        (16, parity_next),
                    ],
                    valid_blocks,
                )?;
                passes.record(3);
                current_is_a = !current_is_a;
            }
            let parity_final = if current_is_a { &parity_a } else { &parity_b };
            let params =
                temps.uniform(&CleanupParams::new(valid.count, vertex_count, valid.count))?;
            encode_kernel(
                &ctx,
                cache,
                &mut encoder,
                UNIFY_WGSL,
                "flip_faces",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(4),
                    BindingSpec::storage_read_only(13),
                    BindingSpec::storage(17),
                ],
                &[
                    (0, &params),
                    (4, &valid.faces),
                    (13, parity_final),
                    (17, &faces_out),
                ],
                valid_blocks,
            )?;
            passes.record(1);
            submit_encoder_labeled(device, queue, encoder, "cleanup unify orientations")?;
            temps.untrack(&faces_out);
            let out = GpuMeshData::from_buffers(
                mesh.positions().clone(),
                faces_out,
                vertex_count,
                valid.count,
            )?;
            Ok(GpuOpResult::new(out, passes))
        })();
        if let Some(conn) = connectivity.take() {
            release_connectivity(temps.pool(), conn);
        }
        drop(valid);
        drop(temps);
        let result = result?;
        self.pool.release_memory()?;
        Ok(result)
    }
}
