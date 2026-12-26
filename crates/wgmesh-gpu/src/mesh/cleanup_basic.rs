//! GPU basic cleanup operations: face removal, unreferenced-vertex removal,
//! duplicate/degenerate/non-manifold face removal and small-component removal.
//!
//! Every operation is implemented with WGSL kernels over GPU-resident buffers
//! and reuses the connectivity and geometry stages from Task 2. Stable
//! compaction uses inclusive prefix scans plus scatter, keeps surviving face
//! order and compacts surviving vertices in ascending old-index order. Only
//! scalar counts are read back to construct the resulting [`GpuMeshData`].

use bytemuck::{Pod, Zeroable};
use wgmesh_core::ErrorDetail;
use wgmesh_core::{RemoveDegenerateOptions, RemoveSmallComponentsOptions, Result, WgMeshError};

use super::connectivity::{build_connectivity, build_edge_adjacency, build_edges};
use super::dispatch::{DispatchGrid, checked_grid, grid_error};
use super::geometry::build_face_geometry;
use super::storage::{GpuMeshData, GpuOpResult, PassStats, canonical_buffer_len};
use super::wgsl::MESH_WORKGROUP_SIZE;
use crate::error::{capture_gpu_errors, submit_encoder_labeled};
use crate::primitives::radix_sort_pairs::{RadixScratch, encode_radix_sort_pairs};
use crate::primitives::scan::{ScanParams, ScanScratch, encode_scan};
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const COMPACT_WGSL: &str = include_str!("../shaders/mesh_compact.wgsl");
const FACE_MASK_WGSL: &str = include_str!("../shaders/mesh_face_mask.wgsl");
const DUPLICATE_WGSL: &str = include_str!("../shaders/mesh_duplicate.wgsl");
const DEGENERATE_WGSL: &str = include_str!("../shaders/mesh_degenerate.wgsl");
const NONMANIFOLD_WGSL: &str = include_str!("../shaders/mesh_nonmanifold_faces.wgsl");
const SMALL_COMPONENTS_WGSL: &str = include_str!("../shaders/mesh_small_components.wgsl");

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CompactParams {
    vertex_count: u32,
    face_count: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FaceMaskParams {
    vertex_count: u32,
    face_count: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DegenerateParams {
    vertex_count: u32,
    face_count: u32,
    abs_thresh: f32,
    rel_thresh: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SingleCountParams {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SmallComponentParams {
    face_count: u32,
    _pad0: u32,
    min_area: f32,
    _pad1: u32,
}

fn blocks_for(n: u32) -> u32 {
    n.div_ceil(MESH_WORKGROUP_SIZE)
}

fn validate_blocks(ctx: &GpuContext, n: u32, what: &str) -> Result<DispatchGrid> {
    let limits = ctx.limits()?;
    checked_grid(n, limits).map_err(|e| grid_error(&format!("cleanup {what}"), e))
}

struct Temps {
    items: Vec<(BufferKind, wgpu::Buffer)>,
}

impl Temps {
    fn new() -> Self {
        Self { items: Vec::new() }
    }

    fn acquire(&mut self, pool: &mut BufferPool, bytes: u64) -> Result<wgpu::Buffer> {
        let buffer = pool.acquire(BufferKind::Storage, bytes)?;
        self.items.push((BufferKind::Storage, buffer.clone()));
        Ok(buffer)
    }

    fn upload<T: Pod>(&mut self, pool: &mut BufferPool, data: &[T]) -> Result<wgpu::Buffer> {
        let buffer = pool.upload(data)?;
        self.items.push((BufferKind::Storage, buffer.clone()));
        Ok(buffer)
    }

    fn uniform<T: Pod>(&mut self, pool: &mut BufferPool, value: &T) -> Result<wgpu::Buffer> {
        let buffer = pool.upload_uniform(value)?;
        self.items.push((BufferKind::Uniform, buffer.clone()));
        Ok(buffer)
    }

    fn release(self, pool: &mut BufferPool) {
        for (kind, buffer) in self.items {
            pool.release(kind, buffer);
        }
    }
}

fn create_group(
    device: &wgpu::Device,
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
            label: Some("wgmesh-mesh-cleanup"),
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
    blocks: u32,
) -> Result<()> {
    let device = ctx.device()?;
    let layout = cache.bind_group_layout(specs)?;
    let pipeline = cache.compute_pipeline(source, entry, specs)?;
    let group = create_group(device, &layout, entries)?;
    if blocks == 0 {
        return Ok(());
    }
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    let grid = DispatchGrid::from_blocks(blocks, max)?;
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgmesh-mesh-cleanup-pass"),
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
    dst_byte_offset: u64,
) {
    encoder.copy_buffer_to_buffer(src, u64::from(src_index) * 4, dst, dst_byte_offset, 4);
}

/// Compacts `mesh` using a GPU-resident per-face keep mask (0/1 u32s).
///
/// Surviving faces keep input order; referenced vertices are compacted in
/// ascending old-index order and surviving face indices are remapped. Returns
/// the compacted mesh and records all dispatched stages into `passes`.
fn compact_with_keep(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &GpuMeshData,
    keep: &wgpu::Buffer,
    passes: &mut PassStats,
) -> Result<GpuMeshData> {
    let _ = ctx.limits()?;
    let vertex_count = mesh.vertex_count();
    let face_count = mesh.face_count();
    if vertex_count > 0 {
        validate_blocks(ctx, vertex_count, "vertex compaction")?;
    }
    if face_count > 0 {
        validate_blocks(ctx, face_count, "face compaction")?;
    }

    let out_positions = pool.acquire(BufferKind::Storage, canonical_buffer_len(vertex_count))?;
    let out_faces = match pool.acquire(BufferKind::Storage, canonical_buffer_len(face_count)) {
        Ok(buffer) => buffer,
        Err(err) => {
            pool.release(BufferKind::Storage, out_positions);
            return Err(err);
        }
    };

    if vertex_count == 0 {
        let built = GpuMeshData::from_buffers(out_positions.clone(), out_faces.clone(), 0, 0);
        return match built {
            Ok(result) => Ok(result),
            Err(err) => {
                pool.release(BufferKind::Storage, out_positions);
                pool.release(BufferKind::Storage, out_faces);
                Err(err)
            }
        };
    }

    let keep_scratch = match ScanScratch::new(pool, face_count) {
        Ok(scratch) => scratch,
        Err(err) => {
            pool.release(BufferKind::Storage, out_positions);
            pool.release(BufferKind::Storage, out_faces);
            return Err(err);
        }
    };
    let ref_scratch = match ScanScratch::new(pool, vertex_count) {
        Ok(scratch) => scratch,
        Err(err) => {
            keep_scratch.release(pool);
            pool.release(BufferKind::Storage, out_positions);
            pool.release(BufferKind::Storage, out_faces);
            return Err(err);
        }
    };
    let mut temps = Temps::new();

    let result = (|| -> Result<GpuMeshData> {
        let device = ctx.device()?;
        let queue = ctx.queue()?;
        let referenced = temps.acquire(pool, u64::from(vertex_count) * 4)?;
        let vertex_prefix = temps.acquire(pool, u64::from(vertex_count) * 4)?;
        let face_prefix = temps.acquire(pool, u64::from(face_count.max(1)) * 4)?;
        let old_to_new = temps.acquire(pool, u64::from(vertex_count) * 4)?;
        let counts = temps.upload(pool, &[0u32; 2])?;
        let params = CompactParams {
            vertex_count,
            face_count,
            _pad0: 0,
            _pad1: 0,
        };
        let params_buf = temps.uniform(pool, &params)?;
        let keep_scan_params = temps.uniform(pool, &ScanParams::new(face_count, true))?;
        let ref_scan_params = temps.uniform(pool, &ScanParams::new(vertex_count, true))?;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-compact"),
        });

        let blocks = blocks_for(vertex_count);
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            COMPACT_WGSL,
            "clear_referenced",
            &[BindingSpec::uniform(0), BindingSpec::storage(3)],
            &[(0, &params_buf), (3, &referenced)],
            blocks,
        )?;
        passes.record(1);

        if face_count > 0 {
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                COMPACT_WGSL,
                "mark_referenced",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage(3),
                ],
                &[
                    (0, &params_buf),
                    (1, keep),
                    (2, mesh.faces()),
                    (3, &referenced),
                ],
                blocks_for(face_count),
            )?;
            passes.record(1);
            encode_scan(
                ctx,
                cache,
                &mut encoder,
                keep,
                &face_prefix,
                face_count,
                &keep_scan_params,
                &keep_scratch,
            )?;
            passes.record(3);
        }

        encode_scan(
            ctx,
            cache,
            &mut encoder,
            &referenced,
            &vertex_prefix,
            vertex_count,
            &ref_scan_params,
            &ref_scratch,
        )?;
        passes.record(3);

        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            COMPACT_WGSL,
            "scatter_positions",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(4),
                BindingSpec::storage_read_only(5),
                BindingSpec::storage_read_only(7),
                BindingSpec::storage(8),
                BindingSpec::storage(9),
            ],
            &[
                (0, &params_buf),
                (4, &referenced),
                (5, &vertex_prefix),
                (7, mesh.positions()),
                (8, &out_positions),
                (9, &old_to_new),
            ],
            blocks,
        )?;
        passes.record(1);

        if face_count > 0 {
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                COMPACT_WGSL,
                "scatter_faces",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage_read_only(6),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage_read_only(10),
                    BindingSpec::storage(11),
                ],
                &[
                    (0, &params_buf),
                    (1, keep),
                    (6, &face_prefix),
                    (2, mesh.faces()),
                    (10, &old_to_new),
                    (11, &out_faces),
                ],
                blocks_for(face_count),
            )?;
            passes.record(1);
            copy_u32(&mut encoder, &face_prefix, face_count - 1, &counts, 0);
        }
        copy_u32(&mut encoder, &vertex_prefix, vertex_count - 1, &counts, 4);

        submit_encoder_labeled(device, queue, encoder, "cleanup compact")?;
        let raw = pool.readback::<u32>(&counts, 2)?;
        let new_face_count = raw[0];
        let new_vertex_count = raw[1];
        if new_face_count > face_count || new_vertex_count > vertex_count {
            return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
                "compaction produced counts ({new_vertex_count}, {new_face_count}) exceeding input ({vertex_count}, {face_count})"
            ))));
        }
        GpuMeshData::from_buffers(
            out_positions.clone(),
            out_faces.clone(),
            new_vertex_count,
            new_face_count,
        )
    })();

    ref_scratch.release(pool);
    keep_scratch.release(pool);
    temps.release(pool);

    match result {
        Ok(compacted) => Ok(compacted),
        Err(err) => {
            pool.release(BufferKind::Storage, out_positions);
            pool.release(BufferKind::Storage, out_faces);
            Err(err)
        }
    }
}

fn upload_keep_flags(pool: &mut BufferPool, flags: &[bool]) -> Result<wgpu::Buffer> {
    let values: Vec<u32> = flags.iter().map(|&flag| u32::from(flag)).collect();
    pool.upload(&values)
}

impl super::GpuExecutor {
    /// Removes faces selected by `face_mask` (`true` removes) and compacts the mesh.
    ///
    /// Surviving faces preserve input order; referenced vertices are compacted
    /// in ascending old-index order.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` when `face_mask.len()` differs from the mesh face count.
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when buffers or dispatches exceed device limits.
    /// - Propagates buffer allocation, pipeline and readback errors.
    pub fn remove_faces(&mut self, mesh: &GpuMeshData, face_mask: &[bool]) -> Result<GpuOpResult> {
        let ctx = self.context.clone();
        let _ = ctx.limits()?;
        let face_count = mesh.face_count() as usize;
        if face_mask.len() != face_count {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "face mask length {} does not match face count {face_count}",
                face_mask.len()
            ))));
        }
        let keep: Vec<bool> = face_mask.iter().map(|&removed| !removed).collect();
        let keep_buf = upload_keep_flags(&mut self.pool, &keep)?;
        let mut passes = PassStats::new();
        let result = compact_with_keep(
            &ctx,
            &mut self.pool,
            &mut self.cache,
            mesh,
            &keep_buf,
            &mut passes,
        );
        self.pool.release(BufferKind::Storage, keep_buf);
        let compacted = result?;
        self.pool.release_memory()?;
        Ok(GpuOpResult::new(compacted, passes))
    }

    /// Removes vertices not referenced by any face, preserving face order.
    ///
    /// Surviving vertices are compacted in ascending old-index order.
    ///
    /// # Errors
    ///
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when buffers or dispatches exceed device limits.
    /// - Propagates buffer allocation, pipeline and readback errors.
    pub fn remove_unreferenced_vertices(&mut self, mesh: &GpuMeshData) -> Result<GpuOpResult> {
        let ctx = self.context.clone();
        let _ = ctx.limits()?;
        let face_count = mesh.face_count() as usize;
        let keep = vec![true; face_count];
        let keep_buf = upload_keep_flags(&mut self.pool, &keep)?;
        let mut passes = PassStats::new();
        let result = compact_with_keep(
            &ctx,
            &mut self.pool,
            &mut self.cache,
            mesh,
            &keep_buf,
            &mut passes,
        );
        self.pool.release(BufferKind::Storage, keep_buf);
        let compacted = result?;
        self.pool.release_memory()?;
        Ok(GpuOpResult::new(compacted, passes))
    }

    /// Removes duplicate faces by unordered vertex triple, keeping the first
    /// occurrence and its winding, then compacts the mesh.
    ///
    /// # Errors
    ///
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when buffers or dispatches exceed device limits.
    /// - Propagates buffer allocation, pipeline and readback errors.
    pub fn remove_duplicate_faces(&mut self, mesh: &GpuMeshData) -> Result<GpuOpResult> {
        let ctx = self.context.clone();
        let _ = ctx.limits()?;
        let face_count = mesh.face_count();
        let mut passes = PassStats::new();
        if face_count == 0 {
            let empty = self.pool.acquire(BufferKind::Storage, 4)?;
            let result = compact_with_keep(
                &ctx,
                &mut self.pool,
                &mut self.cache,
                mesh,
                &empty,
                &mut passes,
            );
            self.pool.release(BufferKind::Storage, empty);
            let output = result?;
            self.pool.release_memory()?;
            return Ok(GpuOpResult::new(output, passes));
        }
        validate_blocks(&ctx, face_count, "duplicate faces")?;

        let keep_buf = self
            .pool
            .acquire(BufferKind::Storage, u64::from(face_count) * 4)?;
        let mut scratch = match RadixScratch::new(&mut self.pool, face_count) {
            Ok(scratch) => scratch,
            Err(err) => {
                self.pool.release(BufferKind::Storage, keep_buf);
                return Err(err);
            }
        };
        let mut temps = Temps::new();
        let result = (|| -> Result<GpuOpResult> {
            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let key_min = temps.acquire(&mut self.pool, u64::from(face_count) * 4)?;
            let key_mid = temps.acquire(&mut self.pool, u64::from(face_count) * 4)?;
            let key_max = temps.acquire(&mut self.pool, u64::from(face_count) * 4)?;
            let face_ids = temps.acquire(&mut self.pool, u64::from(face_count) * 4)?;
            let mid_reordered = temps.acquire(&mut self.pool, u64::from(face_count) * 4)?;
            let min_reordered = temps.acquire(&mut self.pool, u64::from(face_count) * 4)?;
            let sorted_mid = temps.acquire(&mut self.pool, u64::from(face_count) * 4)?;
            let sorted_max = temps.acquire(&mut self.pool, u64::from(face_count) * 4)?;
            let params = SingleCountParams {
                n: face_count,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let params_buf = temps.uniform(&mut self.pool, &params)?;
            let blocks = blocks_for(face_count);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-duplicate"),
            });

            encode_kernel(
                &ctx,
                &mut self.cache,
                &mut encoder,
                DUPLICATE_WGSL,
                "face_sorted_keys",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage(2),
                    BindingSpec::storage(3),
                    BindingSpec::storage(4),
                    BindingSpec::storage(5),
                ],
                &[
                    (0, &params_buf),
                    (1, mesh.faces()),
                    (2, &key_min),
                    (3, &key_mid),
                    (4, &key_max),
                    (5, &face_ids),
                ],
                blocks,
            )?;
            passes.record(1);

            let gather_specs = [
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(6),
                BindingSpec::storage_read_only(7),
                BindingSpec::storage(8),
            ];

            encode_radix_sort_pairs(
                &ctx,
                &mut self.cache,
                &mut encoder,
                &key_max,
                &face_ids,
                &mut scratch,
            )?;
            passes.record(4 * 4);
            let order_by_max = scratch.values_a.clone();
            encode_kernel(
                &ctx,
                &mut self.cache,
                &mut encoder,
                DUPLICATE_WGSL,
                "gather_by_order",
                &gather_specs,
                &[
                    (0, &params_buf),
                    (6, &key_mid),
                    (7, &order_by_max),
                    (8, &mid_reordered),
                ],
                blocks,
            )?;
            passes.record(1);

            encode_radix_sort_pairs(
                &ctx,
                &mut self.cache,
                &mut encoder,
                &mid_reordered,
                &order_by_max,
                &mut scratch,
            )?;
            passes.record(4 * 4);
            let order_by_mid = scratch.values_a.clone();
            encode_kernel(
                &ctx,
                &mut self.cache,
                &mut encoder,
                DUPLICATE_WGSL,
                "gather_by_order",
                &gather_specs,
                &[
                    (0, &params_buf),
                    (6, &key_min),
                    (7, &order_by_mid),
                    (8, &min_reordered),
                ],
                blocks,
            )?;
            passes.record(1);

            encode_radix_sort_pairs(
                &ctx,
                &mut self.cache,
                &mut encoder,
                &min_reordered,
                &order_by_mid,
                &mut scratch,
            )?;
            passes.record(4 * 4);
            let final_order = scratch.values_a.clone();
            encode_kernel(
                &ctx,
                &mut self.cache,
                &mut encoder,
                DUPLICATE_WGSL,
                "gather_by_order",
                &gather_specs,
                &[
                    (0, &params_buf),
                    (6, &key_mid),
                    (7, &final_order),
                    (8, &sorted_mid),
                ],
                blocks,
            )?;
            passes.record(1);
            encode_kernel(
                &ctx,
                &mut self.cache,
                &mut encoder,
                DUPLICATE_WGSL,
                "gather_by_order",
                &gather_specs,
                &[
                    (0, &params_buf),
                    (6, &key_max),
                    (7, &final_order),
                    (8, &sorted_max),
                ],
                blocks,
            )?;
            passes.record(1);

            encode_kernel(
                &ctx,
                &mut self.cache,
                &mut encoder,
                DUPLICATE_WGSL,
                "mark_duplicate_keep",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(9),
                    BindingSpec::storage_read_only(10),
                    BindingSpec::storage_read_only(11),
                    BindingSpec::storage_read_only(12),
                    BindingSpec::storage(13),
                ],
                &[
                    (0, &params_buf),
                    (9, &scratch.keys_a),
                    (10, &sorted_mid),
                    (11, &sorted_max),
                    (12, &final_order),
                    (13, &keep_buf),
                ],
                blocks,
            )?;
            passes.record(1);

            submit_encoder_labeled(device, queue, encoder, "cleanup duplicate faces")?;
            let compacted = compact_with_keep(
                &ctx,
                &mut self.pool,
                &mut self.cache,
                mesh,
                &keep_buf,
                &mut passes,
            )?;
            Ok(GpuOpResult::new(compacted, passes))
        })();
        scratch.release(&mut self.pool);
        temps.release(&mut self.pool);
        self.pool.release(BufferKind::Storage, keep_buf);
        let compacted = result?;
        self.pool.release_memory()?;
        Ok(compacted)
    }

    /// Removes repeated-index faces and faces below the degeneracy area
    /// threshold, then compacts the mesh.
    ///
    /// A face is dropped when its area is strictly below
    /// `min(options.rel_thresh() * max_edge_length^2, options.abs_thresh())`;
    /// equality is kept.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` when `options` has a negative, NaN or infinite threshold.
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when buffers or dispatches exceed device limits.
    /// - Propagates buffer allocation, pipeline and readback errors.
    pub fn remove_degenerate_faces(
        &mut self,
        mesh: &GpuMeshData,
        options: &RemoveDegenerateOptions,
    ) -> Result<GpuOpResult> {
        let ctx = self.context.clone();
        let _ = ctx.limits()?;
        options.validate()?;
        let vertex_count = mesh.vertex_count();
        let face_count = mesh.face_count();
        let mut passes = PassStats::new();
        if face_count == 0 {
            let keep_buf = self
                .pool
                .acquire(BufferKind::Storage, u64::from(face_count.max(1)) * 4)?;
            let result = compact_with_keep(
                &ctx,
                &mut self.pool,
                &mut self.cache,
                mesh,
                &keep_buf,
                &mut passes,
            );
            self.pool.release(BufferKind::Storage, keep_buf);
            let compacted = result?;
            self.pool.release_memory()?;
            return Ok(GpuOpResult::new(compacted, passes));
        }
        validate_blocks(&ctx, face_count, "degenerate faces")?;
        let keep_buf = self
            .pool
            .acquire(BufferKind::Storage, u64::from(face_count) * 4)?;
        let mut temps = Temps::new();
        let result = (|| -> Result<GpuOpResult> {
            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let params = DegenerateParams {
                vertex_count,
                face_count,
                abs_thresh: options.abs_thresh(),
                rel_thresh: options.rel_thresh(),
            };
            let params_buf = temps.uniform(&mut self.pool, &params)?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-degenerate"),
            });
            encode_kernel(
                &ctx,
                &mut self.cache,
                &mut encoder,
                DEGENERATE_WGSL,
                "face_keep_flags",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage(3),
                ],
                &[
                    (0, &params_buf),
                    (1, mesh.positions()),
                    (2, mesh.faces()),
                    (3, &keep_buf),
                ],
                blocks_for(face_count),
            )?;
            passes.record(1);
            submit_encoder_labeled(device, queue, encoder, "cleanup degenerate faces")?;
            let compacted = compact_with_keep(
                &ctx,
                &mut self.pool,
                &mut self.cache,
                mesh,
                &keep_buf,
                &mut passes,
            )?;
            Ok(GpuOpResult::new(compacted, passes))
        })();
        temps.release(&mut self.pool);
        self.pool.release(BufferKind::Storage, keep_buf);
        let output = result?;
        self.pool.release_memory()?;
        Ok(output)
    }

    /// Removes faces beyond the first two incident faces on any edge, then
    /// compacts the mesh.
    ///
    /// Faces are ordered by ascending face id; repeated-index faces are dropped.
    ///
    /// # Errors
    ///
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when buffers or dispatches exceed device limits.
    /// - Propagates buffer allocation, pipeline and readback errors.
    pub fn remove_non_manifold_faces(&mut self, mesh: &GpuMeshData) -> Result<GpuOpResult> {
        let ctx = self.context.clone();
        let _ = ctx.limits()?;
        let face_count = mesh.face_count();
        let mut passes = PassStats::new();
        if face_count == 0 {
            let empty = self.pool.acquire(BufferKind::Storage, 4)?;
            let result = compact_with_keep(
                &ctx,
                &mut self.pool,
                &mut self.cache,
                mesh,
                &empty,
                &mut passes,
            );
            self.pool.release(BufferKind::Storage, empty);
            let output = result?;
            self.pool.release_memory()?;
            return Ok(GpuOpResult::new(output, passes));
        }

        // Step 1: drop repeated-index faces and compact vertices for the
        // connectivity stages.
        validate_blocks(&ctx, face_count, "face mask")?;
        let valid_buf = self
            .pool
            .acquire(BufferKind::Storage, u64::from(face_count) * 4)?;
        let temp_result = (|| -> Result<GpuMeshData> {
            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let mut temps = Temps::new();
            let params = FaceMaskParams {
                vertex_count: mesh.vertex_count(),
                face_count,
                _pad0: 0,
                _pad1: 0,
            };
            let run = (|| -> Result<GpuMeshData> {
                let params_buf = temps.uniform(&mut self.pool, &params)?;
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgmesh-mesh-valid-faces"),
                });
                encode_kernel(
                    &ctx,
                    &mut self.cache,
                    &mut encoder,
                    FACE_MASK_WGSL,
                    "valid_face_mask",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(1),
                        BindingSpec::storage(2),
                    ],
                    &[(0, &params_buf), (1, mesh.faces()), (2, &valid_buf)],
                    blocks_for(face_count),
                )?;
                submit_encoder_labeled(device, queue, encoder, "cleanup non-manifold valid faces")?;
                passes.record(1);
                compact_with_keep(
                    &ctx,
                    &mut self.pool,
                    &mut self.cache,
                    mesh,
                    &valid_buf,
                    &mut passes,
                )
            })();
            temps.release(&mut self.pool);
            run
        })();
        self.pool.release(BufferKind::Storage, valid_buf);
        let temp = temp_result?;
        if temp.face_count() == 0 {
            self.pool.release_memory()?;
            return Ok(GpuOpResult::new(temp, passes));
        }

        // Step 2: build edge adjacency on the valid-face mesh.
        let temp_face_count = temp.face_count();
        let edges = build_edges(&ctx, &mut self.pool, &mut self.cache, &temp)?;
        passes.merge(edges.passes);
        let adjacency = build_edge_adjacency(
            &ctx,
            &mut self.pool,
            &mut self.cache,
            &temp,
            &edges,
            &edges.counts,
        )?;
        passes.merge(adjacency.passes);

        // Step 3: mark faces beyond the first two per edge and compact.
        validate_blocks(&ctx, temp_face_count, "non-manifold faces")?;
        let keep_buf = self
            .pool
            .acquire(BufferKind::Storage, u64::from(temp_face_count) * 4)?;
        let final_result = (|| -> Result<GpuMeshData> {
            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let mut temps = Temps::new();
            let params = SingleCountParams {
                n: temp_face_count,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let run = (|| -> Result<GpuMeshData> {
                let params_buf = temps.uniform(&mut self.pool, &params)?;
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgmesh-mesh-non-manifold"),
                });
                encode_kernel(
                    &ctx,
                    &mut self.cache,
                    &mut encoder,
                    NONMANIFOLD_WGSL,
                    "non_manifold_keep",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(1),
                        BindingSpec::storage_read_only(2),
                        BindingSpec::storage_read_only(3),
                        BindingSpec::storage(4),
                    ],
                    &[
                        (0, &params_buf),
                        (1, &edges.face2edge),
                        (2, &adjacency.edge2face.offsets),
                        (3, &adjacency.edge2face.indices),
                        (4, &keep_buf),
                    ],
                    blocks_for(temp_face_count),
                )?;
                passes.record(1);
                submit_encoder_labeled(device, queue, encoder, "cleanup non-manifold keep")?;
                compact_with_keep(
                    &ctx,
                    &mut self.pool,
                    &mut self.cache,
                    &temp,
                    &keep_buf,
                    &mut passes,
                )
            })();
            temps.release(&mut self.pool);
            run
        })();
        self.pool.release(BufferKind::Storage, keep_buf);
        let final_mesh = final_result?;
        drop(edges);
        drop(adjacency);
        drop(temp);
        self.pool.release_memory()?;
        Ok(GpuOpResult::new(final_mesh, passes))
    }

    /// Removes manifold-connected face components whose total triangle area is
    /// below `options.min_area()`, then compacts the mesh.
    ///
    /// Components with total area `>= options.min_area()` are kept.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` when `options` has a negative, NaN or infinite area.
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when buffers or dispatches exceed device limits.
    /// - Propagates buffer allocation, pipeline and readback errors.
    pub fn remove_small_connected_components(
        &mut self,
        mesh: &GpuMeshData,
        options: &RemoveSmallComponentsOptions,
    ) -> Result<GpuOpResult> {
        let ctx = self.context.clone();
        let _ = ctx.limits()?;
        options.validate()?;
        let face_count = mesh.face_count();
        let mut passes = PassStats::new();
        if face_count == 0 {
            let empty = self.pool.acquire(BufferKind::Storage, 4)?;
            let result = compact_with_keep(
                &ctx,
                &mut self.pool,
                &mut self.cache,
                mesh,
                &empty,
                &mut passes,
            );
            self.pool.release(BufferKind::Storage, empty);
            let output = result?;
            self.pool.release_memory()?;
            return Ok(GpuOpResult::new(output, passes));
        }

        // Step 1: drop repeated-index faces for valid-face connectivity.
        validate_blocks(&ctx, face_count, "face mask")?;
        let valid_buf = self
            .pool
            .acquire(BufferKind::Storage, u64::from(face_count) * 4)?;
        let temp_result = (|| -> Result<GpuMeshData> {
            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let mut temps = Temps::new();
            let params = FaceMaskParams {
                vertex_count: mesh.vertex_count(),
                face_count,
                _pad0: 0,
                _pad1: 0,
            };
            let run = (|| -> Result<GpuMeshData> {
                let params_buf = temps.uniform(&mut self.pool, &params)?;
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgmesh-mesh-valid-faces"),
                });
                encode_kernel(
                    &ctx,
                    &mut self.cache,
                    &mut encoder,
                    FACE_MASK_WGSL,
                    "valid_face_mask",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(1),
                        BindingSpec::storage(2),
                    ],
                    &[(0, &params_buf), (1, mesh.faces()), (2, &valid_buf)],
                    blocks_for(face_count),
                )?;
                submit_encoder_labeled(
                    device,
                    queue,
                    encoder,
                    "cleanup small-components valid faces",
                )?;
                passes.record(1);
                compact_with_keep(
                    &ctx,
                    &mut self.pool,
                    &mut self.cache,
                    mesh,
                    &valid_buf,
                    &mut passes,
                )
            })();
            temps.release(&mut self.pool);
            run
        })();
        self.pool.release(BufferKind::Storage, valid_buf);
        let temp = temp_result?;
        let temp_face_count = temp.face_count();
        if temp_face_count == 0 {
            self.pool.release_memory()?;
            return Ok(GpuOpResult::new(temp, passes));
        }

        // Step 2: face areas and manifold-connected face components.
        let geometry = build_face_geometry(&ctx, &mut self.pool, &mut self.cache, &temp)?;
        passes.merge(geometry.passes);
        let connectivity = build_connectivity(&ctx, &mut self.pool, &mut self.cache, &temp)?;
        passes.merge(connectivity.passes);

        // Step 3: keep faces whose component area reaches the threshold.
        validate_blocks(&ctx, temp_face_count, "small components")?;
        let keep_buf = self
            .pool
            .acquire(BufferKind::Storage, u64::from(temp_face_count) * 4)?;
        let mut scratch = match RadixScratch::new(&mut self.pool, temp_face_count) {
            Ok(scratch) => scratch,
            Err(err) => {
                self.pool.release(BufferKind::Storage, keep_buf);
                return Err(err);
            }
        };
        let mut temps = Temps::new();
        let final_result = (|| -> Result<GpuMeshData> {
            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let face_ids = temps.acquire(&mut self.pool, u64::from(temp_face_count) * 4)?;
            let component_offsets =
                temps.acquire(&mut self.pool, u64::from(temp_face_count) * 4)?;
            let component_keep = temps.acquire(&mut self.pool, u64::from(temp_face_count) * 4)?;
            let params = SmallComponentParams {
                face_count: temp_face_count,
                _pad0: 0,
                min_area: options.min_area(),
                _pad1: 0,
            };
            let params_buf = temps.uniform(&mut self.pool, &params)?;
            let blocks = blocks_for(temp_face_count);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-small-components"),
            });
            encode_kernel(
                &ctx,
                &mut self.cache,
                &mut encoder,
                SMALL_COMPONENTS_WGSL,
                "init_face_ids",
                &[BindingSpec::uniform(0), BindingSpec::storage(8)],
                &[(0, &params_buf), (8, &face_ids)],
                blocks,
            )?;
            passes.record(1);
            encode_radix_sort_pairs(
                &ctx,
                &mut self.cache,
                &mut encoder,
                &connectivity.face_components.ids,
                &face_ids,
                &mut scratch,
            )?;
            passes.record(4 * 4);
            encode_kernel(
                &ctx,
                &mut self.cache,
                &mut encoder,
                SMALL_COMPONENTS_WGSL,
                "component_run_offsets",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(4),
                    BindingSpec::storage(6),
                ],
                &[
                    (0, &params_buf),
                    (4, &scratch.keys_a),
                    (6, &component_offsets),
                ],
                blocks,
            )?;
            passes.record(1);
            encode_kernel(
                &ctx,
                &mut self.cache,
                &mut encoder,
                SMALL_COMPONENTS_WGSL,
                "component_keep_flags",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(4),
                    BindingSpec::storage_read_only(5),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage(6),
                    BindingSpec::storage(7),
                ],
                &[
                    (0, &params_buf),
                    (4, &scratch.keys_a),
                    (5, &scratch.values_a),
                    (2, &geometry.areas),
                    (6, &component_offsets),
                    (7, &component_keep),
                ],
                blocks,
            )?;
            passes.record(1);
            encode_kernel(
                &ctx,
                &mut self.cache,
                &mut encoder,
                SMALL_COMPONENTS_WGSL,
                "emit_face_keep",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(4),
                    BindingSpec::storage_read_only(5),
                    BindingSpec::storage(7),
                    BindingSpec::storage(3),
                ],
                &[
                    (0, &params_buf),
                    (4, &scratch.keys_a),
                    (5, &scratch.values_a),
                    (7, &component_keep),
                    (3, &keep_buf),
                ],
                blocks,
            )?;
            passes.record(1);
            submit_encoder_labeled(device, queue, encoder, "cleanup small-components keep")?;
            compact_with_keep(
                &ctx,
                &mut self.pool,
                &mut self.cache,
                &temp,
                &keep_buf,
                &mut passes,
            )
        })();
        scratch.release(&mut self.pool);
        temps.release(&mut self.pool);
        self.pool.release(BufferKind::Storage, keep_buf);
        let final_mesh = final_result?;
        drop(geometry);
        drop(connectivity);
        drop(temp);
        self.pool.release_memory()?;
        Ok(GpuOpResult::new(final_mesh, passes))
    }
}
