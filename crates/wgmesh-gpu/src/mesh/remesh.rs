//! GPU narrow-band dual-contouring remesh.
//!
//! [`GpuExecutor::remesh`](crate::mesh::GpuExecutor::remesh) mirrors the
//! reference CPU `wgmesh_cpu::remesh_dc`
//! pipeline with GPU-resident buffers: sparse-grid filtering/expansion,
//! corner key dedup and unsigned-distance values, dual-contour vertex/sign
//! generation, quad topology, used-vertex compaction, adaptive triangulation
//! and optional project-back. Only scalar counts (plus the BVH AABB) cross to
//! the host; the final vertex/face buffers become [`GpuMeshData`].
//!
//! The `used` vertex bitmask is an integer-atomic array cleared by an explicit
//! `clear_used` pass before every `mark_used` so pooled buffer reuse cannot
//! leak stale bits across remeshes. Two-word `(hi, lo)` keys keep all key
//! ordering GPU-resident without `u64`; every dispatch is preflighted with
//! `checked_blocks` and typed buffer limits.

use std::sync::OnceLock;
use wgmesh_core::ErrorDetail;

use bytemuck::{Pod, Zeroable};
use wgmesh_core::{RemeshOptions, Result, WgMeshError};

use super::bvh::GpuBvh;
use super::dispatch::{DispatchGrid, checked_blocks};
use super::exact_math::exact_math_source;
use super::sort::{GpuSortedLexPairs, stable_sort_pairs_lex_u32_gpu};
use super::storage::{
    GpuMeshData, GpuOpResult, PassStats, canonical_buffer_len, validate_storage_buffer_len,
};
use super::wgsl::concatenate_sources;
use crate::error::{capture_gpu_errors, poll_device_bounded, submit_encoder};
use crate::primitives::scan::{ScanParams, ScanScratch, encode_scan};
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const COMMON_WGSL: &str = include_str!("../shaders/mesh_bvh_common.wgsl");
const REMESH_WGSL: &str = include_str!("../shaders/mesh_remesh.wgsl");

fn remesh_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| concatenate_sources(&[exact_math_source(), COMMON_WGSL, REMESH_WGSL]))
}

/// Largest supported grid resolution per axis.
const MAX_GRID_SIZE_PER_AXIS: u32 = 4096;
/// Reference narrow-band refinement factor.
const NARROW_BAND_FACTOR: f64 = 0.87;
/// Maximum supported `side = resolution + 1`.
const MAX_GRID_SIDE: u32 = MAX_GRID_SIZE_PER_AXIS + 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct RemeshParams {
    count: u32,
    aux0: u32,
    aux1: u32,
    aux2: u32,
    resolution: f32,
    eps: f32,
    threshold: f32,
    scale: f32,
    project_back: f32,
    /// Runtime-loaded zero (`+0.0`), read by held exact WGSL helpers as `z`.
    zero: f32,
    _pad1: f32,
    _pad2: f32,
    center: [f32; 4],
}

impl Default for RemeshParams {
    fn default() -> Self {
        Self {
            count: 0,
            aux0: 0,
            aux1: 0,
            aux2: 0,
            resolution: 0.0,
            eps: 0.0,
            threshold: 0.0,
            scale: 0.0,
            project_back: 0.0,
            zero: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
            center: [0.0; 4],
        }
    }
}

impl RemeshParams {
    fn count(count: u32) -> Self {
        Self {
            count,
            ..Self::default()
        }
    }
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
        self.track(BufferKind::Storage, buffer.clone());
        Ok(buffer)
    }

    fn uniform<T: Pod>(&mut self, pool: &mut BufferPool, value: &T) -> Result<wgpu::Buffer> {
        let buffer = pool.upload_uniform(value)?;
        self.track(BufferKind::Uniform, buffer.clone());
        Ok(buffer)
    }

    fn track(&mut self, kind: BufferKind, buffer: wgpu::Buffer) {
        self.items.push((kind, buffer));
    }

    /// Return the tracked buffers equal to any entry in `buffers` to `pool`.
    ///
    /// Call only after GPU work using those buffers has completed (for example after a readback
    /// poll). Matching entries are removed from the tracking list so the final `release` does not
    /// release them twice.
    fn release_many(&mut self, pool: &mut BufferPool, buffers: &[&wgpu::Buffer]) {
        let mut index = 0;
        while index < self.items.len() {
            if buffers.iter().any(|buffer| **buffer == self.items[index].1) {
                let (kind, buffer) = self.items.remove(index);
                pool.release(kind, buffer);
            } else {
                index += 1;
            }
        }
    }

    fn release(self, pool: &mut BufferPool) {
        for (kind, buffer) in self.items {
            pool.release(kind, buffer);
        }
    }
}

fn acquire_scan_scratch(pool: &mut BufferPool, temps: &mut Temps, n: u32) -> Result<ScanScratch> {
    let scratch = ScanScratch::new(pool, n)?;
    temps.track(BufferKind::Storage, scratch.block_sums.clone());
    temps.track(BufferKind::Storage, scratch.block_offsets.clone());
    Ok(scratch)
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn sort_lex_tracked(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    temps: &mut Temps,
    hi_in: &wgpu::Buffer,
    lo_in: &wgpu::Buffer,
    payload_in: &wgpu::Buffer,
    count: u32,
    passes: &mut PassStats,
) -> Result<(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer)> {
    let sorted =
        stable_sort_pairs_lex_u32_gpu(ctx, pool, cache, hi_in, lo_in, payload_in, count, passes)?;
    let GpuSortedLexPairs {
        hi, lo, payload, ..
    } = sorted;
    let hi_ref = hi.clone();
    let lo_ref = lo.clone();
    let payload_ref = payload.clone();
    temps.track(BufferKind::Storage, hi);
    temps.track(BufferKind::Storage, lo);
    temps.track(BufferKind::Storage, payload);
    Ok((hi_ref, lo_ref, payload_ref))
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
            label: Some("wgmesh-mesh-remesh"),
            layout,
            entries: &entries,
        })
    })
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn encode_kernel(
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
    let pipeline = cache.compute_pipeline(remesh_source(), entry, specs)?;
    let group = create_group(device, &layout, entries)?;
    if blocks == 0 {
        return Ok(());
    }
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    let grid = DispatchGrid::from_blocks(blocks, max)?;
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgmesh-mesh-remesh-pass"),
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

// ---------------------------------------------------------------------------
// Pure host preflight / arithmetic helpers (unit-tested separately)
// ---------------------------------------------------------------------------

/// Preflight seam used for every remesh dispatch count.
///
/// # Errors
///
/// Returns [`WgMeshError::LimitExceeded`] when `count` cannot fit the device's
/// 2D workgroup grid (see [`super::dispatch::checked_blocks`]); `count == 0`
/// returns 0 and the caller must skip the dispatch.
pub(crate) fn preflight_remesh_count(count: u32, limits: &wgpu::Limits) -> Result<u32> {
    checked_blocks(count, limits)
}

/// Preflight seam for remesh storage buffer sizes.
///
/// # Errors
///
/// Returns [`WgMeshError::LimitExceeded`] when `bytes` exceeds the device
/// buffer or storage-binding limits.
pub(crate) fn preflight_remesh_buffer(bytes: u64, limits: &wgpu::Limits, what: &str) -> Result<()> {
    validate_storage_buffer_len(bytes, limits, what)
}

/// Validates the grid cube bounds in f64 (mirrors CPU `validate_grid_bounds`).
fn validate_grid_cube(center: [f32; 3], scale: f32) -> Result<()> {
    if center.iter().any(|value| !value.is_finite()) {
        return Err(WgMeshError::invalid_input(
            "remesh requires a finite grid center",
        ));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(WgMeshError::invalid_input(
            "remesh requires a finite positive grid scale",
        ));
    }
    let half = scale as f64 * 0.5;
    let limit = f32::MAX as f64;
    for &coordinate in &center {
        let low = coordinate as f64 - half;
        let high = coordinate as f64 + half;
        if !low.is_finite() || !high.is_finite() || low.abs() > limit || high.abs() > limit {
            return Err(WgMeshError::invalid_input("remesh grid cube is not finite"));
        }
    }
    Ok(())
}

/// Reference `eps = band * scale / resolution` evaluated in f64 then cast.
fn compute_eps(band: f32, scale: f32, resolution: u32) -> Result<f32> {
    if resolution == 0 {
        return Err(WgMeshError::invalid_input(
            "remesh requires a non-zero resolution",
        ));
    }
    let eps = (band as f64 * scale as f64 / resolution as f64) as f32;
    if !eps.is_finite() {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring band epsilon is not finite",
        ));
    }
    Ok(eps)
}

/// Reference per-level threshold `0.87 * (scale / current_res)` in f64 then cast.
fn current_threshold(scale: f32, current_res: u32) -> Result<f32> {
    if current_res == 0 {
        return Err(WgMeshError::invalid_input(
            "remesh requires a non-zero current resolution",
        ));
    }
    let threshold = (NARROW_BAND_FACTOR * (scale as f64 / current_res as f64)) as f32;
    if !threshold.is_finite() {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring band threshold is not finite",
        ));
    }
    Ok(threshold)
}

/// Preflights the grid key space and returns `side = resolution + 1`.
fn validate_grid_keys(resolution: u32) -> Result<u32> {
    if resolution == 0 || resolution > MAX_GRID_SIZE_PER_AXIS {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "remesh resolution {resolution} exceeds supported range 1..={MAX_GRID_SIZE_PER_AXIS}"
        ))));
    }
    let side = resolution.checked_add(1).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "remesh grid side for {resolution} overflows u32"
        )))
    })?;
    if side > MAX_GRID_SIDE {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "remesh grid side {side} exceeds {MAX_GRID_SIDE}"
        ))));
    }
    let max_coord = u64::from(side - 1);
    let max_hi = max_coord
        .checked_mul(u64::from(side))
        .and_then(|value| value.checked_add(max_coord))
        .ok_or_else(|| {
            WgMeshError::LimitExceeded(ErrorDetail::new("remesh grid key overflows u64".to_owned()))
        })?;
    if max_hi > u64::from(u32::MAX) {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "remesh grid key maximum {max_hi} overflows u32"
        ))));
    }
    Ok(side)
}

fn checked_children(count: u32) -> Result<u32> {
    count.checked_mul(8).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "remesh 8 * {count} expansion overflows u32"
        )))
    })
}

fn checked_candidates(count: u32) -> Result<u32> {
    count.checked_mul(3).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "remesh 3 * {count} candidates overflow u32"
        )))
    })
}

fn checked_faces(quads: u32) -> Result<u32> {
    quads.checked_mul(2).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "remesh 2 * {quads} faces overflow u32"
        )))
    })
}

fn used_word_count(active_count: u32) -> u32 {
    active_count.div_ceil(32)
}

fn used_word_bytes(words: u32) -> Result<u64> {
    u64::from(words).checked_mul(4).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new("remesh used bitmask bytes overflow u64"))
    })
}

fn empty_remesh_mesh(pool: &mut BufferPool) -> Result<GpuMeshData> {
    let positions = pool.acquire(BufferKind::Storage, canonical_buffer_len(0))?;
    let faces = match pool.acquire(BufferKind::Storage, canonical_buffer_len(0)) {
        Ok(buffer) => buffer,
        Err(err) => {
            pool.release(BufferKind::Storage, positions);
            return Err(err);
        }
    };
    match GpuMeshData::from_buffers(positions.clone(), faces.clone(), 0, 0) {
        Ok(mesh) => Ok(mesh),
        Err(err) => {
            pool.release(BufferKind::Storage, positions);
            pool.release(BufferKind::Storage, faces);
            Err(err)
        }
    }
}

impl super::GpuExecutor {
    /// Remeshes `data` with GPU narrow-band dual contouring.
    ///
    /// The grid is resolved from `options` and the BVH AABB exactly like
    /// [`wgmesh_cpu::ops::remesh`](https://docs.rs/wgmesh-cpu): an explicit
    /// grid is used unchanged, otherwise the grid center is the AABB midpoint
    /// and the side length is `((resolution + 3 * band) / resolution) *
    /// max_extent`. The pipeline mirrors the CPU/the reference algorithm with
    /// GPU-resident sparse-grid coordinates, corner values, dual vertices,
    /// topology, triangulation and optional project-back; only scalar counts
    /// and the AABB are read back to the host.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` when `options` fails validation, when `data` has no
    ///   vertices or faces, or when the input buffers are smaller than the
    ///   reported counts.
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when the grid, key space, buffers, or dispatch
    ///   workgroup counts exceed device limits.
    /// - Propagates GPU buffer, pipeline and readback errors.
    pub fn remesh(&mut self, data: &GpuMeshData, options: &RemeshOptions) -> Result<GpuOpResult> {
        let ctx = self.context.clone();
        let limits = ctx.limits()?.clone();
        options.validate()?;
        let vertex_count = data.vertex_count();
        let face_count = data.face_count();
        if vertex_count == 0 || face_count == 0 {
            return Err(WgMeshError::invalid_input(format!(
                "remesh requires a non-empty mesh (vertices {vertex_count}, faces {face_count})"
            )));
        }
        let needed_positions = u64::from(vertex_count) * 16;
        let needed_faces = u64::from(face_count) * 16;
        if data.positions().size() < needed_positions || data.faces().size() < needed_faces {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "remesh input buffers are smaller than {vertex_count} vertices and {face_count} faces"
            ))));
        }

        let bvh = GpuBvh::build(&ctx, data)?;
        let grid = options.resolve_grid(bvh.aabb())?;
        validate_grid_cube(grid.center(), grid.scale())?;
        let mut passes = PassStats::new();
        passes.merge(bvh.build_stats());

        let mesh = run_remesh(
            &ctx,
            &limits,
            &bvh,
            grid.center(),
            grid.scale(),
            options,
            &mut self.pool,
            &mut self.cache,
            &mut passes,
        );
        drop(bvh);
        let mesh = mesh?;
        self.pool.release_memory()?;
        Ok(GpuOpResult::new(mesh, passes))
    }
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn run_remesh(
    ctx: &GpuContext,
    limits: &wgpu::Limits,
    bvh: &GpuBvh,
    center: [f32; 3],
    scale: f32,
    options: &RemeshOptions,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    passes: &mut PassStats,
) -> Result<GpuMeshData> {
    let resolution = options.resolution();
    let side = validate_grid_keys(resolution)?;
    let base_res = options.base_resolution()?;
    let eps = compute_eps(options.band(), scale, resolution)?;
    let center4 = [center[0], center[1], center[2], 0.0];
    let resolution_f32 = resolution as f32;

    let base_cells_u64 = u64::from(base_res)
        .checked_mul(u64::from(base_res))
        .and_then(|value| value.checked_mul(u64::from(base_res)))
        .ok_or_else(|| {
            WgMeshError::LimitExceeded(ErrorDetail::new("remesh base grid size overflows u64"))
        })?;
    let base_cells = u32::try_from(base_cells_u64).map_err(|_| {
        WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "remesh base grid size {base_cells_u64} exceeds u32 limits"
        )))
    })?;

    let device = ctx.device()?;
    let queue = ctx.queue()?;
    let mut temps = Temps::new();

    let result = (|| -> Result<GpuMeshData> {
        // ---- step 1: sparse narrow-band grid -------------------------------
        let init_blocks = preflight_remesh_count(base_cells, limits)?;
        preflight_remesh_buffer(u64::from(base_cells) * 16, limits, "remesh grid coords")?;
        let coords_init = temps.acquire(pool, u64::from(base_cells) * 16)?;
        let counts = temps.acquire(pool, 4)?;
        let init_params = temps.uniform(
            pool,
            &RemeshParams {
                count: base_cells,
                aux0: base_res,
                ..RemeshParams::default()
            },
        )?;
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-remesh-grid-init"),
            });
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "init_grid",
                &[BindingSpec::uniform(0), BindingSpec::storage(4)],
                &[(0, &init_params), (4, &coords_init)],
                init_blocks,
            )?;
            passes.record(1);
            submit_encoder(device, queue, encoder)?;
        }

        let mut pending_stage = vec![init_params];
        let mut current_coords = coords_init;
        let mut current_count = base_cells;
        let mut current_res = base_res;

        loop {
            let old_coords = current_coords.clone();
            let threshold = current_threshold(scale, current_res)?;
            let filter_blocks = preflight_remesh_count(current_count, limits)?;
            preflight_remesh_count(current_count, limits)?; // scan preflight (3 dispatches)
            preflight_remesh_count(current_count, limits)?; // compact preflight
            let scalar_bytes = u64::from(current_count) * 4;
            preflight_remesh_buffer(scalar_bytes, limits, "remesh cell flags")?;
            preflight_remesh_buffer(scalar_bytes, limits, "remesh cell prefix")?;
            preflight_remesh_buffer(u64::from(current_count) * 16, limits, "remesh grid coords")?;
            let flags = temps.acquire(pool, scalar_bytes)?;
            let prefix = temps.acquire(pool, scalar_bytes)?;
            let compacted = temps.acquire(pool, u64::from(current_count) * 16)?;
            let scan_scratch = acquire_scan_scratch(pool, &mut temps, current_count)?;
            let filter_params = temps.uniform(
                pool,
                &RemeshParams {
                    count: current_count,
                    resolution: current_res as f32,
                    eps,
                    threshold,
                    scale,
                    center: center4,
                    ..RemeshParams::default()
                },
            )?;
            let compact_params = temps.uniform(pool, &RemeshParams::count(current_count))?;
            let scan_params = temps.uniform(pool, &ScanParams::new(current_count, true))?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-remesh-filter"),
            });
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "filter_cells",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage_read_only(3),
                    BindingSpec::storage(5),
                ],
                &[
                    (0, &filter_params),
                    (1, bvh.node_buffer()),
                    (2, bvh.triangle_buffer()),
                    (3, &current_coords),
                    (5, &flags),
                ],
                filter_blocks,
            )?;
            passes.record(1);
            encode_scan(
                ctx,
                cache,
                &mut encoder,
                &flags,
                &prefix,
                current_count,
                &scan_params,
                &scan_scratch,
            )?;
            passes.record(3);
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "compact_coords",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(3),
                    BindingSpec::storage(5),
                    BindingSpec::storage_read_only(18),
                    BindingSpec::storage(4),
                ],
                &[
                    (0, &compact_params),
                    (3, &current_coords),
                    (5, &flags),
                    (18, &prefix),
                    (4, &compacted),
                ],
                filter_blocks,
            )?;
            passes.record(1);
            copy_u32(&mut encoder, &prefix, current_count - 1, &counts, 0);
            submit_encoder(device, queue, encoder)?;
            let active_count = pool.readback::<u32>(&counts, 1)?[0];
            if active_count > current_count {
                return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
                    "remesh active cell count {active_count} exceeds input {current_count}"
                ))));
            }
            temps.release_many(
                pool,
                &[
                    &flags,
                    &prefix,
                    &scan_scratch.block_sums,
                    &scan_scratch.block_offsets,
                    &filter_params,
                    &compact_params,
                    &scan_params,
                    &old_coords,
                ],
            );
            let pending_refs: Vec<&wgpu::Buffer> = pending_stage.iter().collect();
            temps.release_many(pool, &pending_refs);
            pending_stage.clear();
            if active_count == 0 {
                return empty_remesh_mesh(pool);
            }
            if current_res >= resolution {
                current_coords = compacted;
                current_count = active_count;
                break;
            }
            current_res = current_res.checked_mul(2).ok_or_else(|| {
                WgMeshError::LimitExceeded(ErrorDetail::new(
                    "remesh resolution doubling overflows u32",
                ))
            })?;
            let expanded_count = checked_children(active_count)?;
            let expand_blocks = preflight_remesh_count(expanded_count, limits)?;
            preflight_remesh_buffer(
                u64::from(expanded_count) * 16,
                limits,
                "remesh expanded coords",
            )?;
            let expanded = temps.acquire(pool, u64::from(expanded_count) * 16)?;
            let expand_params = temps.uniform(pool, &RemeshParams::count(active_count))?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-remesh-expand"),
            });
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "expand_children",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(3),
                    BindingSpec::storage(4),
                ],
                &[(0, &expand_params), (3, &compacted), (4, &expanded)],
                expand_blocks,
            )?;
            passes.record(1);
            submit_encoder(device, queue, encoder)?;
            pending_stage.push(compacted.clone());
            pending_stage.push(expand_params.clone());
            current_coords = expanded;
            current_count = expanded_count;
        }
        let active_count = current_count;

        // ---- step 2: unique corner keys and unsigned-distance values --------
        let occurrence_count = checked_children(active_count)?;
        let corner_blocks = preflight_remesh_count(occurrence_count, limits)?;
        let corner_bytes = u64::from(occurrence_count) * 4;
        preflight_remesh_buffer(corner_bytes, limits, "remesh corner keys")?;
        let hi_raw = temps.acquire(pool, corner_bytes)?;
        let lo_raw = temps.acquire(pool, corner_bytes)?;
        let payload_raw = temps.acquire(pool, corner_bytes)?;
        let corner_key_params = temps.uniform(
            pool,
            &RemeshParams {
                count: occurrence_count,
                aux0: side,
                ..RemeshParams::default()
            },
        )?;
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-remesh-corner-keys"),
            });
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "corner_keys",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(3),
                    BindingSpec::storage(6),
                    BindingSpec::storage(7),
                    BindingSpec::storage(8),
                ],
                &[
                    (0, &corner_key_params),
                    (3, &current_coords),
                    (6, &hi_raw),
                    (7, &lo_raw),
                    (8, &payload_raw),
                ],
                corner_blocks,
            )?;
            passes.record(1);
            submit_encoder(device, queue, encoder)?;
        }

        preflight_remesh_count(occurrence_count, limits)?; // lex sort preflight
        let (sorted_corner_hi, sorted_corner_lo, sorted_corner_payload) = sort_lex_tracked(
            ctx,
            pool,
            cache,
            &mut temps,
            &hi_raw,
            &lo_raw,
            &payload_raw,
            occurrence_count,
            passes,
        )?;

        let unique_blocks = preflight_remesh_count(occurrence_count, limits)?;
        preflight_remesh_count(occurrence_count, limits)?; // unique flags scan preflight
        preflight_remesh_count(occurrence_count, limits)?; // unique scatter preflight
        preflight_remesh_buffer(corner_bytes, limits, "remesh unique corner flags")?;
        preflight_remesh_buffer(corner_bytes, limits, "remesh unique corner prefix")?;
        preflight_remesh_buffer(corner_bytes, limits, "remesh unique corner keys")?;
        let unique_flags = temps.acquire(pool, corner_bytes)?;
        let unique_prefix = temps.acquire(pool, corner_bytes)?;
        let unique_hi = temps.acquire(pool, corner_bytes)?;
        let unique_lo = temps.acquire(pool, corner_bytes)?;
        let unique_scan_scratch = acquire_scan_scratch(pool, &mut temps, occurrence_count)?;
        let unique_flags_params = temps.uniform(pool, &RemeshParams::count(occurrence_count))?;
        let unique_scan_params = temps.uniform(pool, &ScanParams::new(occurrence_count, true))?;
        let scatter_params = temps.uniform(pool, &RemeshParams::count(occurrence_count))?;
        let unique_count;
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-remesh-corner-unique"),
            });
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "corner_unique_flags",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(6),
                    BindingSpec::storage(7),
                    BindingSpec::storage(5),
                ],
                &[
                    (0, &unique_flags_params),
                    (6, &sorted_corner_hi),
                    (7, &sorted_corner_lo),
                    (5, &unique_flags),
                ],
                unique_blocks,
            )?;
            passes.record(1);
            encode_scan(
                ctx,
                cache,
                &mut encoder,
                &unique_flags,
                &unique_prefix,
                occurrence_count,
                &unique_scan_params,
                &unique_scan_scratch,
            )?;
            passes.record(3);
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "corner_scatter_unique",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(6),
                    BindingSpec::storage(7),
                    BindingSpec::storage(5),
                    BindingSpec::storage_read_only(18),
                    BindingSpec::storage(9),
                    BindingSpec::storage(10),
                ],
                &[
                    (0, &scatter_params),
                    (6, &sorted_corner_hi),
                    (7, &sorted_corner_lo),
                    (5, &unique_flags),
                    (18, &unique_prefix),
                    (9, &unique_hi),
                    (10, &unique_lo),
                ],
                unique_blocks,
            )?;
            passes.record(1);
            copy_u32(
                &mut encoder,
                &unique_prefix,
                occurrence_count - 1,
                &counts,
                0,
            );
            submit_encoder(device, queue, encoder)?;
            unique_count = pool.readback::<u32>(&counts, 1)?[0];
        }
        if unique_count > occurrence_count {
            return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
                "remesh unique corner count {unique_count} exceeds occurrences {occurrence_count}"
            ))));
        }
        temps.release_many(
            pool,
            &[
                &hi_raw,
                &lo_raw,
                &payload_raw,
                &corner_key_params,
                &sorted_corner_hi,
                &sorted_corner_lo,
                &sorted_corner_payload,
                &unique_flags,
                &unique_prefix,
                &unique_scan_scratch.block_sums,
                &unique_scan_scratch.block_offsets,
                &unique_flags_params,
                &unique_scan_params,
                &scatter_params,
            ],
        );
        if unique_count == 0 {
            return empty_remesh_mesh(pool);
        }

        // ---- step 3: corner values, dual vertices and voxel keys ------------
        let value_blocks = preflight_remesh_count(unique_count, limits)?;
        let dual_blocks = preflight_remesh_count(active_count, limits)?;
        preflight_remesh_count(active_count, limits)?; // voxel keys preflight
        preflight_remesh_count(active_count, limits)?; // voxel iota preflight
        let value_bytes = u64::from(unique_count) * 4;
        let active_scalar_bytes = u64::from(active_count) * 4;
        let active_vec_bytes = u64::from(active_count) * 16;
        preflight_remesh_buffer(value_bytes, limits, "remesh corner values")?;
        preflight_remesh_buffer(active_vec_bytes, limits, "remesh dual vertices")?;
        preflight_remesh_buffer(active_vec_bytes, limits, "remesh intersected signs")?;
        preflight_remesh_buffer(active_scalar_bytes, limits, "remesh voxel keys")?;
        let values = temps.acquire(pool, value_bytes)?;
        let dual = temps.acquire(pool, active_vec_bytes)?;
        let intersected = temps.acquire(pool, active_vec_bytes)?;
        let hi_voxel = temps.acquire(pool, active_scalar_bytes)?;
        let lo_voxel = temps.acquire(pool, active_scalar_bytes)?;
        let payload_voxel = temps.acquire(pool, active_scalar_bytes)?;
        let corner_value_params = temps.uniform(
            pool,
            &RemeshParams {
                count: unique_count,
                aux0: side,
                resolution: resolution_f32,
                eps,
                scale,
                center: center4,
                ..RemeshParams::default()
            },
        )?;
        let dual_params = temps.uniform(
            pool,
            &RemeshParams {
                count: active_count,
                aux0: unique_count,
                aux1: side,
                ..RemeshParams::default()
            },
        )?;
        let voxel_key_params = temps.uniform(
            pool,
            &RemeshParams {
                count: active_count,
                aux0: side,
                ..RemeshParams::default()
            },
        )?;
        let iota_params = temps.uniform(pool, &RemeshParams::count(active_count))?;
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-remesh-dual"),
            });
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "corner_values",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage(9),
                    BindingSpec::storage(10),
                    BindingSpec::storage(11),
                ],
                &[
                    (0, &corner_value_params),
                    (1, bvh.node_buffer()),
                    (2, bvh.triangle_buffer()),
                    (9, &unique_hi),
                    (10, &unique_lo),
                    (11, &values),
                ],
                value_blocks,
            )?;
            passes.record(1);
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "dual_contour",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(3),
                    BindingSpec::storage(9),
                    BindingSpec::storage(10),
                    BindingSpec::storage(11),
                    BindingSpec::storage(12),
                    BindingSpec::storage(13),
                ],
                &[
                    (0, &dual_params),
                    (3, &current_coords),
                    (9, &unique_hi),
                    (10, &unique_lo),
                    (11, &values),
                    (12, &dual),
                    (13, &intersected),
                ],
                dual_blocks,
            )?;
            passes.record(1);
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "voxel_keys",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(3),
                    BindingSpec::storage(6),
                    BindingSpec::storage(7),
                ],
                &[
                    (0, &voxel_key_params),
                    (3, &current_coords),
                    (6, &hi_voxel),
                    (7, &lo_voxel),
                ],
                dual_blocks,
            )?;
            passes.record(1);
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "iota",
                &[BindingSpec::uniform(0), BindingSpec::storage(8)],
                &[(0, &iota_params), (8, &payload_voxel)],
                dual_blocks,
            )?;
            passes.record(1);
            submit_encoder(device, queue, encoder)?;
        }

        // ---- step 4: topology, quad candidates and compaction ---------------
        preflight_remesh_count(active_count, limits)?; // voxel lex sort preflight
        let (sorted_voxel_hi, sorted_voxel_lo, sorted_voxel_payload) = sort_lex_tracked(
            ctx,
            pool,
            cache,
            &mut temps,
            &hi_voxel,
            &lo_voxel,
            &payload_voxel,
            active_count,
            passes,
        )?;

        let candidate_count = checked_candidates(active_count)?;
        let candidate_blocks = preflight_remesh_count(candidate_count, limits)?;
        preflight_remesh_count(candidate_count, limits)?; // quad flags preflight
        preflight_remesh_count(candidate_count, limits)?; // quad flags scan preflight
        preflight_remesh_count(candidate_count, limits)?; // quad compaction preflight
        let candidate_vec_bytes = u64::from(candidate_count) * 16;
        let candidate_scalar_bytes = u64::from(candidate_count) * 4;
        preflight_remesh_buffer(candidate_vec_bytes, limits, "remesh candidate quads")?;
        preflight_remesh_buffer(candidate_scalar_bytes, limits, "remesh candidate quad dirs")?;
        preflight_remesh_buffer(candidate_scalar_bytes, limits, "remesh quad flags")?;
        preflight_remesh_buffer(candidate_scalar_bytes, limits, "remesh quad prefix")?;
        preflight_remesh_buffer(candidate_vec_bytes, limits, "remesh compacted quads")?;
        preflight_remesh_buffer(candidate_scalar_bytes, limits, "remesh compacted quad dirs")?;
        let quads_cand = temps.acquire(pool, candidate_vec_bytes)?;
        let dirs_cand = temps.acquire(pool, candidate_scalar_bytes)?;
        let quad_flags_buf = temps.acquire(pool, candidate_scalar_bytes)?;
        let quad_prefix = temps.acquire(pool, candidate_scalar_bytes)?;
        let quads_comp = temps.acquire(pool, candidate_vec_bytes)?;
        let dirs_comp = temps.acquire(pool, candidate_scalar_bytes)?;
        let quad_scan_scratch = acquire_scan_scratch(pool, &mut temps, candidate_count)?;
        let candidate_params = temps.uniform(
            pool,
            &RemeshParams {
                count: candidate_count,
                aux0: active_count,
                aux1: side,
                aux2: resolution,
                ..RemeshParams::default()
            },
        )?;
        let quad_flag_params = temps.uniform(pool, &RemeshParams::count(candidate_count))?;
        let quad_scan_params = temps.uniform(pool, &ScanParams::new(candidate_count, true))?;
        let quad_compact_params = temps.uniform(pool, &RemeshParams::count(candidate_count))?;
        let valid_quad_count;
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-remesh-topology"),
            });
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "quad_candidates",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(3),
                    BindingSpec::storage(13),
                    BindingSpec::storage(6),
                    BindingSpec::storage(7),
                    BindingSpec::storage(8),
                    BindingSpec::storage(14),
                    BindingSpec::storage(15),
                ],
                &[
                    (0, &candidate_params),
                    (3, &current_coords),
                    (13, &intersected),
                    (6, &sorted_voxel_hi),
                    (7, &sorted_voxel_lo),
                    (8, &sorted_voxel_payload),
                    (14, &quads_cand),
                    (15, &dirs_cand),
                ],
                candidate_blocks,
            )?;
            passes.record(1);
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "quad_flags",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(14),
                    BindingSpec::storage(5),
                ],
                &[
                    (0, &quad_flag_params),
                    (14, &quads_cand),
                    (5, &quad_flags_buf),
                ],
                candidate_blocks,
            )?;
            passes.record(1);
            encode_scan(
                ctx,
                cache,
                &mut encoder,
                &quad_flags_buf,
                &quad_prefix,
                candidate_count,
                &quad_scan_params,
                &quad_scan_scratch,
            )?;
            passes.record(3);
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "compact_quads",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(14),
                    BindingSpec::storage(15),
                    BindingSpec::storage(5),
                    BindingSpec::storage_read_only(18),
                    BindingSpec::storage(16),
                    BindingSpec::storage(17),
                ],
                &[
                    (0, &quad_compact_params),
                    (14, &quads_cand),
                    (15, &dirs_cand),
                    (5, &quad_flags_buf),
                    (18, &quad_prefix),
                    (16, &quads_comp),
                    (17, &dirs_comp),
                ],
                candidate_blocks,
            )?;
            passes.record(1);
            copy_u32(&mut encoder, &quad_prefix, candidate_count - 1, &counts, 0);
            submit_encoder(device, queue, encoder)?;
            valid_quad_count = pool.readback::<u32>(&counts, 1)?[0];
        }
        if valid_quad_count > candidate_count {
            return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
                "remesh valid quad count {valid_quad_count} exceeds candidates {candidate_count}"
            ))));
        }
        temps.release_many(
            pool,
            &[
                &current_coords,
                &unique_hi,
                &unique_lo,
                &values,
                &intersected,
                &hi_voxel,
                &lo_voxel,
                &payload_voxel,
                &sorted_voxel_hi,
                &sorted_voxel_lo,
                &sorted_voxel_payload,
                &corner_value_params,
                &dual_params,
                &voxel_key_params,
                &iota_params,
                &quads_cand,
                &dirs_cand,
                &quad_flags_buf,
                &quad_prefix,
                &quad_scan_scratch.block_sums,
                &quad_scan_scratch.block_offsets,
                &candidate_params,
                &quad_flag_params,
                &quad_scan_params,
                &quad_compact_params,
            ],
        );

        // ---- step 5: used-vertex bitmask (explicit clear before mark) --------
        let words = used_word_count(active_count);
        let used_bytes = used_word_bytes(words)?;
        if words > 0 {
            preflight_remesh_count(words, limits)?; // clear_used preflight
        }
        preflight_remesh_buffer(used_bytes.max(4), limits, "remesh used bitmask")?;
        let used_bits = temps.acquire(pool, used_bytes.max(4))?;
        let quad_count = valid_quad_count;
        if quad_count > 0 {
            preflight_remesh_count(quad_count, limits)?; // mark_used preflight
        }
        preflight_remesh_count(active_count, limits)?; // used_to_u32 preflight
        preflight_remesh_count(active_count, limits)?; // used scan preflight
        let flags_used = temps.acquire(pool, active_scalar_bytes)?;
        let prefix_used = temps.acquire(pool, active_scalar_bytes)?;
        let voxel_to_new = temps.acquire(pool, active_scalar_bytes)?;
        let used_scan_scratch = acquire_scan_scratch(pool, &mut temps, active_count)?;
        let clear_params = temps.uniform(pool, &RemeshParams::count(words))?;
        let mark_params = temps.uniform(
            pool,
            &RemeshParams {
                count: quad_count,
                aux0: active_count,
                aux1: words,
                ..RemeshParams::default()
            },
        )?;
        let used_flag_params = temps.uniform(
            pool,
            &RemeshParams {
                count: active_count,
                aux0: words,
                ..RemeshParams::default()
            },
        )?;
        let used_scan_params = temps.uniform(pool, &ScanParams::new(active_count, true))?;
        let used_count;
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-remesh-used"),
            });
            if words > 0 {
                let clear_blocks = preflight_remesh_count(words, limits)?;
                encode_kernel(
                    ctx,
                    cache,
                    &mut encoder,
                    "clear_used",
                    &[BindingSpec::uniform(0), BindingSpec::storage(22)],
                    &[(0, &clear_params), (22, &used_bits)],
                    clear_blocks,
                )?;
                passes.record(1);
            }
            if quad_count > 0 {
                let mark_blocks = preflight_remesh_count(quad_count, limits)?;
                encode_kernel(
                    ctx,
                    cache,
                    &mut encoder,
                    "mark_used",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage(14),
                        BindingSpec::storage(22),
                    ],
                    &[(0, &mark_params), (14, &quads_comp), (22, &used_bits)],
                    mark_blocks,
                )?;
                passes.record(1);
            }
            let flag_blocks = preflight_remesh_count(active_count, limits)?;
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "used_to_u32",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(22),
                    BindingSpec::storage(5),
                ],
                &[(0, &used_flag_params), (22, &used_bits), (5, &flags_used)],
                flag_blocks,
            )?;
            passes.record(1);
            encode_scan(
                ctx,
                cache,
                &mut encoder,
                &flags_used,
                &prefix_used,
                active_count,
                &used_scan_params,
                &used_scan_scratch,
            )?;
            passes.record(3);
            copy_u32(&mut encoder, &prefix_used, active_count - 1, &counts, 0);
            submit_encoder(device, queue, encoder)?;
            used_count = pool.readback::<u32>(&counts, 1)?[0];
        }
        if used_count > active_count {
            return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
                "remesh used vertex count {used_count} exceeds active voxels {active_count}"
            ))));
        }
        if quad_count > 0 && used_count == 0 {
            return Err(WgMeshError::InternalError(ErrorDetail::new(
                "remesh marked quads but produced zero used vertices".to_owned(),
            )));
        }
        if quad_count == 0 && used_count != 0 {
            return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
                "remesh produced {used_count} used vertices without valid quads"
            ))));
        }
        temps.release_many(
            pool,
            &[
                &used_bits,
                &used_scan_scratch.block_sums,
                &used_scan_scratch.block_offsets,
                &clear_params,
                &mark_params,
                &used_flag_params,
                &used_scan_params,
            ],
        );

        let face_count = checked_faces(quad_count)?;
        let position_bytes = canonical_buffer_len(used_count);
        let face_bytes = canonical_buffer_len(face_count);
        preflight_remesh_buffer(position_bytes, limits, "remesh output positions")?;
        preflight_remesh_buffer(face_bytes, limits, "remesh output faces")?;
        let out_positions = pool.acquire(BufferKind::Storage, position_bytes)?;
        let out_faces = match pool.acquire(BufferKind::Storage, face_bytes) {
            Ok(buffer) => buffer,
            Err(err) => {
                pool.release(BufferKind::Storage, out_positions);
                return Err(err);
            }
        };

        // ---- step 6: output vertices, triangulation and project-back --------
        let output_result = (|| -> Result<()> {
            if used_count == 0 {
                return Ok(());
            }
            let used_position_blocks = preflight_remesh_count(active_count, limits)?;
            let triangulate_blocks = if quad_count > 0 {
                Some(preflight_remesh_count(quad_count, limits)?)
            } else {
                None
            };
            let project_blocks = if options.project_back() > 0.0 && used_count > 0 {
                Some(preflight_remesh_count(used_count, limits)?)
            } else {
                None
            };
            let used_position_params = temps.uniform(
                pool,
                &RemeshParams {
                    count: active_count,
                    resolution: resolution_f32,
                    scale,
                    center: center4,
                    ..RemeshParams::default()
                },
            )?;
            let triangulate_params = if triangulate_blocks.is_some() {
                Some(temps.uniform(
                    pool,
                    &RemeshParams {
                        count: quad_count,
                        aux0: used_count,
                        aux1: active_count,
                        ..RemeshParams::default()
                    },
                )?)
            } else {
                None
            };
            let project_params = if project_blocks.is_some() {
                Some(temps.uniform(
                    pool,
                    &RemeshParams {
                        count: used_count,
                        project_back: options.project_back(),
                        ..RemeshParams::default()
                    },
                )?)
            } else {
                None
            };
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-remesh-output"),
            });
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                "used_positions",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(12),
                    BindingSpec::storage(5),
                    BindingSpec::storage_read_only(18),
                    BindingSpec::storage(19),
                    BindingSpec::storage(20),
                ],
                &[
                    (0, &used_position_params),
                    (12, &dual),
                    (5, &flags_used),
                    (18, &prefix_used),
                    (19, &voxel_to_new),
                    (20, &out_positions),
                ],
                used_position_blocks,
            )?;
            passes.record(1);
            if let (Some(blocks), Some(params)) = (triangulate_blocks, triangulate_params.as_ref())
            {
                encode_kernel(
                    ctx,
                    cache,
                    &mut encoder,
                    "triangulate",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage(14),
                        BindingSpec::storage(15),
                        BindingSpec::storage(19),
                        BindingSpec::storage(20),
                        BindingSpec::storage(21),
                    ],
                    &[
                        (0, params),
                        (14, &quads_comp),
                        (15, &dirs_comp),
                        (19, &voxel_to_new),
                        (20, &out_positions),
                        (21, &out_faces),
                    ],
                    blocks,
                )?;
                passes.record(1);
            }
            if let (Some(blocks), Some(params)) = (project_blocks, project_params.as_ref()) {
                encode_kernel(
                    ctx,
                    cache,
                    &mut encoder,
                    "project_back",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(1),
                        BindingSpec::storage_read_only(2),
                        BindingSpec::storage(20),
                    ],
                    &[
                        (0, params),
                        (1, bvh.node_buffer()),
                        (2, bvh.triangle_buffer()),
                        (20, &out_positions),
                    ],
                    blocks,
                )?;
                passes.record(1);
            }
            let submission = submit_encoder(device, queue, encoder)?;
            poll_device_bounded(device, Some(submission))?;
            temps.release_many(pool, &[&used_position_params]);
            if let Some(params) = triangulate_params.as_ref() {
                temps.release_many(pool, &[params]);
            }
            if let Some(params) = project_params.as_ref() {
                temps.release_many(pool, &[params]);
            }
            Ok(())
        })();

        if let Err(err) = output_result {
            pool.release(BufferKind::Storage, out_positions);
            pool.release(BufferKind::Storage, out_faces);
            return Err(err);
        }
        match GpuMeshData::from_buffers(
            out_positions.clone(),
            out_faces.clone(),
            used_count,
            face_count,
        ) {
            Ok(mesh) => Ok(mesh),
            Err(err) => {
                pool.release(BufferKind::Storage, out_positions);
                pool.release(BufferKind::Storage, out_faces);
                Err(err)
            }
        }
    })();

    temps.release(pool);
    result
}

#[cfg(test)]
mod tests;
