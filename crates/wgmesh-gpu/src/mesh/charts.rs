//! Deterministic GPU chart computation.
//!
//! [`crate::mesh::GpuExecutor::compute_charts`] runs the locked chart pipeline from the CPU
//! reference (`wgmesh_cpu::charts`) entirely on the GPU: chart-pair collapse
//! driven by normal-cone costs, chart refinement by smooth score,
//! disconnected-chart reassignment with an integer-atomic union-find, and the
//! exact `(chart, source_vertex)` chart-mesh key ordering. Only scalar loop
//! controls (manifold pair count, chart adjacency key count, collapse end flag,
//! compressed chart counts, DSU change flag and final unique vertex count) are
//! read back mid-pipeline through a four-slot control buffer; one bulk readback
//! returns the final [`ChartData`] arrays.
//!
//! Canonical GPU conventions reused from the shared builders: edges are
//! `[min, max]` ascending, `face2edge` slots are `ab, bc, ca`, `edge2face` rows
//! are ascending face ids, manifold pairs are ascending edge ids, and face
//! geometry/areas/normals are in face order.

use std::sync::OnceLock;
use wgmesh_core::ErrorDetail;

use bytemuck::{Pod, Zeroable};
use wgmesh_core::{ChartData, ComputeChartsOptions, Result, WgMeshError};

use super::connectivity::{build_edge_adjacency, build_edges, read_counts};
use super::dispatch::checked_blocks;
use super::exact_math::exact_math_source;
use super::geometry::build_face_geometry;
use super::sort::{
    STABLE_SORT_LEX_U32_DISPATCHES, STABLE_SORT_U32_DISPATCHES, encode_stable_sort_pairs_lex_u32,
    encode_stable_sort_pairs_u32,
};
use super::storage::{GpuMeshData, PassStats, validate_staging_buffer_len};
use super::wgsl::concatenate_sources;
use crate::error::{capture_gpu_errors, submit_encoder_labeled, with_mapped_read_after};
use crate::primitives::scan::{ScanParams, ScanScratch, encode_scan};
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const CHARTS_WGSL: &str = include_str!("../shaders/mesh_charts.wgsl");

fn chart_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| concatenate_sources(&[exact_math_source(), CHARTS_WGSL]))
}

/// Number of `u32` slots in the scalar control buffer.
const CONTROL_SLOTS: usize = 4;
/// Control slot used for the collapse `end_flag` (1 = no edge collapsed).
const CONTROL_COLLAPSE_END: usize = 0;
/// Control slot used for the DSU `changed` flag.
const CONTROL_DSU_CHANGED: usize = 1;

/// Result of a GPU chart computation: validated chart data plus pass accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuChartsResult {
    charts: ChartData,
    passes: PassStats,
}

impl GpuChartsResult {
    /// Returns the computed chart partition and chart-mesh data.
    pub fn charts(&self) -> &ChartData {
        &self.charts
    }

    /// Returns the stage and dispatch accounting for the computation.
    pub fn passes(&self) -> PassStats {
        self.passes
    }

    /// Consumes the result, returning the chart data and pass accounting.
    pub fn into_parts(self) -> (ChartData, PassStats) {
        (self.charts, self.passes)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ChartsParams {
    n: u32,
    a: u32,
    b: u32,
    c: u32,
    f0: f32,
    f1: f32,
    f2: f32,
    f3: f32,
}

impl ChartsParams {
    const fn count(n: u32) -> Self {
        Self {
            n,
            a: 0,
            b: 0,
            c: 0,
            f0: 0.0,
            f1: 0.0,
            f2: 0.0,
            f3: 0.0,
        }
    }

    const fn with_a(mut self, a: u32) -> Self {
        self.a = a;
        self
    }

    const fn with_b(mut self, b: u32) -> Self {
        self.b = b;
        self
    }

    const fn with_c(mut self, c: u32) -> Self {
        self.c = c;
        self
    }

    const fn with_f0(mut self, f0: f32) -> Self {
        self.f0 = f0;
        self
    }

    const fn with_f1(mut self, f1: f32) -> Self {
        self.f1 = f1;
        self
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

    fn release(self, pool: &mut BufferPool) {
        for (kind, buffer) in self.items {
            pool.release(kind, buffer);
        }
    }
}

fn u32_bytes(len: u32) -> u64 {
    u64::from(len.max(1)) * 4
}

fn vec2_u32_bytes(len: u32) -> u64 {
    u64::from(len.max(1)) * 8
}

fn vec4_bytes(len: u32) -> u64 {
    u64::from(len.max(1)) * 16
}

/// Pure preflight helper for chart mesh shape and dispatch/buffer limits.
fn preflight_chart_shape(face_count: u32, vertex_count: u32, limits: &wgpu::Limits) -> Result<u32> {
    if face_count > 0 && vertex_count == 0 {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "mesh has {face_count} faces but no vertices"
        ))));
    }
    if face_count > u32::MAX / 3 {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "face count {face_count} exceeds u32 edge-slot limits"
        ))));
    }
    if vertex_count > i32::MAX as u32 {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "vertex count {vertex_count} exceeds signed index limits"
        ))));
    }
    let max_slots = face_count.checked_mul(3).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new("chart slot count overflow".to_owned()))
    })?;
    let _ = checked_blocks(max_slots, limits)?;
    let buffer_limit = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    let required = u64::from(max_slots.max(1)) * 4;
    if required > buffer_limit {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "chart key buffers require up to {required} bytes, exceeding device buffer limit {buffer_limit}"
        ))));
    }
    Ok(max_slots)
}

fn create_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    entries: &[(u32, &wgpu::Buffer)],
) -> Result<wgpu::BindGroup> {
    let bind_entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    capture_gpu_errors(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgmesh-mesh-charts"),
            layout,
            entries: &bind_entries,
        })
    })
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn encode_chart(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    encoder: &mut wgpu::CommandEncoder,
    temps: &mut Temps,
    entry: &str,
    params: ChartsParams,
    dispatch_items: u32,
    storage: &[(u32, &wgpu::Buffer)],
) -> Result<u32> {
    if dispatch_items == 0 {
        return Ok(0);
    }
    let limits = ctx.limits()?;
    let blocks = checked_blocks(dispatch_items, limits)?;
    let params_buf = temps.uniform(pool, &params)?;
    let device = ctx.device()?;
    let mut specs = Vec::with_capacity(storage.len() + 1);
    specs.push(BindingSpec::uniform(0));
    let mut bind_entries: Vec<(u32, &wgpu::Buffer)> = Vec::with_capacity(storage.len() + 1);
    bind_entries.push((0, &params_buf));
    for &(binding, buffer) in storage {
        specs.push(BindingSpec::storage(binding));
        bind_entries.push((binding, buffer));
    }
    let layout = cache.bind_group_layout(&specs)?;
    let pipeline = cache.compute_pipeline(chart_source(), entry, &specs)?;
    let group = create_group(device, &layout, &bind_entries)?;
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgmesh-mesh-charts-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(blocks, 1, 1);
    }
    Ok(1)
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn launch_chart(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    temps: &mut Temps,
    entry: &str,
    params: ChartsParams,
    dispatch_items: u32,
    storage: &[(u32, &wgpu::Buffer)],
    passes: &mut PassStats,
) -> Result<()> {
    let device = ctx.device()?;
    let queue = ctx.queue()?;
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wgmesh-mesh-charts"),
    });
    let dispatches = encode_chart(
        ctx,
        pool,
        cache,
        &mut encoder,
        temps,
        entry,
        params,
        dispatch_items,
        storage,
    )?;
    if dispatches == 0 {
        return Ok(());
    }
    submit_encoder_labeled(device, queue, encoder, "charts launch chart")?;
    passes.record(dispatches);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn encode_scan_in(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    encoder: &mut wgpu::CommandEncoder,
    temps: &mut Temps,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    n: u32,
    inclusive: bool,
) -> Result<u32> {
    if n == 0 {
        return Ok(0);
    }
    let _ = checked_blocks(n, ctx.limits()?)?;
    let scratch = ScanScratch::new(pool, n)?;
    temps.track(BufferKind::Storage, scratch.block_sums.clone());
    temps.track(BufferKind::Storage, scratch.block_offsets.clone());
    let params_buf = temps.uniform(pool, &ScanParams::new(n, inclusive))?;
    encode_scan(ctx, cache, encoder, input, output, n, &params_buf, &scratch)?;
    Ok(3)
}

fn encode_scalar_to_control(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Buffer,
    source_index: u32,
    control: &wgpu::Buffer,
    slot: usize,
) {
    encoder.copy_buffer_to_buffer(
        source,
        u64::from(source_index) * 4,
        control,
        slot as u64 * 4,
        4,
    );
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn encode_sort_u32_in(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    encoder: &mut wgpu::CommandEncoder,
    temps: &mut Temps,
    keys_in: &wgpu::Buffer,
    values_in: &wgpu::Buffer,
    count: u32,
    dispatches: &mut u32,
) -> Result<(wgpu::Buffer, wgpu::Buffer)> {
    debug_assert!(count > 0, "batched chart sorts always have items");
    let sorted = encode_stable_sort_pairs_u32(
        ctx,
        pool,
        cache,
        encoder,
        keys_in,
        values_in,
        count,
        &mut temps.items,
    )?;
    *dispatches += STABLE_SORT_U32_DISPATCHES;
    Ok((sorted.keys, sorted.values))
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn encode_sort_lex_in(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    encoder: &mut wgpu::CommandEncoder,
    temps: &mut Temps,
    hi_in: &wgpu::Buffer,
    lo_in: &wgpu::Buffer,
    payload_in: &wgpu::Buffer,
    count: u32,
    dispatches: &mut u32,
) -> Result<(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer)> {
    debug_assert!(count > 0, "batched chart sorts always have items");
    let sorted = encode_stable_sort_pairs_lex_u32(
        ctx,
        pool,
        cache,
        encoder,
        hi_in,
        lo_in,
        payload_in,
        count,
        &mut temps.items,
    )?;
    *dispatches += STABLE_SORT_LEX_U32_DISPATCHES;
    Ok((sorted.hi, sorted.lo, sorted.payload))
}

fn read_control(pool: &mut BufferPool, control: &wgpu::Buffer) -> Result<[u32; CONTROL_SLOTS]> {
    let raw = pool.readback::<u32>(control, CONTROL_SLOTS)?;
    if raw.len() != CONTROL_SLOTS {
        return Err(WgMeshError::InternalError(ErrorDetail::new(
            "chart control buffer readback is truncated".to_owned(),
        )));
    }
    Ok([raw[0], raw[1], raw[2], raw[3]])
}

fn read_bulk_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    parts: &[(&wgpu::Buffer, usize)],
) -> Result<Vec<Vec<u32>>> {
    let mut offsets = Vec::with_capacity(parts.len());
    let mut total_bytes = 0u64;
    for &(buffer, len) in parts {
        let bytes = u64::try_from(len)
            .ok()
            .and_then(|value| value.checked_mul(4))
            .ok_or_else(|| {
                WgMeshError::LimitExceeded(ErrorDetail::new(
                    "chart readback size overflow".to_owned(),
                ))
            })?;
        if bytes > buffer.size() {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "chart readback of {bytes} bytes exceeds buffer size {}",
                buffer.size()
            ))));
        }
        offsets.push((total_bytes, len, bytes));
        total_bytes = total_bytes.checked_add(bytes).ok_or_else(|| {
            WgMeshError::LimitExceeded(ErrorDetail::new("chart readback size overflow".to_owned()))
        })?;
    }
    if total_bytes == 0 {
        return Ok(parts.iter().map(|_| Vec::new()).collect());
    }
    let limits = ctx.limits()?;
    validate_staging_buffer_len(total_bytes, limits)?;
    let staging = pool.acquire(BufferKind::StagingRead, total_bytes)?;
    let result = (|| -> Result<Vec<Vec<u32>>> {
        let device = ctx.device()?;
        let queue = ctx.queue()?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-charts-readback"),
        });
        for (index, &(buffer, _)) in parts.iter().enumerate() {
            let (offset, _, bytes) = offsets[index];
            if bytes > 0 {
                encoder.copy_buffer_to_buffer(buffer, 0, &staging, offset, bytes);
            }
        }
        let submission = submit_encoder_labeled(device, queue, encoder, "charts bulk readback")?;
        with_mapped_read_after(device, &staging, total_bytes, Some(submission), |bytes| {
            let mut outputs = Vec::with_capacity(parts.len());
            for &(offset, len, byte_len) in &offsets {
                let start = usize::try_from(offset).map_err(|_| {
                    WgMeshError::InternalError(ErrorDetail::new(
                        "readback offset exceeds address space".to_owned(),
                    ))
                })?;
                let end = start + byte_len as usize;
                let mut values = Vec::with_capacity(len);
                let (chunks, _) = bytes[start..end].as_chunks::<4>();
                for chunk in chunks {
                    values.push(u32::from_ne_bytes(*chunk));
                }
                outputs.push(values);
            }
            Ok(outputs)
        })
    })();
    // `with_mapped_read_after` unmaps on every success/error path, so the staging buffer is
    // always safe to return to the pool here.
    pool.release(BufferKind::StagingRead, staging);
    result
}

enum CollapseStep {
    End,
    Continue { new_chart_count: u32 },
}

impl super::GpuExecutor {
    /// Computes deterministic reference charts on the GPU.
    ///
    /// The mesh is not mutated. Options and mesh shape are validated first; an
    /// empty face list returns the empty chart representation with zero passes
    /// and no dispatch. Scratch buffers are returned to the pool on success and
    /// error; on success the parked buffers are dropped before returning.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` for invalid options or a mesh with faces and no vertices.
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when counts, buffers or dispatch counts exceed device
    ///   limits.
    /// - Propagates buffer allocation, pipeline, GPU validation and readback
    ///   errors, and [`ChartData::new`] validation failures.
    pub fn compute_charts(
        &mut self,
        mesh: &GpuMeshData,
        options: &ComputeChartsOptions,
    ) -> Result<GpuChartsResult> {
        options.validate()?;
        let ctx = self.context.clone();
        let limits = ctx.limits()?;
        let face_count = mesh.face_count();
        let vertex_count = mesh.vertex_count();
        if face_count == 0 {
            let charts = ChartData::new(Vec::new(), Vec::new(), Vec::new(), vec![0], vec![0], 0)?;
            return Ok(GpuChartsResult {
                charts,
                passes: PassStats::new(),
            });
        }
        let max_slots = preflight_chart_shape(face_count, vertex_count, limits)?;
        let mut temps = Temps::new();
        let result = run_charts(
            &ctx,
            &mut self.pool,
            &mut self.cache,
            mesh,
            options,
            face_count,
            vertex_count,
            max_slots,
            &mut temps,
        );
        temps.release(&mut self.pool);
        let (charts, passes) = result?;
        self.pool.release_memory()?;
        Ok(GpuChartsResult { charts, passes })
    }
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn run_charts(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &GpuMeshData,
    options: &ComputeChartsOptions,
    face_count: u32,
    vertex_count: u32,
    max_slots: u32,
    temps: &mut Temps,
) -> Result<(ChartData, PassStats)> {
    let limits = ctx.limits()?;
    let device = ctx.device()?;
    let queue = ctx.queue()?;
    let mut passes = PassStats::new();

    // Connectivity and face geometry reuse the canonical shared builders.
    let edges = build_edges(ctx, pool, cache, mesh)?;
    let edge_adjacency = build_edge_adjacency(ctx, pool, cache, mesh, &edges, &edges.counts)?;
    let geometry = build_face_geometry(ctx, pool, cache, mesh)?;
    passes
        .merge(edges.passes)
        .merge(edge_adjacency.passes)
        .merge(geometry.passes);
    temps.track(BufferKind::Storage, edges.counts.clone());
    temps.track(BufferKind::Storage, edges.edge_endpoints.clone());
    temps.track(BufferKind::Storage, edges.face2edge.clone());
    temps.track(
        BufferKind::Storage,
        edge_adjacency.edge2face.offsets.clone(),
    );
    temps.track(
        BufferKind::Storage,
        edge_adjacency.edge2face.indices.clone(),
    );
    temps.track(
        BufferKind::Storage,
        edge_adjacency.manifold_face_adj.clone(),
    );
    temps.track(BufferKind::Storage, geometry.areas.clone());
    temps.track(BufferKind::Storage, geometry.normals.clone());
    pool.release(BufferKind::Storage, edges.edge_prefix.clone());
    pool.release(BufferKind::Storage, edge_adjacency.edge_face_counts.clone());
    pool.release(BufferKind::Storage, edge_adjacency.boundaries.clone());
    pool.release(BufferKind::Storage, edge_adjacency.boundary_prefix.clone());
    pool.release(
        BufferKind::Storage,
        edge_adjacency.manifold_face_prefix.clone(),
    );
    pool.release(BufferKind::Storage, geometry.crosses.clone());

    let counts = read_counts(pool, &edges.counts)?;
    let manifold_count = counts.manifold_face_adj_count;
    let edge_count = counts.edge_count;
    if manifold_count > i32::MAX as u32 {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "manifold pair count {manifold_count} exceeds signed index limits"
        ))));
    }
    if edge_count > i32::MAX as u32 {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "edge count {edge_count} exceeds signed index limits"
        ))));
    }
    let pair_slots = manifold_count.checked_mul(2).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new("chart pair slot overflow".to_owned()))
    })?;
    if pair_slots > 0 {
        let _ = checked_blocks(pair_slots, limits)?;
    }

    let control = temps.acquire(pool, u32_bytes(CONTROL_SLOTS as u32))?;
    let ids_a = temps.acquire(pool, u32_bytes(face_count))?;
    let ids_b = temps.acquire(pool, u32_bytes(face_count))?;
    let iota_identity = temps.acquire(pool, u32_bytes(face_count))?;
    let chart_map = temps.acquire(pool, u32_bytes(face_count))?;
    let flags = temps.acquire(pool, u32_bytes(max_slots))?;
    let prefix = temps.acquire(pool, u32_bytes(max_slots))?;
    let chart_face_offsets_buf = temps.acquire(pool, u32_bytes(face_count + 1))?;
    let chart_vertex_offsets = temps.acquire(pool, u32_bytes(face_count + 1))?;
    let chart_areas = temps.acquire(pool, u32_bytes(face_count))?;
    let chart_cones = temps.acquire(pool, vec4_bytes(face_count))?;
    let key_chart = temps.acquire(pool, u32_bytes(max_slots))?;
    let key_vertex = temps.acquire(pool, u32_bytes(max_slots))?;
    let key_slot = temps.acquire(pool, u32_bytes(max_slots))?;
    let unique_chart = temps.acquire(pool, u32_bytes(max_slots))?;
    let chart_faces = temps.acquire(pool, u32_bytes(max_slots))?;
    let vertex_map = temps.acquire(pool, u32_bytes(max_slots))?;

    let mut current_ids = ids_a;
    let mut next_ids = ids_b;
    {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-charts-init"),
        });
        let mut dispatches = 0u32;
        dispatches += encode_chart(
            ctx,
            pool,
            cache,
            &mut encoder,
            temps,
            "init_iota",
            ChartsParams::count(face_count),
            face_count,
            &[(11, &iota_identity)],
        )?;
        dispatches += encode_chart(
            ctx,
            pool,
            cache,
            &mut encoder,
            temps,
            "init_iota",
            ChartsParams::count(face_count),
            face_count,
            &[(11, &current_ids)],
        )?;
        submit_encoder_labeled(device, queue, encoder, "charts init iota")?;
        passes.record(dispatches);
    }
    let mut chart_count = face_count;

    let run_outer = options.global_iterations() > 0 && manifold_count > 0;
    if run_outer {
        let adj_hi = temps.acquire(pool, u32_bytes(manifold_count))?;
        let adj_lo = temps.acquire(pool, u32_bytes(manifold_count))?;
        let adj_len = temps.acquire(pool, u32_bytes(manifold_count))?;
        let starts = temps.acquire(pool, u32_bytes(manifold_count))?;
        let unique_hi = temps.acquire(pool, u32_bytes(manifold_count))?;
        let unique_lo = temps.acquire(pool, u32_bytes(manifold_count))?;
        let unique_len = temps.acquire(pool, u32_bytes(manifold_count))?;
        let slot_raw_chart = temps.acquire(pool, u32_bytes(pair_slots))?;
        let slot_raw_edge = temps.acquire(pool, u32_bytes(pair_slots))?;
        let slot_raw_id = temps.acquire(pool, u32_bytes(pair_slots))?;
        let chart_row_offsets = temps.acquire(pool, u32_bytes(face_count + 1))?;
        let chart_perimeters = temps.acquire(pool, u32_bytes(face_count))?;
        let chart_edge_costs = temps.acquire(pool, u32_bytes(manifold_count))?;
        let propagated = temps.acquire(pool, vec2_u32_bytes(face_count))?;
        let refine_candidates = temps.acquire(pool, vec4_bytes(face_count))?;
        let refine_scores = temps.acquire(pool, vec4_bytes(face_count))?;
        let dsu_parent = temps.acquire(pool, u32_bytes(face_count))?;

        let threshold = options.threshold_cone_half_angle_rad();
        let smooth_strength = options.smooth_strength();
        let area_penalty_weight = options.area_penalty_weight();
        let perimeter_area_ratio_weight = options.perimeter_area_ratio_weight();

        for _ in 0..options.global_iterations() {
            loop {
                let mut stage = Temps::new();
                let step = (|| -> Result<CollapseStep> {
                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("wgmesh-mesh-charts-collapse-header"),
                        });
                    let mut dispatches = 0u32;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "chart_adj_init",
                        ChartsParams::count(manifold_count)
                            .with_a(face_count)
                            .with_b(vertex_count),
                        manifold_count,
                        &[
                            (9, &edge_adjacency.manifold_face_adj),
                            (1, mesh.faces()),
                            (2, mesh.positions()),
                            (10, &current_ids),
                            (12, &adj_hi),
                            (13, &adj_lo),
                            (14, &adj_len),
                        ],
                    )?;
                    let (sorted_hi, sorted_lo, sorted_payload) = encode_sort_lex_in(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        &adj_hi,
                        &adj_lo,
                        &adj_len,
                        manifold_count,
                        &mut dispatches,
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "run_flags_lex",
                        ChartsParams::count(manifold_count),
                        manifold_count,
                        &[(15, &sorted_hi), (16, &sorted_lo), (18, &flags)],
                    )?;
                    dispatches += encode_scan_in(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        &flags,
                        &prefix,
                        manifold_count,
                        true,
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "compact_run_starts",
                        ChartsParams::count(manifold_count).with_a(manifold_count),
                        manifold_count,
                        &[(18, &flags), (19, &prefix), (20, &starts)],
                    )?;
                    encode_scalar_to_control(
                        &mut encoder,
                        &prefix,
                        manifold_count - 1,
                        &control,
                        0,
                    );
                    encode_scalar_to_control(
                        &mut encoder,
                        &sorted_hi,
                        manifold_count - 1,
                        &control,
                        1,
                    );
                    encode_scalar_to_control(
                        &mut encoder,
                        &sorted_lo,
                        manifold_count - 1,
                        &control,
                        2,
                    );
                    submit_encoder_labeled(device, queue, encoder, "charts collapse header")?;
                    passes.record(dispatches);
                    let header = read_control(pool, &control)?;
                    let unique_keys = header[0];
                    let last_is_sentinel = header[1] == u32::MAX && header[2] == u32::MAX;
                    let unique_pairs = if last_is_sentinel {
                        unique_keys.saturating_sub(1)
                    } else {
                        unique_keys
                    };
                    if unique_pairs == 0 {
                        return Ok(CollapseStep::End);
                    }
                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("wgmesh-mesh-charts-collapse-body"),
                        });
                    let mut dispatches = 0u32;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "segment_adj_sum",
                        ChartsParams::count(unique_keys).with_a(manifold_count),
                        unique_keys,
                        &[
                            (15, &sorted_hi),
                            (16, &sorted_lo),
                            (17, &sorted_payload),
                            (20, &starts),
                            (21, &unique_hi),
                            (22, &unique_lo),
                            (23, &unique_len),
                        ],
                    )?;
                    let slot_count = unique_pairs.checked_mul(2).ok_or_else(|| {
                        WgMeshError::LimitExceeded(ErrorDetail::new(
                            "chart slot count overflow".to_owned(),
                        ))
                    })?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "edge_slots",
                        ChartsParams::count(unique_pairs),
                        unique_pairs,
                        &[
                            (21, &unique_hi),
                            (22, &unique_lo),
                            (24, &slot_raw_chart),
                            (25, &slot_raw_edge),
                        ],
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "init_iota",
                        ChartsParams::count(slot_count),
                        slot_count,
                        &[(11, &slot_raw_id)],
                    )?;
                    let (slot_sorted_chart, slot_sorted_edge, _slot_sorted_id) =
                        encode_sort_lex_in(
                            ctx,
                            pool,
                            cache,
                            &mut encoder,
                            &mut stage,
                            &slot_raw_chart,
                            &slot_raw_edge,
                            &slot_raw_id,
                            slot_count,
                            &mut dispatches,
                        )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "chart_edge_offsets",
                        ChartsParams::count(chart_count + 1).with_a(slot_count),
                        chart_count + 1,
                        &[(15, &slot_sorted_chart), (27, &chart_row_offsets)],
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "chart_perims",
                        ChartsParams::count(chart_count)
                            .with_a(slot_count)
                            .with_b(unique_pairs),
                        chart_count,
                        &[
                            (27, &chart_row_offsets),
                            (16, &slot_sorted_edge),
                            (23, &unique_len),
                            (28, &chart_perimeters),
                        ],
                    )?;
                    let (face_charts, face_ids) = encode_sort_u32_in(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        &current_ids,
                        &iota_identity,
                        face_count,
                        &mut dispatches,
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "chart_face_offsets",
                        ChartsParams::count(chart_count + 1).with_a(face_count),
                        chart_count + 1,
                        &[(29, &face_charts), (31, &chart_face_offsets_buf)],
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "chart_cones",
                        ChartsParams::count(chart_count).with_a(face_count),
                        chart_count,
                        &[
                            (31, &chart_face_offsets_buf),
                            (30, &face_ids),
                            (4, &geometry.areas),
                            (3, &geometry.normals),
                            (32, &chart_areas),
                            (33, &chart_cones),
                        ],
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "chart_edge_costs",
                        ChartsParams::count(unique_pairs)
                            .with_a(chart_count)
                            .with_f0(area_penalty_weight)
                            .with_f1(perimeter_area_ratio_weight),
                        unique_pairs,
                        &[
                            (21, &unique_hi),
                            (22, &unique_lo),
                            (23, &unique_len),
                            (33, &chart_cones),
                            (32, &chart_areas),
                            (28, &chart_perimeters),
                            (34, &chart_edge_costs),
                        ],
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "propagate_cost",
                        ChartsParams::count(chart_count)
                            .with_a(slot_count)
                            .with_b(unique_pairs),
                        chart_count,
                        &[
                            (27, &chart_row_offsets),
                            (16, &slot_sorted_edge),
                            (34, &chart_edge_costs),
                            (35, &propagated),
                        ],
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "init_iota",
                        ChartsParams::count(chart_count),
                        chart_count,
                        &[(11, &chart_map)],
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "reset_control",
                        ChartsParams::count(CONTROL_COLLAPSE_END as u32).with_a(1),
                        1,
                        &[(36, &control)],
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "collapse_edges",
                        ChartsParams::count(unique_pairs)
                            .with_a(chart_count)
                            .with_f0(threshold),
                        unique_pairs,
                        &[
                            (21, &unique_hi),
                            (22, &unique_lo),
                            (34, &chart_edge_costs),
                            (35, &propagated),
                            (33, &chart_cones),
                            (37, &chart_map),
                            (36, &control),
                        ],
                    )?;
                    submit_encoder_labeled(device, queue, encoder, "charts collapse body")?;
                    passes.record(dispatches);
                    let collapse_control = read_control(pool, &control)?;
                    if collapse_control[CONTROL_COLLAPSE_END] != 0 {
                        return Ok(CollapseStep::End);
                    }
                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("wgmesh-mesh-charts-collapse-tail"),
                        });
                    let mut dispatches = 0u32;
                    let (map_keys, map_perm) = encode_sort_u32_in(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        &chart_map,
                        &iota_identity,
                        chart_count,
                        &mut dispatches,
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "map_run_flags",
                        ChartsParams::count(chart_count),
                        chart_count,
                        &[(38, &map_keys), (18, &flags)],
                    )?;
                    dispatches += encode_scan_in(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        &flags,
                        &prefix,
                        chart_count,
                        false,
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "map_scatter",
                        ChartsParams::count(chart_count).with_a(chart_count),
                        chart_count,
                        &[(39, &map_perm), (19, &prefix), (37, &chart_map)],
                    )?;
                    encode_scalar_to_control(&mut encoder, &prefix, chart_count - 1, &control, 0);
                    submit_encoder_labeled(device, queue, encoder, "charts collapse tail")?;
                    passes.record(dispatches);
                    let compressed = read_control(pool, &control)?;
                    let new_chart_count = compressed[0].checked_add(1).ok_or_else(|| {
                        WgMeshError::InternalError(ErrorDetail::new(
                            "compressed chart count overflow".to_owned(),
                        ))
                    })?;
                    Ok(CollapseStep::Continue { new_chart_count })
                })();
                stage.release(pool);
                match step? {
                    CollapseStep::End => break,
                    CollapseStep::Continue { new_chart_count } => {
                        launch_chart(
                            ctx,
                            pool,
                            cache,
                            temps,
                            "remap_faces",
                            ChartsParams::count(face_count).with_a(chart_count),
                            face_count,
                            &[(10, &current_ids), (37, &chart_map), (11, &next_ids)],
                            &mut passes,
                        )?;
                        std::mem::swap(&mut current_ids, &mut next_ids);
                        chart_count = new_chart_count;
                    }
                }
            }

            for _ in 0..options.refine_iterations() {
                let mut stage = Temps::new();
                let result = (|| -> Result<u32> {
                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("wgmesh-mesh-charts-refine"),
                        });
                    let mut dispatches = 0u32;
                    let (face_charts, face_ids) = encode_sort_u32_in(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        &current_ids,
                        &iota_identity,
                        face_count,
                        &mut dispatches,
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "chart_face_offsets",
                        ChartsParams::count(chart_count + 1).with_a(face_count),
                        chart_count + 1,
                        &[(29, &face_charts), (31, &chart_face_offsets_buf)],
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "chart_cones",
                        ChartsParams::count(chart_count).with_a(face_count),
                        chart_count,
                        &[
                            (31, &chart_face_offsets_buf),
                            (30, &face_ids),
                            (4, &geometry.areas),
                            (3, &geometry.normals),
                            (32, &chart_areas),
                            (33, &chart_cones),
                        ],
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "refine_candidates",
                        ChartsParams::count(face_count)
                            .with_a(edge_count)
                            .with_b(vertex_count)
                            .with_c(max_slots),
                        face_count,
                        &[
                            (6, &edges.face2edge),
                            (7, &edge_adjacency.edge2face.offsets),
                            (8, &edge_adjacency.edge2face.indices),
                            (5, &edges.edge_endpoints),
                            (2, mesh.positions()),
                            (10, &current_ids),
                            (40, &refine_candidates),
                            (41, &refine_scores),
                        ],
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "refine_choose",
                        ChartsParams::count(face_count)
                            .with_a(chart_count)
                            .with_f0(smooth_strength),
                        face_count,
                        &[
                            (40, &refine_candidates),
                            (41, &refine_scores),
                            (10, &current_ids),
                            (33, &chart_cones),
                            (3, &geometry.normals),
                            (11, &next_ids),
                        ],
                    )?;
                    std::mem::swap(&mut current_ids, &mut next_ids);
                    let (compressed_charts, compressed_face_ids) = encode_sort_u32_in(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        &current_ids,
                        &iota_identity,
                        face_count,
                        &mut dispatches,
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "face_id_run_flags",
                        ChartsParams::count(face_count),
                        face_count,
                        &[(29, &compressed_charts), (18, &flags)],
                    )?;
                    dispatches += encode_scan_in(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        &flags,
                        &prefix,
                        face_count,
                        false,
                    )?;
                    dispatches += encode_chart(
                        ctx,
                        pool,
                        cache,
                        &mut encoder,
                        &mut stage,
                        "face_id_scatter",
                        ChartsParams::count(face_count).with_a(face_count),
                        face_count,
                        &[(39, &compressed_face_ids), (19, &prefix), (11, &next_ids)],
                    )?;
                    encode_scalar_to_control(&mut encoder, &prefix, face_count - 1, &control, 0);
                    submit_encoder_labeled(device, queue, encoder, "charts refine")?;
                    passes.record(dispatches);
                    let compressed = read_control(pool, &control)?;
                    let new_chart_count = compressed[0].checked_add(1).ok_or_else(|| {
                        WgMeshError::InternalError(ErrorDetail::new(
                            "compressed chart count overflow".to_owned(),
                        ))
                    })?;
                    std::mem::swap(&mut current_ids, &mut next_ids);
                    Ok(new_chart_count)
                })();
                stage.release(pool);
                chart_count = result?;
            }

            launch_chart(
                ctx,
                pool,
                cache,
                temps,
                "init_iota",
                ChartsParams::count(face_count),
                face_count,
                &[(11, &dsu_parent)],
                &mut passes,
            )?;
            loop {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgmesh-mesh-charts-dsu"),
                });
                let mut dispatches = 0u32;
                dispatches += encode_chart(
                    ctx,
                    pool,
                    cache,
                    &mut encoder,
                    temps,
                    "reset_control",
                    ChartsParams::count(CONTROL_DSU_CHANGED as u32).with_a(0),
                    1,
                    &[(36, &control)],
                )?;
                dispatches += encode_chart(
                    ctx,
                    pool,
                    cache,
                    &mut encoder,
                    temps,
                    "dsu_hook",
                    ChartsParams::count(manifold_count).with_a(face_count),
                    manifold_count,
                    &[
                        (9, &edge_adjacency.manifold_face_adj),
                        (10, &current_ids),
                        (42, &dsu_parent),
                        (36, &control),
                    ],
                )?;
                dispatches += encode_chart(
                    ctx,
                    pool,
                    cache,
                    &mut encoder,
                    temps,
                    "dsu_compress",
                    ChartsParams::count(face_count),
                    face_count,
                    &[(42, &dsu_parent)],
                )?;
                submit_encoder_labeled(device, queue, encoder, "charts dsu")?;
                passes.record(dispatches);
                let dsu_control = read_control(pool, &control)?;
                if dsu_control[CONTROL_DSU_CHANGED] == 0 {
                    break;
                }
            }
            let mut stage = Temps::new();
            let result = (|| -> Result<u32> {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgmesh-mesh-charts-assign-roots"),
                });
                let mut dispatches = 0u32;
                dispatches += encode_chart(
                    ctx,
                    pool,
                    cache,
                    &mut encoder,
                    &mut stage,
                    "assign_roots",
                    ChartsParams::count(face_count),
                    face_count,
                    &[(42, &dsu_parent), (11, &current_ids)],
                )?;
                let (root_charts, root_face_ids) = encode_sort_u32_in(
                    ctx,
                    pool,
                    cache,
                    &mut encoder,
                    &mut stage,
                    &current_ids,
                    &iota_identity,
                    face_count,
                    &mut dispatches,
                )?;
                dispatches += encode_chart(
                    ctx,
                    pool,
                    cache,
                    &mut encoder,
                    &mut stage,
                    "face_id_run_flags",
                    ChartsParams::count(face_count),
                    face_count,
                    &[(29, &root_charts), (18, &flags)],
                )?;
                dispatches += encode_scan_in(
                    ctx,
                    pool,
                    cache,
                    &mut encoder,
                    &mut stage,
                    &flags,
                    &prefix,
                    face_count,
                    false,
                )?;
                dispatches += encode_chart(
                    ctx,
                    pool,
                    cache,
                    &mut encoder,
                    &mut stage,
                    "face_id_scatter",
                    ChartsParams::count(face_count).with_a(face_count),
                    face_count,
                    &[(39, &root_face_ids), (19, &prefix), (11, &next_ids)],
                )?;
                encode_scalar_to_control(&mut encoder, &prefix, face_count - 1, &control, 0);
                submit_encoder_labeled(device, queue, encoder, "charts assign roots")?;
                passes.record(dispatches);
                let compressed = read_control(pool, &control)?;
                let new_chart_count = compressed[0].checked_add(1).ok_or_else(|| {
                    WgMeshError::InternalError(ErrorDetail::new(
                        "compressed chart count overflow".to_owned(),
                    ))
                })?;
                std::mem::swap(&mut current_ids, &mut next_ids);
                Ok(new_chart_count)
            })();
            stage.release(pool);
            chart_count = result?;
        }
    }

    // Construct the chart mesh from the final chart ids.
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wgmesh-mesh-charts-final-mesh"),
    });
    let mut dispatches = 0u32;
    let (mesh_face_charts, mesh_face_ids) = encode_sort_u32_in(
        ctx,
        pool,
        cache,
        &mut encoder,
        temps,
        &current_ids,
        &iota_identity,
        face_count,
        &mut dispatches,
    )?;
    dispatches += encode_chart(
        ctx,
        pool,
        cache,
        &mut encoder,
        temps,
        "chart_face_offsets",
        ChartsParams::count(chart_count + 1).with_a(face_count),
        chart_count + 1,
        &[(29, &mesh_face_charts), (31, &chart_face_offsets_buf)],
    )?;
    dispatches += encode_chart(
        ctx,
        pool,
        cache,
        &mut encoder,
        temps,
        "expand_chart_keys",
        ChartsParams::count(face_count).with_a(face_count),
        face_count,
        &[
            (29, &mesh_face_charts),
            (30, &mesh_face_ids),
            (1, mesh.faces()),
            (43, &key_chart),
            (44, &key_vertex),
            (45, &key_slot),
        ],
    )?;
    let (key_sorted_chart, key_sorted_vertex, key_sorted_slot) = encode_sort_lex_in(
        ctx,
        pool,
        cache,
        &mut encoder,
        temps,
        &key_chart,
        &key_vertex,
        &key_slot,
        max_slots,
        &mut dispatches,
    )?;
    dispatches += encode_chart(
        ctx,
        pool,
        cache,
        &mut encoder,
        temps,
        "run_flags_lex",
        ChartsParams::count(max_slots),
        max_slots,
        &[
            (15, &key_sorted_chart),
            (16, &key_sorted_vertex),
            (18, &flags),
        ],
    )?;
    dispatches += encode_scan_in(
        ctx,
        pool,
        cache,
        &mut encoder,
        temps,
        &flags,
        &prefix,
        max_slots,
        true,
    )?;
    encode_scalar_to_control(&mut encoder, &prefix, max_slots - 1, &control, 0);
    submit_encoder_labeled(device, queue, encoder, "charts final mesh")?;
    passes.record(dispatches);
    let key_control = read_control(pool, &control)?;
    let unique_vertices = key_control[0];
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wgmesh-mesh-charts-final-keys"),
    });
    let mut dispatches = 0u32;
    dispatches += encode_chart(
        ctx,
        pool,
        cache,
        &mut encoder,
        temps,
        "unique_chart_keys",
        ChartsParams::count(max_slots).with_a(unique_vertices),
        max_slots,
        &[
            (46, &key_sorted_slot),
            (18, &flags),
            (19, &prefix),
            (15, &key_sorted_chart),
            (16, &key_sorted_vertex),
            (48, &chart_faces),
            (49, &vertex_map),
            (47, &unique_chart),
        ],
    )?;
    dispatches += encode_chart(
        ctx,
        pool,
        cache,
        &mut encoder,
        temps,
        "chart_vertex_offsets",
        ChartsParams::count(chart_count + 1).with_a(unique_vertices),
        chart_count + 1,
        &[(47, &unique_chart), (50, &chart_vertex_offsets)],
    )?;
    submit_encoder_labeled(device, queue, encoder, "charts final keys")?;
    passes.record(dispatches);

    let parts = [
        (&current_ids, face_count as usize),
        (&vertex_map, unique_vertices as usize),
        (&chart_faces, max_slots as usize),
        (&chart_face_offsets_buf, chart_count as usize + 1),
        (&chart_vertex_offsets, chart_count as usize + 1),
    ];
    let data = read_bulk_u32(ctx, pool, &parts)?;
    let chart_ids = data[0].clone();
    let chart_vertex_map = data[1].clone();
    let chart_corner_faces = data[2].clone();
    let chart_face_offset = data[3].clone();
    let chart_vertex_offset = data[4].clone();
    let charts = ChartData::new(
        chart_ids,
        chart_vertex_map,
        chart_corner_faces,
        chart_vertex_offset,
        chart_face_offset,
        chart_count,
    )?;
    Ok((charts, passes))
}

#[cfg(test)]
mod tests;
