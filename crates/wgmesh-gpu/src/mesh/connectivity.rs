//! GPU connectivity pipelines and reusable GPU-resident stages.
//!
//! `GpuConnectivity` owns every GPU buffer produced by the full connectivity
//! pipeline; Tasks 3-5 compose these buffers directly without round-tripping the
//! mesh through the CPU. The public [`GpuExecutor::connectivity`](crate::mesh::GpuExecutor::connectivity)
//! entry point
//! builds the pipeline and performs one validated readback into the CPU
//! `Connectivity` reference value.
//!
//! Canonical ordering rules:
//! - directed face edges expand in face order and local slot order `ab, bc, ca`;
//! - unique undirected edges are `[min, max]` pairs sorted lexicographically;
//! - CSR rows list incident ids ascending (stable radix sort with original slot
//!   order as tie-break);
//! - boundary edge ids are ascending; manifold adjacency pairs follow ascending
//!   edge or vertex order;
//! - component ids are compressed by ascending minimum root id;
//! - boundary loops are ordered by ascending boundary component id and list
//!   ascending boundary edge ids within each loop.
//!
//! No `u64` keys, no floating-point atomics and no host synchronization between
//! passes are used; GPU stages are encoded into command buffers and submitted
//! without polling until the final readback.

use bytemuck::{Pod, Zeroable};
use wgmesh_core::ErrorDetail;
use wgmesh_core::{BoundaryLoops, ComponentIds, Connectivity, Csr, Result, WgMeshError};

use super::storage::PassStats;
use super::wgsl::MESH_WORKGROUP_SIZE;
use crate::error::{capture_gpu_errors, submit_encoder};
use crate::primitives::radix_sort_pairs::{
    RadixScratch, encode_radix_sort_pairs, encode_radix_sort_pairs_in_pass,
    encode_radix_sort_pairs_in_pass_to,
};
use crate::primitives::scan::{ScanParams, ScanScratch, encode_scan, encode_scan_in_pass};
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const EDGES_WGSL: &str = include_str!("../shaders/mesh_edges.wgsl");
const CSR_WGSL: &str = include_str!("../shaders/mesh_csr.wgsl");
const COMPONENTS_WGSL: &str = include_str!("../shaders/mesh_components.wgsl");
const BOUNDARY_LOOPS_WGSL: &str = include_str!("../shaders/mesh_boundary_loops.wgsl");

/// Counts-buffer slot holding the number of unique edges.
pub(crate) const COUNT_EDGE_COUNT: usize = 0;
/// Counts-buffer slot holding the number of boundary edges.
pub(crate) const COUNT_BOUNDARY_COUNT: usize = 1;
/// Counts-buffer slot holding the number of face components.
pub(crate) const COUNT_FACE_COMPONENTS: usize = 2;
/// Counts-buffer slot holding the number of boundary components.
pub(crate) const COUNT_BOUNDARY_COMPONENTS: usize = 3;
/// Counts-buffer slot holding the number of boundary loops.
pub(crate) const COUNT_BOUNDARY_LOOPS: usize = 4;
/// Counts-buffer slot holding the total number of edges in boundary loops.
pub(crate) const COUNT_BOUNDARY_LOOP_EDGES: usize = 5;
/// Counts-buffer slot holding the number of manifold face-adjacency pairs.
pub(crate) const COUNT_MANIFOLD_FACE_ADJ: usize = 6;
/// Counts-buffer slot holding the number of manifold boundary-adjacency pairs.
pub(crate) const COUNT_MANIFOLD_BOUND_ADJ: usize = 7;
/// Counts-buffer slot holding the mesh face count (host-known metadata).
pub(crate) const COUNT_FACE_TOTAL: usize = 8;
/// Counts-buffer slot holding the mesh vertex count (host-known metadata).
pub(crate) const COUNT_VERTEX_TOTAL: usize = 9;
/// Number of `u32` slots in the GPU counts buffer.
pub(crate) const COUNTS_LEN: usize = 16;

/// Scalar counts read back from the GPU counts buffer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ConnectivityCounts {
    pub(crate) edge_count: u32,
    pub(crate) boundary_count: u32,
    pub(crate) face_component_count: u32,
    pub(crate) boundary_component_count: u32,
    pub(crate) boundary_loop_count: u32,
    pub(crate) boundary_loop_edge_count: u32,
    pub(crate) manifold_face_adj_count: u32,
    pub(crate) manifold_bound_adj_count: u32,
}

/// Compressed sparse row table owned on the GPU.
///
/// `offsets` has capacity `row_capacity + 1` (at least one entry for empty
/// tables). `indices` has capacity `index_capacity`; the valid prefix length is
/// given by the final row offset. For `edge2face`, the actual row count is the
/// device-side edge count rather than the `row_capacity` allocation bound.
#[allow(dead_code)]
pub(crate) struct GpuCsr {
    pub(crate) offsets: wgpu::Buffer,
    pub(crate) indices: wgpu::Buffer,
    pub(crate) row_capacity: u32,
    pub(crate) index_capacity: u32,
}

/// Sorted unique edges plus the per-slot edge id mapping (`face2edge`).
///
/// `edge_endpoints` stores `[min, max]` per unique edge id (`2 * E` valid
/// `u32`s). `face2edge` stores the edge id of every local face edge `ab, bc, ca`
/// (`3 * face_count` entries; also the slot-to-edge map). `edge_prefix` is the
/// inclusive prefix of run-start flags over `3 * face_count` slots, so its last
/// element is the unique edge count `E`.
#[allow(dead_code)]
pub(crate) struct GpuEdges {
    pub(crate) edge_endpoints: wgpu::Buffer,
    pub(crate) face2edge: wgpu::Buffer,
    pub(crate) edge_prefix: wgpu::Buffer,
    pub(crate) max_slots: u32,
    pub(crate) counts: wgpu::Buffer,
    pub(crate) passes: PassStats,
}

/// Edge-to-face adjacency and edge-derived boundary/manifold structures.
///
/// `edge_face_counts` holds one count per edge id (`max_slots + 1` entries; the
/// extra sentinel entry is zero). `edge2face` rows are sorted by ascending face
/// id. `boundaries` holds ascending boundary edge ids; `boundary_prefix` is the
/// inclusive prefix of boundary flags over edge capacity. `manifold_face_adj`
/// stores flat `[f0, f1]` pairs ordered by ascending edge id and
/// `manifold_face_prefix` is the inclusive prefix of its flags.
#[allow(dead_code)]
pub(crate) struct GpuEdgeAdjacency {
    pub(crate) edge_face_counts: wgpu::Buffer,
    pub(crate) edge2face: GpuCsr,
    pub(crate) boundaries: wgpu::Buffer,
    pub(crate) boundary_prefix: wgpu::Buffer,
    pub(crate) manifold_face_adj: wgpu::Buffer,
    pub(crate) manifold_face_prefix: wgpu::Buffer,
    pub(crate) passes: PassStats,
}

/// Vertex-to-boundary CSR plus manifold boundary adjacency and vertex flags.
#[allow(dead_code)]
pub(crate) struct GpuVertexAdjacency {
    pub(crate) vert2bound: GpuCsr,
    pub(crate) vert_is_boundary: wgpu::Buffer,
    pub(crate) vert_is_manifold: wgpu::Buffer,
    pub(crate) manifold_bound_adj: wgpu::Buffer,
    pub(crate) manifold_bound_prefix: wgpu::Buffer,
    pub(crate) passes: PassStats,
}

/// Compressed component ids owned on the GPU.
#[allow(dead_code)]
pub(crate) struct GpuComponentIds {
    pub(crate) ids: wgpu::Buffer,
    pub(crate) capacity: u32,
}

/// Boundary loops stored as GPU offsets and boundary edge runs.
#[allow(dead_code)]
pub(crate) struct GpuBoundaryLoops {
    pub(crate) offsets: wgpu::Buffer,
    pub(crate) edges: wgpu::Buffer,
    pub(crate) offsets_capacity: u32,
    pub(crate) edges_capacity: u32,
    pub(crate) passes: PassStats,
}

/// Reusable GPU-resident connectivity pipeline result.
#[allow(dead_code)]
pub(crate) struct GpuConnectivity {
    pub(crate) counts: wgpu::Buffer,
    pub(crate) edges: GpuEdges,
    pub(crate) vert2face: GpuCsr,
    pub(crate) vert2edge: GpuCsr,
    pub(crate) edge_face_counts: wgpu::Buffer,
    pub(crate) edge2face: GpuCsr,
    pub(crate) boundaries: wgpu::Buffer,
    pub(crate) boundary_prefix: wgpu::Buffer,
    pub(crate) vert_is_boundary: wgpu::Buffer,
    pub(crate) vert_is_manifold: wgpu::Buffer,
    pub(crate) vert2bound: GpuCsr,
    pub(crate) manifold_face_adj: wgpu::Buffer,
    pub(crate) manifold_face_prefix: wgpu::Buffer,
    pub(crate) manifold_bound_adj: wgpu::Buffer,
    pub(crate) manifold_bound_prefix: wgpu::Buffer,
    pub(crate) face_components: GpuComponentIds,
    pub(crate) boundary_components: GpuComponentIds,
    pub(crate) boundary_loops: GpuBoundaryLoops,
    pub(crate) vertex_count: u32,
    pub(crate) face_count: u32,
    pub(crate) max_slots: u32,
    pub(crate) passes: PassStats,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct EdgeParams {
    n: u32,
    slots: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MeshCsrParams {
    n: u32,
    a: u32,
    b: u32,
    c: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ComponentParams {
    n: u32,
    pair_max: u32,
    pair_count_slot: u32,
    real_count_slot: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BoundaryLoopParams {
    n: u32,
    max_components: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Read the scalar counts from a GPU counts buffer (one short readback).
pub(crate) fn read_counts(
    pool: &mut BufferPool,
    counts: &wgpu::Buffer,
) -> Result<ConnectivityCounts> {
    let raw = pool.readback::<u32>(counts, COUNTS_LEN)?;
    if raw.len() < COUNTS_LEN {
        return Err(WgMeshError::InternalError(ErrorDetail::new(
            "connectivity counts buffer is truncated".to_owned(),
        )));
    }
    Ok(ConnectivityCounts {
        edge_count: raw[COUNT_EDGE_COUNT],
        boundary_count: raw[COUNT_BOUNDARY_COUNT],
        face_component_count: raw[COUNT_FACE_COMPONENTS],
        boundary_component_count: raw[COUNT_BOUNDARY_COMPONENTS],
        boundary_loop_count: raw[COUNT_BOUNDARY_LOOPS],
        boundary_loop_edge_count: raw[COUNT_BOUNDARY_LOOP_EDGES],
        manifold_face_adj_count: raw[COUNT_MANIFOLD_FACE_ADJ],
        manifold_bound_adj_count: raw[COUNT_MANIFOLD_BOUND_ADJ],
    })
}

fn blocks_for(n: u32) -> u32 {
    n.div_ceil(MESH_WORKGROUP_SIZE)
}

fn validate_blocks(ctx: &GpuContext, n: u32, what: &str) -> Result<u32> {
    let blocks = blocks_for(n);
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    if blocks > max {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "mesh {what} requires {blocks} workgroups, exceeding max_compute_workgroups_per_dimension {max}"
        ))));
    }
    Ok(blocks)
}

fn validate_mesh_shape(ctx: &GpuContext, mesh: &super::GpuMeshData) -> Result<u32> {
    // Touch the context first so CPU contexts fail with BackendUnsupported.
    let limits = ctx.limits()?;
    if mesh.face_count() > 0 && mesh.vertex_count() == 0 {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "mesh has {} faces but no vertices",
            mesh.face_count()
        ))));
    }
    if mesh.face_count() > u32::MAX / 3 {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "face count {} exceeds u32 edge-slot limits",
            mesh.face_count()
        ))));
    }
    let max_slots = mesh.face_count().checked_mul(3).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new("edge slot count overflow".to_owned()))
    })?;
    let buffer_limit = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    if u64::from(max_slots) * 8 > buffer_limit {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "connectivity slot buffers require up to {} bytes, exceeding device buffer limit {buffer_limit}",
            u64::from(max_slots) * 8
        ))));
    }
    Ok(max_slots)
}

fn zero_u32_buffer(pool: &mut BufferPool) -> Result<wgpu::Buffer> {
    pool.upload(&[0u32])
}

/// Explicitly zero owned count slots on shortcut paths so reused counts
/// buffers never retain stale values.
fn zero_counts_slots(ctx: &GpuContext, counts: &wgpu::Buffer, slots: &[usize]) -> Result<()> {
    let _ = ctx.limits()?;
    for &slot in slots {
        if slot >= COUNTS_LEN {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "counts slot {slot} is outside the {COUNTS_LEN}-slot counts contract"
            ))));
        }
        let offset = u64::try_from(slot)
            .ok()
            .and_then(|slot| slot.checked_mul(4))
            .ok_or_else(|| {
                WgMeshError::LimitExceeded(ErrorDetail::new(
                    "counts slot offset overflow".to_owned(),
                ))
            })?;
        if offset + 4 > counts.size() {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "counts slot {slot} exceeds counts buffer size {}",
                counts.size()
            ))));
        }
    }
    let queue = ctx.queue()?;
    for &slot in slots {
        let offset = u64::try_from(slot).map_err(|_| {
            WgMeshError::LimitExceeded(ErrorDetail::new("counts slot offset overflow".to_owned()))
        })? * 4;
        queue.write_buffer(counts, offset, &[0u8; 4]);
    }
    Ok(())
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

    fn uniform<T: Pod>(&mut self, pool: &mut BufferPool, value: &T) -> Result<wgpu::Buffer> {
        let buffer = pool.upload_uniform(value)?;
        self.items.push((BufferKind::Uniform, buffer.clone()));
        Ok(buffer)
    }

    fn upload<T: Pod>(&mut self, pool: &mut BufferPool, data: &[T]) -> Result<wgpu::Buffer> {
        let buffer = pool.upload(data)?;
        self.items.push((BufferKind::Storage, buffer.clone()));
        Ok(buffer)
    }

    fn track(&mut self, kind: BufferKind, buffer: &wgpu::Buffer) {
        self.items.push((kind, buffer.clone()));
    }

    fn track_scan(&mut self, scratch: &ScanScratch) {
        self.items
            .push((BufferKind::Storage, scratch.block_sums.clone()));
        self.items
            .push((BufferKind::Storage, scratch.block_offsets.clone()));
    }

    fn track_radix(&mut self, scratch: &RadixScratch) {
        self.track(BufferKind::Storage, &scratch.keys_a);
        self.track(BufferKind::Storage, &scratch.values_a);
        self.track(BufferKind::Storage, &scratch.keys_b);
        self.track(BufferKind::Storage, &scratch.values_b);
        self.track(BufferKind::Storage, &scratch.hist);
        self.track(BufferKind::Storage, &scratch.bin_totals);
        self.track(BufferKind::Storage, &scratch.bin_offsets);
        self.track(BufferKind::Storage, &scratch.hist_offsets);
        for params in &scratch.params_bufs {
            self.track(BufferKind::Uniform, params);
        }
    }

    /// Release every tracked buffer except those in `keep`, draining the list.
    fn release_except(&mut self, pool: &mut BufferPool, keep: &[&wgpu::Buffer]) {
        for (kind, buffer) in self.items.drain(..) {
            if !keep.iter().any(|kept| **kept == buffer) {
                pool.release(kind, buffer);
            }
        }
    }

    fn release(self, pool: &mut BufferPool) {
        for (kind, buffer) in self.items {
            pool.release(kind, buffer);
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

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads dispatch state and pooled buffers
fn encode_kernel_in_pass(
    ctx: &GpuContext,
    cache: &mut PipelineCache,
    pass: &mut wgpu::ComputePass<'_>,
    source: &str,
    entry: &str,
    specs: &[BindingSpec],
    entries: &[(u32, &wgpu::Buffer)],
    blocks: u32,
) -> Result<()> {
    let device = ctx.device()?;
    let layout = cache.bind_group_layout(specs)?;
    let pipeline = cache.compute_pipeline(source, entry, specs)?;
    let group = create_group(device, "wgmesh-mesh-kernel", &layout, entries)?;
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(blocks, 1, 1);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads dispatch state and pooled buffers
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
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("wgmesh-mesh-kernel-pass"),
        timestamp_writes: None,
    });
    encode_kernel_in_pass(ctx, cache, &mut pass, source, entry, specs, entries, blocks)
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

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads dispatch state and pooled buffers
fn clear_buffer_in_pass(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    pass: &mut wgpu::ComputePass<'_>,
    target: &wgpu::Buffer,
    len: u32,
    temps: &mut Temps,
    passes: &mut PassStats,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let blocks = validate_blocks(ctx, len, "clear")?;
    let params = temps.uniform(
        pool,
        &MeshCsrParams {
            n: len,
            a: 0,
            b: 0,
            c: 0,
        },
    )?;
    encode_kernel_in_pass(
        ctx,
        cache,
        pass,
        CSR_WGSL,
        "clear",
        &[BindingSpec::uniform(0), BindingSpec::storage(1)],
        &[(0, &params), (1, target)],
        blocks,
    )?;
    passes.record(1);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads dispatch state and pooled buffers
fn clear_buffer(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::Buffer,
    len: u32,
    temps: &mut Temps,
    passes: &mut PassStats,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("wgmesh-clear-pass"),
        timestamp_writes: None,
    });
    clear_buffer_in_pass(ctx, pool, cache, &mut pass, target, len, temps, passes)
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads dispatch state and pooled buffers
fn encode_scan_stage(
    ctx: &GpuContext,
    _pool: &mut BufferPool,
    cache: &mut PipelineCache,
    encoder: &mut wgpu::CommandEncoder,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    n: u32,
    _inclusive: bool,
    scratch: &ScanScratch,
    params: &wgpu::Buffer,
    passes: &mut PassStats,
) -> Result<()> {
    encode_scan(ctx, cache, encoder, input, output, n, params, scratch)?;
    if n > 0 {
        passes.record(3);
    }
    Ok(())
}

/// Stable lexicographic sort of `(min,max)` two-word keys on resident buffers.
///
/// This helper is defined in `sort.rs` and encoded through the radix primitive;
/// it is re-exported here as the canonical edge ordering stage.
#[allow(clippy::too_many_arguments)] // pipeline stage helper threads dispatch state and pooled buffers
fn encode_edge_lex_sort(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    pass: &mut wgpu::ComputePass<'_>,
    temps: &mut Temps,
    scratch: &mut RadixScratch,
    raw_min: &wgpu::Buffer,
    raw_max: &wgpu::Buffer,
    slot_ids: &wgpu::Buffer,
    sorted_min: &wgpu::Buffer,
    sorted_max: &wgpu::Buffer,
    final_order: &wgpu::Buffer,
    min_reordered: &wgpu::Buffer,
    n: u32,
    passes: &mut PassStats,
) -> Result<()> {
    // `scratch` stays owned by the caller and is released only after the
    // enclosing command buffer is submitted. Returning its uniform parameter
    // buffers to the pool earlier lets later `temps.uniform` uploads overwrite
    // them via `queue.write_buffer` before the radix dispatches execute.
    {
        // Pass 1 sorts by max (low word) carrying original slot ids.
        encode_radix_sort_pairs_in_pass(ctx, cache, pass, raw_max, slot_ids, scratch)?;
        passes.record(4 * 4);
        // Gather min keys in max-sorted order.
        let params = EdgeParams {
            n,
            slots: n,
            _pad0: 0,
            _pad1: 0,
        };
        let params_buf = temps.uniform(pool, &params)?;
        let blocks = validate_blocks(ctx, n, "edge gather")?;
        encode_kernel_in_pass(
            ctx,
            cache,
            pass,
            EDGES_WGSL,
            "gather_by_order",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(5),
                BindingSpec::storage_read_only(6),
                BindingSpec::storage(7),
            ],
            &[
                (0, &params_buf),
                (5, raw_min),
                (6, &scratch.values_a),
                (7, min_reordered),
            ],
            blocks,
        )?;
        passes.record(1);
        // Pass 2 sorts by min (high word) carrying the max-ordered slot ids,
        // writing the sorted keys and final order directly to their outputs.
        let order_input = scratch.values_a.clone();
        encode_radix_sort_pairs_in_pass_to(
            ctx,
            cache,
            pass,
            min_reordered,
            &order_input,
            sorted_min,
            final_order,
            scratch,
        )?;
        passes.record(4 * 4);
        // Gather sorted max keys using the final order.
        let params_buf = temps.uniform(pool, &params)?;
        let blocks = validate_blocks(ctx, n, "edge gather")?;
        encode_kernel_in_pass(
            ctx,
            cache,
            pass,
            EDGES_WGSL,
            "gather_by_order",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(5),
                BindingSpec::storage_read_only(6),
                BindingSpec::storage(7),
            ],
            &[
                (0, &params_buf),
                (5, raw_max),
                (6, final_order),
                (7, sorted_max),
            ],
            blocks,
        )?;
        passes.record(1);
    }
    Ok(())
}

/// Encode the undirected edge expansion, lexicographic sort, dedup prefix and
/// per-slot face2edge gather into `counts`.
#[allow(clippy::too_many_arguments)] // pipeline stage helper threads dispatch state and pooled buffers
fn encode_edges(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &super::GpuMeshData,
    counts: &wgpu::Buffer,
) -> Result<GpuEdges> {
    let max_slots = validate_mesh_shape(ctx, mesh)?;
    if max_slots == 0 {
        zero_counts_slots(ctx, counts, &[COUNT_EDGE_COUNT])?;
        let mut temps = Temps::new();
        let result = (|| -> Result<(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer)> {
            let edge_endpoints = temps.upload(pool, &[0u32])?;
            let face2edge = temps.upload(pool, &[0u32])?;
            let edge_prefix = temps.upload(pool, &[0u32])?;
            Ok((edge_endpoints, face2edge, edge_prefix))
        })();
        return match result {
            Ok((edge_endpoints, face2edge, edge_prefix)) => {
                temps.release_except(pool, &[&edge_endpoints, &face2edge, &edge_prefix]);
                Ok(GpuEdges {
                    edge_endpoints,
                    face2edge,
                    edge_prefix,
                    max_slots: 0,
                    counts: counts.clone(),
                    passes: PassStats::new(),
                })
            }
            Err(err) => {
                temps.release(pool);
                Err(err)
            }
        };
    }
    let mut temps = Temps::new();
    let mut passes = PassStats::new();
    let device = ctx.device()?;
    let queue = ctx.queue()?;

    let edge_endpoints = temps.acquire(pool, u64::from(max_slots) * 2 * 4)?;
    let face2edge = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let edge_prefix = temps.acquire(pool, u64::from(max_slots) * 4)?;

    let raw_min = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let raw_max = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let slot_ids = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let sorted_min = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let sorted_max = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let final_order = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let min_reordered = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let run_flags = temps.acquire(pool, u64::from(max_slots) * 4)?;

    let scan_scratch = ScanScratch::new(pool, max_slots)?;
    temps.track_scan(&scan_scratch);
    let mut radix_scratch = RadixScratch::new(pool, max_slots)?;
    temps.track_radix(&radix_scratch);
    let scan_params = temps.uniform(pool, &ScanParams::new(max_slots, true))?;
    let scan_result = (|| -> Result<()> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-edges"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgmesh-mesh-edges-pass"),
                timestamp_writes: None,
            });
            let blocks = validate_blocks(ctx, max_slots, "edge expand")?;
            let params = temps.uniform(
                pool,
                &EdgeParams {
                    n: max_slots,
                    slots: max_slots,
                    _pad0: 0,
                    _pad1: 0,
                },
            )?;
            encode_kernel_in_pass(
                ctx,
                cache,
                &mut pass,
                EDGES_WGSL,
                "expand_edges",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage(2),
                    BindingSpec::storage(3),
                    BindingSpec::storage(4),
                ],
                &[
                    (0, &params),
                    (1, mesh.faces()),
                    (2, &raw_min),
                    (3, &raw_max),
                    (4, &slot_ids),
                ],
                blocks,
            )?;
            passes.record(1);

            encode_edge_lex_sort(
                ctx,
                pool,
                cache,
                &mut pass,
                &mut temps,
                &mut radix_scratch,
                &raw_min,
                &raw_max,
                &slot_ids,
                &sorted_min,
                &sorted_max,
                &final_order,
                &min_reordered,
                max_slots,
                &mut passes,
            )?;

            let blocks = validate_blocks(ctx, max_slots, "edge run flags")?;
            let params = temps.uniform(
                pool,
                &EdgeParams {
                    n: max_slots,
                    slots: max_slots,
                    _pad0: 0,
                    _pad1: 0,
                },
            )?;
            encode_kernel_in_pass(
                ctx,
                cache,
                &mut pass,
                EDGES_WGSL,
                "edge_run_flags",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(8),
                    BindingSpec::storage_read_only(9),
                    BindingSpec::storage(10),
                ],
                &[
                    (0, &params),
                    (8, &sorted_min),
                    (9, &sorted_max),
                    (10, &run_flags),
                ],
                blocks,
            )?;
            passes.record(1);

            encode_scan_in_pass(
                ctx,
                cache,
                &mut pass,
                &run_flags,
                &edge_prefix,
                max_slots,
                &scan_params,
                &scan_scratch,
            )?;
            passes.record(3);

            let blocks = validate_blocks(ctx, max_slots, "edge finalize")?;
            let params = temps.uniform(
                pool,
                &EdgeParams {
                    n: max_slots,
                    slots: max_slots,
                    _pad0: 0,
                    _pad1: 0,
                },
            )?;
            encode_kernel_in_pass(
                ctx,
                cache,
                &mut pass,
                EDGES_WGSL,
                "edge_finalize",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(8),
                    BindingSpec::storage_read_only(9),
                    BindingSpec::storage(10),
                    BindingSpec::storage_read_only(11),
                    BindingSpec::storage_read_only(12),
                    BindingSpec::storage(13),
                    BindingSpec::storage(14),
                    BindingSpec::storage(15),
                ],
                &[
                    (0, &params),
                    (8, &sorted_min),
                    (9, &sorted_max),
                    (10, &run_flags),
                    (11, &final_order),
                    (12, &edge_prefix),
                    (13, &face2edge),
                    (14, &edge_endpoints),
                    (15, counts),
                ],
                blocks,
            )?;
            passes.record(1);
        }
        submit_encoder(device, queue, encoder)?;
        Ok(())
    })();
    match scan_result {
        Ok(()) => temps.release_except(pool, &[&edge_endpoints, &face2edge, &edge_prefix]),
        Err(err) => {
            temps.release(pool);
            return Err(err);
        }
    }
    Ok(GpuEdges {
        edge_endpoints,
        face2edge,
        edge_prefix,
        max_slots,
        counts: counts.clone(),
        passes,
    })
}

/// Public wrapper: build sorted unique edges and `face2edge` using a fresh
/// counts buffer owned by the returned stage.
#[allow(dead_code)]
pub(crate) fn build_edges(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &super::GpuMeshData,
) -> Result<GpuEdges> {
    let counts = init_counts_for_mesh(pool, mesh)?;
    encode_edges(ctx, pool, cache, mesh, &counts)
}

fn init_counts(pool: &mut BufferPool) -> Result<wgpu::Buffer> {
    let mut values = [0u32; COUNTS_LEN];
    // Extra metadata slots are host-known and useful to shaders.
    // Filled by the caller when a mesh is available; zeros here for empty.
    values[COUNT_FACE_TOTAL] = 0;
    values[COUNT_VERTEX_TOTAL] = 0;
    pool.upload(&values)
}

fn init_counts_for_mesh(pool: &mut BufferPool, mesh: &super::GpuMeshData) -> Result<wgpu::Buffer> {
    let mut values = [0u32; COUNTS_LEN];
    values[COUNT_FACE_TOTAL] = mesh.face_count();
    values[COUNT_VERTEX_TOTAL] = mesh.vertex_count();
    pool.upload(&values)
}

/// Stage result for vertex-to-face CSR.
pub(crate) struct GpuVert2Face {
    pub(crate) csr: GpuCsr,
    pub(crate) passes: PassStats,
}

/// Build the canonical vertex-to-face CSR (`vert2face`) on the GPU.
pub(crate) fn build_vert2face(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &super::GpuMeshData,
) -> Result<GpuVert2Face> {
    let vertex_count = mesh.vertex_count();
    let max_slots = validate_mesh_shape(ctx, mesh)?;
    let mut passes = PassStats::new();
    if max_slots == 0 {
        // F == 0: every row is empty; offsets are V + 1 zeros.
        let offsets_len = vertex_count.checked_add(1).ok_or_else(|| {
            WgMeshError::LimitExceeded(ErrorDetail::new("vertex count overflow".to_owned()))
        })?;
        let mut temps = Temps::new();
        let result = (|| -> Result<(wgpu::Buffer, wgpu::Buffer)> {
            let offsets = temps.acquire(pool, u64::from(offsets_len) * 4)?;
            let indices = temps.upload(pool, &[0u32])?;
            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-vert2face-empty"),
            });
            clear_buffer(
                ctx,
                pool,
                cache,
                &mut encoder,
                &offsets,
                offsets_len,
                &mut temps,
                &mut passes,
            )?;
            submit_encoder(device, queue, encoder)?;
            Ok((offsets, indices))
        })();
        return match result {
            Ok((offsets, indices)) => {
                temps.release_except(pool, &[&offsets, &indices]);
                Ok(GpuVert2Face {
                    csr: GpuCsr {
                        offsets,
                        indices,
                        row_capacity: vertex_count,
                        index_capacity: 0,
                    },
                    passes,
                })
            }
            Err(err) => {
                temps.release(pool);
                Err(err)
            }
        };
    }

    let mut temps = Temps::new();
    let device = ctx.device()?;
    let queue = ctx.queue()?;

    let slot_vertices = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let slot_faces = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let counts_buf = temps.acquire(pool, u64::from(vertex_count) * 4 + 4)?;
    let offsets = temps.acquire(pool, (u64::from(vertex_count) + 1) * 4)?;
    let indices = temps.acquire(pool, u64::from(max_slots) * 4)?;

    let scan_scratch = ScanScratch::new(pool, vertex_count + 1)?;
    temps.track_scan(&scan_scratch);
    let scan_params = temps.uniform(pool, &ScanParams::new(vertex_count + 1, false))?;
    let mut radix_scratch = RadixScratch::new(pool, max_slots)?;
    temps.track_radix(&radix_scratch);
    let run = (|| -> Result<()> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-vert2face"),
        });
        let sorted_keys = radix_scratch.keys_a.clone();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgmesh-mesh-vert2face-pass"),
                timestamp_writes: None,
            });
            let blocks = validate_blocks(ctx, max_slots, "vert slots")?;
            let params = temps.uniform(
                pool,
                &MeshCsrParams {
                    n: max_slots,
                    a: 0,
                    b: 0,
                    c: 0,
                },
            )?;
            encode_kernel_in_pass(
                ctx,
                cache,
                &mut pass,
                CSR_WGSL,
                "vert_slots",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage(3),
                    BindingSpec::storage(4),
                ],
                &[
                    (0, &params),
                    (2, mesh.faces()),
                    (3, &slot_vertices),
                    (4, &slot_faces),
                ],
                blocks,
            )?;
            passes.record(1);

            clear_buffer_in_pass(
                ctx,
                pool,
                cache,
                &mut pass,
                &counts_buf,
                vertex_count + 1,
                &mut temps,
                &mut passes,
            )?;

            let blocks = validate_blocks(ctx, max_slots, "vert face count")?;
            let params = temps.uniform(
                pool,
                &MeshCsrParams {
                    n: max_slots,
                    a: 0,
                    b: 0,
                    c: 0,
                },
            )?;
            encode_kernel_in_pass(
                ctx,
                cache,
                &mut pass,
                CSR_WGSL,
                "count_vert_face",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(6),
                    BindingSpec::storage(7),
                ],
                &[(0, &params), (6, &slot_vertices), (7, &counts_buf)],
                blocks,
            )?;
            passes.record(1);

            encode_scan_in_pass(
                ctx,
                cache,
                &mut pass,
                &counts_buf,
                &offsets,
                vertex_count + 1,
                &scan_params,
                &scan_scratch,
            )?;
            passes.record(3);

            encode_radix_sort_pairs_in_pass_to(
                ctx,
                cache,
                &mut pass,
                &slot_vertices,
                &slot_faces,
                &sorted_keys,
                &indices,
                &mut radix_scratch,
            )?;
            passes.record(4 * 4);
        }
        submit_encoder(device, queue, encoder)?;
        Ok(())
    })();
    match run {
        Ok(()) => temps.release_except(pool, &[&offsets, &indices]),
        Err(err) => {
            temps.release(pool);
            return Err(err);
        }
    }
    Ok(GpuVert2Face {
        csr: GpuCsr {
            offsets,
            indices,
            row_capacity: vertex_count,
            index_capacity: max_slots,
        },
        passes,
    })
}

/// Stage result for vertex-to-edge CSR.
pub(crate) struct GpuVert2Edge {
    pub(crate) csr: GpuCsr,
    pub(crate) passes: PassStats,
}

/// Build the canonical vertex-to-edge CSR (`vert2edge`) on the GPU.
pub(crate) fn build_vert2edge(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &super::GpuMeshData,
    edges: &GpuEdges,
    counts: &wgpu::Buffer,
) -> Result<GpuVert2Edge> {
    let vertex_count = mesh.vertex_count();
    let max_slots = validate_mesh_shape(ctx, mesh)?;
    let mut passes = PassStats::new();
    if max_slots == 0 {
        let offsets_len = vertex_count.checked_add(1).ok_or_else(|| {
            WgMeshError::LimitExceeded(ErrorDetail::new("vertex count overflow".to_owned()))
        })?;
        let mut temps = Temps::new();
        let result = (|| -> Result<(wgpu::Buffer, wgpu::Buffer)> {
            let offsets = temps.acquire(pool, u64::from(offsets_len) * 4)?;
            let indices = temps.upload(pool, &[0u32])?;
            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-vert2edge-empty"),
            });
            clear_buffer(
                ctx,
                pool,
                cache,
                &mut encoder,
                &offsets,
                offsets_len,
                &mut temps,
                &mut passes,
            )?;
            submit_encoder(device, queue, encoder)?;
            Ok((offsets, indices))
        })();
        return match result {
            Ok((offsets, indices)) => {
                temps.release_except(pool, &[&offsets, &indices]);
                Ok(GpuVert2Edge {
                    csr: GpuCsr {
                        offsets,
                        indices,
                        row_capacity: vertex_count,
                        index_capacity: 0,
                    },
                    passes,
                })
            }
            Err(err) => {
                temps.release(pool);
                Err(err)
            }
        };
    }

    let entry_capacity = max_slots.checked_mul(2).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new(
            "vertex-edge entry count overflow".to_owned(),
        ))
    })?;
    let mut temps = Temps::new();
    let device = ctx.device()?;
    let queue = ctx.queue()?;

    let keys = temps.acquire(pool, u64::from(entry_capacity) * 4)?;
    let values = temps.acquire(pool, u64::from(entry_capacity) * 4)?;
    let counts_buf = temps.acquire(pool, (u64::from(vertex_count) + 1) * 4)?;
    let offsets = temps.acquire(pool, (u64::from(vertex_count) + 1) * 4)?;
    let indices = temps.acquire(pool, u64::from(entry_capacity) * 4)?;

    let scan_scratch = ScanScratch::new(pool, vertex_count + 1)?;
    temps.track_scan(&scan_scratch);
    let scan_params = temps.uniform(pool, &ScanParams::new(vertex_count + 1, false))?;
    let mut radix_scratch = RadixScratch::new(pool, entry_capacity)?;
    temps.track_radix(&radix_scratch);
    let run = (|| -> Result<()> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-vert2edge"),
        });
        let blocks = validate_blocks(ctx, entry_capacity, "vert edge entries")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: entry_capacity,
                a: COUNT_EDGE_COUNT as u32,
                b: 0,
                c: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "vert_edge_entries",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(14),
                BindingSpec::storage_read_only(15),
                BindingSpec::storage(16),
                BindingSpec::storage(17),
            ],
            &[
                (0, &params),
                (14, counts),
                (15, &edges.edge_endpoints),
                (16, &keys),
                (17, &values),
            ],
            blocks,
        )?;
        passes.record(1);

        clear_buffer(
            ctx,
            pool,
            cache,
            &mut encoder,
            &counts_buf,
            vertex_count + 1,
            &mut temps,
            &mut passes,
        )?;

        let blocks = validate_blocks(ctx, max_slots, "vert edge count")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: max_slots,
                a: COUNT_EDGE_COUNT as u32,
                b: 0,
                c: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "vert_edge_counts",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(14),
                BindingSpec::storage_read_only(15),
                BindingSpec::storage(19),
            ],
            &[
                (0, &params),
                (14, counts),
                (15, &edges.edge_endpoints),
                (19, &counts_buf),
            ],
            blocks,
        )?;
        passes.record(1);

        encode_scan_stage(
            ctx,
            pool,
            cache,
            &mut encoder,
            &counts_buf,
            &offsets,
            vertex_count + 1,
            false,
            &scan_scratch,
            &scan_params,
            &mut passes,
        )?;

        encode_radix_sort_pairs(ctx, cache, &mut encoder, &keys, &values, &mut radix_scratch)?;
        passes.record(4 * 4);
        encoder.copy_buffer_to_buffer(
            &radix_scratch.values_a,
            0,
            &indices,
            0,
            u64::from(entry_capacity) * 4,
        );
        submit_encoder(device, queue, encoder)?;
        Ok(())
    })();
    match run {
        Ok(()) => temps.release_except(pool, &[&offsets, &indices]),
        Err(err) => {
            temps.release(pool);
            return Err(err);
        }
    }
    Ok(GpuVert2Edge {
        csr: GpuCsr {
            offsets,
            indices,
            row_capacity: vertex_count,
            index_capacity: entry_capacity,
        },
        passes,
    })
}

/// Build edge-to-face CSR, boundary list and manifold face adjacency.
pub(crate) fn build_edge_adjacency(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &super::GpuMeshData,
    edges: &GpuEdges,
    counts: &wgpu::Buffer,
) -> Result<GpuEdgeAdjacency> {
    let max_slots = validate_mesh_shape(ctx, mesh)?;
    let mut passes = PassStats::new();
    if max_slots == 0 {
        zero_counts_slots(
            ctx,
            counts,
            &[COUNT_BOUNDARY_COUNT, COUNT_MANIFOLD_FACE_ADJ],
        )?;
        let mut temps = Temps::new();
        let result = (|| -> Result<[wgpu::Buffer; 7]> {
            Ok([
                temps.upload(pool, &[0u32])?,
                temps.upload(pool, &[0u32])?,
                temps.upload(pool, &[0u32])?,
                temps.upload(pool, &[0u32])?,
                temps.upload(pool, &[0u32])?,
                temps.upload(pool, &[0u32])?,
                temps.upload(pool, &[0u32])?,
            ])
        })();
        return match result {
            Ok(
                [
                    edge_face_counts,
                    offsets,
                    indices,
                    boundaries,
                    boundary_prefix,
                    manifold_face_adj,
                    manifold_face_prefix,
                ],
            ) => {
                temps.release_except(
                    pool,
                    &[
                        &edge_face_counts,
                        &offsets,
                        &indices,
                        &boundaries,
                        &boundary_prefix,
                        &manifold_face_adj,
                        &manifold_face_prefix,
                    ],
                );
                Ok(GpuEdgeAdjacency {
                    edge_face_counts,
                    edge2face: GpuCsr {
                        offsets,
                        indices,
                        row_capacity: 0,
                        index_capacity: 0,
                    },
                    boundaries,
                    boundary_prefix,
                    manifold_face_adj,
                    manifold_face_prefix,
                    passes,
                })
            }
            Err(err) => {
                temps.release(pool);
                Err(err)
            }
        };
    }

    let mut temps = Temps::new();
    let device = ctx.device()?;
    let queue = ctx.queue()?;

    // Returned in GpuEdgeAdjacency, so it must stay owned rather than be
    // released back to the pool with the temporary scratch buffers.
    let edge_face_counts = temps.acquire(pool, (u64::from(max_slots) + 1) * 4)?;
    let offsets = temps.acquire(pool, (u64::from(max_slots) + 1) * 4)?;
    let edge2face_values_persistent = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let slot_faces = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let boundary_flags = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let boundary_prefix = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let boundaries = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let manifold_flags = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let manifold_face_prefix = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let manifold_face_adj = temps.acquire(pool, u64::from(max_slots) * 8)?;

    let e2f_scan_scratch = ScanScratch::new(pool, max_slots + 1)?;
    temps.track_scan(&e2f_scan_scratch);
    let b_scan_scratch = ScanScratch::new(pool, max_slots)?;
    temps.track_scan(&b_scan_scratch);
    let m_scan_scratch = ScanScratch::new(pool, max_slots)?;
    temps.track_scan(&m_scan_scratch);
    let e2f_scan_params = temps.uniform(pool, &ScanParams::new(max_slots + 1, false))?;
    let b_scan_params = temps.uniform(pool, &ScanParams::new(max_slots, true))?;
    let m_scan_params = temps.uniform(pool, &ScanParams::new(max_slots, true))?;
    let mut radix_scratch = RadixScratch::new(pool, max_slots)?;
    temps.track_radix(&radix_scratch);
    let mut e2f_holder: Option<wgpu::Buffer> = None;

    let run = (|| -> Result<()> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-edge-adjacency"),
        });
        clear_buffer(
            ctx,
            pool,
            cache,
            &mut encoder,
            &edge_face_counts,
            max_slots + 1,
            &mut temps,
            &mut passes,
        )?;

        let blocks = validate_blocks(ctx, max_slots, "edge face histogram")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: max_slots,
                a: 0,
                b: 0,
                c: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "count_edge_faces",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(10),
                BindingSpec::storage(7),
            ],
            &[(0, &params), (10, &edges.face2edge), (7, &edge_face_counts)],
            blocks,
        )?;
        passes.record(1);

        encode_scan_stage(
            ctx,
            pool,
            cache,
            &mut encoder,
            &edge_face_counts,
            &offsets,
            max_slots + 1,
            false,
            &e2f_scan_scratch,
            &e2f_scan_params,
            &mut passes,
        )?;

        // Stable sort slots by edge id with face id payload -> canonical rows.
        let blocks = validate_blocks(ctx, max_slots, "slot face ids")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: max_slots,
                a: 0,
                b: 0,
                c: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "slot_face_ids",
            &[BindingSpec::uniform(0), BindingSpec::storage(5)],
            &[(0, &params), (5, &slot_faces)],
            blocks,
        )?;
        passes.record(1);
        encode_radix_sort_pairs(
            ctx,
            cache,
            &mut encoder,
            &edges.face2edge,
            &slot_faces,
            &mut radix_scratch,
        )?;
        passes.record(4 * 4);
        encoder.copy_buffer_to_buffer(
            &radix_scratch.values_a,
            0,
            &edge2face_values_persistent,
            0,
            u64::from(max_slots) * 4,
        );
        e2f_holder = Some(edge2face_values_persistent.clone());

        // Boundary flags at target count 1.
        let blocks = validate_blocks(ctx, max_slots, "boundary flags")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: max_slots,
                a: 1,
                b: 0,
                c: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "edge_target_flags",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(8),
                BindingSpec::storage(9),
            ],
            &[(0, &params), (8, &edge_face_counts), (9, &boundary_flags)],
            blocks,
        )?;
        passes.record(1);

        encode_scan_stage(
            ctx,
            pool,
            cache,
            &mut encoder,
            &boundary_flags,
            &boundary_prefix,
            max_slots,
            true,
            &b_scan_scratch,
            &b_scan_params,
            &mut passes,
        )?;
        copy_u32(
            &mut encoder,
            &boundary_prefix,
            max_slots - 1,
            counts,
            COUNT_BOUNDARY_COUNT,
        );

        let blocks = validate_blocks(ctx, max_slots, "scatter boundaries")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: max_slots,
                a: 0,
                b: 0,
                c: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "scatter_flagged_edges",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage(9),
                BindingSpec::storage_read_only(27),
                BindingSpec::storage(1),
            ],
            &[
                (0, &params),
                (9, &boundary_flags),
                (27, &boundary_prefix),
                (1, &boundaries),
            ],
            blocks,
        )?;
        passes.record(1);

        // Manifold face flags at target count 2.
        let blocks = validate_blocks(ctx, max_slots, "manifold edge flags")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: max_slots,
                a: 2,
                b: 0,
                c: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "edge_target_flags",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(8),
                BindingSpec::storage(9),
            ],
            &[(0, &params), (8, &edge_face_counts), (9, &manifold_flags)],
            blocks,
        )?;
        passes.record(1);

        encode_scan_stage(
            ctx,
            pool,
            cache,
            &mut encoder,
            &manifold_flags,
            &manifold_face_prefix,
            max_slots,
            true,
            &m_scan_scratch,
            &m_scan_params,
            &mut passes,
        )?;
        copy_u32(
            &mut encoder,
            &manifold_face_prefix,
            max_slots - 1,
            counts,
            COUNT_MANIFOLD_FACE_ADJ,
        );

        let blocks = validate_blocks(ctx, max_slots, "manifold face pairs")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: max_slots,
                a: 0,
                b: 0,
                c: 0,
            },
        )?;
        let values_buf = e2f_holder.as_ref().ok_or_else(|| {
            WgMeshError::InternalError(ErrorDetail::new("edge2face values missing".to_owned()))
        })?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "manifold_face_pairs",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(8),
                BindingSpec::storage_read_only(27),
                BindingSpec::storage_read_only(11),
                BindingSpec::storage_read_only(12),
                BindingSpec::storage(13),
            ],
            &[
                (0, &params),
                (8, &edge_face_counts),
                (27, &manifold_face_prefix),
                (11, &offsets),
                (12, values_buf),
                (13, &manifold_face_adj),
            ],
            blocks,
        )?;
        passes.record(1);

        submit_encoder(device, queue, encoder)?;
        Ok(())
    })();
    match run {
        Ok(()) => temps.release_except(
            pool,
            &[
                &edge_face_counts,
                &offsets,
                &edge2face_values_persistent,
                &boundary_prefix,
                &boundaries,
                &manifold_face_adj,
                &manifold_face_prefix,
            ],
        ),
        Err(err) => {
            temps.release(pool);
            return Err(err);
        }
    }
    Ok(GpuEdgeAdjacency {
        edge_face_counts,
        edge2face: GpuCsr {
            offsets,
            indices: edge2face_values_persistent,
            row_capacity: max_slots,
            index_capacity: max_slots,
        },
        boundaries,
        boundary_prefix,
        manifold_face_adj,
        manifold_face_prefix,
        passes,
    })
}

/// Build vertex-to-boundary CSR, vertex boundary/manifold flags and manifold
/// boundary adjacency.
#[allow(clippy::too_many_arguments)] // pipeline stage helper threads dispatch state and pooled buffers
pub(crate) fn build_vertex_adjacency(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &super::GpuMeshData,
    edges: &GpuEdges,
    edge_adjacency: &GpuEdgeAdjacency,
    vert2edge: &GpuCsr,
    counts: &wgpu::Buffer,
) -> Result<GpuVertexAdjacency> {
    let vertex_count = mesh.vertex_count();
    let max_slots = validate_mesh_shape(ctx, mesh)?;
    let mut passes = PassStats::new();
    if max_slots == 0 {
        zero_counts_slots(ctx, counts, &[COUNT_MANIFOLD_BOUND_ADJ])?;
        let offsets_len = vertex_count.checked_add(1).ok_or_else(|| {
            WgMeshError::LimitExceeded(ErrorDetail::new("vertex count overflow".to_owned()))
        })?;
        let mut temps = Temps::new();
        let result = (|| -> Result<(
            wgpu::Buffer,
            wgpu::Buffer,
            wgpu::Buffer,
            wgpu::Buffer,
            wgpu::Buffer,
            wgpu::Buffer,
        )> {
            let offsets = temps.acquire(pool, u64::from(offsets_len) * 4)?;
            let indices = temps.upload(pool, &[0u32])?;
            let vert_is_boundary = if vertex_count == 0 {
                temps.upload(pool, &[0u32])?
            } else {
                temps.acquire(pool, u64::from(vertex_count) * 4)?
            };
            let vert_is_manifold = if vertex_count == 0 {
                temps.upload(pool, &[0u32])?
            } else {
                temps.acquire(pool, u64::from(vertex_count) * 4)?
            };
            let manifold_bound_adj = temps.upload(pool, &[0u32])?;
            let manifold_bound_prefix = temps.upload(pool, &[0u32])?;
            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-vertex-adjacency-empty"),
            });
            clear_buffer(
                ctx,
                pool,
                cache,
                &mut encoder,
                &offsets,
                offsets_len,
                &mut temps,
                &mut passes,
            )?;
            if vertex_count > 0 {
                clear_buffer(
                    ctx,
                    pool,
                    cache,
                    &mut encoder,
                    &vert_is_boundary,
                    vertex_count,
                    &mut temps,
                    &mut passes,
                )?;
                // vert_is_manifold is computed from empty vert2edge rows below.
                let blocks = validate_blocks(ctx, vertex_count, "vert manifold")?;
                let params = temps.uniform(
                    pool,
                    &MeshCsrParams {
                        n: vertex_count,
                        a: 0,
                        b: 0,
                        c: 0,
                    },
                )?;
                encode_kernel(
                    ctx,
                    cache,
                    &mut encoder,
                    CSR_WGSL,
                    "vert_is_manifold",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(20),
                        BindingSpec::storage_read_only(21),
                        BindingSpec::storage_read_only(8),
                        BindingSpec::storage(22),
                    ],
                    &[
                        (0, &params),
                        (20, &vert2edge.offsets),
                        (21, &vert2edge.indices),
                        (8, &edge_adjacency.edge_face_counts),
                        (22, &vert_is_manifold),
                    ],
                    blocks,
                )?;
                passes.record(1);
            }
            submit_encoder(device, queue, encoder)?;
            Ok((
                offsets,
                indices,
                vert_is_boundary,
                vert_is_manifold,
                manifold_bound_adj,
                manifold_bound_prefix,
            ))
        })();
        return match result {
            Ok((
                offsets,
                indices,
                vert_is_boundary,
                vert_is_manifold,
                manifold_bound_adj,
                manifold_bound_prefix,
            )) => {
                temps.release_except(
                    pool,
                    &[
                        &offsets,
                        &indices,
                        &vert_is_boundary,
                        &vert_is_manifold,
                        &manifold_bound_adj,
                        &manifold_bound_prefix,
                    ],
                );
                Ok(GpuVertexAdjacency {
                    vert2bound: GpuCsr {
                        offsets,
                        indices,
                        row_capacity: vertex_count,
                        index_capacity: 0,
                    },
                    vert_is_boundary,
                    vert_is_manifold,
                    manifold_bound_adj,
                    manifold_bound_prefix,
                    passes,
                })
            }
            Err(err) => {
                temps.release(pool);
                Err(err)
            }
        };
    }

    let entry_capacity = max_slots.checked_mul(2).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new(
            "vertex-boundary entry count overflow".to_owned(),
        ))
    })?;
    let mut temps = Temps::new();
    let device = ctx.device()?;
    let queue = ctx.queue()?;

    let keys = temps.acquire(pool, u64::from(entry_capacity) * 4)?;
    let values = temps.acquire(pool, u64::from(entry_capacity) * 4)?;
    let counts_buf = temps.acquire(pool, (u64::from(vertex_count) + 1) * 4)?;
    let offsets = temps.acquire(pool, (u64::from(vertex_count) + 1) * 4)?;
    let indices = temps.acquire(pool, u64::from(entry_capacity) * 4)?;
    let vert_is_boundary = temps.acquire(pool, u64::from(vertex_count) * 4)?;
    let vert_is_manifold = temps.acquire(pool, u64::from(vertex_count) * 4)?;
    let manifold_bound_flags = temps.acquire(pool, u64::from(vertex_count) * 4)?;
    let manifold_bound_prefix = temps.acquire(pool, u64::from(vertex_count.max(1)) * 4)?;
    let manifold_bound_adj = temps.acquire(pool, u64::from(vertex_count.max(1)) * 8)?;

    let scan_scratch = ScanScratch::new(pool, vertex_count + 1)?;
    temps.track_scan(&scan_scratch);
    let scan_params = temps.uniform(pool, &ScanParams::new(vertex_count + 1, false))?;
    let m_scan_scratch = ScanScratch::new(pool, vertex_count)?;
    temps.track_scan(&m_scan_scratch);
    let m_scan_params = temps.uniform(pool, &ScanParams::new(vertex_count, true))?;
    let mut radix_scratch = RadixScratch::new(pool, entry_capacity)?;
    temps.track_radix(&radix_scratch);
    let mut indices_ready = false;

    let run = (|| -> Result<()> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-vertex-adjacency"),
        });
        let blocks = validate_blocks(ctx, entry_capacity, "vert bound entries")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: entry_capacity,
                a: COUNT_BOUNDARY_COUNT as u32,
                b: 0,
                c: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "vert_bound_entries",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(14),
                BindingSpec::storage_read_only(18),
                BindingSpec::storage_read_only(15),
                BindingSpec::storage(16),
                BindingSpec::storage(17),
            ],
            &[
                (0, &params),
                (14, counts),
                (18, &edge_adjacency.boundaries),
                (15, &edges.edge_endpoints),
                (16, &keys),
                (17, &values),
            ],
            blocks,
        )?;
        passes.record(1);

        clear_buffer(
            ctx,
            pool,
            cache,
            &mut encoder,
            &counts_buf,
            vertex_count + 1,
            &mut temps,
            &mut passes,
        )?;
        let blocks = validate_blocks(ctx, max_slots, "vert bound count")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: max_slots,
                a: COUNT_BOUNDARY_COUNT as u32,
                b: 0,
                c: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "vert_bound_counts",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(14),
                BindingSpec::storage_read_only(18),
                BindingSpec::storage_read_only(15),
                BindingSpec::storage(19),
            ],
            &[
                (0, &params),
                (14, counts),
                (18, &edge_adjacency.boundaries),
                (15, &edges.edge_endpoints),
                (19, &counts_buf),
            ],
            blocks,
        )?;
        passes.record(1);

        encode_scan_stage(
            ctx,
            pool,
            cache,
            &mut encoder,
            &counts_buf,
            &offsets,
            vertex_count + 1,
            false,
            &scan_scratch,
            &scan_params,
            &mut passes,
        )?;

        encode_radix_sort_pairs(ctx, cache, &mut encoder, &keys, &values, &mut radix_scratch)?;
        passes.record(4 * 4);
        encoder.copy_buffer_to_buffer(
            &radix_scratch.values_a,
            0,
            &indices,
            0,
            u64::from(entry_capacity) * 4,
        );
        indices_ready = true;

        // vert_is_manifold over the vertex-to-edge CSR.
        let blocks = validate_blocks(ctx, vertex_count, "vert manifold")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: vertex_count,
                a: 0,
                b: 0,
                c: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "vert_is_manifold",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(20),
                BindingSpec::storage_read_only(21),
                BindingSpec::storage_read_only(8),
                BindingSpec::storage(22),
            ],
            &[
                (0, &params),
                (20, &vert2edge.offsets),
                (21, &vert2edge.indices),
                (8, &edge_adjacency.edge_face_counts),
                (22, &vert_is_manifold),
            ],
            blocks,
        )?;
        passes.record(1);

        // vert_is_boundary from vert2bound offsets.
        let blocks = validate_blocks(ctx, vertex_count, "vert boundary")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: vertex_count,
                a: 0,
                b: 0,
                c: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "vert_is_boundary",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(24),
                BindingSpec::storage(22),
            ],
            &[(0, &params), (24, &offsets), (22, &vert_is_boundary)],
            blocks,
        )?;
        passes.record(1);

        // Manifold boundary adjacency flags and scan.
        let blocks = validate_blocks(ctx, vertex_count, "manifold bound flags")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: vertex_count,
                a: 0,
                b: 0,
                c: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "manifold_bound_flags",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(23),
                BindingSpec::storage_read_only(24),
                BindingSpec::storage(26),
            ],
            &[
                (0, &params),
                (23, &vert_is_manifold),
                (24, &offsets),
                (26, &manifold_bound_flags),
            ],
            blocks,
        )?;
        passes.record(1);

        encode_scan_stage(
            ctx,
            pool,
            cache,
            &mut encoder,
            &manifold_bound_flags,
            &manifold_bound_prefix,
            vertex_count,
            true,
            &m_scan_scratch,
            &m_scan_params,
            &mut passes,
        )?;
        copy_u32(
            &mut encoder,
            &manifold_bound_prefix,
            vertex_count - 1,
            counts,
            COUNT_MANIFOLD_BOUND_ADJ,
        );

        let blocks = validate_blocks(ctx, vertex_count, "manifold bound pairs")?;
        let params = temps.uniform(
            pool,
            &MeshCsrParams {
                n: vertex_count,
                a: 0,
                b: 0,
                c: 0,
            },
        )?;
        let _ = indices_ready;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            CSR_WGSL,
            "manifold_bound_pairs",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage(26),
                BindingSpec::storage_read_only(24),
                BindingSpec::storage_read_only(25),
                BindingSpec::storage_read_only(27),
                BindingSpec::storage(13),
            ],
            &[
                (0, &params),
                (26, &manifold_bound_flags),
                (24, &offsets),
                (25, &indices),
                (27, &manifold_bound_prefix),
                (13, &manifold_bound_adj),
            ],
            blocks,
        )?;
        passes.record(1);

        submit_encoder(device, queue, encoder)?;
        Ok(())
    })();
    match run {
        Ok(()) => temps.release_except(
            pool,
            &[
                &offsets,
                &indices,
                &vert_is_boundary,
                &vert_is_manifold,
                &manifold_bound_adj,
                &manifold_bound_prefix,
            ],
        ),
        Err(err) => {
            temps.release(pool);
            return Err(err);
        }
    }
    Ok(GpuVertexAdjacency {
        vert2bound: GpuCsr {
            offsets,
            indices,
            row_capacity: vertex_count,
            index_capacity: entry_capacity,
        },
        vert_is_boundary,
        vert_is_manifold,
        manifold_bound_adj,
        manifold_bound_prefix,
        passes,
    })
}

/// Build compressed component ids for `max_nodes` nodes with a device-side real
/// node count in `counts[real_count_slot]`. `pairs` is a flat `[u,v]` pair
/// array with at most `pair_max` pairs; its actual count lives in
/// `counts[pair_count_slot]`. The resulting component count is written to
/// `counts[count_slot]`.
#[allow(clippy::too_many_arguments)] // pipeline stage helper threads dispatch state and pooled buffers
pub(crate) fn build_components(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    max_nodes: u32,
    pairs: &wgpu::Buffer,
    pair_max: u32,
    pair_count_slot: usize,
    real_count_slot: usize,
    count_slot: usize,
    counts: &wgpu::Buffer,
) -> Result<(GpuComponentIds, PassStats)> {
    let mut passes = PassStats::new();
    if max_nodes == 0 {
        zero_counts_slots(ctx, counts, &[count_slot])?;
        let ids = zero_u32_buffer(pool)?;
        return Ok((GpuComponentIds { ids, capacity: 0 }, passes));
    }
    let mut temps = Temps::new();
    let device = ctx.device()?;
    let queue = ctx.queue()?;

    let flat_a = temps.acquire(pool, u64::from(max_nodes) * 4)?;
    let flat_b = temps.acquire(pool, u64::from(max_nodes) * 4)?;
    let work = temps.acquire(pool, u64::from(max_nodes) * 4)?;
    let root_flags = temps.acquire(pool, u64::from(max_nodes) * 4)?;
    let root_prefix = temps.acquire(pool, u64::from(max_nodes) * 4)?;
    let ids = temps.acquire(pool, u64::from(max_nodes) * 4)?;

    let root_scratch = ScanScratch::new(pool, max_nodes)?;
    temps.track_scan(&root_scratch);
    let root_scan_params = temps.uniform(pool, &ScanParams::new(max_nodes, true))?;

    let rounds = if max_nodes <= 1 {
        0u32
    } else {
        (u32::BITS - (max_nodes - 1).leading_zeros()) + 2
    };

    let run = (|| -> Result<()> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-components"),
        });
        // Identity initialize flat_a.
        let blocks = validate_blocks(ctx, max_nodes, "component init")?;
        let params = temps.uniform(
            pool,
            &ComponentParams {
                n: max_nodes,
                pair_max,
                pair_count_slot: pair_count_slot as u32,
                real_count_slot: real_count_slot as u32,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            COMPONENTS_WGSL,
            "init_identity",
            &[BindingSpec::uniform(0), BindingSpec::storage(5)],
            &[(0, &params), (5, &flat_a)],
            blocks,
        )?;
        passes.record(1);

        let mut current_is_a = true;
        for _round in 0..rounds {
            let (current, next) = if current_is_a {
                (&flat_a, &flat_b)
            } else {
                (&flat_b, &flat_a)
            };
            encoder.copy_buffer_to_buffer(current, 0, &work, 0, u64::from(max_nodes) * 4);
            let params = temps.uniform(
                pool,
                &ComponentParams {
                    n: max_nodes,
                    pair_max,
                    pair_count_slot: pair_count_slot as u32,
                    real_count_slot: real_count_slot as u32,
                },
            )?;
            if pair_max > 0 {
                let blocks = validate_blocks(ctx, pair_max, "component hook")?;
                encode_kernel(
                    ctx,
                    cache,
                    &mut encoder,
                    COMPONENTS_WGSL,
                    "hook_roots",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(1),
                        BindingSpec::storage_read_only(2),
                        BindingSpec::storage_read_only(3),
                        BindingSpec::storage(4),
                    ],
                    &[
                        (0, &params),
                        (1, counts),
                        (2, pairs),
                        (3, current),
                        (4, &work),
                    ],
                    blocks,
                )?;
                passes.record(1);
            }
            let blocks = validate_blocks(ctx, max_nodes, "component compress")?;
            encode_kernel(
                ctx,
                cache,
                &mut encoder,
                COMPONENTS_WGSL,
                "compress_roots",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(4),
                    BindingSpec::storage(5),
                ],
                &[(0, &params), (4, &work), (5, next)],
                blocks,
            )?;
            passes.record(1);
            current_is_a = !current_is_a;
        }

        let roots = if current_is_a { &flat_a } else { &flat_b };
        let blocks = validate_blocks(ctx, max_nodes, "root flags")?;
        let params = temps.uniform(
            pool,
            &ComponentParams {
                n: max_nodes,
                pair_max,
                pair_count_slot: pair_count_slot as u32,
                real_count_slot: real_count_slot as u32,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            COMPONENTS_WGSL,
            "root_flags",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage_read_only(3),
                BindingSpec::storage(7),
            ],
            &[(0, &params), (1, counts), (3, roots), (7, &root_flags)],
            blocks,
        )?;
        passes.record(1);

        encode_scan_stage(
            ctx,
            pool,
            cache,
            &mut encoder,
            &root_flags,
            &root_prefix,
            max_nodes,
            true,
            &root_scratch,
            &root_scan_params,
            &mut passes,
        )?;
        copy_u32(
            &mut encoder,
            &root_prefix,
            max_nodes - 1,
            counts,
            count_slot,
        );

        let blocks = validate_blocks(ctx, max_nodes, "component ids")?;
        let params = temps.uniform(
            pool,
            &ComponentParams {
                n: max_nodes,
                pair_max,
                pair_count_slot: pair_count_slot as u32,
                real_count_slot: real_count_slot as u32,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            COMPONENTS_WGSL,
            "component_ids",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage_read_only(3),
                BindingSpec::storage_read_only(6),
                BindingSpec::storage(7),
            ],
            &[
                (0, &params),
                (1, counts),
                (3, roots),
                (6, &root_prefix),
                (7, &ids),
            ],
            blocks,
        )?;
        passes.record(1);
        submit_encoder(device, queue, encoder)?;
        Ok(())
    })();
    match run {
        Ok(()) => temps.release_except(pool, &[&ids]),
        Err(err) => {
            temps.release(pool);
            return Err(err);
        }
    }
    Ok((
        GpuComponentIds {
            ids,
            capacity: max_nodes,
        },
        passes,
    ))
}

/// Build deterministic boundary loops from boundary components and adjacency.
#[allow(clippy::too_many_arguments)] // pipeline stage helper threads dispatch state and pooled buffers
pub(crate) fn build_boundary_loops(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &super::GpuMeshData,
    edges: &GpuEdges,
    edge_adjacency: &GpuEdgeAdjacency,
    vertex_adjacency: &GpuVertexAdjacency,
    boundary_components: &GpuComponentIds,
    counts: &wgpu::Buffer,
) -> Result<GpuBoundaryLoops> {
    let max_slots = validate_mesh_shape(ctx, mesh)?;
    let mut passes = PassStats::new();
    if max_slots == 0 {
        zero_counts_slots(
            ctx,
            counts,
            &[COUNT_BOUNDARY_LOOPS, COUNT_BOUNDARY_LOOP_EDGES],
        )?;
        let mut temps = Temps::new();
        let result = (|| -> Result<(wgpu::Buffer, wgpu::Buffer)> {
            Ok((temps.upload(pool, &[0u32])?, temps.upload(pool, &[0u32])?))
        })();
        return match result {
            Ok((offsets, edges)) => {
                temps.release_except(pool, &[&offsets, &edges]);
                Ok(GpuBoundaryLoops {
                    offsets,
                    edges,
                    offsets_capacity: 1,
                    edges_capacity: 0,
                    passes,
                })
            }
            Err(err) => {
                temps.release(pool);
                Err(err)
            }
        };
    }

    let mut temps = Temps::new();
    let device = ctx.device()?;
    let queue = ctx.queue()?;

    let is_loop = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let component_sizes = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let loop_flags = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let loop_contrib = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let loop_prefix = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let size_prefix = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let loop_offsets = temps.acquire(pool, u64::from(max_slots + 1) * 4)?;
    let sort_keys = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let sort_values = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let loop_mask = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let loop_mask_prefix = temps.acquire(pool, u64::from(max_slots) * 4)?;
    let loop_edges = temps.acquire(pool, u64::from(max_slots) * 4)?;

    let flags_scratch = ScanScratch::new(pool, max_slots)?;
    temps.track_scan(&flags_scratch);
    let size_scratch = ScanScratch::new(pool, max_slots)?;
    temps.track_scan(&size_scratch);
    let mask_scratch = ScanScratch::new(pool, max_slots)?;
    temps.track_scan(&mask_scratch);
    let flags_params = temps.uniform(pool, &ScanParams::new(max_slots, true))?;
    let size_params = temps.uniform(pool, &ScanParams::new(max_slots, true))?;
    let mask_params = temps.uniform(pool, &ScanParams::new(max_slots, false))?;
    let mut radix_scratch = RadixScratch::new(pool, max_slots)?;
    temps.track_radix(&radix_scratch);

    let run = (|| -> Result<()> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-boundary-loops"),
        });
        let blocks = validate_blocks(ctx, max_slots, "loop init")?;
        let params = temps.uniform(
            pool,
            &BoundaryLoopParams {
                n: max_slots,
                max_components: max_slots,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            BOUNDARY_LOOPS_WGSL,
            "init_loop_state",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage(3),
                BindingSpec::storage(4),
            ],
            &[
                (0, &params),
                (1, counts),
                (3, &is_loop),
                (4, &component_sizes),
            ],
            blocks,
        )?;
        passes.record(1);

        let blocks = validate_blocks(ctx, max_slots, "loop check")?;
        let params = temps.uniform(
            pool,
            &BoundaryLoopParams {
                n: max_slots,
                max_components: max_slots,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            BOUNDARY_LOOPS_WGSL,
            "check_boundary_loops",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage_read_only(2),
                BindingSpec::storage(3),
                BindingSpec::storage_read_only(5),
                BindingSpec::storage_read_only(6),
                BindingSpec::storage_read_only(7),
                BindingSpec::storage_read_only(8),
            ],
            &[
                (0, &params),
                (1, counts),
                (2, &boundary_components.ids),
                (3, &is_loop),
                (5, &edge_adjacency.boundaries),
                (6, &edges.edge_endpoints),
                (7, &vertex_adjacency.vert2bound.offsets),
                (8, &vertex_adjacency.vert2bound.indices),
            ],
            blocks,
        )?;
        passes.record(1);

        let blocks = validate_blocks(ctx, max_slots, "loop sizes")?;
        let params = temps.uniform(
            pool,
            &BoundaryLoopParams {
                n: max_slots,
                max_components: max_slots,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            BOUNDARY_LOOPS_WGSL,
            "count_boundary_component_sizes",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage_read_only(2),
                BindingSpec::storage(4),
            ],
            &[
                (0, &params),
                (1, counts),
                (2, &boundary_components.ids),
                (4, &component_sizes),
            ],
            blocks,
        )?;
        passes.record(1);

        let blocks = validate_blocks(ctx, max_slots, "loop component flags")?;
        let params = temps.uniform(
            pool,
            &BoundaryLoopParams {
                n: max_slots,
                max_components: max_slots,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            BOUNDARY_LOOPS_WGSL,
            "loop_component_flags",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage(3),
                BindingSpec::storage(4),
                BindingSpec::storage(9),
                BindingSpec::storage(10),
            ],
            &[
                (0, &params),
                (1, counts),
                (3, &is_loop),
                (4, &component_sizes),
                (9, &loop_flags),
                (10, &loop_contrib),
            ],
            blocks,
        )?;
        passes.record(1);

        encode_scan_stage(
            ctx,
            pool,
            cache,
            &mut encoder,
            &loop_flags,
            &loop_prefix,
            max_slots,
            true,
            &flags_scratch,
            &flags_params,
            &mut passes,
        )?;
        copy_u32(
            &mut encoder,
            &loop_prefix,
            max_slots - 1,
            counts,
            COUNT_BOUNDARY_LOOPS,
        );

        encode_scan_stage(
            ctx,
            pool,
            cache,
            &mut encoder,
            &loop_contrib,
            &size_prefix,
            max_slots,
            true,
            &size_scratch,
            &size_params,
            &mut passes,
        )?;
        copy_u32(
            &mut encoder,
            &size_prefix,
            max_slots - 1,
            counts,
            COUNT_BOUNDARY_LOOP_EDGES,
        );

        let blocks = validate_blocks(ctx, max_slots, "loop offsets")?;
        let params = temps.uniform(
            pool,
            &BoundaryLoopParams {
                n: max_slots,
                max_components: max_slots,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            BOUNDARY_LOOPS_WGSL,
            "write_loop_offsets",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage(9),
                BindingSpec::storage(10),
                BindingSpec::storage_read_only(11),
                BindingSpec::storage_read_only(12),
                BindingSpec::storage(13),
            ],
            &[
                (0, &params),
                (1, counts),
                (9, &loop_flags),
                (10, &loop_contrib),
                (11, &loop_prefix),
                (12, &size_prefix),
                (13, &loop_offsets),
            ],
            blocks,
        )?;
        passes.record(1);

        let params = temps.uniform(
            pool,
            &BoundaryLoopParams {
                n: 1,
                max_components: max_slots,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            BOUNDARY_LOOPS_WGSL,
            "write_loop_sentinel",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage(13),
            ],
            &[(0, &params), (1, counts), (13, &loop_offsets)],
            1,
        )?;
        passes.record(1);

        let blocks = validate_blocks(ctx, max_slots, "loop sort entries")?;
        let params = temps.uniform(
            pool,
            &BoundaryLoopParams {
                n: max_slots,
                max_components: max_slots,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            BOUNDARY_LOOPS_WGSL,
            "loop_sort_entries",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage_read_only(2),
                BindingSpec::storage_read_only(5),
                BindingSpec::storage(14),
                BindingSpec::storage(15),
            ],
            &[
                (0, &params),
                (1, counts),
                (2, &boundary_components.ids),
                (5, &edge_adjacency.boundaries),
                (14, &sort_keys),
                (15, &sort_values),
            ],
            blocks,
        )?;
        passes.record(1);

        encode_radix_sort_pairs(
            ctx,
            cache,
            &mut encoder,
            &sort_keys,
            &sort_values,
            &mut radix_scratch,
        )?;
        passes.record(4 * 4);

        let blocks = validate_blocks(ctx, max_slots, "loop sort mask")?;
        let params = temps.uniform(
            pool,
            &BoundaryLoopParams {
                n: max_slots,
                max_components: max_slots,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            BOUNDARY_LOOPS_WGSL,
            "loop_sort_mask",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage(3),
                BindingSpec::storage_read_only(16),
                BindingSpec::storage(18),
            ],
            &[
                (0, &params),
                (1, counts),
                (3, &is_loop),
                (16, &radix_scratch.keys_a),
                (18, &loop_mask),
            ],
            blocks,
        )?;
        passes.record(1);

        encode_scan_stage(
            ctx,
            pool,
            cache,
            &mut encoder,
            &loop_mask,
            &loop_mask_prefix,
            max_slots,
            false,
            &mask_scratch,
            &mask_params,
            &mut passes,
        )?;

        let blocks = validate_blocks(ctx, max_slots, "scatter loop edges")?;
        let params = temps.uniform(
            pool,
            &BoundaryLoopParams {
                n: max_slots,
                max_components: max_slots,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            BOUNDARY_LOOPS_WGSL,
            "scatter_loop_edges",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(17),
                BindingSpec::storage(18),
                BindingSpec::storage_read_only(19),
                BindingSpec::storage(20),
            ],
            &[
                (0, &params),
                (17, &radix_scratch.values_a),
                (18, &loop_mask),
                (19, &loop_mask_prefix),
                (20, &loop_edges),
            ],
            blocks,
        )?;
        passes.record(1);

        submit_encoder(device, queue, encoder)?;
        Ok(())
    })();
    match run {
        Ok(()) => temps.release_except(pool, &[&loop_offsets, &loop_edges]),
        Err(err) => {
            temps.release(pool);
            return Err(err);
        }
    }
    Ok(GpuBoundaryLoops {
        offsets: loop_offsets,
        edges: loop_edges,
        offsets_capacity: max_slots + 1,
        edges_capacity: max_slots,
        passes,
    })
}

/// Build the complete GPU-resident connectivity pipeline.
pub(crate) fn build_connectivity(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &super::GpuMeshData,
) -> Result<GpuConnectivity> {
    let vertex_count = mesh.vertex_count();
    let face_count = mesh.face_count();
    let max_slots = validate_mesh_shape(ctx, mesh)?;
    validate_blocks(ctx, max_slots, "connectivity")?;
    validate_blocks(ctx, vertex_count, "vertex")?;
    if vertex_count == 0 && face_count == 0 {
        return empty_gpu_connectivity(pool);
    }
    let counts = init_counts_for_mesh(pool, mesh)?;
    let edges = encode_edges(ctx, pool, cache, mesh, &counts)?;
    let vert2face = build_vert2face(ctx, pool, cache, mesh)?;
    let vert2edge = build_vert2edge(ctx, pool, cache, mesh, &edges, &counts)?;
    let edge_adjacency = build_edge_adjacency(ctx, pool, cache, mesh, &edges, &counts)?;
    let vertex_adjacency = build_vertex_adjacency(
        ctx,
        pool,
        cache,
        mesh,
        &edges,
        &edge_adjacency,
        &vert2edge.csr,
        &counts,
    )?;

    let face_pairs_max = max_slots;
    let (face_components, face_comp_passes) = build_components(
        ctx,
        pool,
        cache,
        face_count,
        &edge_adjacency.manifold_face_adj,
        face_pairs_max,
        COUNT_MANIFOLD_FACE_ADJ,
        COUNT_FACE_TOTAL,
        COUNT_FACE_COMPONENTS,
        &counts,
    )?;
    let (boundary_components, boundary_comp_passes) = build_components(
        ctx,
        pool,
        cache,
        max_slots,
        &vertex_adjacency.manifold_bound_adj,
        vertex_count,
        COUNT_MANIFOLD_BOUND_ADJ,
        COUNT_BOUNDARY_COUNT,
        COUNT_BOUNDARY_COMPONENTS,
        &counts,
    )?;
    let boundary_loops = build_boundary_loops(
        ctx,
        pool,
        cache,
        mesh,
        &edges,
        &edge_adjacency,
        &vertex_adjacency,
        &boundary_components,
        &counts,
    )?;

    let mut passes = PassStats::new();
    passes
        .merge(edges.passes)
        .merge(vert2face.passes)
        .merge(vert2edge.passes)
        .merge(edge_adjacency.passes)
        .merge(vertex_adjacency.passes)
        .merge(face_comp_passes)
        .merge(boundary_comp_passes)
        .merge(boundary_loops.passes);

    Ok(GpuConnectivity {
        counts: counts.clone(),
        edges,
        vert2face: vert2face.csr,
        vert2edge: vert2edge.csr,
        edge_face_counts: edge_adjacency.edge_face_counts,
        edge2face: edge_adjacency.edge2face,
        boundaries: edge_adjacency.boundaries,
        boundary_prefix: edge_adjacency.boundary_prefix,
        vert_is_boundary: vertex_adjacency.vert_is_boundary,
        vert_is_manifold: vertex_adjacency.vert_is_manifold,
        vert2bound: vertex_adjacency.vert2bound,
        manifold_face_adj: edge_adjacency.manifold_face_adj,
        manifold_face_prefix: edge_adjacency.manifold_face_prefix,
        manifold_bound_adj: vertex_adjacency.manifold_bound_adj,
        manifold_bound_prefix: vertex_adjacency.manifold_bound_prefix,
        face_components,
        boundary_components,
        boundary_loops,
        vertex_count,
        face_count,
        max_slots,
        passes,
    })
}

fn empty_gpu_connectivity(pool: &mut BufferPool) -> Result<GpuConnectivity> {
    let counts = init_counts(pool)?;
    let offsets_one = zero_u32_buffer(pool)?;
    let zero = zero_u32_buffer(pool)?;
    let empty_csr = || GpuCsr {
        offsets: offsets_one.clone(),
        indices: zero.clone(),
        row_capacity: 0,
        index_capacity: 0,
    };
    let edges = GpuEdges {
        edge_endpoints: zero.clone(),
        face2edge: zero.clone(),
        edge_prefix: zero.clone(),
        max_slots: 0,
        counts: counts.clone(),
        passes: PassStats::new(),
    };
    Ok(GpuConnectivity {
        counts: counts.clone(),
        edges,
        vert2face: empty_csr(),
        vert2edge: empty_csr(),
        edge_face_counts: zero.clone(),
        edge2face: GpuCsr {
            offsets: offsets_one.clone(),
            indices: zero.clone(),
            row_capacity: 0,
            index_capacity: 0,
        },
        boundaries: zero.clone(),
        boundary_prefix: zero.clone(),
        vert_is_boundary: zero.clone(),
        vert_is_manifold: zero.clone(),
        vert2bound: empty_csr(),
        manifold_face_adj: zero.clone(),
        manifold_face_prefix: zero.clone(),
        manifold_bound_adj: zero.clone(),
        manifold_bound_prefix: zero.clone(),
        face_components: GpuComponentIds {
            ids: zero.clone(),
            capacity: 0,
        },
        boundary_components: GpuComponentIds {
            ids: zero.clone(),
            capacity: 0,
        },
        boundary_loops: GpuBoundaryLoops {
            offsets: offsets_one.clone(),
            edges: zero.clone(),
            offsets_capacity: 1,
            edges_capacity: 0,
            passes: PassStats::new(),
        },
        vertex_count: 0,
        face_count: 0,
        max_slots: 0,
        passes: PassStats::new(),
    })
}

/// Return every distinct pooled buffer owned by `gpu` to `pool` once readback is complete.
fn release_gpu_connectivity(pool: &mut BufferPool, gpu: &GpuConnectivity) {
    let buffers = [
        &gpu.counts,
        &gpu.edges.edge_endpoints,
        &gpu.edges.face2edge,
        &gpu.edges.edge_prefix,
        &gpu.edges.counts,
        &gpu.vert2face.offsets,
        &gpu.vert2face.indices,
        &gpu.vert2edge.offsets,
        &gpu.vert2edge.indices,
        &gpu.edge_face_counts,
        &gpu.edge2face.offsets,
        &gpu.edge2face.indices,
        &gpu.boundaries,
        &gpu.boundary_prefix,
        &gpu.vert_is_boundary,
        &gpu.vert_is_manifold,
        &gpu.vert2bound.offsets,
        &gpu.vert2bound.indices,
        &gpu.manifold_face_adj,
        &gpu.manifold_face_prefix,
        &gpu.manifold_bound_adj,
        &gpu.manifold_bound_prefix,
        &gpu.face_components.ids,
        &gpu.boundary_components.ids,
        &gpu.boundary_loops.offsets,
        &gpu.boundary_loops.edges,
    ];
    let mut seen: Vec<wgpu::Buffer> = Vec::new();
    for buffer in buffers {
        if !seen.iter().any(|released| released == buffer) {
            seen.push(buffer.clone());
            pool.release(BufferKind::Storage, buffer.clone());
        }
    }
}

fn empty_cpu_connectivity() -> Result<Connectivity> {
    Connectivity::new(
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Csr::new(vec![0], Vec::new())?,
        Csr::new(vec![0], Vec::new())?,
        Csr::new(vec![0], Vec::new())?,
        Vec::new(),
        Csr::new(vec![0], Vec::new())?,
        Vec::new(),
        Vec::new(),
        ComponentIds::new(0, Vec::new())?,
        ComponentIds::new(0, Vec::new())?,
        BoundaryLoops::new(vec![0], Vec::new())?,
    )
}

fn bools_from_u32(values: &[u32]) -> Vec<bool> {
    values.iter().map(|&value| value != 0).collect()
}

/// Read back a validated CPU `Connectivity` from a GPU connectivity result.
pub(crate) fn read_connectivity(
    pool: &mut BufferPool,
    gpu: &GpuConnectivity,
) -> Result<Connectivity> {
    if gpu.vertex_count == 0 && gpu.face_count == 0 {
        return empty_cpu_connectivity();
    }
    let counts = read_counts(pool, &gpu.counts)?;
    let edge_count = counts.edge_count as usize;
    let boundary_count = counts.boundary_count as usize;
    let vertex_count = gpu.vertex_count as usize;
    let face_count = gpu.face_count as usize;
    let manifold_face_adj_count = counts.manifold_face_adj_count as usize;
    let manifold_bound_adj_count = counts.manifold_bound_adj_count as usize;
    let loop_count = counts.boundary_loop_count as usize;
    let loop_edge_count = counts.boundary_loop_edge_count as usize;

    // Coalesce independent outputs of the same element type into paired transfers.
    let (boundaries, vert_is_boundary_raw) = pool.readback_pair::<u32>(
        &gpu.boundaries,
        boundary_count,
        &gpu.vert_is_boundary,
        vertex_count,
    )?;
    let (vert_is_manifold_raw, face_component_ids) = pool.readback_pair::<u32>(
        &gpu.vert_is_manifold,
        vertex_count,
        &gpu.face_components.ids,
        face_count,
    )?;
    let (boundary_component_ids, loop_offsets) = pool.readback_pair::<u32>(
        &gpu.boundary_components.ids,
        boundary_count,
        &gpu.boundary_loops.offsets,
        loop_count + 1,
    )?;
    let (vert2face_offsets, vert2edge_offsets) = pool.readback_pair::<u32>(
        &gpu.vert2face.offsets,
        vertex_count + 1,
        &gpu.vert2edge.offsets,
        vertex_count + 1,
    )?;
    let (edge2face_offsets, vert2bound_offsets) = pool.readback_pair::<u32>(
        &gpu.edge2face.offsets,
        edge_count + 1,
        &gpu.vert2bound.offsets,
        vertex_count + 1,
    )?;
    let vert2face_total = vert2face_offsets[vertex_count] as usize;
    let vert2edge_total = vert2edge_offsets[vertex_count] as usize;
    let edge2face_total = edge2face_offsets[edge_count] as usize;
    let vert2bound_total = vert2bound_offsets[vertex_count] as usize;

    let (vert2face_indices, vert2edge_indices) = pool.readback_pair::<u32>(
        &gpu.vert2face.indices,
        vert2face_total,
        &gpu.vert2edge.indices,
        vert2edge_total,
    )?;
    let (edge2face_indices, vert2bound_indices) = pool.readback_pair::<u32>(
        &gpu.edge2face.indices,
        edge2face_total,
        &gpu.vert2bound.indices,
        vert2bound_total,
    )?;
    let loop_edges = pool.readback::<u32>(&gpu.boundary_loops.edges, loop_edge_count)?;
    let (edges_flat, manifold_face_adj) = pool.readback_pair::<[u32; 2]>(
        &gpu.edges.edge_endpoints,
        edge_count,
        &gpu.manifold_face_adj,
        manifold_face_adj_count,
    )?;
    let face2edge = pool.readback::<[u32; 3]>(&gpu.edges.face2edge, face_count)?;
    let manifold_bound_adj =
        pool.readback::<[u32; 2]>(&gpu.manifold_bound_adj, manifold_bound_adj_count)?;

    Connectivity::new(
        edges_flat,
        boundaries,
        bools_from_u32(&vert_is_boundary_raw),
        bools_from_u32(&vert_is_manifold_raw),
        Csr::new(vert2face_offsets, vert2face_indices)?,
        Csr::new(vert2edge_offsets, vert2edge_indices)?,
        Csr::new(edge2face_offsets, edge2face_indices)?,
        face2edge,
        Csr::new(vert2bound_offsets, vert2bound_indices)?,
        manifold_face_adj,
        manifold_bound_adj,
        ComponentIds::new(counts.face_component_count, face_component_ids)?,
        ComponentIds::new(counts.boundary_component_count, boundary_component_ids)?,
        BoundaryLoops::new(loop_offsets, loop_edges)?,
    )
}

impl super::GpuExecutor {
    /// Computes connectivity caches on the GPU and reads them back into the CPU reference form.
    ///
    /// # Errors
    ///
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when intermediate buffers or dispatches exceed device limits.
    /// - `InvalidInput` if the downloaded topology fails structural validation.
    /// - Propagates buffer allocation, validation and readback errors.
    pub fn connectivity(&mut self, mesh: &super::GpuMeshData) -> Result<Connectivity> {
        let ctx = self.context.clone();
        let _ = ctx.limits()?;
        if mesh.vertex_count() == 0 && mesh.face_count() == 0 {
            return empty_cpu_connectivity();
        }
        let gpu = build_connectivity(&ctx, &mut self.pool, &mut self.cache, mesh)?;
        let result = read_connectivity(&mut self.pool, &gpu);
        release_gpu_connectivity(&mut self.pool, &gpu);
        drop(gpu);
        let connectivity = result?;
        self.pool.release_memory()?;
        Ok(connectivity)
    }
}

#[cfg(test)]
mod tests;
