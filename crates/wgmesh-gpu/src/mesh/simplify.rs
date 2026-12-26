//! Deterministic GPU QEM mesh simplification.
//!
//! Mirrors the observable semantics of the CPU reference
//! (`wgmesh-cpu::qem::simplify_cumesh_with`) while keeping the mesh
//! GPU-resident across threshold passes. Only per-pass scalar counts are read
//! back to the host to drive the threshold loop; positions and faces never
//! round-trip through the CPU during simplification.
//!
//! Pass sequence (matching the CPU reference exactly):
//! 1. Filter input faces: drop repeated-index / out-of-range triangles. Empty
//!    filtered meshes return an empty mesh; `faces <= target` returns the
//!    original vertices (including unreferenced ones) and filtered faces.
//! 2. For each threshold pass:
//!    - build canonical unique undirected edges sorted by `(min, max)` and the
//!      ascending `vert2face` CSR;
//!    - compute face planes (`n = normalize(cross(b - a, c - a))`,
//!      `d = -n . a`; degenerate/non-finite crosses poison with NaN);
//!    - sum per-vertex quadrics over incident faces in ascending face id order
//!      (10 upper-triangle coefficients, no float atomics);
//!    - mark boundary vertices (endpoints of edges used by exactly one face);
//!    - compute edge costs: midpoint placement with the boundary endpoint kept
//!      when exactly one endpoint is boundary; cost is
//!      `QEM + lambda_edge_length*len^2 + lambda_skinny*mean_skinny*len^2`;
//!      reject normal flips and non-finite costs;
//!    - propagate the lexicographic minimum `(cost_bits, edge_id)` from edges
//!      to vertices and faces (two-word comparison, no `u64`);
//!    - select vertex-disjoint edges whose cost is `<= threshold` and whose
//!      incident faces propagate that exact pair;
//!    - apply collapses (removed `e1` redirects to kept `e0`, boundary endpoint
//!      wins placement);
//!    - compact vertices ascending old id and faces preserving input order,
//!      dropping faces that became degenerate.
//! 3. Threshold loop: start at `options.thresh()`; if fewer than 1% of faces
//!    were removed, multiply the threshold by 10; if no faces were removed,
//!    escalate and track a zero-collapse streak (cap 64, threshold cap `1e30`,
//!    hard pass cap 512), mirroring the CPU safety guards.
//! 4. Final compaction drops vertices unreferenced by the remaining faces.
//!
//! All WGSL kernels use workgroup size 64, at most eight storage bindings per
//! entry point, fixed loop order and no `u64`/`f64`/floating-point atomics.

use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use wgmesh_core::ErrorDetail;
use wgmesh_core::{Result, SimplifyOptions, WgMeshError};

use super::connectivity::{build_edges, build_vert2face, read_counts};
use super::exact_math::exact_math_source;
use super::storage::{GpuMeshData, GpuOpResult, PassStats};
use super::wgsl::{MESH_WORKGROUP_SIZE, concatenate_sources};
use crate::error::{capture_gpu_errors, submit_encoder_labeled};
use crate::primitives::scan::{ScanParams, ScanScratch, encode_scan_in_pass};
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const QEM_WGSL: &str = include_str!("../shaders/mesh_simplify_qem.wgsl");
const SELECT_WGSL: &str = include_str!("../shaders/mesh_simplify_select.wgsl");
const COMPACT_WGSL: &str = include_str!("../shaders/mesh_simplify_compact.wgsl");

/// Exact comparison and collapse-placement helpers shared by the QEM cost and
/// apply-collapse shaders. Comparisons use an unsigned bit key with signed
/// zeros normalized so subnormals and signed zeros match host IEEE `f32`
/// semantics without relying on device float comparison or `min`/`max`.
const SIMPLIFY_COMMON_WGSL: &str = r#"
fn simpl_order_key(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    if ((bits & 0x7fffffffu) == 0u) {
        return 0x80000000u;
    }
    if ((bits & 0x80000000u) != 0u) {
        return bits ^ 0xffffffffu;
    }
    return bits | 0x80000000u;
}

fn simpl_lt(a: f32, b: f32) -> bool {
    if (xm_is_nan(a) || xm_is_nan(b)) {
        return false;
    }
    return simpl_order_key(a) < simpl_order_key(b);
}

fn simpl_le(a: f32, b: f32) -> bool {
    if (xm_is_nan(a) || xm_is_nan(b)) {
        return false;
    }
    return simpl_order_key(a) <= simpl_order_key(b);
}

fn simpl_gt(a: f32, b: f32) -> bool {
    if (xm_is_nan(a) || xm_is_nan(b)) {
        return false;
    }
    return simpl_order_key(a) > simpl_order_key(b);
}

// Matches Rust `value.clamp(0.0, 1.0)` including NaN (`NaN` returns NaN),
// signed zero and subnormal inputs.
fn simpl_clamp01(value: f32) -> f32 {
    if (simpl_lt(value, 0.0)) {
        return 0.0;
    }
    if (simpl_gt(value, 1.0)) {
        return 1.0;
    }
    return value;
}

// Exact unfused collapse placement shared by the QEM cost and apply kernels.
fn simpl_collapse_placement(
    p0: vec3<f32>,
    p1: vec3<f32>,
    b0: bool,
    b1: bool,
    z: u32,
) -> vec3<f32> {
    var w0 = 0.5;
    var w1 = 0.5;
    if (b0 && !b1) {
        w0 = 1.0;
        w1 = 0.0;
    } else if (!b0 && b1) {
        w0 = 0.0;
        w1 = 1.0;
    }
    let x = xm_add(xm_mul(p0.x, w0, z), xm_mul(p1.x, w1, z), z);
    let y = xm_add(xm_mul(p0.y, w0, z), xm_mul(p1.y, w1, z), z);
    let w = xm_add(xm_mul(p0.z, w0, z), xm_mul(p1.z, w1, z), z);
    return vec3<f32>(x, y, w);
}
"#;

fn qem_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE
        .get_or_init(|| concatenate_sources(&[exact_math_source(), SIMPLIFY_COMMON_WGSL, QEM_WGSL]))
}

fn select_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        concatenate_sources(&[exact_math_source(), SIMPLIFY_COMMON_WGSL, SELECT_WGSL])
    })
}

/// Hard upper bound on simplification passes (CPU safety net).
const MAX_PASSES: usize = 512;
/// Threshold cap after zero-collapse escalation (CPU safety net).
const MAX_THRESHOLD: f32 = 1e30;
/// Zero-collapse streak cap before giving up (CPU safety net).
const ZERO_STREAK_LIMIT: usize = 64;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SimplifyParams {
    n: u32,
    vertex_count: u32,
    face_count: u32,
    target_faces: u32,
    lambda_edge_length: f32,
    lambda_skinny: f32,
    threshold: f32,
    exact_zero: u32,
}

fn make_params(
    n: u32,
    vertex_count: u32,
    face_count: u32,
    _edge_count: u32,
    options: &SimplifyOptions,
    threshold: f32,
) -> SimplifyParams {
    // Zero is the sentinel for "no positive-target fallback" (default
    // `usize::MAX` target), matching CPU `target_faces: Option<usize>`.
    let target_faces = match options.target_faces() {
        usize::MAX => 0,
        target => u32::try_from(target).unwrap_or(0),
    };
    SimplifyParams {
        n,
        vertex_count,
        face_count,
        target_faces,
        lambda_edge_length: options.lambda_edge_length(),
        lambda_skinny: options.lambda_skinny(),
        threshold,
        exact_zero: 0,
    }
}

fn blocks_for(n: u32) -> u32 {
    n.div_ceil(MESH_WORKGROUP_SIZE)
}

fn validate_blocks(ctx: &GpuContext, n: u32, what: &str) -> Result<u32> {
    let blocks = blocks_for(n);
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    if blocks > max {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "simplify {what} requires {blocks} workgroups, exceeding max_compute_workgroups_per_dimension {max}"
        ))));
    }
    Ok(blocks)
}

struct PoolKeep {
    items: Vec<(BufferKind, Option<wgpu::Buffer>)>,
}

impl PoolKeep {
    fn new() -> Self {
        Self { items: Vec::new() }
    }

    fn storage(&mut self, pool: &mut BufferPool, bytes: u64) -> Result<(usize, wgpu::Buffer)> {
        let buffer = pool.acquire(BufferKind::Storage, bytes)?;
        let index = self.items.len();
        self.items.push((BufferKind::Storage, Some(buffer.clone())));
        Ok((index, buffer))
    }

    fn uniform<T: Pod>(&mut self, pool: &mut BufferPool, value: &T) -> Result<wgpu::Buffer> {
        let buffer = pool.upload_uniform(value)?;
        self.items.push((BufferKind::Uniform, Some(buffer.clone())));
        Ok(buffer)
    }

    fn track_storage(&mut self, buffer: wgpu::Buffer) -> usize {
        let index = self.items.len();
        self.items.push((BufferKind::Storage, Some(buffer)));
        index
    }

    fn take(&mut self, index: usize) -> Option<wgpu::Buffer> {
        self.items.get_mut(index).and_then(|(_, slot)| slot.take())
    }

    fn release_all(mut self, pool: &mut BufferPool) {
        for (kind, slot) in self.items.drain(..) {
            if let Some(buffer) = slot {
                pool.release(kind, buffer);
            }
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
            label: Some("wgmesh-mesh-simplify"),
            layout,
            entries: &entries,
        })
    })
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn encode_kernel(
    ctx: &GpuContext,
    cache: &mut PipelineCache,
    pass: &mut wgpu::ComputePass<'_>,
    source: &str,
    entry: &str,
    specs: &[BindingSpec],
    entries: &[(u32, &wgpu::Buffer)],
    blocks: u32,
    passes: &mut PassStats,
) -> Result<()> {
    if blocks == 0 {
        return Ok(());
    }
    let device = ctx.device()?;
    let layout = cache.bind_group_layout(specs)?;
    let pipeline = cache.compute_pipeline(source, entry, specs)?;
    let group = create_group(device, &layout, entries)?;
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(blocks, 1, 1);
    passes.record(1);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn encode_scan_stage(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    local: &mut PoolKeep,
    pass: &mut wgpu::ComputePass<'_>,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    n: u32,
    inclusive: bool,
    scratch: &ScanScratch,
    passes: &mut PassStats,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let params = local.uniform(pool, &ScanParams::new(n, inclusive))?;
    encode_scan_in_pass(ctx, cache, pass, input, output, n, &params, scratch)?;
    passes.record(3);
    Ok(())
}

/// Persistent per-operation scratch buffers reused across threshold passes.
struct Work {
    planes: wgpu::Buffer,
    quadrics: wgpu::Buffer,
    boundary: wgpu::Buffer,
    edge_face_counts: wgpu::Buffer,
    edge_skinny: wgpu::Buffer,
    fallback_state: wgpu::Buffer,
    costs: wgpu::Buffer,
    vertex_min_pairs: wgpu::Buffer,
    face_propagated: wgpu::Buffer,
    selected: wgpu::Buffer,
    removed: wgpu::Buffer,
    moved: wgpu::Buffer,
    redirect: wgpu::Buffer,
    updated_positions: wgpu::Buffer,
    vertex_prefix: wgpu::Buffer,
    vertex_new_id: wgpu::Buffer,
    face_prefix: wgpu::Buffer,
    flags: wgpu::Buffer,
    used_flags: wgpu::Buffer,
}

struct PassOutcome {
    vertex_count: u32,
    face_count: u32,
    passes: PassStats,
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn face_filter_encodings(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &GpuMeshData,
    current_positions: &wgpu::Buffer,
    current_faces: &wgpu::Buffer,
    flags: &wgpu::Buffer,
    face_prefix: &wgpu::Buffer,
) -> Result<(u32, PassStats)> {
    let face_count = mesh.face_count();
    let vertex_count = mesh.vertex_count();
    let mut local = PoolKeep::new();
    let scan_scratch = match ScanScratch::new(pool, face_count) {
        Ok(scratch) => scratch,
        Err(err) => {
            local.release_all(pool);
            return Err(err);
        }
    };
    let result = (|| -> Result<(u32, PassStats)> {
        let device = ctx.device()?;
        let queue = ctx.queue()?;
        let mut passes = PassStats::new();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-simplify-filter"),
        });
        if vertex_count > 0 {
            encoder.copy_buffer_to_buffer(
                mesh.positions(),
                0,
                current_positions,
                0,
                u64::from(vertex_count) * 16,
            );
        }
        let options = SimplifyOptions::default();
        let params = make_params(face_count, vertex_count, face_count, 0, &options, 0.0);
        let params_buf = local.uniform(pool, &params)?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgmesh-mesh-simplify-filter-pass"),
            timestamp_writes: None,
        });
        encode_kernel(
            ctx,
            cache,
            &mut pass,
            COMPACT_WGSL,
            "face_valid_flags",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(9),
                BindingSpec::storage(11),
            ],
            &[(0, &params_buf), (9, mesh.faces()), (11, flags)],
            blocks_for(face_count),
            &mut passes,
        )?;
        encode_scan_stage(
            ctx,
            pool,
            cache,
            &mut local,
            &mut pass,
            flags,
            face_prefix,
            face_count,
            true,
            &scan_scratch,
            &mut passes,
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut pass,
            COMPACT_WGSL,
            "scatter_valid_faces",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(9),
                BindingSpec::storage(11),
                BindingSpec::storage(12),
                BindingSpec::storage(10),
            ],
            &[
                (0, &params_buf),
                (9, mesh.faces()),
                (11, flags),
                (12, face_prefix),
                (10, current_faces),
            ],
            blocks_for(face_count),
            &mut passes,
        )?;
        drop(pass);
        submit_encoder_labeled(device, queue, encoder, "simplify face filter")?;
        let valid = pool.readback_at::<u32>(face_prefix, (face_count - 1) as usize, 1)?;
        Ok((valid[0], passes))
    })();
    scan_scratch.release(pool);
    local.release_all(pool);
    result
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn run_simplify_pass(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    options: &SimplifyOptions,
    threshold: f32,
    current_positions: &wgpu::Buffer,
    current_faces: &wgpu::Buffer,
    alt_positions: &wgpu::Buffer,
    alt_faces: &wgpu::Buffer,
    vertex_count: u32,
    face_count: u32,
    work: &Work,
) -> Result<PassOutcome> {
    let mut local = PoolKeep::new();
    let scan_scratch = match ScanScratch::new(pool, vertex_count.max(face_count)) {
        Ok(scratch) => scratch,
        Err(err) => {
            local.release_all(pool);
            return Err(err);
        }
    };
    let result = (|| -> Result<PassOutcome> {
        let mesh = GpuMeshData::from_buffers(
            current_positions.clone(),
            current_faces.clone(),
            vertex_count,
            face_count,
        )?;
        let vert2face = build_vert2face(ctx, pool, cache, &mesh)?;
        local.track_storage(vert2face.csr.offsets.clone());
        local.track_storage(vert2face.csr.indices.clone());
        let edges = build_edges(ctx, pool, cache, &mesh)?;
        local.track_storage(edges.edge_endpoints.clone());
        local.track_storage(edges.face2edge.clone());
        local.track_storage(edges.edge_prefix.clone());
        local.track_storage(edges.counts.clone());
        let mut passes = PassStats::new();
        passes.merge(vert2face.passes).merge(edges.passes);

        let edge_count = read_counts(pool, &edges.counts)?.edge_count;
        let slot_count = face_count.checked_mul(3).ok_or_else(|| {
            WgMeshError::LimitExceeded(ErrorDetail::new("simplify edge slot overflow".to_owned()))
        })?;

        (|| -> Result<PassOutcome> {
            let device = ctx.device()?;
            let queue = ctx.queue()?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-simplify-pass"),
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgmesh-mesh-simplify-compute"),
                timestamp_writes: None,
            });

            // --- edge face occurrence counts (integer atomics only) --------
            if edge_count > 0 {
                let clear_params = make_params(
                    edge_count,
                    vertex_count,
                    face_count,
                    edge_count,
                    options,
                    threshold,
                );
                let clear_buf = local.uniform(pool, &clear_params)?;
                encode_kernel(
                    ctx,
                    cache,
                    &mut pass,
                    qem_source(),
                    "clear_u32",
                    &[BindingSpec::uniform(0), BindingSpec::storage(12)],
                    &[(0, &clear_buf), (12, &work.edge_face_counts)],
                    blocks_for(edge_count),
                    &mut passes,
                )?;
            }
            let count_params = make_params(
                slot_count,
                vertex_count,
                face_count,
                edge_count,
                options,
                threshold,
            );
            let count_buf = local.uniform(pool, &count_params)?;
            if edge_count > 0 {
                encode_kernel(
                    ctx,
                    cache,
                    &mut pass,
                    qem_source(),
                    "count_edge_faces",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(10),
                        BindingSpec::storage(11),
                    ],
                    &[
                        (0, &count_buf),
                        (10, &edges.face2edge),
                        (11, &work.edge_face_counts),
                    ],
                    blocks_for(slot_count),
                    &mut passes,
                )?;
            }

            // --- boundary vertices ----------------------------------------
            let boundary_params = make_params(
                vertex_count,
                vertex_count,
                face_count,
                edge_count,
                options,
                threshold,
            );
            let boundary_buf = local.uniform(pool, &boundary_params)?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                qem_source(),
                "clear_u32",
                &[BindingSpec::uniform(0), BindingSpec::storage(12)],
                &[(0, &boundary_buf), (12, &work.boundary)],
                blocks_for(vertex_count),
                &mut passes,
            )?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                qem_source(),
                "vertex_boundary_flags",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage_read_only(4),
                    BindingSpec::storage_read_only(5),
                    BindingSpec::storage_read_only(7),
                    BindingSpec::storage_read_only(10),
                    BindingSpec::storage_read_only(13),
                    BindingSpec::storage(8),
                ],
                &[
                    (0, &boundary_buf),
                    (2, current_faces),
                    (4, &vert2face.csr.offsets),
                    (5, &vert2face.csr.indices),
                    (7, &edges.edge_endpoints),
                    (10, &edges.face2edge),
                    (13, &work.edge_face_counts),
                    (8, &work.boundary),
                ],
                blocks_for(vertex_count),
                &mut passes,
            )?;

            // --- face planes and vertex quadrics --------------------------
            let plane_params = make_params(
                face_count,
                vertex_count,
                face_count,
                edge_count,
                options,
                threshold,
            );
            let plane_buf = local.uniform(pool, &plane_params)?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                qem_source(),
                "build_face_planes",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage(3),
                ],
                &[
                    (0, &plane_buf),
                    (1, current_positions),
                    (2, current_faces),
                    (3, &work.planes),
                ],
                blocks_for(face_count),
                &mut passes,
            )?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                qem_source(),
                "normalize_face_planes",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage(3),
                ],
                &[
                    (0, &plane_buf),
                    (1, current_positions),
                    (2, current_faces),
                    (3, &work.planes),
                ],
                blocks_for(face_count),
                &mut passes,
            )?;

            let quadric_params = make_params(
                vertex_count,
                vertex_count,
                face_count,
                edge_count,
                options,
                threshold,
            );
            let quadric_buf = local.uniform(pool, &quadric_params)?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                qem_source(),
                "vertex_quadrics",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(4),
                    BindingSpec::storage_read_only(5),
                    BindingSpec::storage(3),
                    BindingSpec::storage(6),
                ],
                &[
                    (0, &quadric_buf),
                    (4, &vert2face.csr.offsets),
                    (5, &vert2face.csr.indices),
                    (3, &work.planes),
                    (6, &work.quadrics),
                ],
                blocks_for(vertex_count),
                &mut passes,
            )?;

            // --- per-edge collapse cost -----------------------------------
            if edge_count > 0 {
                let cost_params = make_params(
                    edge_count,
                    vertex_count,
                    face_count,
                    edge_count,
                    options,
                    threshold,
                );
                let cost_buf = local.uniform(pool, &cost_params)?;
                encode_kernel(
                    ctx,
                    cache,
                    &mut pass,
                    qem_source(),
                    "edge_incident",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(1),
                        BindingSpec::storage_read_only(2),
                        BindingSpec::storage_read_only(4),
                        BindingSpec::storage_read_only(5),
                        BindingSpec::storage_read_only(7),
                        BindingSpec::storage(8),
                        BindingSpec::storage(14),
                    ],
                    &[
                        (0, &cost_buf),
                        (1, current_positions),
                        (2, current_faces),
                        (4, &vert2face.csr.offsets),
                        (5, &vert2face.csr.indices),
                        (7, &edges.edge_endpoints),
                        (8, &work.boundary),
                        (14, &work.edge_skinny),
                    ],
                    blocks_for(edge_count),
                    &mut passes,
                )?;
                encode_kernel(
                    ctx,
                    cache,
                    &mut pass,
                    qem_source(),
                    "edge_cost",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(1),
                        BindingSpec::storage_read_only(7),
                        BindingSpec::storage(8),
                        BindingSpec::storage(6),
                        BindingSpec::storage(9),
                        BindingSpec::storage(14),
                    ],
                    &[
                        (0, &cost_buf),
                        (1, current_positions),
                        (7, &edges.edge_endpoints),
                        (8, &work.boundary),
                        (6, &work.quadrics),
                        (9, &work.costs),
                        (14, &work.edge_skinny),
                    ],
                    blocks_for(edge_count),
                    &mut passes,
                )?;
            }

            // --- vertex/face barrier propagation --------------------------
            let min_params = make_params(
                vertex_count,
                vertex_count,
                face_count,
                edge_count,
                options,
                threshold,
            );
            let min_buf = local.uniform(pool, &min_params)?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                select_source(),
                "vertex_min_pack",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage_read_only(4),
                    BindingSpec::storage_read_only(5),
                    BindingSpec::storage_read_only(6),
                    BindingSpec::storage(7),
                ],
                &[
                    (0, &min_buf),
                    (1, &vert2face.csr.offsets),
                    (2, &vert2face.csr.indices),
                    (4, &edges.face2edge),
                    (5, &edges.edge_endpoints),
                    (6, &work.costs),
                    (7, &work.vertex_min_pairs),
                ],
                blocks_for(vertex_count),
                &mut passes,
            )?;

            let prop_params = make_params(
                face_count,
                vertex_count,
                face_count,
                edge_count,
                options,
                threshold,
            );
            let prop_buf = local.uniform(pool, &prop_params)?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                select_source(),
                "propagate_face_min",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(3),
                    BindingSpec::storage(7),
                    BindingSpec::storage(8),
                    BindingSpec::storage(16),
                ],
                &[
                    (0, &prop_buf),
                    (3, current_faces),
                    (7, &work.vertex_min_pairs),
                    (8, &work.face_propagated),
                    (16, &work.fallback_state),
                ],
                blocks_for(face_count),
                &mut passes,
            )?;

            // --- selection and collapse application -----------------------
            if edge_count > 0 {
                let select_params = make_params(
                    edge_count,
                    vertex_count,
                    face_count,
                    edge_count,
                    options,
                    threshold,
                );
                let select_buf = local.uniform(pool, &select_params)?;
                encode_kernel(
                    ctx,
                    cache,
                    &mut pass,
                    select_source(),
                    "edge_select",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(1),
                        BindingSpec::storage_read_only(2),
                        BindingSpec::storage_read_only(5),
                        BindingSpec::storage_read_only(6),
                        BindingSpec::storage(8),
                        BindingSpec::storage(9),
                        BindingSpec::storage(16),
                        BindingSpec::storage_read_only(17),
                    ],
                    &[
                        (0, &select_buf),
                        (1, &vert2face.csr.offsets),
                        (2, &vert2face.csr.indices),
                        (5, &edges.edge_endpoints),
                        (6, &work.costs),
                        (8, &work.face_propagated),
                        (9, &work.selected),
                        (16, &work.fallback_state),
                        (17, &work.edge_face_counts),
                    ],
                    blocks_for(edge_count),
                    &mut passes,
                )?;
                encode_kernel(
                    ctx,
                    cache,
                    &mut pass,
                    select_source(),
                    "edge_fallback",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage(9),
                        BindingSpec::storage_read_only(17),
                        BindingSpec::storage(16),
                    ],
                    &[
                        (0, &select_buf),
                        (9, &work.selected),
                        (17, &work.edge_face_counts),
                        (16, &work.fallback_state),
                    ],
                    1,
                    &mut passes,
                )?;
            }

            let clear_params = make_params(
                vertex_count,
                vertex_count,
                face_count,
                edge_count,
                options,
                threshold,
            );
            let clear_buf = local.uniform(pool, &clear_params)?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                COMPACT_WGSL,
                "clear_u32",
                &[BindingSpec::uniform(0), BindingSpec::storage(15)],
                &[(0, &clear_buf), (15, &work.removed)],
                blocks_for(vertex_count),
                &mut passes,
            )?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                COMPACT_WGSL,
                "clear_u32",
                &[BindingSpec::uniform(0), BindingSpec::storage(15)],
                &[(0, &clear_buf), (15, &work.moved)],
                blocks_for(vertex_count),
                &mut passes,
            )?;
            if edge_count > 0 {
                let apply_params = make_params(
                    edge_count,
                    vertex_count,
                    face_count,
                    edge_count,
                    options,
                    threshold,
                );
                let apply_buf = local.uniform(pool, &apply_params)?;
                encode_kernel(
                    ctx,
                    cache,
                    &mut pass,
                    select_source(),
                    "apply_collapse",
                    &[
                        BindingSpec::uniform(0),
                        BindingSpec::storage_read_only(5),
                        BindingSpec::storage(9),
                        BindingSpec::storage_read_only(10),
                        BindingSpec::storage_read_only(11),
                        BindingSpec::storage(12),
                        BindingSpec::storage(13),
                        BindingSpec::storage(14),
                        BindingSpec::storage(15),
                    ],
                    &[
                        (0, &apply_buf),
                        (5, &edges.edge_endpoints),
                        (9, &work.selected),
                        (10, current_positions),
                        (11, &work.boundary),
                        (12, &work.updated_positions),
                        (13, &work.removed),
                        (14, &work.moved),
                        (15, &work.redirect),
                    ],
                    blocks_for(edge_count),
                    &mut passes,
                )?;
            }

            // --- vertex compaction ---------------------------------------
            let keep_params = make_params(
                vertex_count,
                vertex_count,
                face_count,
                edge_count,
                options,
                threshold,
            );
            let keep_buf = local.uniform(pool, &keep_params)?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                COMPACT_WGSL,
                "vertex_keep_flags",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(1),
                    BindingSpec::storage(11),
                ],
                &[(0, &keep_buf), (1, &work.removed), (11, &work.flags)],
                blocks_for(vertex_count),
                &mut passes,
            )?;
            encode_scan_stage(
                ctx,
                pool,
                cache,
                &mut local,
                &mut pass,
                &work.flags,
                &work.vertex_prefix,
                vertex_count,
                true,
                &scan_scratch,
                &mut passes,
            )?;

            encode_kernel(
                ctx,
                cache,
                &mut pass,
                COMPACT_WGSL,
                "compute_vertex_new_id",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(1),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage(7),
                    BindingSpec::storage(8),
                ],
                &[
                    (0, &keep_buf),
                    (1, &work.removed),
                    (2, &work.redirect),
                    (7, &work.vertex_prefix),
                    (8, &work.vertex_new_id),
                ],
                blocks_for(vertex_count),
                &mut passes,
            )?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                COMPACT_WGSL,
                "vertex_scatter",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage(1),
                    BindingSpec::storage_read_only(3),
                    BindingSpec::storage_read_only(4),
                    BindingSpec::storage_read_only(5),
                    BindingSpec::storage(7),
                    BindingSpec::storage(6),
                ],
                &[
                    (0, &keep_buf),
                    (1, &work.removed),
                    (3, &work.moved),
                    (4, current_positions),
                    (5, &work.updated_positions),
                    (7, &work.vertex_prefix),
                    (6, alt_positions),
                ],
                blocks_for(vertex_count),
                &mut passes,
            )?;

            // --- face compaction -----------------------------------------
            let face_params = make_params(
                face_count,
                vertex_count,
                face_count,
                edge_count,
                options,
                threshold,
            );
            let face_buf = local.uniform(pool, &face_params)?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                COMPACT_WGSL,
                "face_keep_flags",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(9),
                    BindingSpec::storage(8),
                    BindingSpec::storage(11),
                ],
                &[
                    (0, &face_buf),
                    (9, current_faces),
                    (8, &work.vertex_new_id),
                    (11, &work.flags),
                ],
                blocks_for(face_count),
                &mut passes,
            )?;
            encode_scan_stage(
                ctx,
                pool,
                cache,
                &mut local,
                &mut pass,
                &work.flags,
                &work.face_prefix,
                face_count,
                true,
                &scan_scratch,
                &mut passes,
            )?;
            encode_kernel(
                ctx,
                cache,
                &mut pass,
                COMPACT_WGSL,
                "face_scatter",
                &[
                    BindingSpec::uniform(0),
                    BindingSpec::storage_read_only(9),
                    BindingSpec::storage(8),
                    BindingSpec::storage(12),
                    BindingSpec::storage(10),
                ],
                &[
                    (0, &face_buf),
                    (9, current_faces),
                    (8, &work.vertex_new_id),
                    (12, &work.face_prefix),
                    (10, alt_faces),
                ],
                blocks_for(face_count),
                &mut passes,
            )?;

            drop(pass);
            submit_encoder_labeled(device, queue, encoder, "simplify pass")?;
            let (vertex_counts, face_counts) = pool.readback_pair_at::<u32>(
                &work.vertex_prefix,
                u64::from(vertex_count - 1) * 4,
                1,
                &work.face_prefix,
                u64::from(face_count - 1) * 4,
                1,
            )?;
            Ok(PassOutcome {
                vertex_count: vertex_counts[0],
                face_count: face_counts[0],
                passes,
            })
        })()
    })();
    scan_scratch.release(pool);
    local.release_all(pool);
    result
}

#[allow(clippy::too_many_arguments)] // pipeline stage helper threads context, pool, cache, temps and bindings
fn run_final_compaction(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    current_positions: &wgpu::Buffer,
    current_faces: &wgpu::Buffer,
    final_positions: &wgpu::Buffer,
    final_faces: &wgpu::Buffer,
    vertex_count: u32,
    face_count: u32,
    work: &Work,
) -> Result<(u32, PassStats)> {
    let mut local = PoolKeep::new();
    let scan_scratch = match ScanScratch::new(pool, vertex_count) {
        Ok(scratch) => scratch,
        Err(err) => {
            local.release_all(pool);
            return Err(err);
        }
    };
    let result = (|| -> Result<(u32, PassStats)> {
        let device = ctx.device()?;
        let queue = ctx.queue()?;
        let options = SimplifyOptions::default();
        let mut passes = PassStats::new();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-simplify-final"),
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgmesh-mesh-simplify-final-compute"),
            timestamp_writes: None,
        });

        let clear_params = make_params(vertex_count, vertex_count, face_count, 0, &options, 0.0);
        let clear_buf = local.uniform(pool, &clear_params)?;
        encode_kernel(
            ctx,
            cache,
            &mut pass,
            COMPACT_WGSL,
            "clear_u32",
            &[BindingSpec::uniform(0), BindingSpec::storage(15)],
            &[(0, &clear_buf), (15, &work.used_flags)],
            blocks_for(vertex_count),
            &mut passes,
        )?;
        let mark_params = make_params(face_count, vertex_count, face_count, 0, &options, 0.0);
        let mark_buf = local.uniform(pool, &mark_params)?;
        encode_kernel(
            ctx,
            cache,
            &mut pass,
            COMPACT_WGSL,
            "mark_referenced",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(9),
                BindingSpec::storage(14),
            ],
            &[(0, &mark_buf), (9, current_faces), (14, &work.used_flags)],
            blocks_for(face_count),
            &mut passes,
        )?;
        let keep_params = make_params(vertex_count, vertex_count, face_count, 0, &options, 0.0);
        let keep_buf = local.uniform(pool, &keep_params)?;
        encode_kernel(
            ctx,
            cache,
            &mut pass,
            COMPACT_WGSL,
            "final_keep_flags",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(13),
                BindingSpec::storage(11),
            ],
            &[(0, &keep_buf), (13, &work.used_flags), (11, &work.flags)],
            blocks_for(vertex_count),
            &mut passes,
        )?;
        encode_scan_stage(
            ctx,
            pool,
            cache,
            &mut local,
            &mut pass,
            &work.flags,
            &work.vertex_prefix,
            vertex_count,
            true,
            &scan_scratch,
            &mut passes,
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut pass,
            COMPACT_WGSL,
            "final_new_id",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage(11),
                BindingSpec::storage(7),
                BindingSpec::storage(8),
            ],
            &[
                (0, &keep_buf),
                (11, &work.flags),
                (7, &work.vertex_prefix),
                (8, &work.vertex_new_id),
            ],
            blocks_for(vertex_count),
            &mut passes,
        )?;
        encode_kernel(
            ctx,
            cache,
            &mut pass,
            COMPACT_WGSL,
            "final_vertex_scatter",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage(11),
                BindingSpec::storage_read_only(4),
                BindingSpec::storage(7),
                BindingSpec::storage(6),
            ],
            &[
                (0, &keep_buf),
                (11, &work.flags),
                (4, current_positions),
                (7, &work.vertex_prefix),
                (6, final_positions),
            ],
            blocks_for(vertex_count),
            &mut passes,
        )?;
        let face_params = make_params(face_count, vertex_count, face_count, 0, &options, 0.0);
        let face_buf = local.uniform(pool, &face_params)?;
        encode_kernel(
            ctx,
            cache,
            &mut pass,
            COMPACT_WGSL,
            "final_face_remap",
            &[
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(9),
                BindingSpec::storage(8),
                BindingSpec::storage(10),
            ],
            &[
                (0, &face_buf),
                (9, current_faces),
                (8, &work.vertex_new_id),
                (10, final_faces),
            ],
            blocks_for(face_count),
            &mut passes,
        )?;
        drop(pass);
        submit_encoder_labeled(device, queue, encoder, "simplify final compaction")?;
        let final_count =
            pool.readback_at::<u32>(&work.vertex_prefix, (vertex_count - 1) as usize, 1)?;
        Ok((final_count[0], passes))
    })();
    scan_scratch.release(pool);
    local.release_all(pool);
    result
}

fn make_empty_mesh(pool: &mut BufferPool) -> Result<GpuMeshData> {
    let positions = pool.acquire(BufferKind::Storage, 4)?;
    let faces = pool.acquire(BufferKind::Storage, 4)?;
    GpuMeshData::from_buffers(positions, faces, 0, 0)
}

fn simplify_impl(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &GpuMeshData,
    options: &SimplifyOptions,
) -> Result<GpuOpResult> {
    let limits = ctx.limits()?;
    let vertex_count = mesh.vertex_count();
    let input_face_count = mesh.face_count();
    if input_face_count == 0 {
        return Ok(GpuOpResult::new(make_empty_mesh(pool)?, PassStats::new()));
    }
    if input_face_count > u32::MAX / 3 {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "face count {input_face_count} exceeds u32 edge-slot limits"
        ))));
    }
    let max_slots = input_face_count * 3;
    let max_items = max_slots.max(vertex_count).max(input_face_count);
    validate_blocks(ctx, max_items, "dispatch")?;
    let buffer_limit = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    let largest_vertex_buffer = u64::from(vertex_count).checked_mul(40).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new("simplify buffer size overflow".to_owned()))
    })?;
    let largest_face_buffer = u64::from(input_face_count).checked_mul(16).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new("simplify buffer size overflow".to_owned()))
    })?;
    let largest_slot_buffer = u64::from(max_slots).checked_mul(8).ok_or_else(|| {
        WgMeshError::LimitExceeded(ErrorDetail::new("simplify buffer size overflow".to_owned()))
    })?;
    if largest_vertex_buffer > buffer_limit
        || largest_face_buffer > buffer_limit
        || largest_slot_buffer > buffer_limit
    {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "simplify buffers exceed device limit {buffer_limit}"
        ))));
    }

    let mut persistent = PoolKeep::new();
    let outcome = (|| -> Result<GpuOpResult> {
        let (cur_pos_idx, mut current_positions) =
            persistent.storage(pool, u64::from(vertex_count) * 16)?;
        let (cur_face_idx, mut current_faces) =
            persistent.storage(pool, u64::from(input_face_count) * 16)?;
        let (_, flags) =
            persistent.storage(pool, u64::from(vertex_count.max(input_face_count)) * 4)?;
        let (_, face_prefix) = persistent.storage(pool, u64::from(input_face_count) * 4)?;

        let (valid_faces, mut passes) = face_filter_encodings(
            ctx,
            pool,
            cache,
            mesh,
            &current_positions,
            &current_faces,
            &flags,
            &face_prefix,
        )?;

        if valid_faces == 0 {
            return Ok(GpuOpResult::new(make_empty_mesh(pool)?, passes));
        }

        let target = options.target_faces();
        if (valid_faces as usize) <= target {
            let positions = persistent.take(cur_pos_idx).ok_or_else(|| {
                WgMeshError::InternalError(ErrorDetail::new("simplify result missing".to_owned()))
            })?;
            let faces = persistent.take(cur_face_idx).ok_or_else(|| {
                WgMeshError::InternalError(ErrorDetail::new("simplify result missing".to_owned()))
            })?;
            let result = GpuMeshData::from_buffers(positions, faces, vertex_count, valid_faces)?;
            return Ok(GpuOpResult::new(result, passes));
        }

        // --- working buffers reused across threshold passes --------------
        let max_vertex = vertex_count;
        let max_face = input_face_count;
        let max_edge = max_slots;
        let (_, planes) = persistent.storage(pool, u64::from(max_face) * 16)?;
        let (_, quadrics) = persistent.storage(pool, u64::from(max_vertex) * 40)?;
        let (_, boundary) = persistent.storage(pool, u64::from(max_vertex) * 4)?;
        let (_, edge_face_counts) = persistent.storage(pool, u64::from(max_edge) * 4)?;
        let (_, edge_skinny) = persistent.storage(pool, u64::from(max_edge) * 8)?;
        let (_, fallback_state) = persistent.storage(pool, 16)?;
        let (_, costs) = persistent.storage(pool, u64::from(max_edge) * 4)?;
        let (_, vertex_min_pairs) = persistent.storage(pool, u64::from(max_vertex) * 8)?;
        let (_, face_propagated) = persistent.storage(pool, u64::from(max_face) * 8)?;
        let (_, selected) = persistent.storage(pool, u64::from(max_edge) * 4)?;
        let (_, removed) = persistent.storage(pool, u64::from(max_vertex) * 4)?;
        let (_, moved) = persistent.storage(pool, u64::from(max_vertex) * 4)?;
        let (_, redirect) = persistent.storage(pool, u64::from(max_vertex) * 4)?;
        let (_, updated_positions) = persistent.storage(pool, u64::from(max_vertex) * 16)?;
        let (_, vertex_prefix) = persistent.storage(pool, u64::from(max_vertex) * 4)?;
        let (_, vertex_new_id) = persistent.storage(pool, u64::from(max_vertex) * 4)?;
        let (_, used_flags) = persistent.storage(pool, u64::from(max_vertex) * 4)?;
        let (alt_pos_idx, mut alt_positions) =
            persistent.storage(pool, u64::from(max_vertex) * 16)?;
        let (alt_face_idx, mut alt_faces) = persistent.storage(pool, u64::from(max_face) * 16)?;

        let work = Work {
            planes,
            quadrics,
            boundary,
            edge_face_counts,
            edge_skinny,
            fallback_state,
            costs,
            vertex_min_pairs,
            face_propagated,
            selected,
            removed,
            moved,
            redirect,
            updated_positions,
            vertex_prefix,
            vertex_new_id,
            face_prefix,
            flags,
            used_flags,
        };

        let mut vertex_count_now = vertex_count;
        let mut face_count_now = valid_faces;
        let mut threshold = options.thresh();
        let mut pass_index = 0usize;
        let mut zero_collapse_streak = 0usize;
        let mut cur_pos_idx = cur_pos_idx;
        let mut cur_face_idx = cur_face_idx;
        let mut cur_alt_pos_idx = alt_pos_idx;
        let mut cur_alt_face_idx = alt_face_idx;

        while (face_count_now as usize) > target && pass_index < MAX_PASSES {
            let before = face_count_now;
            let outcome = run_simplify_pass(
                ctx,
                pool,
                cache,
                options,
                threshold,
                &current_positions,
                &current_faces,
                &alt_positions,
                &alt_faces,
                vertex_count_now,
                face_count_now,
                &work,
            )?;
            passes.merge(outcome.passes);
            pass_index += 1;
            std::mem::swap(&mut current_positions, &mut alt_positions);
            std::mem::swap(&mut current_faces, &mut alt_faces);
            std::mem::swap(&mut cur_pos_idx, &mut cur_alt_pos_idx);
            std::mem::swap(&mut cur_face_idx, &mut cur_alt_face_idx);
            vertex_count_now = outcome.vertex_count;
            face_count_now = outcome.face_count;
            if (face_count_now as usize) <= target {
                break;
            }
            if face_count_now >= before {
                zero_collapse_streak += 1;
                threshold *= 10.0;
                if !threshold.is_finite()
                    || threshold > MAX_THRESHOLD
                    || zero_collapse_streak >= ZERO_STREAK_LIMIT
                {
                    break;
                }
                continue;
            }
            zero_collapse_streak = 0;
            let removed_ratio = f64::from(before - face_count_now) / f64::from(before);
            if removed_ratio < 1e-2 {
                threshold *= 10.0;
                if !threshold.is_finite() {
                    break;
                }
            }
        }

        if face_count_now == 0 || vertex_count_now == 0 {
            return Ok(GpuOpResult::new(make_empty_mesh(pool)?, passes));
        }

        let (final_vertex_count, final_passes) = run_final_compaction(
            ctx,
            pool,
            cache,
            &current_positions,
            &current_faces,
            &alt_positions,
            &alt_faces,
            vertex_count_now,
            face_count_now,
            &work,
        )?;
        passes.merge(final_passes);

        let positions = persistent.take(cur_alt_pos_idx).ok_or_else(|| {
            WgMeshError::InternalError(ErrorDetail::new("simplify result missing".to_owned()))
        })?;
        let faces = persistent.take(cur_alt_face_idx).ok_or_else(|| {
            WgMeshError::InternalError(ErrorDetail::new("simplify result missing".to_owned()))
        })?;
        let _ = (cur_pos_idx, cur_face_idx);
        let result =
            GpuMeshData::from_buffers(positions, faces, final_vertex_count, face_count_now)?;
        Ok(GpuOpResult::new(result, passes))
    })();
    persistent.release_all(pool);
    outcome
}

impl super::GpuExecutor {
    /// Simplifies `mesh` toward `options.target_faces()` using deterministic QEM edge collapses.
    ///
    /// Matches the CPU reference semantics (face plane poisoning, ascending
    /// face-order quadrics, midpoint/boundary placement, edge-length and
    /// skinny penalties, flip rejection, face barrier with two-word
    /// `(cost_bits, edge_id)` tie-break, threshold escalation and ascending
    /// compaction). The mesh stays GPU-resident across passes; only scalar
    /// per-pass counts are read back to drive the threshold loop.
    ///
    /// # Errors
    ///
    /// - Propagates [`SimplifyOptions::validate`] errors (`InvalidInput` for a
    ///   zero target or negative/non-finite weights).
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when buffers or dispatches exceed device limits.
    /// - Propagates buffer allocation, pipeline, scan and readback errors.
    pub fn simplify(
        &mut self,
        mesh: &GpuMeshData,
        options: &SimplifyOptions,
    ) -> Result<GpuOpResult> {
        options.validate()?;
        let ctx = self.context.clone();
        let _ = ctx.limits()?;
        let result = simplify_impl(&ctx, &mut self.pool, &mut self.cache, mesh, options)?;
        self.pool.release_memory()?;
        Ok(result)
    }
}
