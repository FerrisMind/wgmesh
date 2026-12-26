//! Deterministic GPU LBVH construction and unsigned-distance queries.
//!
//! [`GpuBvh::build`] constructs a balanced Morton heap over the canonical
//! triangles of a [`GpuMeshData`] entirely on the GPU. The tree is an opaque
//! internal representation: a padded power-of-two leaf array (`LEAF_SIZE = 4`)
//! holds triangles sorted by a 30-bit Morton code of their centroids, with
//! guarded empty leaves and bottom-up internal AABB unions that ignore empty
//! children. Only the all-vertex AABB (six floats) is read back to the host
//! during construction.
//!
//! Node layout (48 bytes, `#[repr(C)]`, `Pod`):
//!
//! * `min: [f32; 4]`, `max: [f32; 4]` — xyz AABB, w = 0.
//! * `meta: [u32; 4]` — maps to WGSL `aux: vec4<u32>` at byte offset 32
//!   (`meta` is reserved in naga 31): `x` is the internal left child or leaf
//!   start, `y` the internal right child or leaf count, `z` the leaf flag
//!   (1 leaf, 0 internal), `w` padding.
//!
//! Triangle layout (64 bytes): `a`, `b`, `c: [f32; 4]` (xyz, w = 0) and
//! `face: [u32; 4]` with `face[0]` the original face id.
//!
//! Padded leaves store count 0, `meta.x = face_count`, and the canonical empty
//! AABB sentinel `min = [+inf, +inf, +inf, 0]`, `max = [-inf, -inf, -inf, 0]`.
//! A node or leaf is empty iff `aux.z == 1 && aux.y == 0` or `min.x > max.x`.
//!
//! [`GpuBvh::unsigned_distance`] runs a bounded-stack (64) closest-hit
//! traversal on the GPU with lower-face-id tie-breaking, conservative
//! pruning and Ericson-region UVW output. This balanced Morton heap is a
//! locked internal deviation from the Karras tree label; tree shape is not
//! observable in query results.
//!
//! [`GpuBvh::ray_trace`] uses the same bounded-stack traversal with the
//! two-sided Möller test from the shared WGSL helpers, a strict `t < 1000.0`
//! hit cap, lexicographic `(t, face_id)` ties (lower original face id wins),
//! equality-allowed child slab entries and the reference BVH miss sentinel
//! (`face_id = None`, depth `1000.0`, position `origin + 1000 * direction`).
//! Inputs must satisfy the finite-output bound `abs(origin) + 1000 *
//! abs(direction) <= f32::MAX` before dispatch.
//!
//! [`GpuBvh::signed_distance`] starts from the unbounded closest hit and
//! supports [`SignedDistanceMode::Watertight`] (averaged unit normals of
//! triangles within squared distance `< 1e-6` of the closest point, signed
//! with a bitwise `copy_sign` including signed zero) and
//! [`SignedDistanceMode::RayStab`] (32 Fibonacci-lattice directions cast in
//! both signs with the ray predicates). Locked WgMesh extensions: lower-face-id
//! ties, the closest-triangle-normal then positive fallback when no valid
//! normal exists (reference BVH divides by zero), and the deterministic point-bit hash
//! lattice offset instead of PCG32.

use std::time::Instant;
use wgmesh_core::ErrorDetail;

use bytemuck::{Pod, Zeroable};
use wgmesh_core::{
    DistanceOptions, DistanceResult, OpStats, RayTraceResult, Result, SignedDistanceMode,
    SignedDistanceOptions, WgMeshError,
};

use super::dispatch::{DispatchGrid, checked_blocks};
use super::exact_math::exact_math_source;
use super::sort::stable_sort_pairs_u32_gpu;
use super::storage::{GpuMeshData, PassStats, validate_storage_buffer_len};
use super::wgsl::concatenate_sources;
use crate::error::{capture_gpu_errors, submit_encoder_labeled, with_mapped_read_after};
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const COMMON_WGSL: &str = include_str!("../shaders/mesh_bvh_common.wgsl");
const BUILD_WGSL: &str = include_str!("../shaders/mesh_bvh_build.wgsl");
const QUERY_WGSL: &str = include_str!("../shaders/mesh_bvh_query.wgsl");
const RAY_WGSL: &str = include_str!("../shaders/mesh_bvh_ray.wgsl");
const SIGNED_WGSL: &str = include_str!("../shaders/mesh_bvh_signed.wgsl");

/// Exclusive maximum hit distance for rays (reference BVH `MAX_DIST`).
const RAY_MAX_DISTANCE: f32 = 1000.0;
/// Absolute `f64` bound on `abs(origin) + 1000 * abs(direction)`.
const MAX_RAY_OUTPUT_BOUND: f64 = f32::MAX as f64;

/// Triangles per LBVH leaf.
pub const BVH_LEAF_SIZE: u32 = 4;
/// Maximum local traversal stack depth.
pub const BVH_MAX_STACK: u32 = 64;
/// Bytes per [`BvhNode`].
pub const BVH_NODE_BYTES: u64 = 48;
/// Bytes per [`BvhTriangle`].
pub const BVH_TRIANGLE_BYTES: u64 = 64;

/// Largest supported leaf slot count (`height <= 28`).
const MAX_LEAF_SLOTS: u32 = 1 << 28;

/// Canonical empty-AABB sentinel minimum.
#[allow(dead_code)] // asserted by unit tests
pub(crate) const EMPTY_NODE_MIN: [f32; 4] = [f32::INFINITY, f32::INFINITY, f32::INFINITY, 0.0];
/// Canonical empty-AABB sentinel maximum.
#[allow(dead_code)] // asserted by unit tests
pub(crate) const EMPTY_NODE_MAX: [f32; 4] =
    [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0];

/// One GPU BVH node in the exact WGSL `BvhNode` 48-byte layout.
///
/// Rust `meta` maps to WGSL `aux` at byte offset 32; `meta[2]` is the leaf
/// flag (1 leaf, 0 internal). See the module docs for the empty sentinel.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct BvhNode {
    /// AABB minimum xyz (`w = 0`).
    pub min: [f32; 4],
    /// AABB maximum xyz (`w = 0`).
    pub max: [f32; 4],
    /// WGSL `aux`: `[left_or_start, right_or_count, leaf_flag, pad]`.
    pub meta: [u32; 4],
}

/// One GPU sorted triangle in the exact WGSL `BvhTriangle` 64-byte layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct BvhTriangle {
    /// First vertex xyz (`w = 0`).
    pub a: [f32; 4],
    /// Second vertex xyz (`w = 0`).
    pub b: [f32; 4],
    /// Third vertex xyz (`w = 0`).
    pub c: [f32; 4],
    /// `[original_face_id, 0, 0, 0]`.
    pub face: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct AabbInitParams {
    vertex_count: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct AabbReduceParams {
    block_count: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct TriangleBoundsParams {
    face_count: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct MortonParams {
    face_count: u32,
    _pad0: [u32; 3],
    aabb_min: [f32; 4],
    aabb_extent: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct GatherParams {
    face_count: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct LeafParams {
    face_count: u32,
    leaf_base: u32,
    leaf_count: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct InternalParams {
    first_index: u32,
    node_count: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct UnsignedDistanceParams {
    point_count: u32,
    /// Runtime-loaded zero (`+0.0`), read by held exact WGSL helpers as `z`.
    zero: f32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct RayTraceParams {
    ray_count: u32,
    /// Runtime-loaded zero (`+0.0`), read by held exact WGSL helpers as `z`.
    zero: f32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct SignedDistanceParams {
    point_count: u32,
    /// Runtime-loaded zero (`+0.0`), read by held exact WGSL helpers as `z`.
    zero: f32,
    _pad: [u32; 2],
}

type QueryOutputs = (Vec<f32>, Vec<u32>, Option<Vec<[f32; 3]>>);
type RayOutputs = (Vec<[f32; 3]>, Vec<Option<u32>>, Vec<f32>);

/// Pure host layout arithmetic for a face count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BvhLayout {
    face_count: u32,
    leaf_slots: u32,
    height: u32,
    node_count: u32,
    node_bytes: u64,
    triangle_bytes: u64,
}

impl BvhLayout {
    fn new(face_count: u32) -> Result<Self> {
        if face_count == 0 {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                "GpuBvh::build requires at least one triangle".to_owned(),
            )));
        }
        let required_leaves = face_count.div_ceil(BVH_LEAF_SIZE);
        let leaf_slots = required_leaves.checked_next_power_of_two().ok_or_else(|| {
            WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                "required leaf slots for {face_count} triangles overflow u32"
            )))
        })?;
        if leaf_slots > MAX_LEAF_SLOTS {
            return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                "leaf slot count {leaf_slots} exceeds guarded limit {MAX_LEAF_SLOTS}"
            ))));
        }
        let node_count = leaf_slots
            .checked_mul(2)
            .and_then(|value| value.checked_sub(1))
            .ok_or_else(|| {
                WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                    "node count for {leaf_slots} leaf slots overflows u32"
                )))
            })?;
        let height = leaf_slots.trailing_zeros();
        let node_bytes = u64::from(node_count)
            .checked_mul(BVH_NODE_BYTES)
            .ok_or_else(|| {
                WgMeshError::LimitExceeded(ErrorDetail::new(
                    "node buffer byte size overflows u64".to_owned(),
                ))
            })?;
        let triangle_bytes = u64::from(face_count)
            .checked_mul(BVH_TRIANGLE_BYTES)
            .ok_or_else(|| {
                WgMeshError::LimitExceeded(ErrorDetail::new(
                    "triangle buffer byte size overflows u64".to_owned(),
                ))
            })?;
        Ok(Self {
            face_count,
            leaf_slots,
            height,
            node_count,
            node_bytes,
            triangle_bytes,
        })
    }

    fn tri_bounds_bytes(&self) -> Result<u64> {
        u64::from(self.face_count)
            .checked_mul(3 * 16)
            .ok_or_else(|| {
                WgMeshError::LimitExceeded(ErrorDetail::new(
                    "triangle bounds buffer byte size overflows u64".to_owned(),
                ))
            })
    }
}

struct TempBuffers {
    items: Vec<(BufferKind, wgpu::Buffer)>,
}

impl TempBuffers {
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

    fn track(&mut self, kind: BufferKind, buffer: wgpu::Buffer) {
        self.items.push((kind, buffer));
    }

    fn release(self, pool: &mut BufferPool) {
        for (kind, buffer) in self.items {
            pool.release(kind, buffer);
        }
    }
}

/// Deterministic GPU LBVH plus its owned GPU resources.
///
/// Construction copies only the six AABB floats to the host; query execution
/// reads back only the requested per-query outputs. The node and triangle
/// buffers are exposed for downstream GPU compositions (ray/signed queries
/// and remesh); treat them as read-only.
pub struct GpuBvh {
    context: GpuContext,
    pool: BufferPool,
    cache: PipelineCache,
    nodes: wgpu::Buffer,
    triangles: wgpu::Buffer,
    aabb: [[f32; 3]; 2],
    triangle_count: u32,
    node_count: u32,
    build_stats: PassStats,
}

impl GpuBvh {
    /// Builds a deterministic balanced Morton LBVH over `data`.
    ///
    /// # Errors
    ///
    /// - `BackendUnsupported` when `ctx` is a CPU context.
    /// - `InvalidInput` when `data` has no vertices or no faces, or its buffers
    ///   are too small for the reported counts.
    /// - `LimitExceeded` when node/triangle/scratch buffers, counts, or
    ///   dispatch workgroup counts exceed device limits.
    /// - GPU errors mapped per the buffer pool and pipeline cache.
    pub fn build(ctx: &GpuContext, data: &GpuMeshData) -> Result<Self> {
        let device = ctx.device()?;
        let queue = ctx.queue()?;
        let limits = ctx.limits()?;
        let vertex_count = data.vertex_count();
        let face_count = data.face_count();
        if vertex_count == 0 || face_count == 0 {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "GpuBvh::build requires a non-empty triangle mesh (vertices {vertex_count}, faces {face_count})"
            ))));
        }
        let needed_positions = u64::from(vertex_count) * 16;
        let needed_faces = u64::from(face_count) * 16;
        if data.positions().size() < needed_positions || data.faces().size() < needed_faces {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "GpuBvh::build input buffers are smaller than {vertex_count} vertices and {face_count} faces"
            ))));
        }

        let layout = BvhLayout::new(face_count)?;
        let aabb_blocks = checked_blocks(vertex_count, limits)?;
        let face_blocks = checked_blocks(face_count, limits)?;
        let leaf_blocks = checked_blocks(layout.leaf_slots, limits)?;
        let _ = checked_blocks(1, limits)?;
        for depth in 0..layout.height {
            let _ = checked_blocks(1u32 << depth, limits)?;
        }

        validate_storage_buffer_len(layout.node_bytes, limits, "bvh node")?;
        validate_storage_buffer_len(layout.triangle_bytes, limits, "bvh triangle")?;
        let tri_bounds_bytes = layout.tri_bounds_bytes()?;
        validate_storage_buffer_len(tri_bounds_bytes, limits, "bvh triangle bounds")?;
        let partials_bytes = u64::from(aabb_blocks).checked_mul(32).ok_or_else(|| {
            WgMeshError::LimitExceeded(ErrorDetail::new(
                "aabb partial buffer size overflows u64".to_owned(),
            ))
        })?;
        validate_storage_buffer_len(partials_bytes, limits, "bvh aabb partials")?;

        let mut pool = BufferPool::from_context(ctx)?;
        let mut cache = ctx.pipeline_cache()?;
        let nodes = pool.acquire(BufferKind::Storage, layout.node_bytes)?;
        let triangles = match pool.acquire(BufferKind::Storage, layout.triangle_bytes) {
            Ok(buffer) => buffer,
            Err(err) => {
                pool.release(BufferKind::Storage, nodes);
                return Err(err);
            }
        };

        let mut stats = PassStats::new();
        let mut temps = TempBuffers::new();
        let build_result = (|| -> Result<[[f32; 3]; 2]> {
            let partials = temps.acquire(&mut pool, partials_bytes)?;
            let aabb_out = temps.acquire(&mut pool, 32)?;
            let init_params = temps.uniform(
                &mut pool,
                &AabbInitParams {
                    vertex_count,
                    _pad: [0; 3],
                },
            )?;
            let reduce_params = temps.uniform(
                &mut pool,
                &AabbReduceParams {
                    block_count: aabb_blocks,
                    _pad: [0; 3],
                },
            )?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-bvh-aabb"),
            });
            encode_build_kernel(
                ctx,
                &mut cache,
                &mut encoder,
                "aabb_init",
                &[
                    BindingSpec::uniform(12),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage(3),
                ],
                &[(12, &init_params), (1, data.positions()), (3, &partials)],
                aabb_blocks,
            )?;
            stats.record(1);
            encode_build_kernel(
                ctx,
                &mut cache,
                &mut encoder,
                "aabb_reduce",
                &[
                    BindingSpec::uniform(13),
                    BindingSpec::storage(3),
                    BindingSpec::storage(4),
                ],
                &[(13, &reduce_params), (3, &partials), (4, &aabb_out)],
                1,
            )?;
            stats.record(1);
            submit_encoder_labeled(device, queue, encoder, "bvh build aabb")?;
            let raw = pool.readback::<[f32; 4]>(&aabb_out, 2)?;
            let aabb = [
                [raw[0][0], raw[0][1], raw[0][2]],
                [raw[1][0], raw[1][1], raw[1][2]],
            ];
            let finite = aabb.iter().flatten().all(|value| value.is_finite());
            let ordered =
                aabb[0][0] <= aabb[1][0] && aabb[0][1] <= aabb[1][1] && aabb[0][2] <= aabb[1][2];
            if !finite || !ordered {
                return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
                    "AABB reduction produced invalid bounds {aabb:?}"
                ))));
            }

            let tri_bounds = temps.acquire(&mut pool, tri_bounds_bytes)?;
            let keys = temps.acquire(&mut pool, u64::from(face_count) * 4)?;
            let ids = temps.acquire(&mut pool, u64::from(face_count) * 4)?;
            let tb_params = temps.uniform(
                &mut pool,
                &TriangleBoundsParams {
                    face_count,
                    _pad: [0; 3],
                },
            )?;
            let morton_params = temps.uniform(
                &mut pool,
                &MortonParams {
                    face_count,
                    _pad0: [0; 3],
                    aabb_min: [aabb[0][0], aabb[0][1], aabb[0][2], 0.0],
                    aabb_extent: [
                        aabb[1][0] - aabb[0][0],
                        aabb[1][1] - aabb[0][1],
                        aabb[1][2] - aabb[0][2],
                        0.0,
                    ],
                },
            )?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-bvh-bounds-morton"),
            });
            encode_build_kernel(
                ctx,
                &mut cache,
                &mut encoder,
                "triangle_bounds",
                &[
                    BindingSpec::uniform(14),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage(5),
                ],
                &[
                    (14, &tb_params),
                    (1, data.positions()),
                    (2, data.faces()),
                    (5, &tri_bounds),
                ],
                face_blocks,
            )?;
            stats.record(1);
            encode_build_kernel(
                ctx,
                &mut cache,
                &mut encoder,
                "morton_codes",
                &[
                    BindingSpec::uniform(15),
                    BindingSpec::storage(5),
                    BindingSpec::storage(6),
                    BindingSpec::storage(7),
                ],
                &[
                    (15, &morton_params),
                    (5, &tri_bounds),
                    (6, &keys),
                    (7, &ids),
                ],
                face_blocks,
            )?;
            stats.record(1);
            submit_encoder_labeled(device, queue, encoder, "bvh build bounds and morton")?;

            let sorted = stable_sort_pairs_u32_gpu(
                ctx, &mut pool, &mut cache, &keys, &ids, face_count, &mut stats,
            )?;
            temps.track(BufferKind::Storage, sorted.keys.clone());
            temps.track(BufferKind::Storage, sorted.values.clone());

            let gather_params = temps.uniform(
                &mut pool,
                &GatherParams {
                    face_count,
                    _pad: [0; 3],
                },
            )?;
            let leaf_params = temps.uniform(
                &mut pool,
                &LeafParams {
                    face_count,
                    leaf_base: layout.leaf_slots - 1,
                    leaf_count: layout.leaf_slots,
                    _pad: 0,
                },
            )?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-bvh-nodes"),
            });
            encode_build_kernel(
                ctx,
                &mut cache,
                &mut encoder,
                "gather_triangles",
                &[
                    BindingSpec::uniform(16),
                    BindingSpec::storage_read_only(1),
                    BindingSpec::storage_read_only(2),
                    BindingSpec::storage_read_only(8),
                    BindingSpec::storage(9),
                ],
                &[
                    (16, &gather_params),
                    (1, data.positions()),
                    (2, data.faces()),
                    (8, &sorted.values),
                    (9, &triangles),
                ],
                face_blocks,
            )?;
            stats.record(1);
            encode_build_kernel(
                ctx,
                &mut cache,
                &mut encoder,
                "leaf_nodes",
                &[
                    BindingSpec::uniform(17),
                    BindingSpec::storage(9),
                    BindingSpec::storage(10),
                ],
                &[(17, &leaf_params), (9, &triangles), (10, &nodes)],
                leaf_blocks,
            )?;
            stats.record(1);
            for depth in (0..layout.height).rev() {
                let first_index = (1u32 << depth) - 1;
                let level_count = 1u32 << depth;
                let level_blocks = checked_blocks(level_count, limits)?;
                let params = temps.uniform(
                    &mut pool,
                    &InternalParams {
                        first_index,
                        node_count: level_count,
                        _pad: [0; 2],
                    },
                )?;
                encode_build_kernel(
                    ctx,
                    &mut cache,
                    &mut encoder,
                    "internal_level",
                    &[BindingSpec::uniform(18), BindingSpec::storage(10)],
                    &[(18, &params), (10, &nodes)],
                    level_blocks,
                )?;
                stats.record(1);
            }
            submit_encoder_labeled(device, queue, encoder, "bvh build nodes")?;
            Ok(aabb)
        })();

        temps.release(&mut pool);
        match build_result {
            Ok(aabb) => {
                pool.release_memory()?;
                Ok(Self {
                    context: ctx.clone(),
                    pool,
                    cache,
                    nodes,
                    triangles,
                    aabb,
                    triangle_count: face_count,
                    node_count: layout.node_count,
                    build_stats: stats,
                })
            }
            Err(err) => {
                pool.release(BufferKind::Storage, nodes);
                pool.release(BufferKind::Storage, triangles);
                Err(err)
            }
        }
    }

    /// All-vertex AABB `[min, max]` read back during [`GpuBvh::build`].
    pub fn aabb(&self) -> [[f32; 3]; 2] {
        self.aabb
    }

    /// Number of triangles in the tree.
    pub fn triangle_count(&self) -> u32 {
        self.triangle_count
    }

    /// Number of nodes in the tree (`2 * leaf_slots - 1`).
    pub fn node_count(&self) -> u32 {
        self.node_count
    }

    /// Build stage and dispatch accounting.
    pub fn build_stats(&self) -> PassStats {
        self.build_stats
    }

    /// GPU node buffer in the [`BvhNode`] 48-byte layout.
    pub fn node_buffer(&self) -> &wgpu::Buffer {
        &self.nodes
    }

    /// GPU sorted triangle buffer in the [`BvhTriangle`] 64-byte layout.
    pub fn triangle_buffer(&self) -> &wgpu::Buffer {
        &self.triangles
    }

    /// Drops parked scratch buffers and flushes their deferred destruction.
    pub fn release_memory(&mut self) -> Result<()> {
        self.pool.release_memory()
    }

    /// Number of buffers currently parked in the BVH pool.
    pub fn free_buffer_count(&self) -> usize {
        self.pool.free_buffer_count()
    }

    /// Total bytes held by buffers currently parked in the BVH pool.
    pub fn free_buffer_bytes(&self) -> u64 {
        self.pool.free_buffer_bytes()
    }

    /// Computes unbounded unsigned distances and optional barycentric UVW.
    ///
    /// Empty queries return empty results with zero stages/dispatches and no
    /// GPU work. Non-empty queries issue one compute dispatch and read back
    /// the three output buffers once. Scratch buffers stay pooled between
    /// calls; [`GpuBvh::release_memory`] returns them.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` when any query point has a non-finite coordinate.
    /// - `LimitExceeded` when the point count, buffers, or dispatch workgroups
    ///   exceed device limits.
    /// - GPU mapping/validation errors mapped per the buffer pool/cache.
    pub fn unsigned_distance(
        &mut self,
        points: &[[f32; 3]],
        options: DistanceOptions,
    ) -> Result<DistanceResult> {
        let started = Instant::now();
        for (index, point) in points.iter().enumerate() {
            if !point.iter().all(|coordinate| coordinate.is_finite()) {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "query point {index} has a non-finite coordinate"
                ))));
            }
        }
        let backend = self.context.backend();
        let adapter_name = self.context.adapter_info()?.name.clone();
        let count = u32::try_from(points.len()).map_err(|_| {
            WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                "query point count {} exceeds u32 limits",
                points.len()
            )))
        })?;
        if count == 0 {
            let stats = OpStats::new(backend, Some(adapter_name), 0, 0, started.elapsed());
            let uvw = options.return_uvw().then(Vec::new);
            return DistanceResult::new(Vec::new(), Vec::new(), uvw, stats);
        }

        let limits = self.context.limits()?;
        let blocks = preflight_query_count(count, limits)?;
        let grid = DispatchGrid::from_blocks(blocks, limits.max_compute_workgroups_per_dimension)?;
        let device = self.context.device()?;
        let queue = self.context.queue()?;
        let scalar_bytes = u64::from(count) * 4;
        let vec4_bytes = u64::from(count) * 16;
        validate_storage_buffer_len(vec4_bytes, limits, "distance query points")?;
        validate_storage_buffer_len(scalar_bytes, limits, "distance query distances")?;
        validate_storage_buffer_len(scalar_bytes, limits, "distance query face ids")?;
        validate_storage_buffer_len(vec4_bytes, limits, "distance query uvw")?;
        let query_source = concatenate_sources(&[exact_math_source(), COMMON_WGSL, QUERY_WGSL]);
        let nodes = self.nodes.clone();
        let triangles = self.triangles.clone();

        let mut tracked: Vec<(BufferKind, wgpu::Buffer)> = Vec::new();
        let result = (|| -> Result<QueryOutputs> {
            let point_vec4: Vec<[f32; 4]> = points
                .iter()
                .map(|point| [point[0], point[1], point[2], 0.0])
                .collect();
            let point_buf = {
                let buffer = self.pool.upload(&point_vec4)?;
                tracked.push((BufferKind::Storage, buffer.clone()));
                buffer
            };
            let params_buf = {
                let buffer = self.pool.upload_uniform(&UnsignedDistanceParams {
                    point_count: count,
                    zero: 0.0,
                    _pad: [0; 2],
                })?;
                tracked.push((BufferKind::Uniform, buffer.clone()));
                buffer
            };
            let out_distances = acquire_query_buffer(&mut self.pool, scalar_bytes, &mut tracked)?;
            let out_faces = acquire_query_buffer(&mut self.pool, scalar_bytes, &mut tracked)?;
            let out_uvw = acquire_query_buffer(&mut self.pool, vec4_bytes, &mut tracked)?;

            let specs = [
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage_read_only(2),
                BindingSpec::storage_read_only(3),
                BindingSpec::storage(4),
                BindingSpec::storage(5),
                BindingSpec::storage(6),
            ];
            let layout = self.cache.bind_group_layout(&specs)?;
            let pipeline =
                self.cache
                    .compute_pipeline(&query_source, "unsigned_distance", &specs)?;
            let entries = [
                (0, &params_buf),
                (1, &nodes),
                (2, &triangles),
                (3, &point_buf),
                (4, &out_distances),
                (5, &out_faces),
                (6, &out_uvw),
            ];
            let bind_entries: Vec<wgpu::BindGroupEntry<'_>> = entries
                .iter()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let group = capture_gpu_errors(device, || {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wgmesh-bvh-unsigned-distance"),
                    layout: &layout,
                    entries: &bind_entries,
                })
            })?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-bvh-unsigned-distance"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wgmesh-bvh-unsigned-distance-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(grid.x, grid.y, 1);
            }
            submit_encoder_labeled(device, queue, encoder, "bvh unsigned distance query")?;

            let raw = readback_combined(
                &mut self.pool,
                device,
                queue,
                &[
                    (&out_distances, scalar_bytes),
                    (&out_faces, scalar_bytes),
                    (&out_uvw, vec4_bytes),
                ],
            )?;
            let distances = decode_f32s(&raw[..scalar_bytes as usize]);
            let face_start = scalar_bytes as usize;
            let faces_end = face_start + scalar_bytes as usize;
            let face_ids = decode_u32s(&raw[face_start..faces_end]);
            let uvw = if options.return_uvw() {
                Some(decode_uvw_triples(&raw[faces_end..]))
            } else {
                None
            };
            Ok((distances, face_ids, uvw))
        })();

        for (kind, buffer) in tracked {
            self.pool.release(kind, buffer);
        }
        let (distances, face_ids, uvw) = result?;
        let stats = OpStats::new(backend, Some(adapter_name), 1, 1, started.elapsed());
        DistanceResult::new(distances, face_ids, uvw, stats)
    }

    /// Traces rays against the tree using two-sided Möller intersection.
    ///
    /// Hits require a strict `0 <= t < 1000.0`; exact `t` ties choose the
    /// lower original face id. Misses return the reference BVH sentinel: face id
    /// `None`, depth `1000.0`, position `origin + 1000.0 * direction`.
    /// Empty input returns an empty result with zero stages/dispatches and no
    /// GPU work. Scratch buffers stay pooled between calls;
    /// [`GpuBvh::release_memory`] returns them.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` for mismatched slice lengths, non-finite origins or
    ///   directions, zero directions, or an origin/direction pair whose
    ///   finite-output bound `abs(origin) + 1000 * abs(direction)` exceeds
    ///   `f32::MAX`.
    /// - `LimitExceeded` when the ray count, buffers, or dispatch workgroups
    ///   exceed device limits.
    /// - GPU mapping/validation errors mapped per the buffer pool/cache.
    pub fn ray_trace(
        &mut self,
        origins: &[[f32; 3]],
        directions: &[[f32; 3]],
    ) -> Result<RayTraceResult> {
        let started = Instant::now();
        validate_ray_inputs(origins, directions)?;
        let backend = self.context.backend();
        let adapter_name = self.context.adapter_info()?.name.clone();
        let count = u32::try_from(origins.len()).map_err(|_| {
            WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                "ray count {} exceeds u32 limits",
                origins.len()
            )))
        })?;
        if count == 0 {
            let stats = OpStats::new(backend, Some(adapter_name), 0, 0, started.elapsed());
            return RayTraceResult::new(Vec::new(), Vec::new(), Vec::new(), stats);
        }

        let limits = self.context.limits()?;
        let blocks = preflight_query_count(count, limits)?;
        let grid = DispatchGrid::from_blocks(blocks, limits.max_compute_workgroups_per_dimension)?;
        let device = self.context.device()?;
        let queue = self.context.queue()?;
        let scalar_bytes = u64::from(count) * 4;
        let vec4_bytes = u64::from(count) * 16;
        validate_storage_buffer_len(vec4_bytes, limits, "ray trace origins")?;
        validate_storage_buffer_len(vec4_bytes, limits, "ray trace directions")?;
        validate_storage_buffer_len(vec4_bytes, limits, "ray trace positions")?;
        validate_storage_buffer_len(scalar_bytes, limits, "ray trace face ids")?;
        validate_storage_buffer_len(scalar_bytes, limits, "ray trace depths")?;
        let ray_source = concatenate_sources(&[exact_math_source(), COMMON_WGSL, RAY_WGSL]);
        let nodes = self.nodes.clone();
        let triangles = self.triangles.clone();

        let mut tracked: Vec<(BufferKind, wgpu::Buffer)> = Vec::new();
        let result = (|| -> Result<RayOutputs> {
            let origin_vec4: Vec<[f32; 4]> = origins
                .iter()
                .map(|origin| [origin[0], origin[1], origin[2], 0.0])
                .collect();
            let direction_vec4: Vec<[f32; 4]> = directions
                .iter()
                .map(|direction| [direction[0], direction[1], direction[2], 0.0])
                .collect();
            let origin_buf = {
                let buffer = self.pool.upload(&origin_vec4)?;
                tracked.push((BufferKind::Storage, buffer.clone()));
                buffer
            };
            let direction_buf = {
                let buffer = self.pool.upload(&direction_vec4)?;
                tracked.push((BufferKind::Storage, buffer.clone()));
                buffer
            };
            let params_buf = {
                let buffer = self.pool.upload_uniform(&RayTraceParams {
                    ray_count: count,
                    zero: 0.0,
                    _pad: [0; 2],
                })?;
                tracked.push((BufferKind::Uniform, buffer.clone()));
                buffer
            };
            let out_positions = acquire_query_buffer(&mut self.pool, vec4_bytes, &mut tracked)?;
            let out_faces = acquire_query_buffer(&mut self.pool, scalar_bytes, &mut tracked)?;
            let out_depths = acquire_query_buffer(&mut self.pool, scalar_bytes, &mut tracked)?;

            let specs = [
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage_read_only(2),
                BindingSpec::storage_read_only(3),
                BindingSpec::storage_read_only(4),
                BindingSpec::storage(5),
                BindingSpec::storage(6),
                BindingSpec::storage(7),
            ];
            let layout = self.cache.bind_group_layout(&specs)?;
            let pipeline = self
                .cache
                .compute_pipeline(&ray_source, "ray_trace", &specs)?;
            let entries = [
                (0, &params_buf),
                (1, &nodes),
                (2, &triangles),
                (3, &origin_buf),
                (4, &direction_buf),
                (5, &out_positions),
                (6, &out_faces),
                (7, &out_depths),
            ];
            let bind_entries: Vec<wgpu::BindGroupEntry<'_>> = entries
                .iter()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let group = capture_gpu_errors(device, || {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wgmesh-bvh-ray-trace"),
                    layout: &layout,
                    entries: &bind_entries,
                })
            })?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-bvh-ray-trace"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wgmesh-bvh-ray-trace-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(grid.x, grid.y, 1);
            }
            submit_encoder_labeled(device, queue, encoder, "bvh ray trace query")?;

            let raw = readback_combined(
                &mut self.pool,
                device,
                queue,
                &[
                    (&out_positions, vec4_bytes),
                    (&out_faces, scalar_bytes),
                    (&out_depths, scalar_bytes),
                ],
            )?;
            let positions = decode_vec4_xyz(&raw[..vec4_bytes as usize]);
            let face_start = vec4_bytes as usize;
            let depth_start = face_start + scalar_bytes as usize;
            let face_ids = decode_u32s(&raw[face_start..depth_start])
                .into_iter()
                .map(ray_face_id_from_gpu)
                .collect();
            let depths = decode_f32s(&raw[depth_start..]);
            Ok((positions, face_ids, depths))
        })();

        for (kind, buffer) in tracked {
            self.pool.release(kind, buffer);
        }
        let (positions, face_ids, depths) = result?;
        let stats = OpStats::new(backend, Some(adapter_name), 1, 1, started.elapsed());
        RayTraceResult::new(positions, face_ids, depths, stats)
    }

    /// Computes signed distances, closest face ids, and optional UVW using
    /// the requested [`SignedDistanceMode`].
    ///
    /// Empty queries return empty results with zero stages/dispatches and no
    /// GPU work. Non-empty queries issue one compute dispatch and read back
    /// the three output buffers once. Scratch buffers stay pooled between
    /// calls; [`GpuBvh::release_memory`] returns them.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` when any query point has a non-finite coordinate.
    /// - `LimitExceeded` when the point count, buffers, or dispatch workgroups
    ///   exceed device limits.
    /// - GPU mapping/validation errors mapped per the buffer pool/cache.
    pub fn signed_distance(
        &mut self,
        points: &[[f32; 3]],
        options: SignedDistanceOptions,
    ) -> Result<DistanceResult> {
        let started = Instant::now();
        for (index, point) in points.iter().enumerate() {
            if !point.iter().all(|coordinate| coordinate.is_finite()) {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "query point {index} has a non-finite coordinate"
                ))));
            }
        }
        let backend = self.context.backend();
        let adapter_name = self.context.adapter_info()?.name.clone();
        let count = u32::try_from(points.len()).map_err(|_| {
            WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                "query point count {} exceeds u32 limits",
                points.len()
            )))
        })?;
        if count == 0 {
            let stats = OpStats::new(backend, Some(adapter_name), 0, 0, started.elapsed());
            let uvw = options.return_uvw().then(Vec::new);
            return DistanceResult::new(Vec::new(), Vec::new(), uvw, stats);
        }

        let limits = self.context.limits()?;
        let blocks = preflight_query_count(count, limits)?;
        let grid = DispatchGrid::from_blocks(blocks, limits.max_compute_workgroups_per_dimension)?;
        let device = self.context.device()?;
        let queue = self.context.queue()?;
        let scalar_bytes = u64::from(count) * 4;
        let vec4_bytes = u64::from(count) * 16;
        validate_storage_buffer_len(vec4_bytes, limits, "signed distance points")?;
        validate_storage_buffer_len(scalar_bytes, limits, "signed distance distances")?;
        validate_storage_buffer_len(scalar_bytes, limits, "signed distance face ids")?;
        validate_storage_buffer_len(vec4_bytes, limits, "signed distance uvw")?;
        let signed_source = concatenate_sources(&[exact_math_source(), COMMON_WGSL, SIGNED_WGSL]);
        let entry = signed_entry_name(options.mode());
        let nodes = self.nodes.clone();
        let triangles = self.triangles.clone();

        let mut tracked: Vec<(BufferKind, wgpu::Buffer)> = Vec::new();
        let result = (|| -> Result<QueryOutputs> {
            let point_vec4: Vec<[f32; 4]> = points
                .iter()
                .map(|point| [point[0], point[1], point[2], 0.0])
                .collect();
            let point_buf = {
                let buffer = self.pool.upload(&point_vec4)?;
                tracked.push((BufferKind::Storage, buffer.clone()));
                buffer
            };
            let params_buf = {
                let buffer = self.pool.upload_uniform(&SignedDistanceParams {
                    point_count: count,
                    zero: 0.0,
                    _pad: [0; 2],
                })?;
                tracked.push((BufferKind::Uniform, buffer.clone()));
                buffer
            };
            let out_distances = acquire_query_buffer(&mut self.pool, scalar_bytes, &mut tracked)?;
            let out_faces = acquire_query_buffer(&mut self.pool, scalar_bytes, &mut tracked)?;
            let out_uvw = acquire_query_buffer(&mut self.pool, vec4_bytes, &mut tracked)?;

            let specs = [
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage_read_only(2),
                BindingSpec::storage_read_only(3),
                BindingSpec::storage(4),
                BindingSpec::storage(5),
                BindingSpec::storage(6),
            ];
            let layout = self.cache.bind_group_layout(&specs)?;
            let pipeline = self.cache.compute_pipeline(&signed_source, entry, &specs)?;
            let entries = [
                (0, &params_buf),
                (1, &nodes),
                (2, &triangles),
                (3, &point_buf),
                (4, &out_distances),
                (5, &out_faces),
                (6, &out_uvw),
            ];
            let bind_entries: Vec<wgpu::BindGroupEntry<'_>> = entries
                .iter()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let group = capture_gpu_errors(device, || {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wgmesh-bvh-signed-distance"),
                    layout: &layout,
                    entries: &bind_entries,
                })
            })?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-bvh-signed-distance"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wgmesh-bvh-signed-distance-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(grid.x, grid.y, 1);
            }
            submit_encoder_labeled(device, queue, encoder, "bvh signed distance query")?;

            let raw = readback_combined(
                &mut self.pool,
                device,
                queue,
                &[
                    (&out_distances, scalar_bytes),
                    (&out_faces, scalar_bytes),
                    (&out_uvw, vec4_bytes),
                ],
            )?;
            let distances = decode_f32s(&raw[..scalar_bytes as usize]);
            let face_start = scalar_bytes as usize;
            let faces_end = face_start + scalar_bytes as usize;
            let face_ids = decode_u32s(&raw[face_start..faces_end]);
            let uvw = if options.return_uvw() {
                Some(decode_uvw_triples(&raw[faces_end..]))
            } else {
                None
            };
            Ok((distances, face_ids, uvw))
        })();

        for (kind, buffer) in tracked {
            self.pool.release(kind, buffer);
        }
        let (distances, face_ids, uvw) = result?;
        let stats = OpStats::new(backend, Some(adapter_name), 1, 1, started.elapsed());
        DistanceResult::new(distances, face_ids, uvw, stats)
    }
}

/// Preflight seam shared by the distance query paths: validates the query
/// count against workgroup limits before any buffer allocation.
///
/// # Errors
///
/// Returns [`WgMeshError::LimitExceeded`] when the query count needs a
/// workgroup grid that cannot be represented within
/// `limits.max_compute_workgroups_per_dimension` per dimension.
pub(crate) fn preflight_query_count(count: u32, limits: &wgpu::Limits) -> Result<u32> {
    checked_blocks(count, limits)
}

/// Maps a GPU ray face-id output to the public hit face id.
///
/// The shader writes `u32::MAX` for a missed ray; every real original face id
/// is reported as `Some`.
fn ray_face_id_from_gpu(raw: u32) -> Option<u32> {
    if raw == u32::MAX { None } else { Some(raw) }
}

/// Entry point name for a signed-distance mode.
fn signed_entry_name(mode: SignedDistanceMode) -> &'static str {
    match mode {
        SignedDistanceMode::Watertight => "signed_watertight",
        SignedDistanceMode::RayStab => "signed_raystab",
    }
}

/// Validates ray inputs before dispatch.
///
/// Requires equal slice lengths, finite origins and directions, non-zero
/// directions, and the finite-output bound `abs(origin) + 1000 *
/// abs(direction) <= f32::MAX` on every axis, matching the CPU reference.
fn validate_ray_inputs(origins: &[[f32; 3]], directions: &[[f32; 3]]) -> Result<()> {
    if origins.len() != directions.len() {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(
            "ray origins and directions must have the same length".to_owned(),
        )));
    }
    let max_distance = f64::from(RAY_MAX_DISTANCE);
    for (index, (&origin, &direction)) in origins.iter().zip(directions.iter()).enumerate() {
        if !origin.iter().all(|value| value.is_finite()) {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "ray {index} origin has a non-finite coordinate"
            ))));
        }
        if !direction.iter().all(|value| value.is_finite()) {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "ray {index} direction has a non-finite coordinate"
            ))));
        }
        if direction[0] == 0.0 && direction[1] == 0.0 && direction[2] == 0.0 {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "ray {index} direction must be non-zero"
            ))));
        }
        for axis in 0..3 {
            let origin_abs = f64::from(origin[axis]).abs();
            let direction_abs = f64::from(direction[axis]).abs();
            // Compare without adding in `f64`, where a small direction term
            // would be rounded away next to a near-`f32::MAX` origin.
            if origin_abs > MAX_RAY_OUTPUT_BOUND
                || direction_abs > (MAX_RAY_OUTPUT_BOUND - origin_abs) / max_distance
            {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "ray {index} origin and direction exceed the finite output range"
                ))));
            }
            let miss = origin[axis] + RAY_MAX_DISTANCE * direction[axis];
            if !miss.is_finite() {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "ray {index} origin and direction exceed the finite output range"
                ))));
            }
        }
    }
    Ok(())
}

fn acquire_query_buffer(
    pool: &mut BufferPool,
    bytes: u64,
    tracked: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<wgpu::Buffer> {
    let buffer = pool.acquire(BufferKind::Storage, bytes)?;
    tracked.push((BufferKind::Storage, buffer.clone()));
    Ok(buffer)
}

#[allow(clippy::too_many_arguments)] // pipeline encode helper threads context, cache, bindings and dispatch size
fn encode_build_kernel(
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
    let pipeline = cache.compute_pipeline(BUILD_WGSL, entry, specs)?;
    let bind_entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let group = capture_gpu_errors(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgmesh-bvh-build"),
            layout: &layout,
            entries: &bind_entries,
        })
    })?;
    if blocks == 0 {
        return Ok(());
    }
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    let grid = DispatchGrid::from_blocks(blocks, max)?;
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("wgmesh-bvh-build-pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(grid.x, grid.y, 1);
    Ok(())
}

fn readback_combined(
    pool: &mut BufferPool,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    parts: &[(&wgpu::Buffer, u64)],
) -> Result<Vec<u8>> {
    let total: u64 = parts.iter().map(|(_, len)| *len).sum();
    let staging = pool.acquire(BufferKind::StagingRead, total)?;
    let result = (|| -> Result<Vec<u8>> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-bvh-readback"),
        });
        let mut offset = 0u64;
        for (buffer, len) in parts {
            if *len > 0 {
                encoder.copy_buffer_to_buffer(buffer, 0, &staging, offset, *len);
            }
            offset += *len;
        }
        let submission = submit_encoder_labeled(device, queue, encoder, "bvh query readback")?;
        with_mapped_read_after(device, &staging, total, Some(submission), |bytes| {
            Ok(bytes[..total as usize].to_vec())
        })
    })();
    // `with_mapped_read_after` unmaps on every success/error path, so the staging buffer is
    // always safe to return to the pool here.
    pool.release(BufferKind::StagingRead, staging);
    result
}

fn decode_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect()
}

fn decode_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_ne_bytes(*chunk))
        .collect()
}

fn decode_uvw_triples(bytes: &[u8]) -> Vec<[f32; 3]> {
    bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|chunk| {
            [
                f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                f32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                f32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
            ]
        })
        .collect()
}

fn decode_vec4_xyz(bytes: &[u8]) -> Vec<[f32; 3]> {
    decode_uvw_triples(bytes)
}

#[cfg(test)]
mod tests;
