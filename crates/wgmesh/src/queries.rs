//! BVH query validation, CPU result conversion and shared GPU query helpers.
//!
//! The facade validates every query input before dispatching to either the
//! CPU reference ([`wgmesh_cpu::bvh::MeshBvh`]) or a lazily built
//! [`wgmesh_gpu::mesh::bvh::GpuBvh`]. The finite-output ray bound, the
//! distance-query coordinate range and the lower-face-id tie policy match the
//! CPU and GPU BVH layers exactly.

use std::time::Instant;
use wgmesh_core::ErrorDetail;

use wgmesh_core::{
    Backend, DistanceOptions, DistanceResult, MeshData, OpStats, RayTraceResult, Result,
    SignedDistanceOptions, WgMeshError,
};
use wgmesh_cpu::bvh::{DistanceHit, MeshBvh, MeshBvhTopology, RayHit};
use wgmesh_gpu::mesh::bvh::GpuBvh;
use wgmesh_gpu::mesh::{GpuExecutor, GpuMeshData, PassStats};

use crate::mesh::gpu_adapter_name;

/// Maximum ray distance (exclusive) used by the miss sentinel.
const MAX_RAY_DISTANCE: f32 = 1000.0;

/// Absolute `f64` bound on the `f32` expression
/// `abs(origin) + 1000 * abs(direction)`.
const MAX_OUTPUT_BOUND: f64 = f32::MAX as f64;

/// Validates ray origins and directions before any BVH is built or dispatched.
///
/// Lengths must match, every origin and direction must be finite, no direction
/// may be zero, and every axis must keep the miss position `origin + 1000 *
/// direction` (and therefore every shorter hit position) finite.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] for mismatched lengths, non-finite
/// values, zero directions, or an origin/direction pair whose finite output
/// range overflows `f32`.
pub(crate) fn validate_ray_inputs(origins: &[[f32; 3]], directions: &[[f32; 3]]) -> Result<()> {
    if origins.len() != directions.len() {
        return Err(WgMeshError::invalid_input(
            "ray origins and directions must have the same length",
        ));
    }
    let max_distance = f64::from(MAX_RAY_DISTANCE);
    for (index, (&origin, &direction)) in origins.iter().zip(directions.iter()).enumerate() {
        if !origin.iter().all(|value| value.is_finite()) {
            return Err(WgMeshError::invalid_input(format!(
                "ray {index} origin must be finite"
            )));
        }
        if !direction.iter().all(|value| value.is_finite()) {
            return Err(WgMeshError::invalid_input(format!(
                "ray {index} direction must be finite"
            )));
        }
        if direction[0] == 0.0 && direction[1] == 0.0 && direction[2] == 0.0 {
            return Err(WgMeshError::invalid_input(format!(
                "ray {index} direction must be non-zero"
            )));
        }
        for axis in 0..3 {
            let origin_abs = f64::from(origin[axis]).abs();
            let direction_abs = f64::from(direction[axis]).abs();
            // Compare `origin_abs + 1000 * direction_abs <= MAX` without
            // adding in f64, where a small direction term would be rounded
            // away next to a near-`f32::MAX` origin.
            if origin_abs > MAX_OUTPUT_BOUND
                || direction_abs > (MAX_OUTPUT_BOUND - origin_abs) / max_distance
            {
                return Err(WgMeshError::invalid_input(format!(
                    "ray {index} origin and direction exceed the finite output range"
                )));
            }
            let miss = origin[axis] + MAX_RAY_DISTANCE * direction[axis];
            if !miss.is_finite() {
                return Err(WgMeshError::invalid_input(format!(
                    "ray {index} origin and direction exceed the finite output range"
                )));
            }
        }
    }
    Ok(())
}

/// Maximum absolute coordinate accepted for distance-query points.
///
/// Distances are computed through `f32` squared-distance arithmetic in the
/// CPU and GPU BVH paths. Keeping query coordinates within this bound (with
/// mesh coordinates in the same range) guarantees that coordinate
/// differences, squared distances and the final `sqrt` stay finite in `f32`
/// (`12 * 1e18^2` is well below `f32::MAX`). Extreme finite coordinates that
/// would overflow the distance arithmetic are rejected at the facade boundary
/// instead of panicking or returning non-finite distances.
const MAX_QUERY_COORDINATE: f32 = 1e18;

/// Validates distance-query points before any BVH is built or dispatched.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] when any point coordinate is NaN,
/// infinite or exceeds the safe `f32` squared-distance coordinate range.
pub(crate) fn validate_query_points(points: &[[f32; 3]]) -> Result<()> {
    for (index, point) in points.iter().enumerate() {
        if !point.iter().all(|value| value.is_finite()) {
            return Err(WgMeshError::invalid_input(format!(
                "query point {index} must be finite"
            )));
        }
        if point.iter().any(|value| value.abs() > MAX_QUERY_COORDINATE) {
            return Err(WgMeshError::invalid_input(format!(
                "query point {index} exceeds the supported distance-query coordinate range (|coordinate| <= {MAX_QUERY_COORDINATE:e})"
            )));
        }
    }
    Ok(())
}

/// Validates mesh vertex coordinates for CPU distance queries.
///
/// CPU BVH distance arithmetic is `f32`; meshes with extreme finite vertex
/// coordinates outside [`MAX_QUERY_COORDINATE`] can overflow squared
/// distances to `inf`/`NaN`. Rejecting them at the facade boundary keeps
/// distance queries panic-free and finite. This check runs only on the CPU
/// reference path (including CPU fallback), after the empty-query shortcut.
fn validate_mesh_distance_coordinates(data: &MeshData) -> Result<()> {
    for (index, position) in data.positions().iter().enumerate() {
        if !position.iter().all(|value| value.is_finite()) {
            return Err(WgMeshError::invalid_input(format!(
                "mesh vertex {index} must be finite for distance queries"
            )));
        }
        if position
            .iter()
            .any(|value| value.abs() > MAX_QUERY_COORDINATE)
        {
            return Err(WgMeshError::invalid_input(format!(
                "mesh vertex {index} exceeds the supported distance-query coordinate range (|coordinate| <= {MAX_QUERY_COORDINATE:e})"
            )));
        }
    }
    Ok(())
}

/// Validates finite distance-query outputs before they become a facade result.
fn validate_distance_output(
    distances: &[f32],
    uvw: Option<&[[f32; 3]]>,
    label: &str,
) -> Result<()> {
    if let Some((index, _)) = distances.iter().enumerate().find(|(_, d)| !d.is_finite()) {
        return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
            "{label}: distance result {index} is not finite"
        ))));
    }
    if let Some(uvw) = uvw
        && let Some((index, _)) = uvw
            .iter()
            .enumerate()
            .find(|(_, value)| !value.iter().all(|component| component.is_finite()))
    {
        return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
            "{label}: distance result {index} has a non-finite UVW coordinate"
        ))));
    }
    Ok(())
}

/// Rejects queries against meshes without any triangle.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] when the mesh has no vertices or no
/// faces.
pub(crate) fn require_query_mesh(vertex_count: usize, face_count: usize) -> Result<()> {
    if vertex_count == 0 || face_count == 0 {
        return Err(WgMeshError::invalid_input(format!(
            "queries require a mesh with at least one triangle (vertices {vertex_count}, faces {face_count})"
        )));
    }
    Ok(())
}

/// Builds CPU query statistics (`stages = 1`, `dispatches = 0`, no adapter).
pub(crate) fn cpu_query_stats(started: Instant) -> OpStats {
    OpStats::new(Backend::Cpu, None, 1, 0, started.elapsed())
}

/// Returns an empty CPU ray-trace result with CPU statistics.
pub(crate) fn empty_cpu_ray_result(started: Instant) -> Result<RayTraceResult> {
    RayTraceResult::new(Vec::new(), Vec::new(), Vec::new(), cpu_query_stats(started))
}

/// Returns an empty CPU distance result with CPU statistics.
pub(crate) fn empty_cpu_distance_result(
    return_uvw: bool,
    started: Instant,
) -> Result<DistanceResult> {
    let uvw = return_uvw.then(Vec::new);
    DistanceResult::new(Vec::new(), Vec::new(), uvw, cpu_query_stats(started))
}

/// Returns an empty GPU query statistics value (no stages or dispatches).
pub(crate) fn empty_gpu_stats(
    executor: &GpuExecutor,
    effective_backend: Backend,
    started: Instant,
) -> OpStats {
    OpStats::new(
        effective_backend,
        gpu_adapter_name(executor),
        0,
        0,
        started.elapsed(),
    )
}

/// Returns an empty GPU ray-trace result without building or dispatching.
pub(crate) fn empty_gpu_ray_result(
    executor: &GpuExecutor,
    effective_backend: Backend,
    started: Instant,
) -> Result<RayTraceResult> {
    let stats = empty_gpu_stats(executor, effective_backend, started);
    RayTraceResult::new(Vec::new(), Vec::new(), Vec::new(), stats)
}

/// Returns an empty GPU distance result without building or dispatching.
pub(crate) fn empty_gpu_distance_result(
    executor: &GpuExecutor,
    effective_backend: Backend,
    return_uvw: bool,
    started: Instant,
) -> Result<DistanceResult> {
    let stats = empty_gpu_stats(executor, effective_backend, started);
    let uvw = return_uvw.then(Vec::new);
    DistanceResult::new(Vec::new(), Vec::new(), uvw, stats)
}

/// Converts CPU [`RayHit`] values into a core [`RayTraceResult`].
fn ray_result_from_hits(hits: Vec<RayHit>, stats: OpStats) -> Result<RayTraceResult> {
    let mut positions = Vec::with_capacity(hits.len());
    let mut face_ids = Vec::with_capacity(hits.len());
    let mut depths = Vec::with_capacity(hits.len());
    for hit in hits {
        positions.push(hit.position);
        face_ids.push(hit.face_id);
        depths.push(hit.depth);
    }
    RayTraceResult::new(positions, face_ids, depths, stats)
}

/// Converts CPU [`DistanceHit`] values into a core [`DistanceResult`].
fn distance_result_from_hits(
    hits: &[DistanceHit],
    return_uvw: bool,
    stats: OpStats,
) -> Result<DistanceResult> {
    let distances: Vec<f32> = hits.iter().map(|hit| hit.distance).collect();
    let face_ids = hits.iter().map(|hit| hit.face_id).collect();
    let uvw = return_uvw.then(|| hits.iter().map(|hit| hit.uvw).collect::<Vec<_>>());
    validate_distance_output(&distances, uvw.as_deref(), "CPU distance query")?;
    DistanceResult::new(distances, face_ids, uvw, stats)
}

/// Rebuilds a core [`RayTraceResult`] with replacement statistics.
fn ray_result_with_stats(result: &RayTraceResult, stats: OpStats) -> Result<RayTraceResult> {
    RayTraceResult::new(
        result.positions().to_vec(),
        result.face_ids().to_vec(),
        result.depths().to_vec(),
        stats,
    )
}

/// Rebuilds a core [`DistanceResult`] with replacement statistics.
fn distance_result_with_stats(result: &DistanceResult, stats: OpStats) -> Result<DistanceResult> {
    validate_distance_output(result.distances(), result.uvw(), "GPU distance query")?;
    DistanceResult::new(
        result.distances().to_vec(),
        result.face_ids().to_vec(),
        result.uvw().map(<[[f32; 3]]>::to_vec),
        stats,
    )
}

/// Returns a BVH over `data`, building and caching the topology on first use.
pub(crate) fn cpu_bvh<'a>(
    data: &'a MeshData,
    cache: &'a mut Option<MeshBvhTopology>,
) -> Result<MeshBvh<'a>> {
    if cache.is_none() {
        let vertices = data.as_flat_vertices();
        let faces = data.as_flat_faces();
        let topology = MeshBvhTopology::build(vertices, faces)?;
        *cache = Some(topology);
    }
    let cache: &'a Option<MeshBvhTopology> = cache;
    let topology = cache.as_ref().ok_or_else(|| {
        WgMeshError::InternalError(ErrorDetail::new(
            "CPU BVH topology missing after build".to_owned(),
        ))
    })?;
    Ok(MeshBvh::from_topology(
        data.as_flat_vertices(),
        data.as_flat_faces(),
        topology,
    ))
}

/// Runs a ray-trace query on CPU storage without touching the GPU.
pub(crate) fn cpu_ray_trace(
    data: &MeshData,
    cache: &mut Option<MeshBvhTopology>,
    origins: &[[f32; 3]],
    directions: &[[f32; 3]],
    started: Instant,
) -> Result<RayTraceResult> {
    if origins.is_empty() {
        return empty_cpu_ray_result(started);
    }
    let bvh = cpu_bvh(data, cache)?;
    let hits = bvh.ray_trace(origins, directions)?;
    ray_result_from_hits(hits, cpu_query_stats(started))
}

/// Runs an unsigned-distance query on CPU storage without touching the GPU.
pub(crate) fn cpu_unsigned_distance(
    data: &MeshData,
    cache: &mut Option<MeshBvhTopology>,
    points: &[[f32; 3]],
    return_uvw: bool,
    started: Instant,
) -> Result<DistanceResult> {
    if points.is_empty() {
        return empty_cpu_distance_result(return_uvw, started);
    }
    validate_mesh_distance_coordinates(data)?;
    let bvh = cpu_bvh(data, cache)?;
    let hits = bvh.unsigned_distance(points)?;
    distance_result_from_hits(&hits, return_uvw, cpu_query_stats(started))
}

/// Runs a signed-distance query on CPU storage without touching the GPU.
pub(crate) fn cpu_signed_distance(
    data: &MeshData,
    cache: &mut Option<MeshBvhTopology>,
    points: &[[f32; 3]],
    options: SignedDistanceOptions,
    started: Instant,
) -> Result<DistanceResult> {
    if points.is_empty() {
        return empty_cpu_distance_result(options.return_uvw(), started);
    }
    validate_mesh_distance_coordinates(data)?;
    let bvh = cpu_bvh(data, cache)?;
    let hits = bvh.signed_distance(points, options.mode())?;
    distance_result_from_hits(&hits, options.return_uvw(), cpu_query_stats(started))
}

/// Lazily builds or reuses the cached GPU BVH and traces rays on it.
///
/// A BVH built during this call is cached only after the query succeeds; a
/// failed query leaves the cache unchanged. Statistics merge the build
/// stages/dispatches into the query counts when the build happened in this
/// call.
pub(crate) fn gpu_ray_trace(
    executor: &GpuExecutor,
    data: &GpuMeshData,
    cached: &mut Option<GpuBvh>,
    origins: &[[f32; 3]],
    directions: &[[f32; 3]],
    effective_backend: Backend,
    started: Instant,
) -> Result<RayTraceResult> {
    let mut built = if cached.is_none() {
        Some(GpuBvh::build(executor.context(), data)?)
    } else {
        None
    };
    let bvh = match cached.as_mut() {
        Some(existing) => existing,
        None => built.as_mut().ok_or_else(|| {
            WgMeshError::InternalError(ErrorDetail::new("GPU BVH missing after lazy build"))
        })?,
    };
    let query_result = bvh.ray_trace(origins, directions)?;
    let build_stats = built
        .as_ref()
        .map(GpuBvh::build_stats)
        .unwrap_or_else(PassStats::new);
    let stats = gpu_query_stats(
        executor,
        effective_backend,
        build_stats,
        query_result.stats(),
        started,
    );
    let result = ray_result_with_stats(&query_result, stats)?;
    if let Some(built) = built {
        *cached = Some(built);
    }
    Ok(result)
}

/// Lazily builds or reuses the cached GPU BVH and runs an unsigned-distance query.
pub(crate) fn gpu_unsigned_distance(
    executor: &GpuExecutor,
    data: &GpuMeshData,
    cached: &mut Option<GpuBvh>,
    points: &[[f32; 3]],
    options: DistanceOptions,
    effective_backend: Backend,
    started: Instant,
) -> Result<DistanceResult> {
    let mut built = if cached.is_none() {
        Some(GpuBvh::build(executor.context(), data)?)
    } else {
        None
    };
    let bvh = match cached.as_mut() {
        Some(existing) => existing,
        None => built.as_mut().ok_or_else(|| {
            WgMeshError::InternalError(ErrorDetail::new("GPU BVH missing after lazy build"))
        })?,
    };
    let query_result = bvh.unsigned_distance(points, options)?;
    let build_stats = built
        .as_ref()
        .map(GpuBvh::build_stats)
        .unwrap_or_else(PassStats::new);
    let stats = gpu_query_stats(
        executor,
        effective_backend,
        build_stats,
        query_result.stats(),
        started,
    );
    let result = distance_result_with_stats(&query_result, stats)?;
    if let Some(built) = built {
        *cached = Some(built);
    }
    Ok(result)
}

/// Lazily builds or reuses the cached GPU BVH and runs a signed-distance query.
pub(crate) fn gpu_signed_distance(
    executor: &GpuExecutor,
    data: &GpuMeshData,
    cached: &mut Option<GpuBvh>,
    points: &[[f32; 3]],
    options: SignedDistanceOptions,
    effective_backend: Backend,
    started: Instant,
) -> Result<DistanceResult> {
    let mut built = if cached.is_none() {
        Some(GpuBvh::build(executor.context(), data)?)
    } else {
        None
    };
    let bvh = match cached.as_mut() {
        Some(existing) => existing,
        None => built.as_mut().ok_or_else(|| {
            WgMeshError::InternalError(ErrorDetail::new("GPU BVH missing after lazy build"))
        })?,
    };
    let query_result = bvh.signed_distance(points, options)?;
    let build_stats = built
        .as_ref()
        .map(GpuBvh::build_stats)
        .unwrap_or_else(PassStats::new);
    let stats = gpu_query_stats(
        executor,
        effective_backend,
        build_stats,
        query_result.stats(),
        started,
    );
    let result = distance_result_with_stats(&query_result, stats)?;
    if let Some(built) = built {
        *cached = Some(built);
    }
    Ok(result)
}

/// Merges lazy-build accounting into the GPU query statistics.
fn gpu_query_stats(
    executor: &GpuExecutor,
    effective_backend: Backend,
    build_stats: PassStats,
    query_stats: &OpStats,
    started: Instant,
) -> OpStats {
    OpStats::new(
        effective_backend,
        gpu_adapter_name(executor),
        build_stats.stages().saturating_add(query_stats.stages()),
        build_stats
            .dispatches()
            .saturating_add(query_stats.dispatches()),
        started.elapsed(),
    )
}
