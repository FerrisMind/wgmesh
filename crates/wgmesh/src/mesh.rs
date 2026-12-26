//! Mesh handle: backend policy, storage, lazy caches and mesh operations.

use std::fmt;
use std::time::Instant;
use wgmesh_core::ErrorDetail;

use wgmesh_core::{
    Backend, ChartData, ComputeChartsOptions, Connectivity, DistanceOptions, DistanceResult,
    FillHolesOptions, Geometry, MeshData, OpStats, RayTraceResult, RemeshOptions,
    RemoveDegenerateOptions, RemoveSmallComponentsOptions, Result, SignedDistanceOptions,
    SimplifyOptions, WgMeshError, connectivity, geometry,
};
#[cfg(feature = "xatlas")]
use wgmesh_core::{UvUnwrapOptions, UvUnwrapResult};
use wgmesh_cpu::bvh::MeshBvhTopology;
use wgmesh_cpu::ops;
use wgmesh_gpu::GpuContext;
use wgmesh_gpu::mesh::bvh::GpuBvh;
use wgmesh_gpu::mesh::{GpuExecutor, GpuMeshData, GpuOpResult, PassStats};

use crate::backend::{resolve_mesh_backend, should_fallback_to_cpu};
use crate::queries::{
    cpu_ray_trace, cpu_signed_distance, cpu_unsigned_distance, empty_gpu_distance_result,
    empty_gpu_ray_result, gpu_ray_trace, gpu_signed_distance, gpu_unsigned_distance,
    require_query_mesh, validate_query_points, validate_ray_inputs,
};

/// Backing storage for a [`Mesh`].
///
/// CPU-backed meshes own validated [`MeshData`]. GPU-backed meshes keep the
/// canonical `[f32; 4]`/`[u32; 4]` payload in GPU storage buffers alongside the
/// executor that owns the context, buffer pool and a handle to the
/// context-shared pipeline cache.
// The GPU variant owns the executor and GPU payload directly; boxing them would
// add indirection on the hot storage path for a facade that usually has a few
// meshes and already allocates device resources.
#[allow(clippy::large_enum_variant)]
enum MeshStorage {
    Cpu(MeshData),
    Gpu {
        executor: GpuExecutor,
        data: GpuMeshData,
        bvh: Option<GpuBvh>,
    },
}

/// High-level mesh handle with backend policy and lazy analysis caches.
///
/// A `Mesh` owns validated mesh data on either CPU or GPU storage and tracks
/// the backend originally requested by the caller alongside the effective
/// backend that executed operations. Geometry and connectivity are computed
/// lazily and cached as CPU values until the next mutation or
/// [`Mesh::clear_cache`].
///
/// Backend policy:
/// - [`Backend::Cpu`] always stores and executes on the CPU.
/// - [`Backend::Gpu`] requires a GPU context. Upload, preflight and operation
///   errors are returned to the caller and never fall back to the CPU.
/// - [`Backend::Auto`] stores the mesh on the GPU when the context has a GPU
///   adapter and the upload succeeds, and otherwise uses CPU storage. If a GPU
///   operation later reports an unsupported operation or device-limit
///   preflight failure, the mesh switches to CPU storage permanently and
///   reports [`Backend::Cpu`] in [`OpStats`].
///
/// `Mesh` is `Send + Sync + Debug` and intentionally does not implement `Clone`
/// or `PartialEq`: cloning or comparing a mesh is expensive and requires
/// explicit conversions rather than implicit copies.
///
/// # Examples
///
/// ```
/// use wgmesh::{Backend, GpuContext, Mesh};
///
/// let ctx = GpuContext::new(Backend::Cpu)?;
/// let vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
/// let faces = [0, 1, 2];
/// let mut mesh = Mesh::from_cpu(&ctx, &vertices, &faces)?;
///
/// assert_eq!(mesh.num_vertices(), 3);
/// assert_eq!(mesh.num_faces(), 1);
/// assert_eq!(mesh.backend(), Backend::Cpu);
/// assert!((mesh.geometry()?.face_areas()[0] - 0.5).abs() < 1e-6);
/// let stats = mesh.remove_unreferenced_vertices()?;
/// assert_eq!(stats.backend(), Backend::Cpu);
/// # Ok::<(), wgmesh::WgMeshError>(())
/// ```
pub struct Mesh {
    storage: MeshStorage,
    requested_backend: Backend,
    effective_backend: Backend,
    geometry: Option<Geometry>,
    connectivity: Option<Connectivity>,
    charts: Option<ChartData>,
    cpu_bvh: Option<MeshBvhTopology>,
}

impl Mesh {
    /// Creates a mesh from flat vertex-coordinate and face-index slices.
    ///
    /// `vertices` holds packed `xyz` triples and `faces` holds packed `ijk`
    /// triples. Inputs are validated with [`MeshData::from_flat`] before the
    /// backend request is resolved. When the effective backend is GPU the data
    /// is uploaded into GPU storage; `Backend::Auto` falls back to CPU storage
    /// if the upload fails.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when either slice length is not a
    /// multiple of three or a coordinate is non-finite,
    /// [`WgMeshError::IndexOutOfBounds`] when a face references a missing
    /// vertex, and [`WgMeshError::LimitExceeded`] when a collection exceeds
    /// `u32::MAX` elements. Propagates backend resolution and explicit GPU
    /// upload errors from [`Mesh::from_mesh_data`].
    pub fn from_cpu(ctx: &GpuContext, vertices: &[f32], faces: &[u32]) -> Result<Self> {
        let data = MeshData::from_flat(vertices, faces)?;
        Self::from_mesh_data(ctx, data)
    }

    /// Creates a mesh from owned, validated-when-needed [`MeshData`].
    ///
    /// `data` is validated with [`MeshData::validate`] and the effective backend
    /// is resolved from `ctx` before any state is constructed. GPU storage is
    /// created for [`Backend::Gpu`] contexts and for [`Backend::Auto`] contexts
    /// with a GPU adapter. Under [`Backend::Auto`] an executor or upload
    /// failure falls back to CPU storage without error; explicit GPU requests
    /// return the failure.
    ///
    /// # Errors
    ///
    /// Propagates [`MeshData::validate`] errors for invalid mesh data, returns
    /// [`WgMeshError::NoAdapter`] when a GPU backend is requested without a GPU
    /// adapter, and propagates GPU executor/upload errors for explicit GPU
    /// requests.
    pub fn from_mesh_data(ctx: &GpuContext, data: MeshData) -> Result<Self> {
        data.validate()?;
        let requested_backend = ctx.requested_backend();
        let resolved = resolve_mesh_backend(requested_backend, ctx.backend())?;
        let (storage, effective_backend) = if matches!(resolved, Backend::Gpu(_)) {
            let gpu_storage = GpuExecutor::new(ctx).and_then(|executor| {
                let gpu_data = executor.upload(&data)?;
                Ok(MeshStorage::Gpu {
                    executor,
                    data: gpu_data,
                    bvh: None,
                })
            });
            match gpu_storage {
                Ok(storage) => (storage, resolved),
                Err(_) if matches!(requested_backend, Backend::Auto) => {
                    (MeshStorage::Cpu(data), Backend::Cpu)
                }
                Err(err) => return Err(err),
            }
        } else {
            (MeshStorage::Cpu(data), Backend::Cpu)
        };
        Ok(Self {
            storage,
            requested_backend,
            effective_backend,
            geometry: None,
            connectivity: None,
            charts: None,
            cpu_bvh: None,
        })
    }

    /// Returns an owned CPU copy of the mesh data.
    ///
    /// CPU storage is cloned directly. GPU storage performs one staging
    /// readback and validates the decoded mesh with [`MeshData::new`].
    ///
    /// # Errors
    ///
    /// GPU readback can return [`WgMeshError::BackendUnsupported`],
    /// [`WgMeshError::BufferMapFailed`], [`WgMeshError::External`],
    /// [`WgMeshError::LimitExceeded`] or [`WgMeshError::InternalError`],
    /// and propagates [`MeshData::new`] validation errors if the GPU
    /// buffers hold invalid values. CPU storage is infallible.
    pub fn to_cpu(&self) -> Result<MeshData> {
        match &self.storage {
            MeshStorage::Cpu(data) => Ok(data.clone()),
            MeshStorage::Gpu { executor, data, .. } => data.to_mesh_data(executor.context()),
        }
    }

    /// Returns the number of vertices in the mesh.
    pub fn num_vertices(&self) -> usize {
        match &self.storage {
            MeshStorage::Cpu(data) => data.num_vertices(),
            MeshStorage::Gpu { data, .. } => data.vertex_count() as usize,
        }
    }

    /// Returns the number of triangles in the mesh.
    pub fn num_faces(&self) -> usize {
        match &self.storage {
            MeshStorage::Cpu(data) => data.num_faces(),
            MeshStorage::Gpu { data, .. } => data.face_count() as usize,
        }
    }

    /// Returns `true` when the mesh has no vertices and no faces.
    pub fn is_empty(&self) -> bool {
        self.num_vertices() == 0 && self.num_faces() == 0
    }

    /// Returns the effective backend that executes operations on this mesh.
    ///
    /// This is [`Backend::Cpu`] for CPU storage and the context's
    /// [`Backend::Gpu`] backend for GPU storage. An [`Backend::Auto`] mesh that
    /// was uploaded to the GPU and later fell back to CPU storage reports
    /// [`Backend::Cpu`] permanently.
    pub fn backend(&self) -> Backend {
        self.effective_backend
    }

    /// Returns the backend originally requested by the caller.
    ///
    /// This is the requesting context's backend (for example
    /// [`Backend::Auto`]) and is kept for diagnostics and logging; compare with
    /// [`Mesh::backend`] for the backend that actually executed operations.
    pub fn requested_backend(&self) -> Backend {
        self.requested_backend
    }

    /// Drops cached connectivity, geometry, chart data, CPU BVH topology and
    /// GPU BVH so they are recomputed on demand.
    ///
    /// Mesh data is untouched. Caches are also cleared automatically after
    /// every successful mutation and after an [`Backend::Auto`] GPU-to-CPU
    /// fallback. Works for both CPU and GPU storage.
    pub fn clear_cache(&mut self) {
        self.geometry = None;
        self.connectivity = None;
        self.charts = None;
        self.cpu_bvh = None;
        if let MeshStorage::Gpu { bvh, .. } = &mut self.storage {
            *bvh = None;
        }
    }

    /// Drops buffers parked in GPU buffer pools and flushes their deferred
    /// destruction.
    ///
    /// Releases the executor pool and any cached BVH pool for GPU-backed
    /// meshes. Live mesh and cached BVH buffers are untouched. No-op for CPU
    /// storage.
    ///
    /// # Errors
    ///
    /// Propagates device poll errors from `GpuExecutor::release_memory` and
    /// `GpuBvh::release_memory`.
    pub fn release_gpu_memory(&mut self) -> Result<()> {
        if let MeshStorage::Gpu { executor, bvh, .. } = &mut self.storage {
            executor.release_memory()?;
            if let Some(bvh) = bvh {
                bvh.release_memory()?;
            }
        }
        Ok(())
    }

    /// Returns cached face/vertex geometry, computing it if necessary.
    ///
    /// Face areas use squared length units, face normals are unit vectors in
    /// face order, and vertex normals are area-weighted normals in vertex
    /// order. Vertex normals are normalized unit vectors when the area-weighted
    /// face cross sum has a valid direction, zero for isolated vertices or
    /// when both the sum and the first incident cross lack a valid direction,
    /// and otherwise the raw (unnormalized) first incident face cross.
    /// Computing geometry also ensures the connectivity cache is
    /// populated. GPU-backed meshes compute geometry with the GPU pipeline and
    /// read back the validated CPU value. Under [`Backend::Auto`], an
    /// unsupported or device-limit preflight failure from either the
    /// connectivity or geometry pipeline switches the mesh to CPU storage
    /// permanently, clears all caches and computes both values on the CPU
    /// (caching both); explicit [`Backend::Gpu`] errors and other failures
    /// propagate without falling back.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`connectivity::compute`], GPU executor geometry
    /// or connectivity pipelines, and [`geometry::compute_with_connectivity`];
    /// the geometry cache remains empty on failure. On a fallback, the
    /// connectivity and geometry caches are both populated with CPU results.
    pub fn geometry(&mut self) -> Result<&Geometry> {
        if self.geometry.is_none() {
            let _ = self.connectivity()?;
            let requested_backend = self.requested_backend;
            let outcome = match &mut self.storage {
                MeshStorage::Cpu(data) => {
                    let connectivity = self.connectivity.as_ref().ok_or_else(|| {
                        WgMeshError::InternalError(ErrorDetail::new(
                            "connectivity cache missing after compute",
                        ))
                    })?;
                    GeometryOutcome::Ready(geometry::compute_with_connectivity(data, connectivity)?)
                }
                MeshStorage::Gpu { executor, data, .. } => match executor.geometry(data) {
                    Ok(geometry) => GeometryOutcome::Ready(geometry),
                    Err(err) if should_fallback_to_cpu(requested_backend, &err) => {
                        let cpu_data = data.to_mesh_data(executor.context())?;
                        let connectivity = self
                            .connectivity
                            .as_ref()
                            .ok_or_else(|| {
                                WgMeshError::InternalError(ErrorDetail::new(
                                    "connectivity cache missing after compute",
                                ))
                            })?
                            .clone();
                        let geometry =
                            geometry::compute_with_connectivity(&cpu_data, &connectivity)?;
                        GeometryOutcome::Fallback(Box::new(GeometryFallback {
                            cpu_data,
                            connectivity,
                            geometry,
                        }))
                    }
                    Err(err) => return Err(err),
                },
            };
            match outcome {
                GeometryOutcome::Ready(geometry) => self.geometry = Some(geometry),
                GeometryOutcome::Fallback(fallback) => {
                    let GeometryFallback {
                        cpu_data,
                        connectivity,
                        geometry,
                    } = *fallback;
                    self.storage = MeshStorage::Cpu(cpu_data);
                    self.effective_backend = Backend::Cpu;
                    self.clear_cache();
                    self.connectivity = Some(connectivity);
                    self.geometry = Some(geometry);
                }
            }
        }
        self.geometry.as_ref().ok_or_else(|| {
            WgMeshError::InternalError(ErrorDetail::new("geometry cache missing after compute"))
        })
    }

    /// Returns cached connectivity/adjacency data, computing it if necessary.
    ///
    /// Edges are canonically oriented as `[min, max]` and sorted by that key;
    /// CSR rows and adjacency pairs are in ascending id order. GPU-backed
    /// meshes compute connectivity with the GPU pipeline and read back the
    /// validated CPU value. Under [`Backend::Auto`], an unsupported or
    /// device-limit preflight failure switches the mesh to CPU storage
    /// permanently, clears all caches and computes connectivity on the CPU;
    /// explicit [`Backend::Gpu`] errors and other failures propagate without
    /// falling back.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`connectivity::compute`] or the GPU connectivity
    /// pipeline; the cache remains empty on failure.
    pub fn connectivity(&mut self) -> Result<&Connectivity> {
        if self.connectivity.is_none() {
            let requested_backend = self.requested_backend;
            let outcome = match &mut self.storage {
                MeshStorage::Cpu(data) => ConnectivityOutcome::Ready(connectivity::compute(data)?),
                MeshStorage::Gpu { executor, data, .. } => match executor.connectivity(data) {
                    Ok(connectivity) => ConnectivityOutcome::Ready(connectivity),
                    Err(err) if should_fallback_to_cpu(requested_backend, &err) => {
                        let cpu_data = data.to_mesh_data(executor.context())?;
                        let connectivity = connectivity::compute(&cpu_data)?;
                        ConnectivityOutcome::Fallback {
                            cpu_data,
                            connectivity,
                        }
                    }
                    Err(err) => return Err(err),
                },
            };
            match outcome {
                ConnectivityOutcome::Ready(connectivity) => {
                    self.connectivity = Some(connectivity);
                }
                ConnectivityOutcome::Fallback {
                    cpu_data,
                    connectivity,
                } => {
                    self.storage = MeshStorage::Cpu(cpu_data);
                    self.effective_backend = Backend::Cpu;
                    self.clear_cache();
                    self.connectivity = Some(connectivity);
                }
            }
        }
        self.connectivity.as_ref().ok_or_else(|| {
            WgMeshError::InternalError(ErrorDetail::new("connectivity cache missing after compute"))
        })
    }

    /// Computes chart partition data and caches it, replacing any previous
    /// chart cache.
    ///
    /// `options` are validated before any backend work; invalid options leave
    /// the mesh, its backend, its caches and the previous chart cache
    /// unchanged. On success only the chart cache changes: mesh geometry and
    /// connectivity caches are kept because the mesh is not mutated.
    ///
    /// CPU-backed meshes compute charts with the deterministic CPU reference
    /// and report [`Backend::Cpu`] statistics with one stage and zero
    /// dispatches. GPU-backed meshes compute charts on the GPU and report the
    /// effective GPU backend, adapter name and GPU pass accounting; an empty
    /// mesh returns the empty chart representation with zero passes and no
    /// dispatch. Under [`Backend::Auto`], an unsupported or device-limit
    /// preflight failure converts the mesh to CPU storage permanently, clears
    /// all caches and recomputes on the CPU with CPU statistics; explicit
    /// [`Backend::Gpu`] errors and other GPU failures propagate without
    /// falling back.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] for invalid options or a mesh
    /// with faces and no vertices, and propagates CPU or GPU chart computation
    /// and readback errors. On failure the previous chart cache and all other
    /// state are left unchanged.
    pub fn compute_charts(&mut self, options: ComputeChartsOptions) -> Result<OpStats> {
        options.validate()?;
        let started = Instant::now();
        let requested_backend = self.requested_backend;
        let outcome = match &mut self.storage {
            MeshStorage::Cpu(data) => {
                let charts = wgmesh_cpu::charts::compute_charts(data, &options)?;
                ChartsOutcome::Cpu(charts)
            }
            MeshStorage::Gpu { executor, data, .. } => {
                match executor.compute_charts(data, &options) {
                    Ok(result) => {
                        let (charts, passes) = result.into_parts();
                        let adapter = gpu_adapter_name(executor);
                        ChartsOutcome::Gpu {
                            charts,
                            passes,
                            adapter,
                        }
                    }
                    Err(err) if should_fallback_to_cpu(requested_backend, &err) => {
                        let cpu_data = data.to_mesh_data(executor.context())?;
                        let charts = wgmesh_cpu::charts::compute_charts(&cpu_data, &options)?;
                        ChartsOutcome::Fallback { cpu_data, charts }
                    }
                    Err(err) => return Err(err),
                }
            }
        };
        let elapsed = started.elapsed();
        match outcome {
            ChartsOutcome::Cpu(charts) => {
                self.charts = Some(charts);
                Ok(OpStats::new(Backend::Cpu, None, 1, 0, elapsed))
            }
            ChartsOutcome::Gpu {
                charts,
                passes,
                adapter,
            } => {
                self.charts = Some(charts);
                Ok(OpStats::new(
                    self.effective_backend,
                    adapter,
                    passes.stages(),
                    passes.dispatches(),
                    elapsed,
                ))
            }
            ChartsOutcome::Fallback { cpu_data, charts } => {
                self.storage = MeshStorage::Cpu(cpu_data);
                self.effective_backend = Backend::Cpu;
                self.clear_cache();
                self.charts = Some(charts);
                Ok(OpStats::new(Backend::Cpu, None, 1, 0, elapsed))
            }
        }
    }

    /// Returns the chart partition cached by the last successful
    /// [`Mesh::compute_charts`] or `Mesh::uv_unwrap` call.
    ///
    /// This accessor never computes charts implicitly. Mutating operations,
    /// [`Mesh::clear_cache`] and [`Backend::Auto`] GPU-to-CPU fallbacks clear
    /// the cached charts.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when no chart partition has been
    /// computed or cached.
    pub fn charts(&self) -> Result<&ChartData> {
        self.charts.as_ref().ok_or_else(|| {
            WgMeshError::invalid_input("compute_charts must be called before charts")
        })
    }

    /// Removes degenerate faces, computes charts and unwraps UVs in place.
    ///
    /// This is the reference-compatible default UV unwrap flow. All options are
    /// validated before any mutation; invalid options leave the mesh, its
    /// backend, its caches and the chart cache unchanged. The flow then:
    ///
    /// 1. Removes degenerate faces in place with the fixed default
    ///    [`RemoveDegenerateOptions`] using the mesh's backend policy. This
    ///    compacts vertices, drops unreferenced vertices, mutates the mesh and
    ///    clears all caches. The cleanup arithmetic is WgMesh's existing CPU/GPU
    ///    arithmetic (extension E7) and is not an exact reference cleanup parity
    ///    claim.
    /// 2. Computes charts on the cleaned mesh with `options.compute_charts()`
    ///    using [`Mesh::compute_charts`] policy, populating the chart cache.
    /// 3. Reads the cleaned mesh positions/faces (a validated readback for GPU
    ///    storage) and runs [`wgmesh_uv::uv_unwrap_with_charts`] with the
    ///    cached chart partition and `options`.
    ///
    /// If a later phase fails after cleanup, the error is propagated and the
    /// mesh remains in the consistent cleaned state; this in-place cleanup
    /// behavior is part of the public contract. For a non-mutating extension
    /// path that does its own normal-cone charting without cleanup, use
    /// [`uv_unwrap_robust`](crate::uv_unwrap_robust) instead.
    ///
    /// Combined statistics report the final effective backend, the final GPU
    /// adapter name (`None` for CPU), `cleanup.stages() + chart stages + 1`
    /// for the xatlas/assembly host stage, `cleanup dispatches + chart
    /// dispatches`, and elapsed time covering the whole call. An empty cleaned
    /// mesh still returns a valid empty [`UvUnwrapResult`] with chart count 0,
    /// zero atlas dimensions and the accumulated statistics.
    ///
    /// # Errors
    ///
    /// Propagates [`WgMeshError::InvalidInput`] for invalid options, cleanup
    /// errors, chart computation errors and UV unwrap validation errors, and
    /// propagates xatlas or readback errors from the later phases.
    #[cfg(feature = "xatlas")]
    pub fn uv_unwrap(&mut self, options: UvUnwrapOptions) -> Result<UvUnwrapResult> {
        options.validate()?;
        let started = Instant::now();
        let cleanup_stats = self.remove_degenerate_faces(RemoveDegenerateOptions::default())?;
        let chart_stats = self.compute_charts(options.compute_charts())?;
        let charts = self.charts.as_ref().ok_or_else(|| {
            WgMeshError::InternalError(ErrorDetail::new("chart cache missing after compute_charts"))
        })?;
        let data = match &self.storage {
            MeshStorage::Cpu(mesh_data) => wgmesh_uv::uv_unwrap_with_charts(
                mesh_data.positions(),
                mesh_data.faces(),
                charts,
                &options,
            )?,
            MeshStorage::Gpu { executor, data, .. } => {
                let cpu_data = data.to_mesh_data(executor.context())?;
                wgmesh_uv::uv_unwrap_with_charts(
                    cpu_data.positions(),
                    cpu_data.faces(),
                    charts,
                    &options,
                )?
            }
        };
        let adapter = match &self.storage {
            MeshStorage::Cpu(_) => None,
            MeshStorage::Gpu { executor, .. } => gpu_adapter_name(executor),
        };
        let stages = cleanup_stats
            .stages()
            .saturating_add(chart_stats.stages())
            .saturating_add(1);
        let dispatches = cleanup_stats
            .dispatches()
            .saturating_add(chart_stats.dispatches());
        let stats = OpStats::new(
            self.effective_backend,
            adapter,
            stages,
            dispatches,
            started.elapsed(),
        );
        Ok(UvUnwrapResult::new(data, stats))
    }

    /// Simplifies the mesh toward `options.target_faces()` using QEM.
    ///
    /// The default target (`usize::MAX`) is a no-op that preserves the
    /// original vertex buffer, unreferenced vertices and face order, except
    /// that repeated-index faces are dropped by the underlying helper before
    /// the target check. GPU-backed meshes execute the GPU QEM pipeline; an
    /// [`Backend::Auto`] mesh may switch permanently to CPU storage if the GPU
    /// operation hits an unsupported or device-limit preflight failure.
    ///
    /// # Errors
    ///
    /// Propagates [`wgmesh_core::WgMeshError::InvalidInput`] for invalid
    /// options, output validation errors for CPU execution, and GPU executor
    /// errors for explicit GPU requests. On failure the mesh, its backend and
    /// its caches are left unchanged.
    pub fn simplify(&mut self, options: SimplifyOptions) -> Result<OpStats> {
        self.run_op(
            |data| ops::simplify(data, &options),
            |executor, data| executor.simplify(data, &options),
        )
    }

    /// Removes faces selected by `face_mask` and compacts surviving vertices.
    ///
    /// `face_mask[i] == true` drops face `i`; surviving faces keep input order
    /// and surviving vertices are renumbered by ascending old index. This
    /// polarity matches the reference documented contract; the reference path
    /// keeps `true` entries internally
    /// and therefore uses the opposite internal convention.
    ///
    /// # Errors
    ///
    /// Returns [`wgmesh_core::WgMeshError::InvalidInput`] when
    /// `face_mask.len()` differs from [`Mesh::num_faces`], and propagates
    /// output validation errors for CPU execution or GPU executor errors for
    /// explicit GPU requests. On failure the mesh and its caches are left
    /// unchanged.
    pub fn remove_faces(&mut self, face_mask: &[bool]) -> Result<OpStats> {
        self.run_op(
            |data| ops::remove_faces(data, face_mask),
            |executor, data| executor.remove_faces(data, face_mask),
        )
    }

    /// Removes vertices not referenced by any face.
    ///
    /// # Errors
    ///
    /// Propagates output validation errors for CPU execution or GPU executor
    /// errors for explicit GPU requests; on failure the mesh and its caches
    /// are left unchanged.
    pub fn remove_unreferenced_vertices(&mut self) -> Result<OpStats> {
        self.run_op(ops::remove_unreferenced_vertices, |executor, data| {
            executor.remove_unreferenced_vertices(data)
        })
    }

    /// Removes duplicate faces (by unordered vertex-index triple), keeping the
    /// first occurrence and winding, then compacts unreferenced vertices.
    ///
    /// # Errors
    ///
    /// Propagates output validation errors for CPU execution or GPU executor
    /// errors for explicit GPU requests; on failure the mesh and its caches
    /// are left unchanged.
    pub fn remove_duplicate_faces(&mut self) -> Result<OpStats> {
        self.run_op(ops::remove_duplicate_faces, |executor, data| {
            executor.remove_duplicate_faces(data)
        })
    }

    /// Removes repeated-index and degenerate faces according to `options`.
    ///
    /// # Errors
    ///
    /// Propagates option validation errors and, depending on the effective
    /// backend, output validation or GPU executor errors. On failure the mesh
    /// and its caches are left unchanged.
    pub fn remove_degenerate_faces(&mut self, options: RemoveDegenerateOptions) -> Result<OpStats> {
        self.run_op(
            |data| ops::remove_degenerate_faces(data, &options),
            |executor, data| executor.remove_degenerate_faces(data, &options),
        )
    }

    /// Closes boundary loops below `options.max_hole_perimeter()` with a
    /// centroid fan.
    ///
    /// Centroid vertices are appended to the vertex buffer; output is not
    /// compacted.
    ///
    /// # Errors
    ///
    /// Propagates option validation errors and, depending on the effective
    /// backend, output validation or GPU executor errors. On failure the mesh
    /// and its caches are left unchanged.
    pub fn fill_holes(&mut self, options: FillHolesOptions) -> Result<OpStats> {
        self.run_op(
            |data| ops::fill_holes(data, &options),
            |executor, data| executor.fill_holes(data, &options),
        )
    }

    /// Splits vertices to repair non-manifold edges, keeping every
    /// non-degenerate face.
    ///
    /// Repeated-index faces are dropped by the underlying helper before repair.
    ///
    /// # Errors
    ///
    /// Propagates output validation errors for CPU execution or GPU executor
    /// errors for explicit GPU requests; on failure the mesh and its caches
    /// are left unchanged.
    pub fn repair_non_manifold_edges(&mut self) -> Result<OpStats> {
        self.run_op(ops::repair_non_manifold_edges, |executor, data| {
            executor.repair_non_manifold_edges(data)
        })
    }

    /// Drops faces beyond the first two incident to each non-manifold edge
    /// and compacts surviving vertices.
    ///
    /// # Errors
    ///
    /// Propagates output validation errors for CPU execution or GPU executor
    /// errors for explicit GPU requests; on failure the mesh and its caches
    /// are left unchanged.
    pub fn remove_non_manifold_faces(&mut self) -> Result<OpStats> {
        self.run_op(ops::remove_non_manifold_faces, |executor, data| {
            executor.remove_non_manifold_faces(data)
        })
    }

    /// Drops manifold-connected components whose total triangle area is below
    /// `options.min_area()` (squared length units), then compacts surviving
    /// vertices.
    ///
    /// # Errors
    ///
    /// Propagates option validation errors and, depending on the effective
    /// backend, output validation or GPU executor errors. On failure the mesh
    /// and its caches are left unchanged.
    pub fn remove_small_connected_components(
        &mut self,
        options: RemoveSmallComponentsOptions,
    ) -> Result<OpStats> {
        self.run_op(
            |data| ops::remove_small_connected_components(data, &options),
            |executor, data| executor.remove_small_connected_components(data, &options),
        )
    }

    /// Makes face winding consistent across manifold adjacency, anchored at
    /// each component's minimum-index face; vertices are not compacted.
    ///
    /// Repeated-index faces are dropped by the underlying helper.
    ///
    /// # Errors
    ///
    /// Propagates output validation errors for CPU execution or GPU executor
    /// errors for explicit GPU requests; on failure the mesh and its caches
    /// are left unchanged.
    pub fn unify_face_orientations(&mut self) -> Result<OpStats> {
        self.run_op(ops::unify_face_orientations, |executor, data| {
            executor.unify_face_orientations(data)
        })
    }

    /// Remeshes the surface with narrow-band dual contouring.
    ///
    /// `options` are validated and the mesh must contain at least one vertex
    /// and one face before any work is dispatched; invalid options or an empty
    /// mesh return [`WgMeshError::InvalidInput`] and leave the mesh unchanged.
    /// CPU-backed meshes run the CPU reference pipeline. GPU-backed meshes run
    /// the GPU pipeline; under [`Backend::Auto`], an unsupported or
    /// device-limit preflight failure converts the mesh to CPU storage
    /// permanently and reports CPU statistics. An explicit [`Backend::Gpu`]
    /// request returns the GPU error instead of falling back.
    ///
    /// On success the mesh payload is replaced, vertex and face counts are
    /// updated, every cache (geometry, connectivity and GPU BVH) is cleared,
    /// and subsequent queries observe the remeshed surface.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] for invalid options or an empty
    /// mesh, validates the remeshed output, and propagates CPU or GPU remesh
    /// errors. On failure the mesh, its backend and its caches are left
    /// unchanged.
    pub fn remesh(&mut self, options: RemeshOptions) -> Result<OpStats> {
        options.validate()?;
        if self.num_vertices() == 0 || self.num_faces() == 0 {
            return Err(WgMeshError::invalid_input(
                "remesh requires a non-empty mesh",
            ));
        }
        self.run_op(
            |data| ops::remesh(data, &options),
            |executor, data| executor.remesh(data, &options),
        )
    }

    /// Traces rays through the mesh and returns one hit or miss record per ray.
    ///
    /// Inputs are validated before any BVH is built or dispatched: origins and
    /// directions must have equal lengths, every value must be finite, each
    /// direction must be non-zero, and the miss position
    /// `origin + 1000 * direction` must stay finite on every axis. An empty
    /// query returns an empty result without building or dispatching a BVH.
    /// Hits follow the locked lower-face-id tie policy; misses report
    /// `face_id = None`, depth `1000.0` and the sentinel miss position.
    ///
    /// CPU-backed meshes lazily build and cache the CPU reference BVH; the
    /// build is included in the first query's elapsed time. GPU-backed
    /// meshes lazily build and cache a GPU BVH; the first query includes the
    /// build stages and dispatches in its statistics. Under [`Backend::Auto`],
    /// an unsupported or device-limit preflight failure switches the mesh to
    /// CPU storage permanently, clears all caches and returns CPU statistics.
    /// An explicit [`Backend::Gpu`] request returns the GPU error instead.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] for invalid ray inputs or a mesh
    /// without triangles, and propagates BVH build, query and readback errors.
    /// On failure the mesh, its backend and its caches are left unchanged.
    pub fn ray_trace(
        &mut self,
        origins: &[[f32; 3]],
        directions: &[[f32; 3]],
    ) -> Result<RayTraceResult> {
        let started = Instant::now();
        validate_ray_inputs(origins, directions)?;
        let requested = self.requested_backend;
        let effective = self.effective_backend;
        let outcome = match &mut self.storage {
            MeshStorage::Cpu(data) => {
                require_query_mesh(data.num_vertices(), data.num_faces())?;
                QueryOutcome::Ready(cpu_ray_trace(
                    data,
                    &mut self.cpu_bvh,
                    origins,
                    directions,
                    started,
                )?)
            }
            MeshStorage::Gpu {
                executor,
                data,
                bvh,
            } => {
                require_query_mesh(data.vertex_count() as usize, data.face_count() as usize)?;
                if origins.is_empty() {
                    return empty_gpu_ray_result(executor, effective, started);
                }
                match gpu_ray_trace(executor, data, bvh, origins, directions, effective, started) {
                    Ok(result) => QueryOutcome::Ready(result),
                    Err(err) if should_fallback_to_cpu(requested, &err) => {
                        let cpu_data = data.to_mesh_data(executor.context())?;
                        let mut cache = None;
                        let result =
                            cpu_ray_trace(&cpu_data, &mut cache, origins, directions, started)?;
                        QueryOutcome::Fallback { cpu_data, result }
                    }
                    Err(err) => return Err(err),
                }
            }
        };
        Ok(self.finish_query(outcome))
    }

    /// Returns unsigned distances, closest face ids and optional UVW
    /// coordinates for every query point.
    ///
    /// Every point must have finite coordinates; the mesh must contain at
    /// least one triangle. An empty query returns an empty result without
    /// building or dispatching a BVH. Distances are unbounded and exact ties
    /// select the lower original face id. UVW entries are present if and only
    /// if `options.return_uvw()` is set. Query coordinates and CPU mesh vertex
    /// coordinates must stay within the safe distance-query range
    /// (`|coordinate| <= 1e18`) so `f32` squared-distance arithmetic stays
    /// finite; outputs are validated to be finite before returning.
    ///
    /// CPU-backed meshes lazily build and cache the CPU reference BVH; the
    /// build is included in the first query's elapsed time. GPU-backed
    /// meshes lazily build and cache a GPU BVH, with build stages and
    /// dispatches included in the first query's statistics. Under
    /// [`Backend::Auto`], an unsupported or device-limit preflight failure
    /// switches the mesh to CPU storage permanently, clears all caches and
    /// returns CPU statistics; an explicit [`Backend::Gpu`] request returns the
    /// error instead.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] for non-finite or out-of-range
    /// points, CPU mesh vertices outside the distance-query coordinate range,
    /// or a mesh without triangles; returns [`WgMeshError::InternalError`] if
    /// a computed distance or UVW value is non-finite; and propagates BVH
    /// build, query and readback errors. On failure the mesh, its backend and
    /// its caches are left unchanged.
    pub fn unsigned_distance(
        &mut self,
        points: &[[f32; 3]],
        options: DistanceOptions,
    ) -> Result<DistanceResult> {
        let started = Instant::now();
        validate_query_points(points)?;
        let requested = self.requested_backend;
        let effective = self.effective_backend;
        let outcome = match &mut self.storage {
            MeshStorage::Cpu(data) => {
                require_query_mesh(data.num_vertices(), data.num_faces())?;
                QueryOutcome::Ready(cpu_unsigned_distance(
                    data,
                    &mut self.cpu_bvh,
                    points,
                    options.return_uvw(),
                    started,
                )?)
            }
            MeshStorage::Gpu {
                executor,
                data,
                bvh,
            } => {
                require_query_mesh(data.vertex_count() as usize, data.face_count() as usize)?;
                if points.is_empty() {
                    return empty_gpu_distance_result(
                        executor,
                        effective,
                        options.return_uvw(),
                        started,
                    );
                }
                match gpu_unsigned_distance(
                    executor, data, bvh, points, options, effective, started,
                ) {
                    Ok(result) => QueryOutcome::Ready(result),
                    Err(err) if should_fallback_to_cpu(requested, &err) => {
                        let cpu_data = data.to_mesh_data(executor.context())?;
                        let mut cache = None;
                        let result = cpu_unsigned_distance(
                            &cpu_data,
                            &mut cache,
                            points,
                            options.return_uvw(),
                            started,
                        )?;
                        QueryOutcome::Fallback { cpu_data, result }
                    }
                    Err(err) => return Err(err),
                }
            }
        };
        Ok(self.finish_query(outcome))
    }

    /// Returns signed distances, closest face ids and optional UVW coordinates
    /// for every query point.
    ///
    /// Every point must have finite coordinates; the mesh must contain at
    /// least one triangle. An empty query returns an empty result without
    /// building or dispatching a BVH. `options.mode()` selects Watertight
    /// (averaged nearby unit normals) or RayStab (32 Fibonacci-lattice rays in
    /// both directions) signing, and UVW entries are present if and only if
    /// `options.return_uvw()` is set. Query coordinates and CPU mesh vertex
    /// coordinates must stay within the safe distance-query range
    /// (`|coordinate| <= 1e18`) so `f32` squared-distance arithmetic stays
    /// finite; outputs are validated to be finite before returning.
    ///
    /// CPU-backed meshes lazily build and cache the CPU reference BVH; the
    /// build is included in the first query's elapsed time. GPU-backed
    /// meshes lazily build and cache a GPU BVH, with build stages and
    /// dispatches included in the first query's statistics. Under
    /// [`Backend::Auto`], an unsupported or device-limit preflight failure
    /// switches the mesh to CPU storage permanently, clears all caches and
    /// returns CPU statistics; an explicit [`Backend::Gpu`] request returns the
    /// error instead.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] for non-finite or out-of-range
    /// points, CPU mesh vertices outside the distance-query coordinate range,
    /// or a mesh without triangles; returns [`WgMeshError::InternalError`] if
    /// a computed distance or UVW value is non-finite; and propagates BVH
    /// build, query and readback errors. On failure the mesh, its backend and
    /// its caches are left unchanged.
    pub fn signed_distance(
        &mut self,
        points: &[[f32; 3]],
        options: SignedDistanceOptions,
    ) -> Result<DistanceResult> {
        let started = Instant::now();
        validate_query_points(points)?;
        let requested = self.requested_backend;
        let effective = self.effective_backend;
        let outcome = match &mut self.storage {
            MeshStorage::Cpu(data) => {
                require_query_mesh(data.num_vertices(), data.num_faces())?;
                QueryOutcome::Ready(cpu_signed_distance(
                    data,
                    &mut self.cpu_bvh,
                    points,
                    options,
                    started,
                )?)
            }
            MeshStorage::Gpu {
                executor,
                data,
                bvh,
            } => {
                require_query_mesh(data.vertex_count() as usize, data.face_count() as usize)?;
                if points.is_empty() {
                    return empty_gpu_distance_result(
                        executor,
                        effective,
                        options.return_uvw(),
                        started,
                    );
                }
                match gpu_signed_distance(executor, data, bvh, points, options, effective, started)
                {
                    Ok(result) => QueryOutcome::Ready(result),
                    Err(err) if should_fallback_to_cpu(requested, &err) => {
                        let cpu_data = data.to_mesh_data(executor.context())?;
                        let mut cache = None;
                        let result =
                            cpu_signed_distance(&cpu_data, &mut cache, points, options, started)?;
                        QueryOutcome::Fallback { cpu_data, result }
                    }
                    Err(err) => return Err(err),
                }
            }
        };
        Ok(self.finish_query(outcome))
    }

    /// Applies a query outcome, committing a sticky GPU-to-CPU fallback when
    /// needed.
    fn finish_query<T>(&mut self, outcome: QueryOutcome<T>) -> T {
        match outcome {
            QueryOutcome::Ready(result) => result,
            QueryOutcome::Fallback { cpu_data, result } => {
                self.storage = MeshStorage::Cpu(cpu_data);
                self.effective_backend = Backend::Cpu;
                self.clear_cache();
                result
            }
        }
    }

    fn run_op<C, G>(&mut self, cpu_op: C, gpu_op: G) -> Result<OpStats>
    where
        C: FnOnce(&MeshData) -> Result<MeshData>,
        G: FnOnce(&mut GpuExecutor, &GpuMeshData) -> Result<GpuOpResult>,
    {
        let started = Instant::now();
        let requested_backend = self.requested_backend;
        let next = match &mut self.storage {
            MeshStorage::Cpu(data) => {
                let next = cpu_op(data)?;
                next.validate()?;
                NextState::Cpu(next)
            }
            MeshStorage::Gpu {
                executor,
                data,
                bvh: _,
            } => match gpu_op(executor, data) {
                Ok(result) => {
                    let (next, passes) = result.into_parts();
                    let adapter = gpu_adapter_name(executor);
                    NextState::Gpu {
                        data: next,
                        passes,
                        adapter,
                    }
                }
                Err(err) if should_fallback_to_cpu(requested_backend, &err) => {
                    let cpu_data = data.to_mesh_data(executor.context())?;
                    let next = cpu_op(&cpu_data)?;
                    next.validate()?;
                    NextState::Cpu(next)
                }
                Err(err) => return Err(err),
            },
        };
        let elapsed = started.elapsed();
        match next {
            NextState::Cpu(data) => {
                self.storage = MeshStorage::Cpu(data);
                self.effective_backend = Backend::Cpu;
                self.clear_cache();
                Ok(OpStats::new(Backend::Cpu, None, 1, 0, elapsed))
            }
            NextState::Gpu {
                data,
                passes,
                adapter,
            } => {
                match &mut self.storage {
                    MeshStorage::Gpu { data: stored, .. } => *stored = data,
                    MeshStorage::Cpu(_) => {
                        return Err(WgMeshError::InternalError(ErrorDetail::new(
                            "GPU operation result without GPU storage",
                        )));
                    }
                }
                self.clear_cache();
                self.release_gpu_memory()?;
                Ok(OpStats::new(
                    self.effective_backend,
                    adapter,
                    passes.stages(),
                    passes.dispatches(),
                    elapsed,
                ))
            }
        }
    }
}

/// Query outcome that may commit a sticky GPU-to-CPU fallback.
enum QueryOutcome<T> {
    Ready(T),
    Fallback { cpu_data: MeshData, result: T },
}

/// Outcome of a connectivity computation before it is committed to the mesh.
enum ConnectivityOutcome {
    Ready(Connectivity),
    Fallback {
        cpu_data: MeshData,
        connectivity: Connectivity,
    },
}

/// Data produced when geometry computation falls back from GPU to CPU.
struct GeometryFallback {
    cpu_data: MeshData,
    connectivity: Connectivity,
    geometry: Geometry,
}

/// Outcome of a geometry computation before it is committed to the mesh.
enum GeometryOutcome {
    Ready(Geometry),
    Fallback(Box<GeometryFallback>),
}

/// Outcome of a chart computation stage before it is committed to the mesh.
enum ChartsOutcome {
    Cpu(ChartData),
    Gpu {
        charts: ChartData,
        passes: PassStats,
        adapter: Option<String>,
    },
    Fallback {
        cpu_data: MeshData,
        charts: ChartData,
    },
}

/// Next mesh state produced by [`Mesh::run_op`].
enum NextState {
    Cpu(MeshData),
    Gpu {
        data: GpuMeshData,
        passes: PassStats,
        adapter: Option<String>,
    },
}

pub(crate) fn gpu_adapter_name(executor: &GpuExecutor) -> Option<String> {
    executor
        .context()
        .adapter_info()
        .ok()
        .map(|info| info.name.clone())
}

impl fmt::Debug for Mesh {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mesh")
            .field("backend", &self.effective_backend)
            .field("vertices", &self.num_vertices())
            .field("faces", &self.num_faces())
            .field("geometry_cached", &self.geometry.is_some())
            .field("connectivity_cached", &self.connectivity.is_some())
            .field("charts_cached", &self.charts.is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests;
