//! Mesh handle: backend policy, storage, lazy caches and mesh operations.

use std::fmt;
use std::time::Instant;

use wgmesh_core::{
    Backend, Connectivity, FillHolesOptions, Geometry, MeshData, OpStats, RemoveDegenerateOptions,
    RemoveSmallComponentsOptions, Result, SimplifyOptions, WgMeshError, connectivity, geometry,
};
use wgmesh_cpu::ops;
use wgmesh_gpu::GpuContext;
use wgmesh_gpu::mesh::{GpuExecutor, GpuMeshData, GpuOpResult, PassStats};

use crate::backend::{resolve_mesh_backend, should_fallback_to_cpu};

/// Backing storage for a [`Mesh`].
///
/// CPU-backed meshes own validated [`MeshData`]. GPU-backed meshes keep the
/// canonical `[f32; 4]`/`[u32; 4]` payload in GPU storage buffers alongside the
/// executor that owns the context, buffer pool and pipeline cache.
// The GPU variant owns the executor and GPU payload directly; boxing them would
// add indirection on the hot storage path for a facade that usually has a few
// meshes and already allocates device resources.
#[allow(clippy::large_enum_variant)]
enum MeshStorage {
    Cpu(MeshData),
    Gpu {
        executor: GpuExecutor,
        data: GpuMeshData,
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
    /// [`WgMeshError::BufferMapFailed`], [`WgMeshError::LimitExceeded`] or
    /// [`WgMeshError::InternalError`], and propagates [`MeshData::new`]
    /// validation errors if the GPU buffers hold invalid values. CPU storage
    /// is infallible.
    pub fn to_cpu(&self) -> Result<MeshData> {
        match &self.storage {
            MeshStorage::Cpu(data) => Ok(data.clone()),
            MeshStorage::Gpu { executor, data } => data.to_mesh_data(executor.context()),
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

    /// Drops cached connectivity and geometry so they are recomputed on demand.
    ///
    /// Mesh data is untouched. Caches are also cleared automatically after
    /// every successful mutation. Works for both CPU and GPU storage.
    pub fn clear_cache(&mut self) {
        self.geometry = None;
        self.connectivity = None;
    }

    /// Returns cached face/vertex geometry, computing it if necessary.
    ///
    /// Face areas use squared length units, face normals are unit vectors in
    /// face order, and vertex normals are area-weighted unit vectors in vertex
    /// order. Computing geometry also ensures the connectivity cache is
    /// populated. GPU-backed meshes compute geometry with the GPU pipeline and
    /// read back the validated CPU value.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`connectivity::compute`], GPU executor geometry
    /// or connectivity pipelines, and [`geometry::compute_with_connectivity`];
    /// the geometry cache remains empty on failure.
    pub fn geometry(&mut self) -> Result<&Geometry> {
        if self.geometry.is_none() {
            let _ = self.connectivity()?;
            let computed = match &mut self.storage {
                MeshStorage::Cpu(data) => {
                    let connectivity = self.connectivity.as_ref().ok_or_else(|| {
                        WgMeshError::InternalError(
                            "connectivity cache missing after compute".into(),
                        )
                    })?;
                    geometry::compute_with_connectivity(data, connectivity)?
                }
                MeshStorage::Gpu { executor, data } => executor.geometry(data)?,
            };
            self.geometry = Some(computed);
        }
        self.geometry.as_ref().ok_or_else(|| {
            WgMeshError::InternalError("geometry cache missing after compute".into())
        })
    }

    /// Returns cached connectivity/adjacency data, computing it if necessary.
    ///
    /// Edges are canonically oriented as `[min, max]` and sorted by that key;
    /// CSR rows and adjacency pairs are in ascending id order. GPU-backed
    /// meshes compute connectivity with the GPU pipeline and read back the
    /// validated CPU value.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`connectivity::compute`] or the GPU connectivity
    /// pipeline; the cache remains empty on failure.
    pub fn connectivity(&mut self) -> Result<&Connectivity> {
        if self.connectivity.is_none() {
            let computed = match &mut self.storage {
                MeshStorage::Cpu(data) => connectivity::compute(data)?,
                MeshStorage::Gpu { executor, data } => executor.connectivity(data)?,
            };
            self.connectivity = Some(computed);
        }
        self.connectivity.as_ref().ok_or_else(|| {
            WgMeshError::InternalError("connectivity cache missing after compute".into())
        })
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
            MeshStorage::Gpu { executor, data } => match gpu_op(executor, data) {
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
                        return Err(WgMeshError::InternalError(
                            "GPU operation result without GPU storage".into(),
                        ));
                    }
                }
                self.clear_cache();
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

/// Next mesh state produced by [`Mesh::run_op`].
enum NextState {
    Cpu(MeshData),
    Gpu {
        data: GpuMeshData,
        passes: PassStats,
        adapter: Option<String>,
    },
}

fn gpu_adapter_name(executor: &GpuExecutor) -> Option<String> {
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
            .finish()
    }
}
