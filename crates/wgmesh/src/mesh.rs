//! Mesh handle: backend policy, storage, lazy caches and CPU operations.

use std::fmt;
use std::time::Instant;

use wgmesh_core::{
    Backend, Connectivity, FillHolesOptions, Geometry, MeshData, OpStats, RemoveDegenerateOptions,
    RemoveSmallComponentsOptions, Result, SimplifyOptions, WgMeshError, connectivity, geometry,
};
use wgmesh_cpu::ops;
use wgmesh_gpu::GpuContext;

use crate::backend::resolve_mesh_backend;

/// Backing storage for a [`Mesh`].
///
/// M1 stores validated CPU mesh data; GPU buffers arrive with the M2 GPU mesh
/// pipelines.
enum MeshStorage {
    Cpu(MeshData),
}

/// High-level mesh handle with backend policy and lazy analysis caches.
///
/// A `Mesh` owns validated [`MeshData`] and tracks the backend originally
/// requested by the caller alongside the effective backend that executed
/// operations. Geometry and connectivity are computed lazily and cached until
/// the next mutation or [`Mesh::clear_cache`].
///
/// `Mesh` is `Send + Sync + Debug` and intentionally does not implement `Clone`
/// or `PartialEq`: cloning or comparing a mesh is expensive and, once GPU
/// storage exists, requires explicit conversions rather than implicit copies.
///
/// In M1 all operations run on the CPU. `Backend::Auto` resolves to
/// `Backend::Cpu`, and explicit `Backend::Gpu(_)` requests fail until M2 adds
/// GPU mesh pipelines. Backend selection is documented on
/// [`wgmesh_core::Backend`].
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
    /// Creates a CPU-backed mesh from flat vertex-coordinate and face-index slices.
    ///
    /// `vertices` holds packed `xyz` triples and `faces` holds packed `ijk`
    /// triples. Inputs are validated with [`MeshData::from_flat`] before the
    /// backend request is resolved.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when either slice length is not a
    /// multiple of three or a coordinate is non-finite,
    /// [`WgMeshError::IndexOutOfBounds`] when a face references a missing
    /// vertex, and [`WgMeshError::LimitExceeded`] when a collection exceeds
    /// `u32::MAX` elements. Propagates backend resolution errors from
    /// [`Mesh::from_mesh_data`].
    pub fn from_cpu(ctx: &GpuContext, vertices: &[f32], faces: &[u32]) -> Result<Self> {
        let data = MeshData::from_flat(vertices, faces)?;
        Self::from_mesh_data(ctx, data)
    }

    /// Creates a mesh from owned, validated-when-needed [`MeshData`].
    ///
    /// `data` is validated with [`MeshData::validate`] and the effective backend
    /// is resolved from `ctx` before any state is constructed.
    ///
    /// # Errors
    ///
    /// Propagates [`MeshData::validate`] errors for invalid mesh data, and
    /// returns [`WgMeshError::BackendUnsupported`] or [`WgMeshError::NoAdapter`]
    /// when a GPU backend is requested (see [`Mesh::from_cpu`] and the crate
    /// backend policy).
    pub fn from_mesh_data(ctx: &GpuContext, data: MeshData) -> Result<Self> {
        data.validate()?;
        let requested_backend = ctx.requested_backend();
        let effective_backend = resolve_mesh_backend(requested_backend, ctx.backend())?;
        Ok(Self {
            storage: MeshStorage::Cpu(data),
            requested_backend,
            effective_backend,
            geometry: None,
            connectivity: None,
        })
    }

    /// Returns a cloned copy of the CPU mesh data.
    ///
    /// The clone is explicit because mesh transfer may become a GPU readback
    /// once GPU storage exists; M1 always succeeds.
    ///
    /// # Errors
    ///
    /// Currently infallible; the `Result` preserves the future GPU readback
    /// error path.
    pub fn to_cpu(&self) -> Result<MeshData> {
        Ok(self.data().clone())
    }

    /// Returns the number of vertices in the mesh.
    pub fn num_vertices(&self) -> usize {
        self.data().num_vertices()
    }

    /// Returns the number of triangles in the mesh.
    pub fn num_faces(&self) -> usize {
        self.data().num_faces()
    }

    /// Returns `true` when the mesh has no vertices and no faces.
    pub fn is_empty(&self) -> bool {
        self.data().is_empty()
    }

    /// Returns the effective backend that executes operations on this mesh.
    ///
    /// In M1 this is always [`Backend::Cpu`], including meshes created with a
    /// context whose requested backend is [`Backend::Auto`] and that selected
    /// a GPU adapter. A context that explicitly requests [`Backend::Gpu`]
    /// cannot create a mesh in M1.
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
    /// every successful mutation.
    pub fn clear_cache(&mut self) {
        self.geometry = None;
        self.connectivity = None;
    }

    /// Returns cached face/vertex geometry, computing it if necessary.
    ///
    /// Face areas use squared length units, face normals are unit vectors in
    /// face order, and vertex normals are area-weighted unit vectors in vertex
    /// order. Computing geometry also ensures the connectivity cache is
    /// populated.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`connectivity::compute`] and
    /// [`geometry::compute_with_connectivity`]; the cache remains empty on
    /// failure.
    pub fn geometry(&mut self) -> Result<&Geometry> {
        if self.geometry.is_none() {
            let _ = self.connectivity()?;
            let data = self.data();
            let connectivity = self.connectivity.as_ref().ok_or_else(|| {
                WgMeshError::InternalError("connectivity cache missing after compute".into())
            })?;
            let computed = geometry::compute_with_connectivity(data, connectivity)?;
            self.geometry = Some(computed);
        }
        self.geometry.as_ref().ok_or_else(|| {
            WgMeshError::InternalError("geometry cache missing after compute".into())
        })
    }

    /// Returns cached connectivity/adjacency data, computing it if necessary.
    ///
    /// Edges are canonically oriented as `[min, max]` and sorted by that key;
    /// CSR rows and adjacency pairs are in ascending id order.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`connectivity::compute`]; the cache remains
    /// empty on failure.
    pub fn connectivity(&mut self) -> Result<&Connectivity> {
        if self.connectivity.is_none() {
            let data = self.data();
            let computed = connectivity::compute(data)?;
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
    /// the target check.
    ///
    /// # Errors
    ///
    /// Propagates [`wgmesh_core::WgMeshError::InvalidInput`] for invalid
    /// options and validation errors for the produced mesh. On failure the
    /// mesh and its caches are left unchanged.
    pub fn simplify(&mut self, options: SimplifyOptions) -> Result<OpStats> {
        self.run_op(|data| ops::simplify(data, &options))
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
    /// output validation errors. On failure the mesh and its caches are left
    /// unchanged.
    pub fn remove_faces(&mut self, face_mask: &[bool]) -> Result<OpStats> {
        self.run_op(|data| ops::remove_faces(data, face_mask))
    }

    /// Removes vertices not referenced by any face.
    ///
    /// # Errors
    ///
    /// Propagates output validation errors; on failure the mesh and its caches
    /// are left unchanged.
    pub fn remove_unreferenced_vertices(&mut self) -> Result<OpStats> {
        self.run_op(ops::remove_unreferenced_vertices)
    }

    /// Removes duplicate faces (by unordered vertex-index triple), keeping the
    /// first occurrence and winding, then compacts unreferenced vertices.
    ///
    /// # Errors
    ///
    /// Propagates output validation errors; on failure the mesh and its caches
    /// are left unchanged.
    pub fn remove_duplicate_faces(&mut self) -> Result<OpStats> {
        self.run_op(ops::remove_duplicate_faces)
    }

    /// Removes repeated-index and degenerate faces according to `options`.
    ///
    /// # Errors
    ///
    /// Propagates option validation errors and output validation errors. On
    /// failure the mesh and its caches are left unchanged.
    pub fn remove_degenerate_faces(&mut self, options: RemoveDegenerateOptions) -> Result<OpStats> {
        self.run_op(|data| ops::remove_degenerate_faces(data, &options))
    }

    /// Closes boundary loops below `options.max_hole_perimeter()` with a
    /// centroid fan.
    ///
    /// Centroid vertices are appended to the vertex buffer; output is not
    /// compacted.
    ///
    /// # Errors
    ///
    /// Propagates option validation errors and output validation errors. On
    /// failure the mesh and its caches are left unchanged.
    pub fn fill_holes(&mut self, options: FillHolesOptions) -> Result<OpStats> {
        self.run_op(|data| ops::fill_holes(data, &options))
    }

    /// Splits vertices to repair non-manifold edges, keeping every
    /// non-degenerate face.
    ///
    /// Repeated-index faces are dropped by the underlying helper before repair.
    ///
    /// # Errors
    ///
    /// Propagates output validation errors; on failure the mesh and its caches
    /// are left unchanged.
    pub fn repair_non_manifold_edges(&mut self) -> Result<OpStats> {
        self.run_op(ops::repair_non_manifold_edges)
    }

    /// Drops faces beyond the first two incident to each non-manifold edge
    /// and compacts surviving vertices.
    ///
    /// # Errors
    ///
    /// Propagates output validation errors; on failure the mesh and its caches
    /// are left unchanged.
    pub fn remove_non_manifold_faces(&mut self) -> Result<OpStats> {
        self.run_op(ops::remove_non_manifold_faces)
    }

    /// Drops manifold-connected components whose total triangle area is below
    /// `options.min_area()` (squared length units), then compacts surviving
    /// vertices.
    ///
    /// # Errors
    ///
    /// Propagates option validation errors and output validation errors. On
    /// failure the mesh and its caches are left unchanged.
    pub fn remove_small_connected_components(
        &mut self,
        options: RemoveSmallComponentsOptions,
    ) -> Result<OpStats> {
        self.run_op(|data| ops::remove_small_connected_components(data, &options))
    }

    /// Makes face winding consistent across manifold adjacency, anchored at
    /// each component's minimum-index face; vertices are not compacted.
    ///
    /// Repeated-index faces are dropped by the underlying helper.
    ///
    /// # Errors
    ///
    /// Propagates output validation errors; on failure the mesh and its caches
    /// are left unchanged.
    pub fn unify_face_orientations(&mut self) -> Result<OpStats> {
        self.run_op(ops::unify_face_orientations)
    }

    fn data(&self) -> &MeshData {
        match &self.storage {
            MeshStorage::Cpu(data) => data,
        }
    }

    fn run_op<F>(&mut self, op: F) -> Result<OpStats>
    where
        F: FnOnce(&MeshData) -> Result<MeshData>,
    {
        let started = Instant::now();
        let next = op(self.data())?;
        next.validate()?;
        self.storage = MeshStorage::Cpu(next);
        self.clear_cache();
        let elapsed = started.elapsed();
        Ok(OpStats::new(self.effective_backend, None, 1, 0, elapsed))
    }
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
