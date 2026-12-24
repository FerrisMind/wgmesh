//! WgMesh public facade.
//!
//! The facade exposes the supported public surface: backend and error types,
//! [`GpuContext`], validated [`MeshData`] and geometry/connectivity analysis
//! types, chart and UV unwrap options and results, operation options and
//! statistics, the [`Mesh`] handle, the robust UV unwrap extension from
//! `wgmesh-uv`, and mesh file I/O re-exported as [`io`].
//!
//! # Cargo features
//!
//! - `serde` enables serialization/deserialization for the core value types
//!   that support it (currently [`MeshData`]).
//! - `uvunwrap` is an experimental optional feature that re-exports the
//!   dependency `uvunwrap` 0.3 integration
//!   ([`Density`], [`MeshInput`], [`UvunwrapOptions`], [`Packing`] and
//!   [`uv_unwrap_uvunwrap`]). These types are owned by the pre-1.0 dependency
//!   crate and are not covered by facade API stability guarantees; the
//!   deterministic [`uv_unwrap_robust`] and [`uv_unwrap_with_charts`] paths
//!   remain available without the feature.
//!
//! # Examples
//! ```
//! use wgmesh::{Backend, GpuContext, Mesh, SimplifyOptions};
//! let ctx = GpuContext::new(Backend::Cpu)?;
//! let vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
//! let faces = [0, 1, 2];
//! let mut mesh = Mesh::from_cpu(&ctx, &vertices, &faces)?;
//! let area = mesh.geometry()?.face_areas()[0];
//! assert!((area - 0.5).abs() < 1e-6);
//! let _stats = mesh.simplify(SimplifyOptions::default().with_target_faces(1))?;
//! let data = mesh.to_cpu()?;
//! assert_eq!(data.num_faces(), 1);
//! # Ok::<(), wgmesh::WgMeshError>(())
//! ```

#![forbid(unsafe_code)]

mod backend;
mod mesh;
mod queries;

pub use mesh::Mesh;
pub use wgmesh_core::{
    AdapterPreference, Backend, BoundaryLoops, ChartData, ChartOptions, ComponentIds,
    ComputeChartsOptions, Connectivity, Csr, DistanceOptions, DistanceResult, ErrorDetail,
    FillHolesOptions, Geometry, GpuFace, GpuVertex, MeshData, OpStats, PackOptions, RayTraceResult,
    RemeshGrid, RemeshOptions, RemoveDegenerateOptions, RemoveSmallComponentsOptions, Result,
    SignedDistanceMode, SignedDistanceOptions, SimplifyOptions, UvUnwrapData, UvUnwrapOptions,
    UvUnwrapResult, WgMeshError,
};
pub use wgmesh_gpu::GpuContext;
/// Mesh file I/O for OBJ, PLY and STL, re-exported from `wgmesh-io`.
pub use wgmesh_io as io;
#[cfg(feature = "uvunwrap")]
pub use wgmesh_uv::{Density, MeshInput, Options as UvunwrapOptions, Packing, uv_unwrap_uvunwrap};
pub use wgmesh_uv::{
    UvAtlas, area_weighted_vertex_normals, uv_unwrap_robust, uv_unwrap_with_charts,
    welded_vertex_normals,
};
