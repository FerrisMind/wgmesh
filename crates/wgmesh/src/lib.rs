//! WgMesh public facade.
//!
//! The facade exposes the supported public surface: backend and error types,
//! [`GpuContext`], validated [`MeshData`] and geometry/connectivity analysis
//! types, operation options and statistics, the [`Mesh`] handle, and mesh file
//! I/O re-exported as [`io`].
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
    AdapterPreference, Backend, BoundaryLoops, ComponentIds, Connectivity, Csr, DistanceOptions,
    DistanceResult, FillHolesOptions, Geometry, GpuFace, GpuVertex, MeshData, OpStats,
    RayTraceResult, RemeshGrid, RemeshOptions, RemoveDegenerateOptions,
    RemoveSmallComponentsOptions, Result, SignedDistanceMode, SignedDistanceOptions,
    SimplifyOptions, WgMeshError,
};
pub use wgmesh_gpu::GpuContext;
/// Mesh file I/O for OBJ, PLY and STL, re-exported from `wgmesh-io`.
pub use wgmesh_io as io;
