//! UV charting and atlas generation for WgMesh.

#![forbid(unsafe_code)]

mod atlas;
mod unwrap;
#[cfg(feature = "uvunwrap")]
mod uvunwrap_backend;
mod xatlas_safe;

pub use atlas::{UvAtlas, area_weighted_vertex_normals, uv_unwrap_robust, welded_vertex_normals};
pub use unwrap::uv_unwrap_with_charts;
#[cfg(feature = "uvunwrap")]
pub use uvunwrap_backend::{Density, MeshInput, Options, Packing, uv_unwrap_uvunwrap};

#[allow(unused_imports)] // consumed by the default uv_unwrap assembly in a later task
pub(crate) use xatlas_safe::{AtlasInput, AtlasMeshOutput, AtlasOutput, AtlasVertex, run_atlas};
