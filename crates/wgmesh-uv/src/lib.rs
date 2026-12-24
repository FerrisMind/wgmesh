//! UV charting and atlas generation for WgMesh.

#![forbid(unsafe_code)]

mod atlas;
mod unwrap;
mod xatlas_safe;

pub use atlas::{UvAtlas, area_weighted_vertex_normals, uv_unwrap_robust, welded_vertex_normals};
pub use unwrap::uv_unwrap_with_charts;

#[allow(unused_imports)] // consumed by the default uv_unwrap assembly in a later task
pub(crate) use xatlas_safe::{AtlasInput, AtlasMeshOutput, AtlasOutput, AtlasVertex, run_atlas};
