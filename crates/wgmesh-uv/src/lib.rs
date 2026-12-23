//! UV charting and atlas generation for WgMesh.

#![forbid(unsafe_code)]

mod atlas;

pub use atlas::{UvAtlas, area_weighted_vertex_normals, uv_unwrap_robust, welded_vertex_normals};
