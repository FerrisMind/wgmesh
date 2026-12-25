//! UV charting and atlas generation for WgMesh.
//!
//! This crate is an internal implementation detail. Use the `wgmesh` facade
//! for the supported public API.
//!
//! # Features
//!
//! * `xatlas` (default): the `xatlas-rs-v2` backend, providing
//!   `uv_unwrap_with_charts`, `uv_unwrap_robust`, `UvAtlas` and the
//!   vertex-normal helpers.
//! * `uvunwrap`: the optional pure-Rust `uv_unwrap_uvunwrap` backend. Works
//!   with or without `xatlas`, so the crate can be built without the C++
//!   xatlas dependency via `default-features = false, features = ["uvunwrap"]`.

#![forbid(unsafe_code)]

#[cfg(feature = "xatlas")]
mod atlas;
#[cfg(feature = "xatlas")]
mod unwrap;
#[cfg(feature = "uvunwrap")]
mod uvunwrap_backend;
#[cfg(feature = "xatlas")]
mod xatlas_safe;

#[cfg(feature = "xatlas")]
pub use atlas::{UvAtlas, area_weighted_vertex_normals, uv_unwrap_robust, welded_vertex_normals};
#[cfg(feature = "xatlas")]
pub use unwrap::uv_unwrap_with_charts;
#[cfg(feature = "uvunwrap")]
pub use uvunwrap_backend::{Density, Options, Packing, uv_unwrap_uvunwrap};
