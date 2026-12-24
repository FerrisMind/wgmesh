//! CPU reference backend for WgMesh.
//!
//! This crate is an internal implementation detail. Use the `wgmesh` facade
//! for the supported public API.

#![forbid(unsafe_code)]

pub mod bvh;
pub mod charts;
pub mod mesh_ops;
pub mod normal_cones;
pub mod ops;
pub mod qem;
pub mod remesh_dc;
