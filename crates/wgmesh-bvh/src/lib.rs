//! BVH implementations for WgMesh.
//!
//! This crate is an internal implementation detail. Use the `wgmesh` facade
//! for the supported public API.
//!
//! The CPU reference BVH builds a deterministic median-split tree over
//! borrowed `(vertices, faces)` buffers and answers closest-point, ray,
//! unsigned-distance, and signed-distance queries. All query results use
//! the lowest original face id on exact distance/depth ties, matching the
//! locked WgMesh determinism policy; the full reference semantics and
//! documented extensions are in the `cpu` module docs.

#![forbid(unsafe_code)]

mod cpu;

pub use cpu::{ClosestPoint, DistanceHit, MeshBvh, RayHit};
pub use wgmesh_core::SignedDistanceMode;
