//! BVH implementations for WgMesh.

#![forbid(unsafe_code)]

mod cpu;

pub use cpu::{ClosestPoint, MeshBvh};
