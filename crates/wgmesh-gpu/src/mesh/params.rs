//! Uniform parameter layouts shared by mesh kernels.
//!
//! All layouts are 16-byte aligned, `Pod`/`Zeroable` and free of implicit
//! padding, so they can be uploaded directly with
//! [`BufferPool::upload_uniform`](crate::BufferPool::upload_uniform).

use bytemuck::{Pod, Zeroable};

use super::wgsl::MESH_WORKGROUP_SIZE;

/// Uniform parameters carrying mesh element counts.
///
/// Layout (16 bytes): `vertex_count`, `face_count`, `reserved0`, `reserved1`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct MeshParams {
    vertex_count: u32,
    face_count: u32,
    reserved0: u32,
    reserved1: u32,
}

impl MeshParams {
    /// Creates mesh parameters for `vertex_count` vertices and `face_count` faces.
    pub const fn new(vertex_count: u32, face_count: u32) -> Self {
        Self {
            vertex_count,
            face_count,
            reserved0: 0,
            reserved1: 0,
        }
    }

    /// Returns the number of vertices.
    pub const fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    /// Returns the number of faces.
    pub const fn face_count(&self) -> u32 {
        self.face_count
    }
}

/// Uniform parameters for a single-count kernel and its dispatch geometry.
///
/// Layout (16 bytes): `n`, `blocks`, `reserved0`, `reserved1`. `blocks` is
/// `ceil(n / 64)`, the number of workgroups needed to cover `n` items.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct IndexParams {
    n: u32,
    blocks: u32,
    reserved0: u32,
    reserved1: u32,
}

impl IndexParams {
    /// Creates index parameters for `n` items with `blocks = ceil(n / 64)`.
    pub const fn new(n: u32) -> Self {
        Self {
            n,
            blocks: n.div_ceil(MESH_WORKGROUP_SIZE),
            reserved0: 0,
            reserved1: 0,
        }
    }

    /// Returns the number of items.
    pub const fn n(&self) -> u32 {
        self.n
    }

    /// Returns the number of workgroups covering the items.
    pub const fn blocks(&self) -> u32 {
        self.blocks
    }
}
