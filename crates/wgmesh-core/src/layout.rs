//! GPU transfer layout: `[f32; 4]` / `[u32; 4]`, xyz/ijk plus zero padding.
//!
//! The GPU-facing representation of a mesh stores each vertex as four `f32`
//! values and each face as four `u32` indices. The fourth component is always
//! zero when produced by [`MeshData::to_gpu_layout`](crate::MeshData::to_gpu_layout)
//! and ignored when consumed by
//! [`MeshData::from_gpu_layout`](crate::MeshData::from_gpu_layout).
//!
//! Both aliases are plain arrays, so their size (16 bytes) and alignment
//! (4 bytes) are fixed by the type itself; no `repr(Rust)` layout is involved.

/// GPU vertex: `[x, y, z, 0.0]`.
pub type GpuVertex = [f32; 4];

/// GPU face: `[i, j, k, 0]`.
pub type GpuFace = [u32; 4];
