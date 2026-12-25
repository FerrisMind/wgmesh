//! GPU foundation for WgMesh: wgpu context, buffer pool, pipeline cache, WGSL primitives and
//! GPU-resident mesh storage and execution scaffolding.
//!
//! This crate is an internal implementation detail. Use the `wgmesh` facade
//! for the supported public API.
//!
//! # Example
//!
//! ```no_run
//! use wgmesh_core::Backend;
//! use wgmesh_gpu::{BufferPool, GpuContext, PipelineCache, primitives::scan_exclusive_u32};
//!
//! # fn main() -> wgmesh_core::Result<()> {
//! let ctx = GpuContext::new(Backend::Auto)?;
//! let mut pool = BufferPool::from_context(&ctx)?;
//! let mut cache = PipelineCache::new(ctx.device()?);
//! let prefix = scan_exclusive_u32(&ctx, &mut pool, &mut cache, &[1, 2, 3])?;
//! assert_eq!(prefix, [0, 1, 3]);
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]

mod error;

pub mod buffer_pool;
pub mod context;
pub mod mesh;
pub mod pipeline_cache;
pub mod primitives;

#[cfg(test)]
mod test_gpu;

pub use buffer_pool::{BufferKind, BufferPool};
pub use context::GpuContext;
pub use pipeline_cache::{BindingKind, BindingSpec, PipelineCache};
