//! GPU-resident mesh storage, shared kernel scaffolding and operation modules.
//!
//! [`GpuMeshData`] owns the canonical mesh buffers (`[f32; 4]` vertices and
//! `[u32; 4]` faces). [`GpuExecutor`] owns the context, buffer pool, a handle
//! to the context-shared pipeline cache and dispatch accounting used by mesh
//! pipelines. [`PassStats`] records
//! the number of stages and compute dispatches issued by an operation, and
//! [`GpuOpResult`] pairs a resulting payload with those counts.

pub mod bvh;
pub mod charts;
pub mod cleanup_basic;
pub mod cleanup_structural;
pub mod connectivity;
pub(crate) mod dispatch;
pub mod exact_math;
pub mod geometry;
pub mod params;
pub mod remesh;
pub mod simplify;
pub mod sort;
pub mod storage;
pub mod wgsl;

#[cfg(test)]
mod tests;

pub use charts::GpuChartsResult;
pub use storage::{GpuMeshData, GpuOpResult, PassStats};

use std::fmt;

use wgmesh_core::{MeshData, Result};

use crate::{BufferPool, GpuContext, PipelineCache};

/// Owns the context, buffer pool, a handle to the context-shared pipeline
/// cache and accounting helpers for mesh operations.
pub struct GpuExecutor {
    context: GpuContext,
    pool: BufferPool,
    cache: PipelineCache,
}

impl GpuExecutor {
    /// Creates an executor bound to `ctx` with an empty buffer pool and a handle to the
    /// context's shared pipeline cache.
    ///
    /// # Errors
    ///
    /// Returns [`wgmesh_core::WgMeshError::BackendUnsupported`] when `ctx` is a CPU
    /// context.
    pub fn new(ctx: &GpuContext) -> Result<Self> {
        let pool = BufferPool::from_context(ctx)?;
        let cache = ctx.pipeline_cache()?;
        Ok(Self {
            context: ctx.clone(),
            pool,
            cache,
        })
    }

    /// Returns the context this executor was created from.
    pub fn context(&self) -> &GpuContext {
        &self.context
    }

    /// Returns the reusable buffer pool.
    pub fn buffer_pool(&self) -> &BufferPool {
        &self.pool
    }

    /// Returns the reusable buffer pool for mutation during an operation.
    pub fn buffer_pool_mut(&mut self) -> &mut BufferPool {
        &mut self.pool
    }

    /// Drops every buffer parked in this executor's pool and flushes their deferred destruction.
    ///
    /// # Errors
    /// Propagates [`BufferPool::release_memory`] poll errors.
    pub fn release_memory(&mut self) -> Result<()> {
        self.pool.release_memory()
    }

    /// Returns the pipeline cache.
    pub fn pipeline_cache(&self) -> &PipelineCache {
        &self.cache
    }

    /// Returns the pipeline cache for mutation during an operation.
    pub fn pipeline_cache_mut(&mut self) -> &mut PipelineCache {
        &mut self.cache
    }

    /// Uploads `data` into canonical GPU mesh buffers using the executor's context.
    ///
    /// # Errors
    ///
    /// Propagates the errors documented on [`GpuMeshData::upload`].
    pub fn upload(&self, data: &MeshData) -> Result<GpuMeshData> {
        GpuMeshData::upload(&self.context, data)
    }
}

impl fmt::Debug for GpuExecutor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuExecutor")
            .field("backend", &self.context.backend())
            .field("free_buffers", &self.pool.free_buffer_count())
            .field("cached_pipelines", &self.cache.cached_pipeline_count())
            .finish()
    }
}
