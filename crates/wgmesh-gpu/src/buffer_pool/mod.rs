//! Reusable GPU buffer pool (implemented in Task 2).
//!
//! The public types below are placeholder scaffolding so the crate skeleton and its doctest
//! compile before Task 2 replaces this module.

use crate::context::GpuContext;

/// Kind of buffer managed by [`BufferPool`] (placeholder; finalized in Task 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferKind {
    /// Storage buffer for compute input/output/scratch.
    Storage,
    /// Uniform buffer for shader parameter blocks.
    Uniform,
    /// Host-readable staging buffer.
    StagingRead,
}

/// Placeholder buffer pool (implemented in Task 2).
pub struct BufferPool;

impl BufferPool {
    /// Create a pool bound to `ctx`'s device, queue and limits (placeholder).
    pub fn from_context(_ctx: &GpuContext) -> Self {
        Self
    }
}
