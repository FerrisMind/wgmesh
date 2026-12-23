//! Prefix sum primitive (implemented in Task 4).
//!
//! The public function below is placeholder scaffolding so the crate-level doctest compiles
//! before Task 4 replaces this module.

use wgmesh_core::{Result, WgMeshError};

use crate::{BufferPool, GpuContext, PipelineCache};

/// Exclusive prefix sum of `input` (placeholder; implemented in Task 4).
///
/// # Errors
/// Placeholder returns `InternalError` until Task 4 implements the GPU scan.
pub fn scan_exclusive_u32(
    _ctx: &GpuContext,
    _pool: &mut BufferPool,
    _cache: &mut PipelineCache,
    _input: &[u32],
) -> Result<Vec<u32>> {
    Err(WgMeshError::InternalError(
        "scan primitive is implemented in Task 4".to_owned(),
    ))
}
