//! Shared dispatch preflight for mesh pipelines.
//!
//! Every mesh compute entry point uses [`WORKGROUP_SIZE`] invocations per
//! workgroup. Callers must preflight each dispatch with [`checked_blocks`]
//! before allocating or submitting so workgroup-limit failures surface as
//! [`WgMeshError::LimitExceeded`] rather than wgpu validation errors.

use wgmesh_core::ErrorDetail;
use wgmesh_core::{Result, WgMeshError};

use super::wgsl::MESH_WORKGROUP_SIZE;

/// Workgroups needed to cover `count` invocations, validated against `limits`.
///
/// A `count` of zero returns `Ok(0)`; callers must early-return without
/// dispatching in that case. Otherwise returns `ceil(count / 64)` and fails
/// with [`WgMeshError::LimitExceeded`] when that exceeds
/// `limits.max_compute_workgroups_per_dimension`.
///
/// # Errors
///
/// Returns [`WgMeshError::LimitExceeded`] when the required workgroup count
/// exceeds the device limit.
pub(crate) fn checked_blocks(count: u32, limits: &wgpu::Limits) -> Result<u32> {
    let blocks = count.div_ceil(MESH_WORKGROUP_SIZE);
    if blocks > limits.max_compute_workgroups_per_dimension {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "dispatch for {count} items requires {blocks} workgroups, exceeding \
             max_compute_workgroups_per_dimension {}",
            limits.max_compute_workgroups_per_dimension
        ))));
    }
    Ok(blocks)
}
