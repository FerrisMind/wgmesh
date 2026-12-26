//! Shared dispatch preflight and 2D workgroup-grid planning.
//!
//! Every compute entry point uses [`WORKGROUP_SIZE`] invocations per workgroup.
//! Small dispatches keep the 1D grid `(blocks, 1, 1)` with
//! `blocks = ceil(count / 64)`. When `blocks` exceeds the device cap
//! `limits.max_compute_workgroups_per_dimension` (`max_groups`), the total block
//! count is laid out on a 2D grid:
//!
//! - `blocks == 0`: no dispatch is issued; callers must keep their zero-count
//!   early returns.
//! - `blocks <= max_groups`: grid `(blocks, 1)` — exactly the 1D dispatch.
//! - otherwise: `x = max_groups`, `y = ceil(blocks / max_groups)`; the host
//!   dispatches `(x, y, 1)`.
//!
//! Uniform parameters keep receiving the total block count and item count.
//! Shaders linearize every dispatch as `item = global_id.x + global_id.y *
//! grid.x * 64u` and `block = workgroup_id.x + workgroup_id.y * grid.x`.
//!
//! A dispatch fails with [`WgMeshError::LimitExceeded`] only when the grid
//! cannot be represented: `max_groups == 0`, `y > max_groups`, or the covered
//! span of the launched rectangle `x * y * 64` items does not fit in `u32`
//! (`u32::MAX + 1` items).
//!
//! Callers must preflight each dispatch with [`checked_blocks`] or
//! [`checked_grid`] before allocating or submitting so limit failures surface
//! as [`WgMeshError::LimitExceeded`] rather than wgpu validation errors.

use wgmesh_core::ErrorDetail;
use wgmesh_core::{Result, WgMeshError};

use super::wgsl::MESH_WORKGROUP_SIZE;

/// Planned workgroup grid for one dispatch.
///
/// `blocks` is the total number of workgroups (what uniform parameters
/// receive); `x` and `y` are the dimensions passed to
/// `dispatch_workgroups(x, y, 1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DispatchGrid {
    /// Total number of workgroups needed to cover the dispatch.
    pub blocks: u32,
    /// Workgroups dispatched along x.
    pub x: u32,
    /// Workgroups dispatched along y.
    pub y: u32,
}

impl DispatchGrid {
    /// Plan a grid for an explicit total workgroup count.
    ///
    /// # Errors
    /// See [`grid_for_blocks`].
    pub(crate) fn from_blocks(blocks: u32, max_groups: u32) -> Result<Self> {
        let (x, y) = grid_for_blocks(blocks, max_groups)?;
        Ok(Self { blocks, x, y })
    }
}

/// Lay out `blocks` total workgroups on a 2D grid capped at `max_groups` per
/// dimension.
///
/// `blocks == 0` returns `(0, 0)` (no dispatch). Otherwise returns
/// `(blocks, 1)` when `blocks <= max_groups`, and
/// `(max_groups, ceil(blocks / max_groups))` when `blocks > max_groups`.
/// All products are computed in `u64`.
///
/// # Errors
///
/// Returns [`WgMeshError::LimitExceeded`] when `max_groups == 0`, when the
/// required `y` exceeds `max_groups`, or when the covered item span
/// `x * y * 64` of the launched rectangle does not fit in `u32::MAX + 1` items.
pub(crate) fn grid_for_blocks(blocks: u32, max_groups: u32) -> Result<(u32, u32)> {
    if max_groups == 0 {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "dispatch of {blocks} workgroups requires a 2D grid but \
             max_compute_workgroups_per_dimension is 0"
        ))));
    }
    if blocks == 0 {
        return Ok((0, 0));
    }
    let max = u64::from(max_groups);
    let total = u64::from(blocks);
    if total > max * max {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "dispatch of {blocks} workgroups exceeds 2D grid capacity {max_groups}x{max_groups}"
        ))));
    }
    let x = blocks.min(max_groups);
    let y = total.div_ceil(u64::from(x));
    if y > max {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "dispatch of {blocks} workgroups requires y = {y}, exceeding \
             max_compute_workgroups_per_dimension {max_groups}"
        ))));
    }
    let covered = u64::from(x) * y * 64u64;
    if covered > u64::from(u32::MAX) + 1 {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "dispatch of {blocks} workgroups covers {covered} items, exceeding u32 limits"
        ))));
    }
    let y = u32::try_from(y).map_err(|_| {
        WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "dispatch of {blocks} workgroups requires y beyond u32 limits"
        )))
    })?;
    Ok((x, y))
}

/// Workgroups needed to cover `count` invocations and their 2D dispatch grid.
///
/// A `count` of zero returns a grid with `blocks == 0`; callers must
/// early-return without dispatching in that case. Otherwise `blocks` is
/// `ceil(count / 64)` and the `(x, y)` shape comes from [`grid_for_blocks`]
/// using `limits.max_compute_workgroups_per_dimension`.
///
/// # Errors
///
/// Returns [`WgMeshError::LimitExceeded`] only when the required grid cannot
/// be represented (see [`grid_for_blocks`]).
pub(crate) fn checked_grid(count: u32, limits: &wgpu::Limits) -> Result<DispatchGrid> {
    let blocks = count.div_ceil(MESH_WORKGROUP_SIZE);
    DispatchGrid::from_blocks(blocks, limits.max_compute_workgroups_per_dimension)
}

/// Total workgroups needed to cover `count` invocations, validated against
/// `limits`.
///
/// A `count` of zero returns `Ok(0)`; callers must early-return without
/// dispatching in that case. Otherwise returns `ceil(count / 64)`. The call
/// fails with [`WgMeshError::LimitExceeded`] only when the 2D grid planned by
/// [`checked_grid`] cannot be represented; counts larger than
/// `limits.max_compute_workgroups_per_dimension` workgroups are valid when they
/// fit the 2D grid.
///
/// # Errors
///
/// Returns [`WgMeshError::LimitExceeded`] when the dispatch cannot fit a 2D
/// grid on the device.
pub(crate) fn checked_blocks(count: u32, limits: &wgpu::Limits) -> Result<u32> {
    checked_grid(count, limits).map(|grid| grid.blocks)
}

/// Prefix a planner [`WgMeshError::LimitExceeded`] with the dispatch subject.
///
/// `subject` names the dispatch (for example `mesh vert edge entries`). Only
/// `LimitExceeded` is prefixed; any other error is returned unchanged so the
/// planner's specific cause (zero cap, 2D capacity, y overflow, u32 span) is
/// preserved.
pub(crate) fn grid_error(subject: &str, error: WgMeshError) -> WgMeshError {
    match error {
        WgMeshError::LimitExceeded(detail) => {
            WgMeshError::LimitExceeded(detail.with_prefix(subject))
        }
        error => error,
    }
}

#[cfg(test)]
mod tests;
