//! Shared WGSL constants and source snippets for mesh shaders.
//!
//! Every mesh compute entry point must use this workgroup size, reference at most
//! [`MAX_STORAGE_BINDINGS_PER_ENTRY`] storage buffers, and avoid `u64`, `f64` and
//! floating-point atomics. Dispatches larger than the device's per-dimension
//! workgroup cap are issued on a 2D workgroup grid `(x, y, 1)`, so every compute
//! entry point must derive its item index as
//! `global_id.x + global_id.y * grid.x * 64u` and its block index as
//! `workgroup_id.x + workgroup_id.y * grid.x` (with overflow-safe bounds guards
//! against the uniform count) instead of assuming `grid.y == 1`. The snippets
//! below are plain WGSL fragments that kernels can concatenate with
//! [`concatenate_sources`] or embed in their own modules.

use crate::primitives::WORKGROUP_SIZE;

/// Workgroup size used by every mesh compute shader.
pub const MESH_WORKGROUP_SIZE: u32 = WORKGROUP_SIZE;

/// Maximum number of storage buffers referenced by one compute entry point.
pub const MAX_STORAGE_BINDINGS_PER_ENTRY: usize = 8;

/// Number of components stored per canonical GPU vertex (`[f32; 4]`).
pub const VERTEX_COMPONENTS: u32 = 4;

/// Number of components stored per canonical GPU face (`[u32; 4]`).
pub const FACE_COMPONENTS: u32 = 4;

/// WGSL attribute matching [`MESH_WORKGROUP_SIZE`].
pub const WORKGROUP_SIZE_ATTRIBUTE: &str = "@workgroup_size(64)";

/// Shared bounds predicate for compute invocations.
pub const BOUNDS_CHECK_SNIPPET: &str = "\
fn mesh_in_bounds(index: u32, count: u32) -> bool {
    return index < count;
}";

/// Shared lexicographic predicate for two-word keys `(hi, lo)`.
///
/// This replaces packed `u64` comparisons so tie-breaking stays deterministic
/// without 64-bit WGSL integers.
pub const PAIR_KEY_LESS_SNIPPET: &str = "\
fn mesh_pair_key_less(a_hi: u32, a_lo: u32, b_hi: u32, b_lo: u32) -> bool {
    if a_hi != b_hi {
        return a_hi < b_hi;
    }
    return a_lo < b_lo;
}";

/// Concatenates WGSL fragments in order, separating them with newlines.
pub fn concatenate_sources(parts: &[&str]) -> String {
    parts.join("\n")
}
