//! GPU building blocks implemented in WGSL with no external runtime.

pub mod compact;
pub mod csr_build;
pub mod hash_table;
pub mod radix_sort_pairs;
pub mod scan;
pub mod segmented_reduce;
pub mod union_find;

pub use scan::scan_exclusive_u32;

/// Workgroup size used by every compute shader and dispatch calculation.
pub const WORKGROUP_SIZE: u32 = 64;

/// Number of workgroups needed to cover `items` invocations.
#[allow(dead_code)] // used by primitives implemented in later tasks
pub(crate) fn workgroup_count(items: u32) -> u32 {
    items.div_ceil(WORKGROUP_SIZE)
}

/// Convert a slice length to `u32`, rejecting sizes that cannot be addressed by WGSL indices.
#[allow(dead_code)] // used by primitives implemented in later tasks
pub(crate) fn validate_len(len: usize) -> wgmesh_core::Result<u32> {
    u32::try_from(len).map_err(|_| {
        wgmesh_core::WgMeshError::InvalidInput(format!("length {len} exceeds u32 index range"))
    })
}

#[cfg(test)]
mod tests;
