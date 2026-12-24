//! GPU building blocks implemented in WGSL with no external runtime.

use wgmesh_core::ErrorDetail;
pub mod compact;
pub mod csr_build;
pub mod hash_table;
pub mod radix_sort_pairs;
pub mod scan;
pub mod segmented_reduce;
pub mod union_find;

pub use compact::compact_u32;
pub use csr_build::{CsrResult, csr_build_u32};
pub use hash_table::{KeyValueU32, PairKey, PairKeyValue, hash_table_u32, pair_table_u32};
pub use radix_sort_pairs::radix_sort_pairs_u32;
pub use scan::{scan_exclusive_u32, scan_inclusive_u32};
pub use segmented_reduce::{segmented_reduce_f32, segmented_reduce_u32};
pub use union_find::union_find_u32;

/// Workgroup size used by every compute shader and dispatch calculation.
pub const WORKGROUP_SIZE: u32 = 64;

/// Number of workgroups needed to cover `items` invocations.
pub(crate) fn workgroup_count(items: u32) -> u32 {
    items.div_ceil(WORKGROUP_SIZE)
}

/// Convert a slice length to `u32`, rejecting sizes that cannot be addressed by WGSL indices.
pub(crate) fn validate_len(len: usize) -> wgmesh_core::Result<u32> {
    u32::try_from(len).map_err(|_| {
        wgmesh_core::WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "length {len} exceeds u32 index range"
        )))
    })
}

#[cfg(test)]
mod tests;
