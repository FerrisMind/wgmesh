//! Stable lexicographic sorting of two-word `(hi, lo)` keys with payload.
//!
//! WGSL has no `u64`, so composed mesh kernels represent 64-bit order keys as
//! two `u32` words. [`stable_sort_pairs_lex_u32`] orders such entries by `hi`
//! first and `lo` second using two consecutive stable LSD radix passes over
//! [`radix_sort_pairs_u32`]: the first pass sorts by `lo` while carrying the
//! original index, and the second pass sorts the reordered `hi` words while
//! carrying those indices. Equal `(hi, lo)` keys keep their original relative
//! order, matching a stable sort over a packed key.

use wgmesh_core::{Result, WgMeshError};

use crate::primitives::radix_sort_pairs::radix_sort_pairs_u32;
use crate::primitives::validate_len;
use crate::{BufferPool, GpuContext, PipelineCache};

/// Sorted `(hi, lo)` keys and their reordered payload.
pub type SortedLexPairs = (Vec<(u32, u32)>, Vec<u32>);

/// Stable lexicographic sort of `(hi, lo)` keys with a parallel `u32` payload.
///
/// Returns the keys and payload in sorted order. Equal `(hi, lo)` keys preserve
/// the original payload order. No `u64` packed key is formed.
///
/// # Errors
///
/// - `InvalidInput` when `keys.len() != payload.len()` or the length exceeds
///   `u32::MAX`.
/// - `BackendUnsupported` when `ctx` is a CPU context, including for empty
///   inputs.
/// - `LimitExceeded` or validation errors propagated from the radix sort
///   primitive.
pub fn stable_sort_pairs_lex_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    keys: &[(u32, u32)],
    payload: &[u32],
) -> Result<SortedLexPairs> {
    if keys.len() != payload.len() {
        return Err(WgMeshError::InvalidInput(format!(
            "keys length {} does not match payload length {}",
            keys.len(),
            payload.len()
        )));
    }
    let count = validate_len(keys.len())?;
    let _ = ctx.device()?;
    if count == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let lo_keys: Vec<u32> = keys.iter().map(|&(_, lo)| lo).collect();
    let indices: Vec<u32> = (0..count).collect();
    let (_, order_by_lo) = radix_sort_pairs_u32(ctx, pool, cache, &lo_keys, &indices)?;

    let hi_keys: Vec<u32> = order_by_lo
        .iter()
        .map(|&index| keys[index as usize].0)
        .collect();
    let (_, order) = radix_sort_pairs_u32(ctx, pool, cache, &hi_keys, &order_by_lo)?;

    let mut sorted_keys = Vec::with_capacity(keys.len());
    let mut sorted_payload = Vec::with_capacity(payload.len());
    for &index in &order {
        let index = index as usize;
        sorted_keys.push(keys[index]);
        sorted_payload.push(payload[index]);
    }
    Ok((sorted_keys, sorted_payload))
}
