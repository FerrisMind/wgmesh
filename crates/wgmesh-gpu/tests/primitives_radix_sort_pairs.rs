mod common;

use common::gpu_context;
use wgmesh_core::WgMeshError;
use wgmesh_gpu::primitives::radix_sort_pairs::radix_sort_pairs_u32;
use wgmesh_gpu::{BufferPool, GpuContext, PipelineCache};

/// Stable CPU reference: sorts pairs by key, preserving original order for equal keys.
fn cpu_sort_pairs(keys: &[u32], values: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut pairs: Vec<(u32, u32)> = keys.iter().copied().zip(values.iter().copied()).collect();
    pairs.sort_by_key(|&(key, _)| key);
    pairs.into_iter().unzip()
}

/// Deterministic key function with guaranteed repeats for `n >= 59`.
fn mix(i: usize) -> u32 {
    let bucket = (i as u32) % 59;
    bucket.wrapping_mul(0x9E37_79B9)
}

fn setup(ctx: &GpuContext) -> (BufferPool, PipelineCache) {
    let pool = BufferPool::from_context(ctx).expect("GPU context required");
    let cache = PipelineCache::new(ctx.device().expect("GPU context required"));
    (pool, cache)
}

#[test]
fn radix_sort_pairs_matches_cpu_on_boundary_sizes() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    for len in [0usize, 1, 63, 64, 65, 257, 1000] {
        let keys: Vec<u32> = (0..len).map(mix).collect();
        let values: Vec<u32> = (0..len).map(|i| (i as u32).wrapping_mul(7)).collect();
        let expected = cpu_sort_pairs(&keys, &values);
        let actual = radix_sort_pairs_u32(&ctx, &mut pool, &mut cache, &keys, &values)
            .unwrap_or_else(|err| panic!("len {len}: radix sort failed: {err}"));
        assert_eq!(actual, expected, "len {len}");
    }
}

#[test]
fn radix_sort_pairs_is_stable_for_duplicate_keys() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let duplicate_keys = [0u32, 1, 7, 255, 256, 0xFFFF_FFFF];
    for len in [65usize, 1000] {
        let keys: Vec<u32> = (0..len)
            .map(|i| duplicate_keys[i % duplicate_keys.len()])
            .collect();
        let values: Vec<u32> = (0..len).map(|i| i as u32).collect();
        let expected = cpu_sort_pairs(&keys, &values);
        let actual = radix_sort_pairs_u32(&ctx, &mut pool, &mut cache, &keys, &values)
            .unwrap_or_else(|err| panic!("len {len}: radix sort failed: {err}"));
        assert_eq!(actual, expected, "len {len}");
        let (sorted_keys, sorted_values) = actual;
        for i in 1..len {
            if sorted_keys[i] == sorted_keys[i - 1] {
                assert!(
                    sorted_values[i] > sorted_values[i - 1],
                    "len {len}: values for equal key {} are not increasing at {i}",
                    sorted_keys[i]
                );
            }
        }
    }
}

#[test]
fn radix_sort_pairs_handles_full_u32_key_range() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let mut keys: Vec<u32> = vec![
        0xFFFF_FFFF,
        0xFFFF_FFFE,
        0x8000_0000,
        0x00FF_FFFF,
        65_536,
        65_535,
        256,
        255,
        1,
        0,
    ];
    let mut state = 0x1234_5678u32;
    for _ in 0..200 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        keys.push(state | 0x8000_0000);
    }
    let values: Vec<u32> = (0..keys.len()).map(|i| i as u32).collect();
    let expected = cpu_sort_pairs(&keys, &values);
    let actual = radix_sort_pairs_u32(&ctx, &mut pool, &mut cache, &keys, &values)
        .expect("radix sort full range");
    assert_eq!(actual, expected);
}

#[test]
fn radix_sort_pairs_empty_and_single_element() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let empty =
        radix_sort_pairs_u32(&ctx, &mut pool, &mut cache, &[], &[]).expect("radix sort empty");
    assert_eq!(empty, (Vec::new(), Vec::new()));

    let single = radix_sort_pairs_u32(&ctx, &mut pool, &mut cache, &[0xDEAD_BEEF], &[9])
        .expect("radix sort single");
    assert_eq!(single, (vec![0xDEAD_BEEF], vec![9]));
}

#[test]
fn radix_sort_pairs_mismatched_lengths_return_invalid_input() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let err = radix_sort_pairs_u32(&ctx, &mut pool, &mut cache, &[1, 2, 3], &[10, 20])
        .expect_err("mismatched lengths must fail");
    assert!(
        matches!(err, WgMeshError::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );
}

#[test]
fn radix_sort_pairs_is_deterministic_across_runs() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let len = 257usize;
    let keys: Vec<u32> = (0..len).map(mix).collect();
    let values: Vec<u32> = (0..len).map(|i| i as u32).collect();
    let first = radix_sort_pairs_u32(&ctx, &mut pool, &mut cache, &keys, &values)
        .expect("radix sort run 1");
    let second = radix_sort_pairs_u32(&ctx, &mut pool, &mut cache, &keys, &values)
        .expect("radix sort run 2");
    assert_eq!(first, second);
    assert_eq!(first, cpu_sort_pairs(&keys, &values));
}
