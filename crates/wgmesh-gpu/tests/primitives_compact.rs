mod common;

use common::gpu_context;
use wgmesh_core::WgMeshError;
use wgmesh_gpu::primitives::compact::compact_u32;
use wgmesh_gpu::{BufferPool, GpuContext, PipelineCache};

fn cpu_compact(values: &[u32], mask: &[u32]) -> Vec<u32> {
    values
        .iter()
        .zip(mask)
        .filter(|pair| *pair.1 != 0)
        .map(|(&v, _)| v)
        .collect()
}

fn setup(ctx: &GpuContext) -> (BufferPool, PipelineCache) {
    let pool = BufferPool::from_context(ctx).expect("GPU context required");
    let cache = PipelineCache::new(ctx.device().expect("GPU context required"));
    (pool, cache)
}

fn values_for(len: usize) -> Vec<u32> {
    (0..len).map(|i| i as u32 + 1).collect()
}

fn patterned_mask(len: usize) -> Vec<u32> {
    (0..len).map(|i| u32::from((i * 7 + 3) % 5 != 0)).collect()
}

#[test]
fn compact_matches_cpu_and_preserves_order() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    for len in [0usize, 1, 63, 64, 65, 257] {
        let values = values_for(len);
        let mask = patterned_mask(len);
        let expected = cpu_compact(&values, &mask);
        let actual = compact_u32(&ctx, &mut pool, &mut cache, &values, &mask)
            .expect("compact should succeed");
        assert_eq!(actual, expected, "len {len}");
    }
}

#[test]
fn compact_all_false_returns_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let values = values_for(65);
    let mask = vec![0u32; 65];
    let actual =
        compact_u32(&ctx, &mut pool, &mut cache, &values, &mask).expect("compact should succeed");
    assert!(actual.is_empty());
}

#[test]
fn compact_all_true_preserves_input() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let values = values_for(65);
    let mask = vec![1u32; 65];
    let actual =
        compact_u32(&ctx, &mut pool, &mut cache, &values, &mask).expect("compact should succeed");
    assert_eq!(actual, values);
}

#[test]
fn compact_mismatched_lengths_return_invalid_input() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let values = [1u32, 2, 3, 4];
    let mask = [1u32, 0, 1];
    let err = compact_u32(&ctx, &mut pool, &mut cache, &values, &mask)
        .expect_err("mismatched lengths must fail");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "got {err:?}");
}

#[test]
fn compact_is_deterministic_across_runs() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let values = values_for(257);
    let mask = patterned_mask(257);
    let expected = cpu_compact(&values, &mask);
    let first = compact_u32(&ctx, &mut pool, &mut cache, &values, &mask).expect("run 1");
    let second = compact_u32(&ctx, &mut pool, &mut cache, &values, &mask).expect("run 2");
    assert_eq!(first, second);
    assert_eq!(first, expected);
}
