mod common;

use common::gpu_context;
use wgmesh_gpu::PipelineCache;
use wgmesh_gpu::primitives::scan::{scan_exclusive_u32, scan_inclusive_u32};
use wgmesh_gpu::{BufferPool, GpuContext};

fn cpu_exclusive(input: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(input.len());
    let mut sum = 0u32;
    for &value in input {
        out.push(sum);
        sum = sum.wrapping_add(value);
    }
    out
}

fn cpu_inclusive(input: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(input.len());
    let mut sum = 0u32;
    for &value in input {
        sum = sum.wrapping_add(value);
        out.push(sum);
    }
    out
}

fn setup(ctx: &GpuContext) -> (BufferPool, PipelineCache) {
    let pool = BufferPool::from_context(ctx).expect("GPU context required");
    let cache = PipelineCache::new(ctx.device().expect("GPU context required"));
    (pool, cache)
}

#[test]
fn scan_exclusive_matches_cpu_on_boundary_sizes() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    for len in [0usize, 1, 63, 64, 65, 127, 128, 129, 1000] {
        let input: Vec<u32> = (0..len).map(|i| (i % 17) as u32 + 1).collect();
        let expected = cpu_exclusive(&input);
        let actual =
            scan_exclusive_u32(&ctx, &mut pool, &mut cache, &input).expect("scan exclusive");
        assert_eq!(actual, expected, "len {len}");
    }
}

#[test]
fn scan_inclusive_matches_cpu_on_boundary_sizes() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    for len in [0usize, 1, 63, 64, 65, 127, 128, 129, 1000] {
        let input: Vec<u32> = (0..len).map(|i| (i % 17) as u32 + 1).collect();
        let expected = cpu_inclusive(&input);
        let actual =
            scan_inclusive_u32(&ctx, &mut pool, &mut cache, &input).expect("scan inclusive");
        assert_eq!(actual, expected, "len {len}");
    }
}

#[test]
fn scan_single_element_identities() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let input = [42u32];
    let exclusive = scan_exclusive_u32(&ctx, &mut pool, &mut cache, &input).expect("exclusive");
    assert_eq!(exclusive, [0]);
    let inclusive = scan_inclusive_u32(&ctx, &mut pool, &mut cache, &input).expect("inclusive");
    assert_eq!(inclusive, [42]);
}

#[test]
fn scan_handles_more_than_64_blocks() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let len = 4097usize;
    let input: Vec<u32> = (0..len).map(|i| (i % 5) as u32 + 1).collect();
    let exclusive =
        scan_exclusive_u32(&ctx, &mut pool, &mut cache, &input).expect("scan exclusive");
    assert_eq!(exclusive, cpu_exclusive(&input));
    let inclusive =
        scan_inclusive_u32(&ctx, &mut pool, &mut cache, &input).expect("scan inclusive");
    assert_eq!(inclusive, cpu_inclusive(&input));
}

#[test]
fn scan_is_deterministic_across_runs() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let len = 257usize;
    let input: Vec<u32> = (0..len).map(|i| (i % 17) as u32 + 1).collect();
    let expected_exclusive = cpu_exclusive(&input);
    let expected_inclusive = cpu_inclusive(&input);
    let ex1 = scan_exclusive_u32(&ctx, &mut pool, &mut cache, &input).expect("exclusive run 1");
    let ex2 = scan_exclusive_u32(&ctx, &mut pool, &mut cache, &input).expect("exclusive run 2");
    assert_eq!(ex1, ex2);
    assert_eq!(ex1, expected_exclusive);
    let in1 = scan_inclusive_u32(&ctx, &mut pool, &mut cache, &input).expect("inclusive run 1");
    let in2 = scan_inclusive_u32(&ctx, &mut pool, &mut cache, &input).expect("inclusive run 2");
    assert_eq!(in1, in2);
    assert_eq!(in1, expected_inclusive);
}
