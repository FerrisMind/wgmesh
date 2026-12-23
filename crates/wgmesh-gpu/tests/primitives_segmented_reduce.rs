mod common;

use common::gpu_context;
use wgmesh_core::WgMeshError;
use wgmesh_gpu::primitives::segmented_reduce::{segmented_reduce_f32, segmented_reduce_u32};
use wgmesh_gpu::{BufferPool, GpuContext, PipelineCache};

fn cpu_reduce_u32(values: &[u32], offsets: &[u32]) -> Vec<u32> {
    offsets
        .windows(2)
        .map(|pair| {
            values[pair[0] as usize..pair[1] as usize]
                .iter()
                .copied()
                .fold(0u32, u32::wrapping_add)
        })
        .collect()
}

fn cpu_reduce_f32(values: &[f32], offsets: &[u32]) -> Vec<f32> {
    offsets
        .windows(2)
        .map(|pair| {
            values[pair[0] as usize..pair[1] as usize]
                .iter()
                .copied()
                .sum()
        })
        .collect()
}

fn offsets_from_lengths(lengths: &[usize]) -> Vec<u32> {
    let mut offsets = vec![0u32];
    for &len in lengths {
        let last = *offsets.last().expect("offsets always has an initial zero");
        offsets.push(last + len as u32);
    }
    offsets
}

fn setup(ctx: &GpuContext) -> (BufferPool, PipelineCache) {
    let pool = BufferPool::from_context(ctx).expect("GPU context required");
    let cache = PipelineCache::new(ctx.device().expect("GPU context required"));
    (pool, cache)
}

#[test]
fn segmented_reduce_u32_matches_cpu_on_boundary_layouts() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    for lengths in [&[0usize, 1, 63, 64, 65, 257][..], &[64, 0, 65, 0, 0, 1][..]] {
        let offsets = offsets_from_lengths(lengths);
        let total = *offsets.last().expect("offsets is non-empty") as usize;
        let values: Vec<u32> = (0..total).map(|i| (i % 13) as u32 + 1).collect();
        let expected = cpu_reduce_u32(&values, &offsets);
        let actual = segmented_reduce_u32(&ctx, &mut pool, &mut cache, &offsets, &values)
            .expect("segmented reduce u32");
        assert_eq!(actual, expected, "lengths {lengths:?}");
    }
}

#[test]
fn segmented_reduce_u32_handles_empty_and_single_element() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let empty = segmented_reduce_u32(&ctx, &mut pool, &mut cache, &[0], &[])
        .expect("empty segmented reduce");
    assert!(empty.is_empty());
    let single = segmented_reduce_u32(&ctx, &mut pool, &mut cache, &[0, 1], &[42])
        .expect("single element segmented reduce");
    assert_eq!(single, [42]);
}

#[test]
fn segmented_reduce_u32_zero_length_segments_are_zero() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let actual = segmented_reduce_u32(
        &ctx,
        &mut pool,
        &mut cache,
        &[0, 0, 3, 3, 5, 5],
        &[1, 2, 3, 4, 5],
    )
    .expect("zero-length segments");
    assert_eq!(actual, [0, 6, 0, 9, 0]);

    let empty_values = segmented_reduce_u32(&ctx, &mut pool, &mut cache, &[0, 0, 0], &[])
        .expect("empty values with segments");
    assert_eq!(empty_values, [0, 0]);
}

#[test]
fn segmented_reduce_u32_large_segment_exceeding_workgroup() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let n = 1000usize;
    let values: Vec<u32> = (0..n).map(|i| (i % 9) as u32 + 1).collect();
    let offsets = [0u32, n as u32];
    let expected = cpu_reduce_u32(&values, &offsets);
    let actual = segmented_reduce_u32(&ctx, &mut pool, &mut cache, &offsets, &values)
        .expect("large segment");
    assert_eq!(actual, expected);
}

#[test]
fn segmented_reduce_f32_matches_cpu_within_tolerance_and_is_deterministic() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let offsets = offsets_from_lengths(&[0, 1, 65, 64, 257]);
    let total = *offsets.last().expect("offsets is non-empty") as usize;
    let values: Vec<f32> = (0..total).map(|i| ((i * 7) % 11) as f32 * 0.25).collect();
    let expected = cpu_reduce_f32(&values, &offsets);
    let first = segmented_reduce_f32(&ctx, &mut pool, &mut cache, &offsets, &values)
        .expect("segmented reduce f32 run 1");
    let second = segmented_reduce_f32(&ctx, &mut pool, &mut cache, &offsets, &values)
        .expect("segmented reduce f32 run 2");
    assert_eq!(first.len(), expected.len());
    for (index, ((actual, cpu), rerun)) in first.iter().zip(&expected).zip(&second).enumerate() {
        assert!(
            (actual - cpu).abs() <= 1e-4,
            "segment {index}: gpu {actual} vs cpu {cpu}"
        );
        assert_eq!(
            actual.to_bits(),
            rerun.to_bits(),
            "segment {index} differs between runs"
        );
    }
}

#[test]
fn segmented_reduce_invalid_offsets_rejected() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let values = [1u32, 2, 3];
    for offsets in [
        &[][..],
        &[1, 2][..],
        &[0, 2, 1][..],
        &[0, 2][..],
        &[0, 4][..],
    ] {
        let err = segmented_reduce_u32(&ctx, &mut pool, &mut cache, offsets, &values)
            .expect_err("invalid offsets must be rejected");
        assert!(
            matches!(err, WgMeshError::InvalidInput(_)),
            "offsets {offsets:?} gave {err:?}"
        );
    }
}
