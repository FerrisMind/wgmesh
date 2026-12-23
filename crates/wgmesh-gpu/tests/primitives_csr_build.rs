mod common;

use common::gpu_context;
use wgmesh_core::WgMeshError;
use wgmesh_gpu::primitives::csr_build::{CsrResult, csr_build_u32};
use wgmesh_gpu::{BufferPool, GpuContext, PipelineCache};

fn cpu_csr(n_rows: u32, rows: &[u32], values: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let rows_len = n_rows as usize;
    let mut counts = vec![0u32; rows_len];
    for &row in rows {
        counts[row as usize] += 1;
    }
    let mut offsets = vec![0u32; rows_len + 1];
    for (i, count) in counts.iter().enumerate() {
        offsets[i + 1] = offsets[i] + count;
    }
    let mut cursor = offsets[..rows_len].to_vec();
    let mut data = vec![0u32; values.len()];
    for (&row, &value) in rows.iter().zip(values) {
        let position = cursor[row as usize] as usize;
        data[position] = value;
        cursor[row as usize] += 1;
    }
    (offsets, data)
}

fn setup(ctx: &GpuContext) -> (BufferPool, PipelineCache) {
    let pool = BufferPool::from_context(ctx).expect("GPU context required");
    let cache = PipelineCache::new(ctx.device().expect("GPU context required"));
    (pool, cache)
}

fn build(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n_rows: u32,
    rows: &[u32],
    values: &[u32],
) -> CsrResult {
    csr_build_u32(ctx, pool, cache, n_rows, rows, values).expect("csr build should succeed")
}

#[test]
fn csr_build_matches_cpu_and_preserves_within_row_order() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let rows = [3u32, 0, 3, 1, 3, 0, 4];
    let values = [10u32, 11, 12, 13, 14, 15, 16];
    let (expected_offsets, expected_data) = cpu_csr(5, &rows, &values);
    let result = build(&ctx, &mut pool, &mut cache, 5, &rows, &values);
    assert_eq!(result.offsets(), expected_offsets);
    assert_eq!(result.data(), expected_data);
    let row3_start = result.offsets()[3] as usize;
    let row3_end = result.offsets()[4] as usize;
    assert_eq!(&result.data()[row3_start..row3_end], &[10, 12, 14]);
}

#[test]
fn csr_build_empty_edges_produces_zero_offsets() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let result = build(&ctx, &mut pool, &mut cache, 5, &[], &[]);
    assert_eq!(result.offsets(), &[0, 0, 0, 0, 0, 0]);
    assert!(result.data().is_empty());

    let empty = build(&ctx, &mut pool, &mut cache, 0, &[], &[]);
    assert_eq!(empty.offsets(), &[0]);
    assert!(empty.data().is_empty());
}

#[test]
fn csr_build_single_row_and_single_edge() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let single = build(&ctx, &mut pool, &mut cache, 1, &[0, 0, 0], &[7, 8, 9]);
    assert_eq!(single.offsets(), &[0, 3]);
    assert_eq!(single.data(), &[7, 8, 9]);

    let edge = build(&ctx, &mut pool, &mut cache, 3, &[1], &[42]);
    assert_eq!(edge.offsets(), &[0, 0, 1, 1]);
    assert_eq!(edge.data(), &[42]);
}

#[test]
fn csr_build_boundary_sizes() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    for n_rows in [63u32, 64, 65, 257] {
        for m in [63u32, 64, 65, 257] {
            let rows: Vec<u32> = (0..m).map(|i| (i * 13 + 7) % n_rows).collect();
            let values: Vec<u32> = (0..m).map(|i| i + 1).collect();
            let (expected_offsets, expected_data) = cpu_csr(n_rows, &rows, &values);
            let result = build(&ctx, &mut pool, &mut cache, n_rows, &rows, &values);
            assert_eq!(result.offsets(), expected_offsets, "n_rows {n_rows}, m {m}");
            assert_eq!(result.data(), expected_data, "n_rows {n_rows}, m {m}");
        }
    }
}

#[test]
fn csr_build_out_of_range_row_returns_invalid_input() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let err = csr_build_u32(&ctx, &mut pool, &mut cache, 3, &[0, 3], &[1, 2])
        .expect_err("out of range row must fail");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "got {err:?}");

    let err = csr_build_u32(&ctx, &mut pool, &mut cache, 3, &[0, 1], &[1])
        .expect_err("mismatched lengths must fail");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "got {err:?}");
}

#[test]
fn csr_build_oversized_empty_rows_returns_limit_exceeded() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let err = csr_build_u32(&ctx, &mut pool, &mut cache, u32::MAX - 1, &[], &[])
        .expect_err("huge row count must be rejected before host allocation");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)), "got {err:?}");
}

#[test]
fn csr_build_is_deterministic_across_runs() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let n_rows = 65u32;
    let m = 257u32;
    let rows: Vec<u32> = (0..m).map(|i| (i * 7 + 3) % n_rows).collect();
    let values: Vec<u32> = (0..m).map(|i| i + 1).collect();
    let (expected_offsets, expected_data) = cpu_csr(n_rows, &rows, &values);
    let first = build(&ctx, &mut pool, &mut cache, n_rows, &rows, &values);
    let second = build(&ctx, &mut pool, &mut cache, n_rows, &rows, &values);
    assert_eq!(first, second);
    assert_eq!(first.offsets(), expected_offsets);
    assert_eq!(first.data(), expected_data);
}
