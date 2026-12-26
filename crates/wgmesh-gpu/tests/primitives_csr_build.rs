mod common;

use common::{gpu_context, gpu_context_with_max_workgroups};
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
    let limits = ctx.limits().expect("GPU limits");
    let max_bytes = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    let n_rows = u32::try_from(max_bytes / 4).expect("row limit must fit in u32");
    assert!(
        u64::from(n_rows + 1) * 4 > max_bytes,
        "derived row count must exceed the offsets buffer size limit"
    );
    let err = csr_build_u32(&ctx, &mut pool, &mut cache, n_rows, &[], &[])
        .expect_err("offsets buffer above device limits must be rejected");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)), "got {err:?}");
    assert!(
        err.to_string().contains("offsets buffer size"),
        "error must come from the offsets size check: {err}"
    );
}

#[test]
fn csr_build_large_empty_rows_within_limits_succeeds() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let limits = ctx.limits().expect("GPU limits");
    let max_bytes = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    let max_blocks = limits.max_compute_workgroups_per_dimension;
    let n_rows = max_blocks
        .saturating_add(1)
        .saturating_mul(wgmesh_gpu::primitives::WORKGROUP_SIZE);
    assert!(
        u64::from(n_rows) * 4 <= max_bytes,
        "test row count must stay within offsets buffer limits"
    );
    let result = build(&ctx, &mut pool, &mut cache, n_rows, &[], &[]);
    assert_eq!(result.offsets().len(), n_rows as usize + 1);
    assert!(result.offsets().iter().all(|&offset| offset == 0));
    assert!(result.data().is_empty());
}

#[test]
fn csr_build_dispatch_limits_use_2d_grid() {
    let Some(ctx) = gpu_context_with_max_workgroups(1) else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let err = csr_build_u32(&ctx, &mut pool, &mut cache, 65, &[0], &[7])
        .expect_err("dispatch above the 1x1 grid capacity must fail");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)), "got {err:?}");
    assert!(
        err.to_string().contains("grid capacity"),
        "error must mention the grid capacity: {err}"
    );
    drop(pool);
    drop(cache);
    drop(ctx);

    // Positive twin: 16,500 rows need 258 blocks, exceeding the 256 cap but
    // fitting the 256 x 256 grid.
    let Some(ctx) = gpu_context_with_max_workgroups(256) else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let n_rows = 16_500u32;
    let m = 16_500usize;
    let rows: Vec<u32> = (0..m)
        .map(|i| ((i * 7 + 3) % n_rows as usize) as u32)
        .collect();
    let values: Vec<u32> = (0..m).map(|i| (i as u32) + 1).collect();
    let (expected_offsets, expected_data) = cpu_csr(n_rows, &rows, &values);
    let result = build(&ctx, &mut pool, &mut cache, n_rows, &rows, &values);
    assert_eq!(result.offsets(), expected_offsets);
    assert_eq!(result.data(), expected_data);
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
