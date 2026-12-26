use super::*;
use crate::mesh::dispatch::checked_blocks;
use crate::mesh::sort::{
    GpuSortedLexPairs, GpuSortedPairs, stable_sort_pairs_lex_u32_gpu, stable_sort_pairs_u32_gpu,
};
use crate::mesh::storage::PassStats;
use crate::tests::gpu::shared_gpu_context;
use crate::{BufferKind, BufferPool, GpuContext, PipelineCache};
use wgmesh_core::{Backend, WgMeshError};

mod ray_signed;

#[test]
fn node_and_triangle_layouts_match_wgsl_sizes() {
    assert_eq!(std::mem::size_of::<BvhNode>() as u64, BVH_NODE_BYTES);
    assert_eq!(
        std::mem::size_of::<BvhTriangle>() as u64,
        BVH_TRIANGLE_BYTES
    );
    assert_eq!(std::mem::offset_of!(BvhNode, meta), 32);
    assert_eq!(std::mem::offset_of!(BvhTriangle, face), 48);
}

#[test]
fn empty_node_sentinels_are_canonical() {
    assert_eq!(
        EMPTY_NODE_MIN,
        [f32::INFINITY, f32::INFINITY, f32::INFINITY, 0.0]
    );
    assert_eq!(
        EMPTY_NODE_MAX,
        [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0]
    );
    assert_eq!(BVH_LEAF_SIZE, 4);
    assert_eq!(BVH_MAX_STACK, 64);
}

#[test]
fn layout_boundaries_match_balanced_heap_formula() {
    let expected = [
        (1u32, 1u32, 0u32, 1u32),
        (2, 1, 0, 1),
        (4, 1, 0, 1),
        (5, 2, 1, 3),
        (9, 4, 2, 7),
        (63, 16, 4, 31),
        (64, 16, 4, 31),
        (65, 32, 5, 63),
    ];
    for (face_count, leaf_slots, height, node_count) in expected {
        let layout = BvhLayout::new(face_count).expect("valid layout");
        assert_eq!(layout.face_count, face_count);
        assert_eq!(layout.leaf_slots, leaf_slots);
        assert_eq!(layout.height, height);
        assert_eq!(layout.node_count, node_count);
        assert_eq!(layout.node_bytes, u64::from(node_count) * 48);
        assert_eq!(layout.triangle_bytes, u64::from(face_count) * 64);
        assert_eq!(
            layout.tri_bounds_bytes().expect("bounds bytes"),
            u64::from(face_count) * 48
        );
    }
}

#[test]
fn layout_rejects_empty_and_oversized_face_counts() {
    let empty = BvhLayout::new(0).expect_err("zero faces must fail");
    assert!(matches!(empty, WgMeshError::InvalidInput(_)), "{empty}");
    for face_count in [((1u32 << 28) * 4) + 1, u32::MAX] {
        let oversized = BvhLayout::new(face_count).expect_err("oversized mesh must fail");
        assert!(
            matches!(oversized, WgMeshError::LimitExceeded(_)),
            "{face_count}: {oversized}"
        );
    }
}

#[test]
fn checked_blocks_boundaries_and_zero() {
    let limits = wgpu::Limits {
        max_compute_workgroups_per_dimension: 3,
        ..Default::default()
    };
    assert_eq!(checked_blocks(0, &limits).expect("zero"), 0);
    assert_eq!(checked_blocks(1, &limits).expect("one"), 1);
    assert_eq!(checked_blocks(64, &limits).expect("64"), 1);
    assert_eq!(checked_blocks(65, &limits).expect("65"), 2);
    assert_eq!(checked_blocks(192, &limits).expect("exact limit"), 3);
    assert_eq!(checked_blocks(193, &limits).expect("2D grid"), 4);
    assert_eq!(
        checked_blocks(576, &limits).expect("n * n block boundary"),
        9
    );
    let over = checked_blocks(577, &limits).expect_err("over 2D capacity");
    assert!(matches!(over, WgMeshError::LimitExceeded(_)), "{over}");
    assert!(
        over.to_string().contains("3x3"),
        "error must mention the grid capacity: {over}"
    );

    let defaults = wgpu::Limits::default();
    let default_max = defaults.max_compute_workgroups_per_dimension;
    if let Ok(count) = u32::try_from(u64::from(default_max) * 64) {
        assert_eq!(
            checked_blocks(count, &defaults).expect("max work"),
            default_max
        );
        if let Some(over_count) = count.checked_add(1) {
            assert_eq!(
                checked_blocks(over_count, &defaults).expect("2D row after max work"),
                default_max + 1
            );
        }
    }
    assert_eq!(
        checked_blocks(6_000_000, &defaults).expect("six million items"),
        93_750
    );
}

#[test]
fn preflight_query_count_matches_checked_blocks() {
    let limits = wgpu::Limits {
        max_compute_workgroups_per_dimension: 2,
        ..Default::default()
    };
    assert_eq!(preflight_query_count(0, &limits).expect("zero"), 0);
    assert_eq!(preflight_query_count(64, &limits).expect("64"), 1);
    assert_eq!(preflight_query_count(128, &limits).expect("128"), 2);
    assert_eq!(preflight_query_count(129, &limits).expect("129"), 3);
    assert_eq!(
        preflight_query_count(256, &limits).expect("n * n blocks"),
        4
    );
    let over = preflight_query_count(257, &limits).expect_err("257");
    assert!(matches!(over, WgMeshError::LimitExceeded(_)), "{over}");
    assert!(
        over.to_string().contains("2x2"),
        "error must mention the grid capacity: {over}"
    );
    for count in [0u32, 1, 63, 64, 65, 129, 256, 257, 1000] {
        assert_eq!(
            preflight_query_count(count, &limits).is_ok(),
            checked_blocks(count, &limits).is_ok(),
            "count {count}"
        );
    }
}

#[test]
fn decode_helpers_round_trip_host_values() {
    let floats = [1.5f32, -2.25, 0.0, f32::INFINITY];
    let mut float_bytes = Vec::new();
    for value in floats {
        float_bytes.extend_from_slice(&value.to_ne_bytes());
    }
    assert_eq!(decode_f32s(&float_bytes), floats);

    let ints = [0u32, 1, 0xdead_beef, u32::MAX];
    let mut int_bytes = Vec::new();
    for value in ints {
        int_bytes.extend_from_slice(&value.to_ne_bytes());
    }
    assert_eq!(decode_u32s(&int_bytes), ints);

    let triples = [[0.25f32, 0.5, 0.25], [1.0, 0.0, 0.0]];
    let mut uvw_bytes = Vec::new();
    for triple in triples {
        for value in [triple[0], triple[1], triple[2], 0.0] {
            uvw_bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    assert_eq!(decode_uvw_triples(&uvw_bytes), triples);

    // A trailing partial element is ignored rather than panicking.
    assert_eq!(
        decode_u32s(&[1, 2, 3, 4, 5]),
        vec![u32::from_ne_bytes([1, 2, 3, 4])]
    );
}

fn expect_error<T>(result: std::result::Result<T, WgMeshError>, what: &str) -> WgMeshError {
    match result {
        Err(err) => err,
        Ok(_) => panic!("{what}"),
    }
}

fn sorted_pairs_oracle(keys: &[u32], values: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut pairs: Vec<(u32, u32)> = keys.iter().copied().zip(values.iter().copied()).collect();
    pairs.sort_by_key(|&(key, _)| key);
    (
        pairs.iter().map(|&(key, _)| key).collect(),
        pairs.iter().map(|&(_, value)| value).collect(),
    )
}

fn sorted_lex_oracle(hi: &[u32], lo: &[u32], payload: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut triples: Vec<(u32, u32, u32)> = hi
        .iter()
        .copied()
        .zip(lo.iter().copied())
        .zip(payload.iter().copied())
        .map(|((hi, lo), payload)| (hi, lo, payload))
        .collect();
    triples.sort_by_key(|&(hi, lo, _)| (hi, lo));
    (
        triples.iter().map(|&(hi, _, _)| hi).collect(),
        triples.iter().map(|&(_, lo, _)| lo).collect(),
        triples.iter().map(|&(_, _, payload)| payload).collect(),
    )
}

fn sort_pairs_case(ctx: &GpuContext, count: usize) -> (Vec<u32>, Vec<u32>, PassStats) {
    let keys: Vec<u32> = (0..count)
        .map(|index| ((index * 37 + (index / 5) * 11) % 17) as u32)
        .collect();
    let values: Vec<u32> = (0..count).map(|index| 1000u32 + index as u32).collect();
    let mut pool = BufferPool::from_context(ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let keys_in = pool.upload(&keys).expect("upload keys");
    let values_in = pool.upload(&values).expect("upload values");
    let mut passes = PassStats::new();
    let sorted: GpuSortedPairs = stable_sort_pairs_u32_gpu(
        ctx,
        &mut pool,
        &mut cache,
        &keys_in,
        &values_in,
        count as u32,
        &mut passes,
    )
    .expect("sort");
    assert_eq!(sorted.len as usize, count);
    let out_keys = pool
        .readback::<u32>(&sorted.keys, count)
        .expect("read keys");
    let out_values = pool
        .readback::<u32>(&sorted.values, count)
        .expect("read values");
    sorted.release(&mut pool);
    pool.release(BufferKind::Storage, keys_in);
    pool.release(BufferKind::Storage, values_in);
    (out_keys, out_values, passes)
}

fn sort_lex_case(ctx: &GpuContext, count: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>, PassStats) {
    let hi: Vec<u32> = (0..count)
        .map(|index| ((index * 13 + index / 7) % 5) as u32)
        .collect();
    let lo: Vec<u32> = (0..count)
        .map(|index| ((index * 29 + index / 3) % 11) as u32)
        .collect();
    let payload: Vec<u32> = (0..count).map(|index| 7u32 + index as u32 * 2).collect();
    let mut pool = BufferPool::from_context(ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let hi_in = pool.upload(&hi).expect("upload hi");
    let lo_in = pool.upload(&lo).expect("upload lo");
    let payload_in = pool.upload(&payload).expect("upload payload");
    let mut passes = PassStats::new();
    let sorted: GpuSortedLexPairs = stable_sort_pairs_lex_u32_gpu(
        ctx,
        &mut pool,
        &mut cache,
        &hi_in,
        &lo_in,
        &payload_in,
        count as u32,
        &mut passes,
    )
    .expect("lex sort");
    assert_eq!(sorted.len as usize, count);
    let out_hi = pool.readback::<u32>(&sorted.hi, count).expect("read hi");
    let out_lo = pool.readback::<u32>(&sorted.lo, count).expect("read lo");
    let out_payload = pool
        .readback::<u32>(&sorted.payload, count)
        .expect("read payload");
    sorted.release(&mut pool);
    pool.release(BufferKind::Storage, hi_in);
    pool.release(BufferKind::Storage, lo_in);
    pool.release(BufferKind::Storage, payload_in);
    (out_hi, out_lo, out_payload, passes)
}

#[test]
fn gpu_single_key_sort_is_stable_and_matches_cpu_oracle() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    for count in [1usize, 2, 63, 64, 65, 137] {
        let keys: Vec<u32> = (0..count)
            .map(|index| ((index * 37 + (index / 5) * 11) % 17) as u32)
            .collect();
        let values: Vec<u32> = (0..count).map(|index| 1000u32 + index as u32).collect();
        let (expected_keys, expected_values) = sorted_pairs_oracle(&keys, &values);
        let (actual_keys, actual_values, passes) = sort_pairs_case(&ctx, count);
        assert_eq!(actual_keys, expected_keys, "count {count} keys");
        assert_eq!(actual_values, expected_values, "count {count} values");
        assert_eq!(passes.stages(), 1, "count {count} stages");
        assert_eq!(passes.dispatches(), 16, "count {count} dispatches");
    }
}

#[test]
fn gpu_lex_sort_is_stable_and_matches_cpu_oracle() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    for count in [1usize, 2, 63, 64, 65, 137] {
        let hi: Vec<u32> = (0..count)
            .map(|index| ((index * 13 + index / 7) % 5) as u32)
            .collect();
        let lo: Vec<u32> = (0..count)
            .map(|index| ((index * 29 + index / 3) % 11) as u32)
            .collect();
        let payload: Vec<u32> = (0..count).map(|index| 7u32 + index as u32 * 2).collect();
        let (expected_hi, expected_lo, expected_payload) = sorted_lex_oracle(&hi, &lo, &payload);
        let (actual_hi, actual_lo, actual_payload, passes) = sort_lex_case(&ctx, count);
        assert_eq!(actual_hi, expected_hi, "count {count} hi");
        assert_eq!(actual_lo, expected_lo, "count {count} lo");
        assert_eq!(actual_payload, expected_payload, "count {count} payload");
        assert_eq!(passes.stages(), 1, "count {count} stages");
        assert_eq!(passes.dispatches(), 35, "count {count} dispatches");
    }
}

#[test]
fn gpu_sort_helpers_handle_zero_count_without_dispatch() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let empty = pool.upload::<u32>(&[]).expect("empty input");
    let mut passes = PassStats::new();
    let sorted =
        stable_sort_pairs_u32_gpu(&ctx, &mut pool, &mut cache, &empty, &empty, 0, &mut passes)
            .expect("zero single sort");
    assert_eq!(sorted.len, 0);
    assert_eq!(passes, PassStats::default());
    assert!(sorted.keys.size() >= 4);
    assert!(sorted.values.size() >= 4);
    sorted.release(&mut pool);

    let lex = stable_sort_pairs_lex_u32_gpu(
        &ctx,
        &mut pool,
        &mut cache,
        &empty,
        &empty,
        &empty,
        0,
        &mut passes,
    )
    .expect("zero lex sort");
    assert_eq!(lex.len, 0);
    assert_eq!(passes, PassStats::default());
    assert!(lex.hi.size() >= 4);
    assert!(lex.lo.size() >= 4);
    assert!(lex.payload.size() >= 4);
    lex.release(&mut pool);
    pool.release(BufferKind::Storage, empty);
}

#[test]
fn gpu_sort_helpers_reject_short_input_buffers() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let tiny = pool.upload(&[1u32]).expect("tiny input");
    let mut passes = PassStats::new();
    let err = expect_error(
        stable_sort_pairs_u32_gpu(&ctx, &mut pool, &mut cache, &tiny, &tiny, 2, &mut passes),
        "short single input",
    );
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    assert_eq!(passes, PassStats::default());

    let err = expect_error(
        stable_sort_pairs_lex_u32_gpu(
            &ctx,
            &mut pool,
            &mut cache,
            &tiny,
            &tiny,
            &tiny,
            2,
            &mut passes,
        ),
        "short lex input",
    );
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    assert_eq!(passes, PassStats::default());
    pool.release(BufferKind::Storage, tiny);
}

#[test]
fn gpu_sort_helpers_reject_cpu_contexts() {
    let Some(gpu_ctx) = shared_gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&gpu_ctx).expect("pool");
    let mut cache = PipelineCache::new(gpu_ctx.device().expect("device"));
    let input = pool.upload(&[1u32, 2]).expect("input");
    let cpu_ctx = GpuContext::new(Backend::Cpu).expect("cpu context");
    let mut passes = PassStats::new();
    let err = expect_error(
        stable_sort_pairs_u32_gpu(
            &cpu_ctx,
            &mut pool,
            &mut cache,
            &input,
            &input,
            2,
            &mut passes,
        ),
        "cpu single sort",
    );
    assert!(matches!(err, WgMeshError::BackendUnsupported(_)), "{err}");
    let err = expect_error(
        stable_sort_pairs_lex_u32_gpu(
            &cpu_ctx,
            &mut pool,
            &mut cache,
            &input,
            &input,
            &input,
            2,
            &mut passes,
        ),
        "cpu lex sort",
    );
    assert!(matches!(err, WgMeshError::BackendUnsupported(_)), "{err}");
    assert_eq!(passes, PassStats::default());
    pool.release(BufferKind::Storage, input);
}
