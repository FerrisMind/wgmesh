mod common;

use common::gpu_context;
use rustc_hash::FxHashMap;
use wgmesh_core::WgMeshError;
use wgmesh_gpu::primitives::hash_table::{
    KeyValueU32, PairKey, PairKeyValue, hash_table_u32, pair_table_u32,
};
use wgmesh_gpu::{BufferPool, GpuContext, PipelineCache};

fn setup(ctx: &GpuContext) -> (BufferPool, PipelineCache) {
    let pool = BufferPool::from_context(ctx).expect("GPU context required");
    let cache = PipelineCache::new(ctx.device().expect("GPU context required"));
    (pool, cache)
}

fn cpu_hash_table(entries: &[KeyValueU32]) -> FxHashMap<u32, u32> {
    let mut map: FxHashMap<u32, u32> = FxHashMap::default();
    for entry in entries {
        map.entry(entry.key)
            .and_modify(|value| *value = (*value).min(entry.value))
            .or_insert(entry.value);
    }
    map
}

fn cpu_pair_table(entries: &[PairKeyValue]) -> FxHashMap<PairKey, u32> {
    let mut map: FxHashMap<PairKey, u32> = FxHashMap::default();
    for entry in entries {
        let key = PairKey {
            hi: entry.key_hi,
            lo: entry.key_lo,
        };
        map.entry(key)
            .and_modify(|value| *value = (*value).min(entry.value))
            .or_insert(entry.value);
    }
    map
}

fn expected_from_hash(map: &FxHashMap<u32, u32>, queries: &[u32]) -> Vec<Option<u32>> {
    queries.iter().map(|key| map.get(key).copied()).collect()
}

fn expected_from_pair(map: &FxHashMap<PairKey, u32>, queries: &[PairKey]) -> Vec<Option<u32>> {
    queries.iter().map(|key| map.get(key).copied()).collect()
}

fn mix(index: u32) -> u32 {
    index.wrapping_mul(0x9E37_79B9) ^ (index << 7)
}

/// Keys chosen so `hash(key) & 15` collides: `{1, 3}` share slot 7, `{7, 11}` share slot 4,
/// and `{4, 15}` share slot 5.
fn small_hash_entries() -> Vec<KeyValueU32> {
    vec![
        KeyValueU32 { key: 1, value: 101 },
        KeyValueU32 { key: 3, value: 103 },
        KeyValueU32 { key: 7, value: 107 },
        KeyValueU32 {
            key: 11,
            value: 111,
        },
        KeyValueU32 { key: 4, value: 104 },
        KeyValueU32 {
            key: 15,
            value: 115,
        },
        KeyValueU32 { key: 0, value: 100 },
        KeyValueU32 { key: 2, value: 102 },
    ]
}

/// Exactly `count` entries with `key_hi` covering `0`, `1`, `2` and `0xFFFF_FFFF`.
/// The last three entries add duplicates and near-maximum keys.
fn pair_entries(count: usize) -> Vec<PairKeyValue> {
    let his = [0u32, 1, 2, 0xFFFF_FFFF];
    let generated = count.saturating_sub(3);
    let mut entries: Vec<PairKeyValue> = (0..generated)
        .map(|i| PairKeyValue {
            key_hi: his[(i * 7 + i / 4) % his.len()],
            key_lo: mix(i as u32) ^ 0xA5A5_5A5A,
            value: (i as u32).wrapping_mul(11).wrapping_add(5),
        })
        .collect();
    entries.push(PairKeyValue {
        key_hi: u32::MAX,
        key_lo: u32::MAX,
        value: 7,
    });
    entries.push(PairKeyValue {
        key_hi: u32::MAX,
        key_lo: u32::MAX,
        value: 3,
    });
    entries.push(PairKeyValue {
        key_hi: 0xFFFF_FFFE,
        key_lo: 0xFFFF_FFFE,
        value: 11,
    });
    entries
}

#[test]
fn hash_table_u32_build_and_lookup_matches_reference() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);

    let small_entries = small_hash_entries();
    let small_queries = [
        0u32,
        1,
        2,
        3,
        4,
        7,
        11,
        15,
        5,
        6,
        42,
        0xDEAD_BEEF,
        0xFFFF_FFFE,
    ];
    let small_expected = expected_from_hash(&cpu_hash_table(&small_entries), &small_queries);
    let small_actual = hash_table_u32(
        &ctx,
        &mut pool,
        &mut cache,
        &small_entries,
        &small_queries,
        16,
    )
    .expect("hash table capacity 16");
    assert_eq!(small_actual, small_expected);

    let mut large_entries: Vec<KeyValueU32> = (0..48u32)
        .map(|i| KeyValueU32 {
            key: i.wrapping_mul(97).wrapping_add(3),
            value: i.wrapping_mul(13).wrapping_add(1),
        })
        .collect();
    large_entries.extend([
        KeyValueU32 { key: 7, value: 107 },
        KeyValueU32 {
            key: 11,
            value: 111,
        },
        KeyValueU32 { key: 4, value: 104 },
        KeyValueU32 {
            key: 15,
            value: 115,
        },
        KeyValueU32 {
            key: 0xFFFF_FFFE,
            value: 0,
        },
        KeyValueU32 {
            key: 0xDEAD_BEEF,
            value: 9,
        },
    ]);
    let mut large_queries: Vec<u32> = large_entries.iter().map(|entry| entry.key).collect();
    large_queries.extend([1_000_000, 0xFFFF_FFFD, 0x8000_0000]);
    let large_expected = expected_from_hash(&cpu_hash_table(&large_entries), &large_queries);
    let large_actual = hash_table_u32(
        &ctx,
        &mut pool,
        &mut cache,
        &large_entries,
        &large_queries,
        64,
    )
    .expect("hash table capacity 64");
    assert_eq!(large_actual, large_expected);
}

#[test]
fn hash_table_u32_duplicate_keys_store_minimum_value() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);

    // Keys 7 and 11 collide at capacity 8; key 7 repeats with values 9, 3, 7, 3.
    let entries = [
        KeyValueU32 { key: 7, value: 9 },
        KeyValueU32 { key: 7, value: 3 },
        KeyValueU32 { key: 7, value: 7 },
        KeyValueU32 { key: 7, value: 3 },
        KeyValueU32 { key: 3, value: 50 },
        KeyValueU32 { key: 11, value: 20 },
        KeyValueU32 { key: 11, value: 4 },
    ];
    let queries = [7u32, 11, 3, 8];
    let expected = vec![Some(3), Some(4), Some(50), None];
    for run in 0..4 {
        let actual = hash_table_u32(&ctx, &mut pool, &mut cache, &entries, &queries, 8)
            .unwrap_or_else(|err| panic!("run {run}: hash table failed: {err}"));
        assert_eq!(actual, expected, "run {run}");
    }
}

#[test]
fn hash_table_u32_invalid_capacity_or_reserved_key_is_rejected() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);

    let entries4 = [
        KeyValueU32 { key: 1, value: 1 },
        KeyValueU32 { key: 2, value: 2 },
        KeyValueU32 { key: 3, value: 3 },
        KeyValueU32 { key: 4, value: 4 },
    ];
    for capacity in [0u32, 3, 4] {
        let result = hash_table_u32(&ctx, &mut pool, &mut cache, &entries4, &[1], capacity);
        assert!(
            matches!(result, Err(WgMeshError::InvalidInput(_))),
            "capacity {capacity} must be rejected"
        );
    }
    assert!(matches!(
        hash_table_u32(&ctx, &mut pool, &mut cache, &[], &[], 0),
        Err(WgMeshError::InvalidInput(_))
    ));

    let reserved_entries = [KeyValueU32 {
        key: u32::MAX,
        value: 1,
    }];
    assert!(matches!(
        hash_table_u32(&ctx, &mut pool, &mut cache, &reserved_entries, &[1], 4),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        hash_table_u32(
            &ctx,
            &mut pool,
            &mut cache,
            &[KeyValueU32 { key: 1, value: 1 }],
            &[u32::MAX],
            4,
        ),
        Err(WgMeshError::InvalidInput(_))
    ));
}

#[test]
fn hash_table_u32_is_deterministic_across_runs() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);

    let entries: Vec<KeyValueU32> = (0..257u32)
        .map(|i| {
            let mut key = mix(i) ^ 0x5A5A_A5A5;
            if key == u32::MAX {
                key = 0;
            }
            KeyValueU32 {
                key,
                value: i.wrapping_mul(13).wrapping_add(7),
            }
        })
        .collect();
    let mut queries: Vec<u32> = entries.iter().map(|entry| entry.key).collect();
    queries.extend([u32::MAX - 1, 0x1234_5678, 0]);
    let expected = expected_from_hash(&cpu_hash_table(&entries), &queries);

    let first = hash_table_u32(&ctx, &mut pool, &mut cache, &entries, &queries, 1024)
        .expect("first hash table run");
    let second = hash_table_u32(&ctx, &mut pool, &mut cache, &entries, &queries, 1024)
        .expect("second hash table run");
    assert_eq!(first, second);
    assert_eq!(first, expected);
}

#[test]
fn pair_table_matches_reference_for_keys_above_u32() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);

    let entries = pair_entries(257);
    let map = cpu_pair_table(&entries);
    let mut queries: Vec<PairKey> = entries
        .iter()
        .map(|entry| PairKey {
            hi: entry.key_hi,
            lo: entry.key_lo,
        })
        .collect();
    queries.extend([
        PairKey { hi: 3, lo: 0 },
        PairKey {
            hi: 3,
            lo: u32::MAX,
        },
        PairKey {
            hi: u32::MAX,
            lo: u32::MAX,
        },
        PairKey { hi: 7, lo: 7 },
    ]);
    let expected = expected_from_pair(&map, &queries);
    let actual = pair_table_u32(&ctx, &mut pool, &mut cache, &entries, &queries)
        .expect("pair table reference");
    assert_eq!(actual, expected);
}

#[test]
fn pair_table_duplicate_keys_store_minimum_value() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);

    let entries = [
        PairKeyValue {
            key_hi: 5,
            key_lo: 7,
            value: 9,
        },
        PairKeyValue {
            key_hi: 5,
            key_lo: 7,
            value: 3,
        },
        PairKeyValue {
            key_hi: 5,
            key_lo: 7,
            value: 7,
        },
        PairKeyValue {
            key_hi: 5,
            key_lo: 7,
            value: 3,
        },
        PairKeyValue {
            key_hi: u32::MAX,
            key_lo: u32::MAX,
            value: 10,
        },
        PairKeyValue {
            key_hi: u32::MAX,
            key_lo: u32::MAX,
            value: 2,
        },
        PairKeyValue {
            key_hi: 0,
            key_lo: 0,
            value: u32::MAX,
        },
        PairKeyValue {
            key_hi: 0,
            key_lo: 0,
            value: 5,
        },
    ];
    let queries = [
        PairKey { hi: 5, lo: 7 },
        PairKey {
            hi: u32::MAX,
            lo: u32::MAX,
        },
        PairKey { hi: 0, lo: 0 },
        PairKey { hi: 5, lo: 8 },
    ];
    let expected = vec![Some(3), Some(2), Some(5), None];
    for run in 0..2 {
        let actual = pair_table_u32(&ctx, &mut pool, &mut cache, &entries, &queries)
            .unwrap_or_else(|err| panic!("run {run}: pair table failed: {err}"));
        assert_eq!(actual, expected, "run {run}");
    }
}

#[test]
fn pair_table_empty_inputs_and_absent_queries() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);

    let queries3 = [
        PairKey { hi: 1, lo: 2 },
        PairKey {
            hi: u32::MAX,
            lo: u32::MAX,
        },
        PairKey {
            hi: 0,
            lo: 0xFFFF_FFFE,
        },
    ];
    let empty = pair_table_u32(&ctx, &mut pool, &mut cache, &[], &queries3)
        .expect("pair table empty entries");
    assert_eq!(empty, vec![None, None, None]);

    let entries5: Vec<PairKeyValue> = (0..5u32)
        .map(|i| PairKeyValue {
            key_hi: i,
            key_lo: i * 3,
            value: i + 100,
        })
        .collect();
    let no_queries = pair_table_u32(&ctx, &mut pool, &mut cache, &entries5, &[])
        .expect("pair table empty queries");
    assert!(no_queries.is_empty());

    let absent = [
        PairKey { hi: 7, lo: 0 },
        PairKey { hi: 7, lo: 1 },
        PairKey {
            hi: u32::MAX,
            lo: u32::MAX,
        },
        PairKey {
            hi: 0x8000_0000,
            lo: 0x8000_0000,
        },
    ];
    let missing = pair_table_u32(&ctx, &mut pool, &mut cache, &entries5, &absent)
        .expect("pair table absent queries");
    assert_eq!(missing, vec![None, None, None, None]);
}

#[test]
fn pair_table_is_deterministic_across_runs() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);

    let entries = pair_entries(300);
    let map = cpu_pair_table(&entries);
    let mut queries: Vec<PairKey> = entries
        .iter()
        .map(|entry| PairKey {
            hi: entry.key_hi,
            lo: entry.key_lo,
        })
        .collect();
    queries.extend([
        PairKey { hi: 3, lo: 3 },
        PairKey { hi: 3, lo: 3 },
        PairKey { hi: 2, lo: 0 },
    ]);
    let expected = expected_from_pair(&map, &queries);

    let first = pair_table_u32(&ctx, &mut pool, &mut cache, &entries, &queries)
        .expect("first pair table run");
    let second = pair_table_u32(&ctx, &mut pool, &mut cache, &entries, &queries)
        .expect("second pair table run");
    assert_eq!(first, second);
    assert_eq!(first, expected);
}
