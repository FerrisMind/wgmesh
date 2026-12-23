//! GPU hash table primitives.
//!
//! [`hash_table_u32`] is an open-addressed `u32 -> u32` table using linear probing and
//! [`atomicMin`](https://www.w3.org/TR/WGSL/#atomic-builtin-functions) so duplicate keys keep
//! the minimum value regardless of atomic ordering. Keys and values are stored in separate
//! atomic arrays; `u32::MAX` is reserved as the empty-slot sentinel.
//!
//! [`pair_table_u32`] is the two-word-key fallback: entries are sorted by `(hi, lo)` with two
//! stable radix sorts, deduplicated on the GPU keeping the minimum value, then queried with
//! binary search.

use bytemuck::{Pod, Zeroable};
use wgmesh_core::{Result, WgMeshError};

use super::radix_sort_pairs::{RadixScratch, encode_radix_sort_pairs};
use super::{validate_len, workgroup_count};
use crate::error::capture_gpu_errors;
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const HASH_TABLE_WGSL: &str = include_str!("../../shaders/hash_table.wgsl");
const PAIR_GATHER_WGSL: &str = include_str!("../../shaders/pair_gather.wgsl");
const PAIR_RECORDS_WGSL: &str = include_str!("../../shaders/pair_records.wgsl");
const PAIR_DEDUP_WGSL: &str = include_str!("../../shaders/pair_dedup.wgsl");
const PAIR_LOOKUP_WGSL: &str = include_str!("../../shaders/pair_lookup.wgsl");

/// Reserved empty-slot sentinel key; rejected as table input.
const EMPTY_KEY: u32 = u32::MAX;

/// `(key, value)` entry for [`hash_table_u32`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct KeyValueU32 {
    /// Hash key; `u32::MAX` is reserved as the empty-slot sentinel and rejected as input.
    pub key: u32,
    /// Stored value.
    pub value: u32,
}

/// Two-word key `(hi, lo)` for [`pair_table_u32`] (fallback when keys don't fit `u32`).
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct PairKey {
    /// High word (primary sort key).
    pub hi: u32,
    /// Low word (secondary sort key).
    pub lo: u32,
}

/// Entry for [`pair_table_u32`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PairKeyValue {
    /// High word of the key.
    pub key_hi: u32,
    /// Low word of the key.
    pub key_lo: u32,
    /// Stored value.
    pub value: u32,
}

/// Uniform control block shared by the hash table shader entry points.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct HashParams {
    table_size: u32,
    n: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Uniform control block shared by the pair fallback shaders.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PairParams {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// Validated problem shape for [`run_hash_table`].
#[derive(Debug, Clone, Copy)]
struct HashTableShape {
    capacity: u32,
    entry_count: u32,
    query_count: u32,
}

/// Validated problem shape for [`run_pair_table`].
#[derive(Debug, Clone, Copy)]
struct PairShape {
    entry_count: u32,
    query_count: u32,
}

/// Open-addressed `u32 -> u32` table: build from `entries`, then look up `queries`.
///
/// Duplicate keys store the minimum value (deterministic regardless of atomic ordering); absent
/// keys return `None`. `capacity` must be a power of two strictly greater than `entries.len()`.
///
/// # Errors
/// - `InvalidInput` if `capacity == 0`, `!capacity.is_power_of_two()`, `entries.len() >= capacity`,
///   `entries.len()`/`queries.len()` exceed `u32::MAX`, or a key equals `u32::MAX`.
/// - `LimitExceeded` if buffers or dispatch counts exceed device limits.
pub fn hash_table_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    entries: &[KeyValueU32],
    queries: &[u32],
    capacity: u32,
) -> Result<Vec<Option<u32>>> {
    validate_capacity(capacity, entries.len())?;
    let entry_count = validate_len(entries.len())?;
    let query_count = validate_len(queries.len())?;
    validate_hash_keys(entries, queries)?;
    if entries.is_empty() {
        return Ok(vec![None; queries.len()]);
    }
    if queries.is_empty() {
        return Ok(Vec::new());
    }
    validate_hash_dispatch(ctx, capacity, entry_count, query_count)?;

    let shape = HashTableShape {
        capacity,
        entry_count,
        query_count,
    };
    let mut owned = Vec::new();
    let result = run_hash_table(ctx, pool, cache, entries, queries, shape, &mut owned);
    for (kind, buffer) in owned {
        pool.release(kind, buffer);
    }
    result
}

/// Two-u32 key fallback: sort-based table (radix sort on `(hi, lo)` + dedup + binary search).
///
/// Duplicate keys store the minimum value. Empty `entries` returns `None` for every query.
///
/// # Errors
/// - `InvalidInput` if lengths exceed `u32::MAX`.
/// - `LimitExceeded` if buffers or dispatch counts exceed device limits.
pub fn pair_table_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    entries: &[PairKeyValue],
    queries: &[PairKey],
) -> Result<Vec<Option<u32>>> {
    let entry_count = validate_len(entries.len())?;
    let query_count = validate_len(queries.len())?;
    if entries.is_empty() {
        return Ok(vec![None; queries.len()]);
    }
    if queries.is_empty() {
        return Ok(Vec::new());
    }
    validate_pair_dispatch(ctx, entry_count, query_count)?;

    let shape = PairShape {
        entry_count,
        query_count,
    };
    let mut owned = Vec::new();
    let result = run_pair_table(ctx, pool, cache, entries, queries, shape, &mut owned);
    for (kind, buffer) in owned {
        pool.release(kind, buffer);
    }
    result
}

/// Validate that `capacity` is a nonzero power of two strictly greater than `entry_count`.
///
/// # Errors
/// `InvalidInput` when the capacity constraints are violated.
fn validate_capacity(capacity: u32, entry_count: usize) -> Result<()> {
    if capacity == 0 || !capacity.is_power_of_two() {
        return Err(WgMeshError::InvalidInput(format!(
            "hash table capacity {capacity} must be a nonzero power of two"
        )));
    }
    if entry_count >= capacity as usize {
        return Err(WgMeshError::InvalidInput(format!(
            "hash table entry count {entry_count} must be smaller than capacity {capacity}"
        )));
    }
    Ok(())
}

/// Reject `u32::MAX` in entry keys and query keys (reserved empty-slot sentinel).
///
/// # Errors
/// `InvalidInput` when an entry or query key equals `u32::MAX`.
fn validate_hash_keys(entries: &[KeyValueU32], queries: &[u32]) -> Result<()> {
    if let Some(index) = entries.iter().position(|entry| entry.key == EMPTY_KEY) {
        return Err(WgMeshError::InvalidInput(format!(
            "hash table entry {index} uses reserved key u32::MAX"
        )));
    }
    if let Some(index) = queries.iter().position(|&key| key == EMPTY_KEY) {
        return Err(WgMeshError::InvalidInput(format!(
            "hash table query {index} uses reserved key u32::MAX"
        )));
    }
    Ok(())
}

fn validate_hash_dispatch(
    ctx: &GpuContext,
    capacity: u32,
    entry_count: u32,
    query_count: u32,
) -> Result<()> {
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    for (label, items) in [
        ("capacity", capacity),
        ("entries", entry_count),
        ("queries", query_count),
    ] {
        let blocks = workgroup_count(items);
        if blocks > max {
            return Err(WgMeshError::LimitExceeded(format!(
                "hash table {label} require {blocks} workgroups, exceeding \
                 max_compute_workgroups_per_dimension {max}"
            )));
        }
    }
    Ok(())
}

fn validate_pair_dispatch(ctx: &GpuContext, entry_count: u32, query_count: u32) -> Result<()> {
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    for (label, items) in [("entries", entry_count), ("queries", query_count)] {
        let blocks = workgroup_count(items);
        if blocks > max {
            return Err(WgMeshError::LimitExceeded(format!(
                "pair table {label} require {blocks} workgroups, exceeding \
                 max_compute_workgroups_per_dimension {max}"
            )));
        }
    }
    Ok(())
}

/// Mix a `u32` key with the Murmur3 finalizer; must match `hash_u32` in `hash_table.wgsl`.
#[cfg(test)] // CPU reference locked to the WGSL implementation by unit tests
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    x = x.wrapping_mul(0xc2b2_ae35);
    x ^= x >> 16;
    x
}

fn run_hash_table(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    entries: &[KeyValueU32],
    queries: &[u32],
    shape: HashTableShape,
    owned: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<Vec<Option<u32>>> {
    let device = ctx.device()?;
    let queue = ctx.queue()?;

    let keys: Vec<u32> = entries.iter().map(|entry| entry.key).collect();
    let values: Vec<u32> = entries.iter().map(|entry| entry.value).collect();
    let table_bytes = u64::from(shape.capacity) * 4;
    let query_bytes = u64::from(shape.query_count) * 4;

    let keys_in = upload_owned(pool, &keys, owned)?;
    let values_in = upload_owned(pool, &values, owned)?;
    let table_keys = acquire_owned(pool, BufferKind::Storage, table_bytes, owned)?;
    let table_values = acquire_owned(pool, BufferKind::Storage, table_bytes, owned)?;
    let out_values = acquire_owned(pool, BufferKind::Storage, query_bytes, owned)?;
    let out_found = acquire_owned(pool, BufferKind::Storage, query_bytes, owned)?;
    let insert_params = HashParams {
        table_size: shape.capacity,
        n: shape.entry_count,
        _pad0: 0,
        _pad1: 0,
    };
    let insert_params_buf = uniform_owned(pool, &insert_params, owned)?;
    let lookup_params = HashParams {
        table_size: shape.capacity,
        n: shape.query_count,
        _pad0: 0,
        _pad1: 0,
    };
    let lookup_params_buf = uniform_owned(pool, &lookup_params, owned)?;

    let init_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage(1),
        BindingSpec::storage(2),
    ];
    let init_layout = cache.bind_group_layout(&init_specs)?;
    let init_pipeline = cache.compute_pipeline(HASH_TABLE_WGSL, "init", &init_specs)?;
    let init_group = create_bind_group(
        device,
        "wgmesh-hash-table-init",
        &init_layout,
        &[
            (0, insert_params_buf.as_entire_binding()),
            (1, table_keys.as_entire_binding()),
            (2, table_values.as_entire_binding()),
        ],
    )?;

    let insert_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage_read_only(2),
        BindingSpec::storage(3),
        BindingSpec::storage(4),
    ];
    let insert_layout = cache.bind_group_layout(&insert_specs)?;
    let insert_pipeline = cache.compute_pipeline(HASH_TABLE_WGSL, "insert", &insert_specs)?;
    let insert_group = create_bind_group(
        device,
        "wgmesh-hash-table-insert",
        &insert_layout,
        &[
            (0, insert_params_buf.as_entire_binding()),
            (1, keys_in.as_entire_binding()),
            (2, values_in.as_entire_binding()),
            (3, table_keys.as_entire_binding()),
            (4, table_values.as_entire_binding()),
        ],
    )?;

    let lookup_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage(1),
        BindingSpec::storage(2),
        BindingSpec::storage_read_only(3),
        BindingSpec::storage(4),
        BindingSpec::storage(5),
    ];
    let lookup_layout = cache.bind_group_layout(&lookup_specs)?;
    let lookup_pipeline = cache.compute_pipeline(HASH_TABLE_WGSL, "lookup", &lookup_specs)?;
    let queries_in = upload_owned(pool, queries, owned)?;
    let lookup_group = create_bind_group(
        device,
        "wgmesh-hash-table-lookup",
        &lookup_layout,
        &[
            (0, lookup_params_buf.as_entire_binding()),
            (1, table_keys.as_entire_binding()),
            (2, table_values.as_entire_binding()),
            (3, queries_in.as_entire_binding()),
            (4, out_values.as_entire_binding()),
            (5, out_found.as_entire_binding()),
        ],
    )?;

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wgmesh-hash-table"),
    });
    dispatch(
        &mut encoder,
        "wgmesh-hash-table-init",
        &init_pipeline,
        &init_group,
        workgroup_count(shape.capacity),
    );
    dispatch(
        &mut encoder,
        "wgmesh-hash-table-insert",
        &insert_pipeline,
        &insert_group,
        workgroup_count(shape.entry_count),
    );
    dispatch(
        &mut encoder,
        "wgmesh-hash-table-lookup",
        &lookup_pipeline,
        &lookup_group,
        workgroup_count(shape.query_count),
    );
    let _ = queue.submit([encoder.finish()]);
    poll_device(device)?;

    let len = shape.query_count as usize;
    let found = pool.readback::<u32>(&out_found, len)?;
    let read_values = pool.readback::<u32>(&out_values, len)?;
    Ok(found
        .into_iter()
        .zip(read_values)
        .map(|(flag, value)| (flag != 0).then_some(value))
        .collect())
}

fn run_pair_table(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    entries: &[PairKeyValue],
    queries: &[PairKey],
    shape: PairShape,
    owned: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<Vec<Option<u32>>> {
    let device = ctx.device()?;
    let queue = ctx.queue()?;
    let n = shape.entry_count;
    let query_count = shape.query_count;
    let item_bytes = u64::from(n) * 4;
    let query_bytes = u64::from(query_count) * 4;

    let hi: Vec<u32> = entries.iter().map(|entry| entry.key_hi).collect();
    let lo: Vec<u32> = entries.iter().map(|entry| entry.key_lo).collect();
    let val: Vec<u32> = entries.iter().map(|entry| entry.value).collect();
    let indices: Vec<u32> = (0..n).collect();

    let hi_buf = upload_owned(pool, &hi, owned)?;
    let lo_buf = upload_owned(pool, &lo, owned)?;
    let val_buf = upload_owned(pool, &val, owned)?;
    let idx_buf = upload_owned(pool, &indices, owned)?;
    let hi_of_order_buf = acquire_owned(pool, BufferKind::Storage, item_bytes, owned)?;
    let sorted_hi_buf = acquire_owned(pool, BufferKind::Storage, item_bytes, owned)?;
    let sorted_lo_buf = acquire_owned(pool, BufferKind::Storage, item_bytes, owned)?;
    let sorted_val_buf = acquire_owned(pool, BufferKind::Storage, item_bytes, owned)?;
    let uniq_hi_buf = acquire_owned(pool, BufferKind::Storage, item_bytes, owned)?;
    let uniq_lo_buf = acquire_owned(pool, BufferKind::Storage, item_bytes, owned)?;
    let uniq_val_buf = acquire_owned(pool, BufferKind::Storage, item_bytes, owned)?;
    let meta_buf = acquire_owned(pool, BufferKind::Storage, 4, owned)?;
    let queries_buf = upload_owned(pool, queries, owned)?;
    let out_values_buf = acquire_owned(pool, BufferKind::Storage, query_bytes, owned)?;
    let out_found_buf = acquire_owned(pool, BufferKind::Storage, query_bytes, owned)?;
    let n_params = PairParams {
        n,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let n_params_buf = uniform_owned(pool, &n_params, owned)?;
    let query_params = PairParams {
        n: query_count,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let query_params_buf = uniform_owned(pool, &query_params, owned)?;

    let mut scratch1 = RadixScratch::new(pool, n)?;
    let mut scratch2 = match RadixScratch::new(pool, n) {
        Ok(scratch) => scratch,
        Err(err) => {
            scratch1.release(pool);
            return Err(err);
        }
    };

    let result = (|| -> Result<Vec<Option<u32>>> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-pair-table"),
        });

        // Sort by low word first so the second stable sort keeps lo order within equal hi.
        encode_radix_sort_pairs(ctx, cache, &mut encoder, &lo_buf, &idx_buf, &mut scratch1)?;

        let gather_specs = [
            BindingSpec::uniform(0),
            BindingSpec::storage_read_only(1),
            BindingSpec::storage_read_only(2),
            BindingSpec::storage(3),
        ];
        let gather_layout = cache.bind_group_layout(&gather_specs)?;
        let gather_pipeline = cache.compute_pipeline(PAIR_GATHER_WGSL, "main", &gather_specs)?;
        let gather_group = create_bind_group(
            device,
            "wgmesh-pair-gather",
            &gather_layout,
            &[
                (0, n_params_buf.as_entire_binding()),
                (1, hi_buf.as_entire_binding()),
                (2, scratch1.values_a.as_entire_binding()),
                (3, hi_of_order_buf.as_entire_binding()),
            ],
        )?;
        dispatch(
            &mut encoder,
            "wgmesh-pair-gather",
            &gather_pipeline,
            &gather_group,
            workgroup_count(n),
        );

        encode_radix_sort_pairs(
            ctx,
            cache,
            &mut encoder,
            &hi_of_order_buf,
            &scratch1.values_a,
            &mut scratch2,
        )?;

        let records_specs = [
            BindingSpec::uniform(0),
            BindingSpec::storage_read_only(1),
            BindingSpec::storage_read_only(2),
            BindingSpec::storage_read_only(3),
            BindingSpec::storage_read_only(4),
            BindingSpec::storage(5),
            BindingSpec::storage(6),
            BindingSpec::storage(7),
        ];
        let records_layout = cache.bind_group_layout(&records_specs)?;
        let records_pipeline = cache.compute_pipeline(PAIR_RECORDS_WGSL, "main", &records_specs)?;
        let records_group = create_bind_group(
            device,
            "wgmesh-pair-records",
            &records_layout,
            &[
                (0, n_params_buf.as_entire_binding()),
                (1, hi_buf.as_entire_binding()),
                (2, lo_buf.as_entire_binding()),
                (3, val_buf.as_entire_binding()),
                (4, scratch2.values_a.as_entire_binding()),
                (5, sorted_hi_buf.as_entire_binding()),
                (6, sorted_lo_buf.as_entire_binding()),
                (7, sorted_val_buf.as_entire_binding()),
            ],
        )?;
        dispatch(
            &mut encoder,
            "wgmesh-pair-records",
            &records_pipeline,
            &records_group,
            workgroup_count(n),
        );

        let dedup_specs = [
            BindingSpec::uniform(0),
            BindingSpec::storage_read_only(1),
            BindingSpec::storage_read_only(2),
            BindingSpec::storage_read_only(3),
            BindingSpec::storage(4),
            BindingSpec::storage(5),
            BindingSpec::storage(6),
            BindingSpec::storage(7),
        ];
        let dedup_layout = cache.bind_group_layout(&dedup_specs)?;
        let dedup_pipeline = cache.compute_pipeline(PAIR_DEDUP_WGSL, "main", &dedup_specs)?;
        let dedup_group = create_bind_group(
            device,
            "wgmesh-pair-dedup",
            &dedup_layout,
            &[
                (0, n_params_buf.as_entire_binding()),
                (1, sorted_hi_buf.as_entire_binding()),
                (2, sorted_lo_buf.as_entire_binding()),
                (3, sorted_val_buf.as_entire_binding()),
                (4, uniq_hi_buf.as_entire_binding()),
                (5, uniq_lo_buf.as_entire_binding()),
                (6, uniq_val_buf.as_entire_binding()),
                (7, meta_buf.as_entire_binding()),
            ],
        )?;
        dispatch(
            &mut encoder,
            "wgmesh-pair-dedup",
            &dedup_pipeline,
            &dedup_group,
            1,
        );

        let lookup_specs = [
            BindingSpec::uniform(0),
            BindingSpec::storage_read_only(1),
            BindingSpec::storage_read_only(2),
            BindingSpec::storage_read_only(3),
            BindingSpec::storage_read_only(4),
            BindingSpec::storage_read_only(5),
            BindingSpec::storage(6),
            BindingSpec::storage(7),
        ];
        let lookup_layout = cache.bind_group_layout(&lookup_specs)?;
        let lookup_pipeline = cache.compute_pipeline(PAIR_LOOKUP_WGSL, "main", &lookup_specs)?;
        let lookup_group = create_bind_group(
            device,
            "wgmesh-pair-lookup",
            &lookup_layout,
            &[
                (0, query_params_buf.as_entire_binding()),
                (1, uniq_hi_buf.as_entire_binding()),
                (2, uniq_lo_buf.as_entire_binding()),
                (3, uniq_val_buf.as_entire_binding()),
                (4, meta_buf.as_entire_binding()),
                (5, queries_buf.as_entire_binding()),
                (6, out_values_buf.as_entire_binding()),
                (7, out_found_buf.as_entire_binding()),
            ],
        )?;
        dispatch(
            &mut encoder,
            "wgmesh-pair-lookup",
            &lookup_pipeline,
            &lookup_group,
            workgroup_count(query_count),
        );

        let _ = queue.submit([encoder.finish()]);
        poll_device(device)?;
        let len = query_count as usize;
        let found = pool.readback::<u32>(&out_found_buf, len)?;
        let read_values = pool.readback::<u32>(&out_values_buf, len)?;
        Ok(found
            .into_iter()
            .zip(read_values)
            .map(|(flag, value)| (flag != 0).then_some(value))
            .collect())
    })();

    scratch1.release(pool);
    scratch2.release(pool);
    result
}

fn acquire_owned(
    pool: &mut BufferPool,
    kind: BufferKind,
    bytes: u64,
    owned: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<wgpu::Buffer> {
    let buffer = pool.acquire(kind, bytes)?;
    owned.push((kind, buffer.clone()));
    Ok(buffer)
}

fn upload_owned<T: Pod>(
    pool: &mut BufferPool,
    data: &[T],
    owned: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<wgpu::Buffer> {
    let buffer = pool.upload(data)?;
    owned.push((BufferKind::Storage, buffer.clone()));
    Ok(buffer)
}

fn uniform_owned<T: Pod>(
    pool: &mut BufferPool,
    params: &T,
    owned: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<wgpu::Buffer> {
    let buffer = pool.upload_uniform(params)?;
    owned.push((BufferKind::Uniform, buffer.clone()));
    Ok(buffer)
}

fn create_bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    bindings: &[(u32, wgpu::BindingResource<'_>)],
) -> Result<wgpu::BindGroup> {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = bindings
        .iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: resource.clone(),
        })
        .collect();
    capture_gpu_errors(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        })
    })
}

fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
    workgroups: u32,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(workgroups, 1, 1);
}

fn poll_device(device: &wgpu::Device) -> Result<()> {
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map(|_| ())
        .map_err(|err| WgMeshError::BufferMapFailed(format!("device poll failed: {err}")))
}

#[cfg(test)]
mod tests;
