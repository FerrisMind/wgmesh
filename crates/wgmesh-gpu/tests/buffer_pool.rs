mod common;

use common::gpu_context;
use wgmesh_core::{Backend, WgMeshError};
use wgmesh_gpu::{BufferKind, BufferPool, GpuContext};

#[test]
fn pool_rejects_cpu_context() {
    let ctx = GpuContext::new(Backend::Cpu).expect("CPU context");
    match BufferPool::from_context(&ctx) {
        Err(WgMeshError::BackendUnsupported(_)) => {}
        Err(other) => panic!("expected BackendUnsupported, got {other:?}"),
        Ok(_) => panic!("expected BackendUnsupported, got Ok"),
    }
}

#[test]
fn upload_and_readback_roundtrip_u32() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let buffer = pool.upload(&[10u32, 20, 30, 40]).expect("upload");
    let out: Vec<u32> = pool.readback(&buffer, 4).expect("readback");
    assert_eq!(out, [10, 20, 30, 40]);
}

#[test]
fn released_buffer_is_reused_from_pool() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let buffer = pool
        .acquire(BufferKind::Storage, 64)
        .expect("acquire storage");
    assert_eq!(buffer.size(), 64);
    assert_eq!(pool.free_buffer_count(), 0);

    pool.release(BufferKind::Storage, buffer);
    assert_eq!(pool.free_buffer_count(), 1);

    let buffer = pool
        .acquire(BufferKind::Storage, 64)
        .expect("reacquire storage");
    assert_eq!(buffer.size(), 64);
    assert_eq!(pool.free_buffer_count(), 0);

    ctx.queue()
        .expect("GPU context required")
        .write_buffer(&buffer, 0, &[1u8, 2, 3, 4]);
    let out: Vec<u32> = pool.readback(&buffer, 1).expect("readback reused");
    assert_eq!(out, [u32::from_le_bytes([1, 2, 3, 4])]);

    pool.release(BufferKind::Storage, buffer);
    let count_before = pool.free_buffer_count();
    let bigger = pool
        .acquire(BufferKind::Storage, 128)
        .expect("acquire larger bucket");
    assert_eq!(bigger.size(), 128);
    assert_eq!(pool.free_buffer_count(), count_before);
}

#[test]
fn oversized_acquire_returns_limit_exceeded() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let too_big = ctx.limits().expect("GPU context required").max_buffer_size + 4;
    match pool.acquire(BufferKind::Storage, too_big) {
        Err(WgMeshError::LimitExceeded(_)) => {}
        other => panic!("expected LimitExceeded, got {other:?}"),
    }
}

#[test]
fn oversized_storage_binding_returns_limit_exceeded() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let limits = ctx.limits().expect("GPU context required");
    let too_big = if limits.max_storage_buffer_binding_size < limits.max_buffer_size {
        limits.max_storage_buffer_binding_size + 4
    } else {
        limits.max_buffer_size + 4
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    match pool.acquire(BufferKind::Storage, too_big) {
        Err(WgMeshError::LimitExceeded(_)) => {}
        other => panic!("expected LimitExceeded, got {other:?}"),
    }
}

#[test]
fn readback_out_of_bounds_returns_invalid_input() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let buffer = pool
        .acquire(BufferKind::Storage, 16)
        .expect("acquire storage");
    match pool.readback::<u32>(&buffer, 5) {
        Err(WgMeshError::InvalidInput(_)) => {}
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn empty_upload_and_readback_handled() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let buffer = pool.upload::<u32>(&[]).expect("empty upload");
    assert_eq!(buffer.size(), 4);
    let out: Vec<u32> = pool.readback(&buffer, 0).expect("empty readback");
    assert!(out.is_empty());
}

#[test]
fn upload_uniform_roundtrip_and_kind_separation() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let params = [7u32, 11, 13, 17];
    let uniform = pool.upload_uniform(&params).expect("upload uniform");
    assert_eq!(uniform.size(), 16);
    let out: Vec<u32> = pool.readback(&uniform, 4).expect("readback uniform");
    assert_eq!(out, params);

    pool.clear();
    pool.release(BufferKind::Uniform, uniform);
    assert_eq!(pool.free_buffer_count(), 1);

    let storage = pool
        .acquire(BufferKind::Storage, 16)
        .expect("acquire storage");
    assert_eq!(
        pool.free_buffer_count(),
        1,
        "storage must not reuse a uniform bucket"
    );
    pool.release(BufferKind::Storage, storage);
    assert_eq!(pool.free_buffer_count(), 2);

    let reused = pool
        .acquire(BufferKind::Uniform, 16)
        .expect("reacquire uniform");
    assert_eq!(reused.size(), 16);
    assert_eq!(
        pool.free_buffer_count(),
        1,
        "reacquiring the uniform must pop its bucket"
    );
}

#[test]
fn clear_empties_free_list() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let first = pool
        .acquire(BufferKind::Storage, 32)
        .expect("acquire first");
    let second = pool.upload(&[1u32, 2]).expect("upload second");
    pool.release(BufferKind::Storage, first);
    pool.release(BufferKind::Storage, second);
    assert_eq!(pool.free_buffer_count(), 2);

    pool.clear();
    assert_eq!(pool.free_buffer_count(), 0);
    let fresh = pool
        .acquire(BufferKind::Storage, 32)
        .expect("acquire after clear");
    assert_eq!(fresh.size(), 32);
}

#[test]
fn upload_uniform_rejects_zero_sized_type() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    match pool.upload_uniform(&()) {
        Err(WgMeshError::InvalidInput(_)) => {}
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn readback_rejects_unaligned_length() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let buffer = pool
        .upload_bytes(BufferKind::Storage, &[0u8; 8])
        .expect("upload bytes");
    match pool.readback_bytes(&buffer, 3) {
        Err(WgMeshError::InvalidInput(_)) => {}
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn best_fit_reuse_picks_smallest_fitting_buffer() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let small = pool
        .acquire(BufferKind::Storage, 64)
        .expect("acquire small");
    let medium = pool
        .acquire(BufferKind::Storage, 128)
        .expect("acquire medium");
    pool.release(BufferKind::Storage, small);
    pool.release(BufferKind::Storage, medium);
    assert_eq!(pool.free_buffer_count(), 2);

    let picked = pool
        .acquire(BufferKind::Storage, 60)
        .expect("best fit small");
    assert_eq!(picked.size(), 64);
    let picked_large = pool
        .acquire(BufferKind::Storage, 100)
        .expect("best fit medium");
    assert_eq!(picked_large.size(), 128);
    assert_eq!(pool.free_buffer_count(), 0);
}

#[test]
fn reuse_allows_larger_buffer_for_smaller_request() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let buffer = pool
        .acquire(BufferKind::Storage, 128)
        .expect("acquire large");
    let queue = ctx.queue().expect("GPU context required");
    queue.write_buffer(&buffer, 0, &[7u8; 128]);
    pool.release(BufferKind::Storage, buffer);

    let reused = pool
        .acquire(BufferKind::Storage, 32)
        .expect("acquire smaller");
    assert_eq!(reused.size(), 128);
    assert_eq!(pool.free_buffer_count(), 0);
    let out: Vec<u32> = pool.readback(&reused, 1).expect("readback prefix");
    assert_eq!(out, [u32::from_le_bytes([7, 7, 7, 7])]);
}

#[test]
fn empty_upload_zeroes_reused_buffer() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let queue = ctx.queue().expect("GPU context required");
    let buffer = pool
        .acquire(BufferKind::Storage, 4)
        .expect("acquire storage");
    queue.write_buffer(&buffer, 0, &[0xABu8; 4]);
    pool.release(BufferKind::Storage, buffer);
    assert_eq!(pool.free_buffer_count(), 1);

    let empty = pool.upload::<u32>(&[]).expect("empty upload");
    assert_eq!(empty.size(), 4);
    assert_eq!(pool.free_buffer_count(), 0);
    let out: Vec<u32> = pool.readback(&empty, 1).expect("readback zeroed");
    assert_eq!(out, [0]);
}

#[test]
fn free_list_is_bounded_by_buffer_count() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let buffers: Vec<wgpu::Buffer> = (0..300)
        .map(|_| {
            pool.acquire(BufferKind::Storage, 4)
                .expect("acquire storage")
        })
        .collect();
    assert_eq!(pool.free_buffer_count(), 0);
    let total_bytes: u64 = buffers.iter().map(wgpu::Buffer::size).sum();
    for buffer in buffers {
        pool.release(BufferKind::Storage, buffer);
    }
    assert_eq!(pool.free_buffer_count(), 256);
    assert!(
        pool.free_buffer_bytes() < total_bytes,
        "cache must drop buffers beyond the count bound"
    );
    assert_eq!(pool.free_buffer_bytes(), 256 * 4);
}

#[test]
fn repeated_readback_reuses_single_staging_buffer() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let buffer = pool.upload(&[1u32, 2, 3, 4]).expect("upload");
    for _ in 0..8 {
        let out: Vec<u32> = pool.readback(&buffer, 4).expect("readback");
        assert_eq!(out, [1, 2, 3, 4]);
    }
    assert_eq!(pool.free_buffer_count(), 1);
    assert_eq!(pool.free_buffer_bytes(), 16);

    let reloaded: Vec<u32> = pool.readback(&buffer, 4).expect("readback reused staging");
    assert_eq!(reloaded, [1, 2, 3, 4]);
    assert_eq!(pool.free_buffer_count(), 1);
    assert_eq!(pool.free_buffer_bytes(), 16);
}

#[test]
fn invalid_readback_does_not_touch_free_list() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let buffer = pool.upload(&[1u32, 2, 3, 4]).expect("upload");
    match pool.readback::<u32>(&buffer, 5) {
        Err(WgMeshError::InvalidInput(_)) => {}
        other => panic!("expected InvalidInput, got {other:?}"),
    }
    assert_eq!(pool.free_buffer_count(), 0);
    assert_eq!(pool.free_buffer_bytes(), 0);
}
