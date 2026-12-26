mod common;

use common::gpu_context;
use wgmesh_core::MeshData;
use wgmesh_gpu::mesh::bvh::GpuBvh;
use wgmesh_gpu::mesh::{GpuExecutor, GpuMeshData};
use wgmesh_gpu::{BufferKind, BufferPool};

fn cube() -> MeshData {
    MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
    )
    .expect("cube is valid")
}

#[test]
fn buffer_pool_release_memory_empties_free_list() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("GPU context required");
    let first = pool.upload(&[1u32, 2, 3, 4]).expect("upload first");
    let second = pool.upload(&[5u32, 6, 7, 8]).expect("upload second");
    let third = pool.upload(&[9u32, 10, 11, 12]).expect("upload third");
    pool.release(BufferKind::Storage, first);
    pool.release(BufferKind::Storage, second);
    pool.release(BufferKind::Storage, third);
    assert!(
        pool.free_buffer_count() > 0,
        "released buffers must be parked in the free list before release_memory"
    );
    assert!(
        pool.free_buffer_bytes() > 0,
        "parked buffers must account for free bytes before release_memory"
    );

    pool.release_memory()
        .expect("BufferPool::release_memory must succeed");
    assert_eq!(
        pool.free_buffer_count(),
        0,
        "BufferPool::release_memory must empty the free list"
    );
    assert_eq!(
        pool.free_buffer_bytes(),
        0,
        "BufferPool::release_memory must release all parked bytes"
    );

    let uploaded = pool
        .upload(&[41u32, 42, 43, 44])
        .expect("upload after release_memory");
    let out: Vec<u32> = pool
        .readback(&uploaded, 4)
        .expect("readback after release_memory");
    assert_eq!(
        out,
        [41, 42, 43, 44],
        "pool must remain usable after release_memory"
    );
}

#[test]
fn executor_release_memory_empties_pool() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let buffer = executor
        .buffer_pool_mut()
        .acquire(BufferKind::Storage, 64)
        .expect("acquire storage");
    executor
        .buffer_pool_mut()
        .release(BufferKind::Storage, buffer);
    assert!(
        executor.buffer_pool().free_buffer_count() > 0,
        "released buffer must be parked in the executor pool before release_memory"
    );
    assert!(
        executor.buffer_pool().free_buffer_bytes() > 0,
        "parked buffer must account for free bytes before release_memory"
    );

    executor
        .release_memory()
        .expect("GpuExecutor::release_memory must succeed");
    assert_eq!(
        executor.buffer_pool().free_buffer_count(),
        0,
        "GpuExecutor::release_memory must empty the executor pool free list"
    );
    assert_eq!(
        executor.buffer_pool().free_buffer_bytes(),
        0,
        "GpuExecutor::release_memory must release all parked executor pool bytes"
    );
}

#[test]
fn bvh_build_leaves_pool_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let data = GpuMeshData::upload(&ctx, &cube()).expect("upload");
    let bvh = GpuBvh::build(&ctx, &data).expect("bvh build must succeed");
    assert_eq!(
        bvh.free_buffer_count(),
        0,
        "GpuBvh::build must not park buffers in the BVH pool"
    );
    assert_eq!(
        bvh.free_buffer_bytes(),
        0,
        "GpuBvh::build must not park buffer bytes in the BVH pool"
    );
}

#[test]
fn bvh_release_memory_succeeds() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let data = GpuMeshData::upload(&ctx, &cube()).expect("upload");
    let mut bvh = GpuBvh::build(&ctx, &data).expect("bvh build must succeed");
    bvh.release_memory()
        .expect("GpuBvh::release_memory must succeed");
    assert_eq!(
        bvh.free_buffer_count(),
        0,
        "GpuBvh::release_memory must leave the BVH pool free list empty"
    );
    assert_eq!(
        bvh.free_buffer_bytes(),
        0,
        "GpuBvh::release_memory must leave no parked BVH pool bytes"
    );
}
