mod common;

use common::gpu_context;
use wgmesh_core::WgMeshError;
use wgmesh_gpu::{BindingSpec, PipelineCache};

const TEST_WGSL: &str = r"
struct Params { n: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < params.n) { output[gid.x] = input[gid.x] + 1u; }
}
";

fn test_bindings() -> [BindingSpec; 3] {
    [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage(2),
    ]
}

#[test]
fn executors_from_one_context_share_the_pipeline_cache() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut first = wgmesh_gpu::mesh::GpuExecutor::new(&ctx).expect("first executor");
    let second = wgmesh_gpu::mesh::GpuExecutor::new(&ctx).expect("second executor");
    let before = second.pipeline_cache().cached_pipeline_count();
    first
        .pipeline_cache_mut()
        .compute_pipeline(TEST_WGSL, "main", &test_bindings())
        .expect("pipeline through first executor");
    assert_eq!(second.pipeline_cache().cached_pipeline_count(), before + 1);
    assert_eq!(first.pipeline_cache().cached_pipeline_count(), before + 1);
}

#[test]
fn cached_pipeline_count_deduplicates_identical_requests() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut cache = PipelineCache::new(ctx.device().expect("GPU context required"));
    let bindings = test_bindings();

    cache
        .compute_pipeline(TEST_WGSL, "main", &bindings)
        .expect("first pipeline");
    cache
        .compute_pipeline(TEST_WGSL, "main", &bindings)
        .expect("second pipeline");
    assert_eq!(cache.cached_pipeline_count(), 1);

    let reversed = [bindings[2], bindings[1], bindings[0]];
    cache
        .compute_pipeline(TEST_WGSL, "main", &reversed)
        .expect("reversed bindings pipeline");
    assert_eq!(cache.cached_pipeline_count(), 1);

    let other_source = format!("{TEST_WGSL}\n// distinct source");
    cache
        .compute_pipeline(&other_source, "main", &bindings)
        .expect("other source pipeline");
    assert_eq!(cache.cached_pipeline_count(), 2);
}

#[test]
fn bind_group_layouts_reuse_cached_layout() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut cache = PipelineCache::new(ctx.device().expect("GPU context required"));
    let bindings = test_bindings();

    let first = cache.bind_group_layout(&bindings).expect("first layout");
    let second = cache.bind_group_layout(&bindings).expect("second layout");
    assert_eq!(first, second);

    let reversed = [bindings[2], bindings[0], bindings[1]];
    let permuted = cache.bind_group_layout(&reversed).expect("permuted layout");
    assert_eq!(first, permuted);
}

#[test]
fn invalid_wgsl_returns_error_without_panic() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut cache = PipelineCache::new(ctx.device().expect("GPU context required"));

    match cache.compute_pipeline("this is not wgsl", "main", &[BindingSpec::uniform(0)]) {
        Err(WgMeshError::InternalError(_)) => {}
        other => panic!("expected InternalError, got {other:?}"),
    }
    assert_eq!(cache.cached_pipeline_count(), 0);
}

#[test]
fn duplicate_binding_index_returns_invalid_input() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut cache = PipelineCache::new(ctx.device().expect("GPU context required"));
    let duplicate = [BindingSpec::storage(1), BindingSpec::storage(1)];

    match cache.compute_pipeline(TEST_WGSL, "main", &duplicate) {
        Err(WgMeshError::InvalidInput(_)) => {}
        other => panic!("expected InvalidInput, got {other:?}"),
    }
    assert_eq!(cache.cached_pipeline_count(), 0);
}

#[test]
fn uniform_and_storage_bindings_dispatch_and_readback() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let device = ctx.device().expect("GPU context required");
    let queue = ctx.queue().expect("GPU context required");
    let mut cache = PipelineCache::new(device);
    let bindings = test_bindings();

    let pipeline = cache
        .compute_pipeline(TEST_WGSL, "main", &bindings)
        .expect("pipeline");
    let layout = cache.bind_group_layout(&bindings).expect("layout");

    let params = [4u32, 0, 0, 0];
    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("params"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&params));

    let input_data = [1u32, 2, 3, 4];
    let input = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("input"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&input_data));

    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("output"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&output, 0, bytemuck::cast_slice(&[0u32; 4]));

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wgmesh-test-bg"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wgmesh-test-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgmesh-test-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    queue.submit([encoder.finish()]);
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll after dispatch");

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wgmesh-readback-encoder"),
    });
    encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, 16);
    queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll for map");
    receiver
        .recv()
        .expect("map callback")
        .expect("map succeeded");

    let mapped = slice.get_mapped_range().expect("mapped range");
    let result: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
    drop(mapped);
    staging.unmap();

    assert_eq!(result, [2, 3, 4, 5]);
}
