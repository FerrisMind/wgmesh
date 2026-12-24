use super::*;
use crate::BufferPool;
use crate::test_gpu::shared_gpu_context;

#[test]
fn with_mapped_read_captures_invalid_map_usage_and_leaves_device_usable() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let device = ctx.device().expect("device");
    let queue = ctx.queue().expect("queue");
    // No MAP_READ usage: `map_async` must report a validation error to the active error scope
    // instead of reaching wgpu's default uncaptured-error panic.
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wgmesh-error-test-no-map-read"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let result = with_mapped_read(device, &buffer, 4, |bytes| Ok(bytes.len()));
    match result {
        Err(WgMeshError::InternalError(message)) => {
            assert!(message.contains("validation"), "{message}");
        }
        other => panic!("expected captured validation error, got {other:?}"),
    }

    // The failed map must not leave the buffer mapped or the device poisoned.
    queue.write_buffer(&buffer, 0, bytemuck::bytes_of(&42u32));
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let value = pool
        .readback::<u32>(&buffer, 1)
        .expect("readback after failed map");
    assert_eq!(value, vec![42]);
}

#[test]
fn submit_encoder_captures_validation_error_from_finish_and_submit() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let device = ctx.device().expect("device");
    let queue = ctx.queue().expect("queue");
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wgmesh-error-test-submit"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wgmesh-error-test-submit-encoder"),
    });
    // Same-buffer copy is a validation error; it must be captured by the submit scopes.
    encoder.copy_buffer_to_buffer(&buffer, 0, &buffer, 0, 4);

    let result = submit_encoder(device, queue, encoder);
    match result {
        Err(WgMeshError::InternalError(message)) => {
            assert!(message.contains("validation"), "{message}");
        }
        other => panic!("expected captured validation error, got {other:?}"),
    }

    queue.write_buffer(&buffer, 0, bytemuck::bytes_of(&7u32));
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let value = pool
        .readback::<u32>(&buffer, 1)
        .expect("readback after failed submit");
    assert_eq!(value, vec![7]);
}
