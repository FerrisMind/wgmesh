use std::fmt;

use super::*;
use crate::BufferPool;
use crate::tests::gpu::shared_gpu_context;

#[derive(Debug)]
struct MockDeviceError;

impl fmt::Display for MockDeviceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("mock device failure")
    }
}

impl std::error::Error for MockDeviceError {}

#[test]
fn adapter_mapping_preserves_wgpu_request_adapter_source() {
    let upstream = wgpu::RequestAdapterError::EnvNotSet;
    let error = map_request_adapter_error(upstream.clone());
    assert!(matches!(error, WgMeshError::NoAdapter(_)), "{error:?}");
    assert_eq!(
        error.to_string(),
        format!("no suitable GPU adapter: {upstream}")
    );
    let source = std::error::Error::source(&error).expect("adapter source is preserved");
    assert_eq!(
        source.downcast_ref::<wgpu::RequestAdapterError>(),
        Some(&upstream)
    );
    assert!(source.source().is_none(), "adapter error is the chain root");
}

#[test]
fn device_mapping_preserves_external_source() {
    let error = map_device_error(MockDeviceError);
    assert!(matches!(error, WgMeshError::DeviceLost(_)), "{error:?}");
    assert_eq!(
        error.to_string(),
        "GPU device lost or creation failed: mock device failure"
    );
    let source = std::error::Error::source(&error).expect("device source is preserved");
    assert!(source.downcast_ref::<MockDeviceError>().is_some());
}

#[test]
fn poll_mapping_preserves_wgpu_poll_source() {
    for upstream in [
        wgpu::PollError::Timeout,
        wgpu::PollError::CantWait,
        wgpu::PollError::WrongSubmissionIndex(2, 1),
    ] {
        let expected = upstream.to_string();
        let error = map_poll_error(upstream);
        assert!(
            matches!(error, WgMeshError::External { .. }),
            "poll errors are distinct from BufferMapFailed: {error:?}"
        );
        assert!(!matches!(error, WgMeshError::BufferMapFailed(_)));
        assert_eq!(
            error.to_string(),
            format!("{}: {expected}", poll_context(&error))
        );
        let source = std::error::Error::source(&error).expect("poll source is preserved");
        assert!(source.downcast_ref::<wgpu::PollError>().is_some());
    }
}

fn poll_context(error: &WgMeshError) -> &'static str {
    let message = error.to_string();
    if message.starts_with("GPU device poll timed out: ") {
        "GPU device poll timed out"
    } else if message.starts_with("GPU device poll used an unknown submission index: ") {
        "GPU device poll used an unknown submission index"
    } else if message.starts_with("GPU device cannot wait synchronously during poll: ") {
        "GPU device cannot wait synchronously during poll"
    } else {
        panic!("unexpected poll error message: {message}");
    }
}

#[test]
fn buffer_map_and_wait_mappings_preserve_sources() {
    let error = map_buffer_async_error(wgpu::BufferAsyncError);
    assert!(
        matches!(error, WgMeshError::BufferMapFailed(_)),
        "{error:?}"
    );
    let source = std::error::Error::source(&error).expect("map callback source is preserved");
    assert!(source.downcast_ref::<wgpu::BufferAsyncError>().is_some());

    for upstream in [
        mpsc::RecvTimeoutError::Timeout,
        mpsc::RecvTimeoutError::Disconnected,
    ] {
        let expected = upstream.to_string();
        let error = map_map_callback_wait_error(upstream);
        assert!(
            matches!(error, WgMeshError::BufferMapFailed(_)),
            "{error:?}"
        );
        assert!(error.to_string().contains(&expected), "{error}");
        let source = std::error::Error::source(&error).expect("wait source is preserved");
        assert!(source.downcast_ref::<mpsc::RecvTimeoutError>().is_some());
    }
}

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

    let result = with_mapped_read_after(device, &buffer, 4, None, |bytes| Ok(bytes.len()));
    match result {
        Err(error @ WgMeshError::InternalError(_)) => {
            let message = error.to_string();
            assert!(message.contains("validation"), "{message}");
            let source =
                std::error::Error::source(&error).expect("wgpu validation source is preserved");
            assert!(source.downcast_ref::<wgpu::Error>().is_some());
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
        Err(error @ WgMeshError::InternalError(_)) => {
            let message = error.to_string();
            assert!(message.contains("validation"), "{message}");
            let source =
                std::error::Error::source(&error).expect("wgpu validation source is preserved");
            assert!(source.downcast_ref::<wgpu::Error>().is_some());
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

#[test]
fn uncaptured_sink_retains_first_error_and_maps_preserving_source() {
    let sink = UncapturedErrorSink::default();
    sink.record(wgpu::Error::Validation {
        source: Box::new(MockDeviceError),
        description: "first validation failure".to_owned(),
    });
    sink.record(wgpu::Error::OutOfMemory {
        source: Box::new(MockDeviceError),
    });
    let first = sink.take().expect("first error is retained");
    assert!(matches!(first, wgpu::Error::Validation { .. }));
    assert!(sink.take().is_none(), "additional errors are only logged");

    let mapped = map_gpu_error(first, Some("uncaptured GPU operation"));
    assert!(
        matches!(mapped, WgMeshError::InternalError(_)),
        "{mapped:?}"
    );
    assert_eq!(
        mapped.to_string(),
        "internal error: uncaptured GPU operation: wgpu validation error: first validation failure"
    );
    let source = std::error::Error::source(&mapped).expect("wgpu error source is preserved");
    assert!(source.downcast_ref::<wgpu::Error>().is_some());

    sink.record(wgpu::Error::OutOfMemory {
        source: Box::new(MockDeviceError),
    });
    let mapped_oom = map_gpu_error(sink.take().expect("oom retained"), None);
    assert!(
        matches!(mapped_oom, WgMeshError::LimitExceeded(_)),
        "{mapped_oom:?}"
    );
    let source = std::error::Error::source(&mapped_oom).expect("wgpu error source is preserved");
    assert!(source.downcast_ref::<wgpu::Error>().is_some());
}
