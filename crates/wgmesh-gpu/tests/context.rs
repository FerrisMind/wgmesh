mod common;

use common::gpu_context;
use wgmesh_core::{Backend, WgMeshError};
use wgmesh_gpu::GpuContext;

#[test]
fn cpu_backend_is_rejected() {
    match GpuContext::new(Backend::Cpu) {
        Err(WgMeshError::BackendUnsupported(_)) => {}
        _ => panic!("expected BackendUnsupported"),
    }
}

#[test]
fn empty_backend_mask_reports_no_adapter() {
    match GpuContext::with_backends(Backend::Auto, wgpu::Backends::empty()) {
        Err(WgMeshError::NoAdapter(_)) => {}
        _ => panic!("expected NoAdapter"),
    }
}

#[test]
fn auto_context_meets_compute_requirements() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    assert!(ctx.supports_compute());
    assert!(!ctx.adapter_info().name.is_empty());
    assert!(ctx.limits().max_storage_buffers_per_shader_stage >= 8);
    assert!(ctx.limits().max_buffer_size > 0);
    assert_ne!(ctx.backend(), wgpu::Backend::Noop);
    assert!(wgpu::Limits::defaults().check_limits(ctx.limits()));
}

#[test]
fn context_clones_share_device() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let clone = ctx.clone();
    assert!(std::ptr::eq(ctx.device(), clone.device()));
    assert!(std::ptr::eq(ctx.queue(), clone.queue()));
}
