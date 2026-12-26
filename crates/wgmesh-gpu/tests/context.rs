mod common;

use common::gpu_context;
use wgmesh_core::{AdapterPreference, Backend, WgMeshError};
use wgmesh_gpu::GpuContext;

#[test]
fn cpu_context_is_created_without_adapter() {
    let ctx = GpuContext::new(Backend::Cpu).expect("CPU context creation must succeed");
    assert_eq!(ctx.requested_backend(), Backend::Cpu);
    assert_eq!(ctx.backend(), Backend::Cpu);
    assert_eq!(ctx.wgpu_backend(), None);
    assert!(!ctx.supports_compute());
    assert!(matches!(
        ctx.device(),
        Err(WgMeshError::BackendUnsupported(_))
    ));
    assert!(matches!(
        ctx.queue(),
        Err(WgMeshError::BackendUnsupported(_))
    ));
    assert!(matches!(
        ctx.limits(),
        Err(WgMeshError::BackendUnsupported(_))
    ));
    assert!(matches!(
        ctx.adapter_info(),
        Err(WgMeshError::BackendUnsupported(_))
    ));
    assert!(matches!(
        ctx.downlevel_flags(),
        Err(WgMeshError::BackendUnsupported(_))
    ));

    let clone = ctx.clone();
    assert_eq!(clone.requested_backend(), Backend::Cpu);
    assert_eq!(clone.backend(), Backend::Cpu);
    assert_eq!(clone.wgpu_backend(), None);
    assert!(!clone.supports_compute());
    assert!(matches!(
        clone.device(),
        Err(WgMeshError::BackendUnsupported(_))
    ));

    let debug = format!("{ctx:?}");
    assert!(!debug.is_empty());
}

#[test]
fn empty_backend_mask_reports_no_adapter() {
    match GpuContext::with_backends(
        Backend::Gpu(AdapterPreference::Auto),
        wgpu::Backends::empty(),
    ) {
        Err(WgMeshError::NoAdapter(_)) => {}
        other => panic!("expected NoAdapter, got {other:?}"),
    }
}

#[test]
fn auto_with_empty_backend_mask_falls_back_to_cpu() {
    let ctx = GpuContext::with_backends(Backend::Auto, wgpu::Backends::empty())
        .expect("Auto must fall back to a CPU context");
    assert_eq!(ctx.requested_backend(), Backend::Auto);
    assert_eq!(ctx.backend(), Backend::Cpu);
    assert_eq!(ctx.wgpu_backend(), None);
    assert!(!ctx.supports_compute());
    assert!(matches!(
        ctx.device(),
        Err(WgMeshError::BackendUnsupported(_))
    ));
}

#[test]
fn auto_context_meets_compute_requirements() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    assert_eq!(ctx.requested_backend(), Backend::Auto);
    assert_eq!(ctx.backend(), Backend::Gpu(AdapterPreference::Auto));
    assert!(ctx.supports_compute());
    assert!(
        !ctx.adapter_info()
            .expect("GPU adapter info")
            .name
            .is_empty()
    );
    let limits = ctx.limits().expect("GPU limits");
    assert!(limits.max_storage_buffers_per_shader_stage >= 8);
    assert!(limits.max_buffer_size > 0);
    let mut expected_limits = wgpu::Limits::defaults();
    if let Some(max_workgroups) = wgmesh_gpu_testkit::test_max_workgroups_from_env()
        .expect("valid WGMESH_TEST_MAX_WORKGROUPS")
    {
        expected_limits.max_compute_workgroups_per_dimension = max_workgroups;
    }
    assert!(
        expected_limits.check_limits(limits),
        "context limits must meet defaults for the selected cap: {limits:?}"
    );
    assert!(matches!(ctx.wgpu_backend(), Some(backend) if backend != wgpu::Backend::Noop));
    assert!(matches!(
        ctx.downlevel_flags(),
        Ok(flags) if flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
    ));
    assert!(!format!("{ctx:?}").is_empty());
}

#[test]
fn context_pipeline_cache_is_shared_and_absent_on_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut first = ctx.pipeline_cache().expect("first cache handle");
    let second = ctx.pipeline_cache().expect("second cache handle");
    let before = second.cached_pipeline_count();
    let source = "@compute @workgroup_size(1)\nfn main() {}\n";
    first
        .compute_pipeline(source, "main", &[])
        .expect("pipeline through first handle");
    assert_eq!(second.cached_pipeline_count(), before + 1);

    let cpu = GpuContext::new(Backend::Cpu).expect("CPU context");
    assert!(matches!(
        cpu.pipeline_cache(),
        Err(WgMeshError::BackendUnsupported(_))
    ));
}

#[test]
fn context_clones_share_device() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let clone = ctx.clone();
    assert!(std::ptr::eq(
        ctx.device().expect("GPU device"),
        clone.device().expect("GPU device")
    ));
    assert!(std::ptr::eq(
        ctx.queue().expect("GPU queue"),
        clone.queue().expect("GPU queue")
    ));
}
