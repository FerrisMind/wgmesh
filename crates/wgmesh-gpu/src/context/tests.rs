use super::*;

#[test]
fn power_preference_maps_adapter_preference() {
    assert!(matches!(
        select_power_preference(Backend::Cpu),
        Err(WgMeshError::BackendUnsupported(_))
    ));
    assert!(matches!(
        select_power_preference(Backend::Auto),
        Ok(wgpu::PowerPreference::None)
    ));
    assert!(matches!(
        select_power_preference(Backend::Gpu(AdapterPreference::Auto)),
        Ok(wgpu::PowerPreference::None)
    ));
    assert!(matches!(
        select_power_preference(Backend::Gpu(AdapterPreference::HighPerformance)),
        Ok(wgpu::PowerPreference::HighPerformance)
    ));
    assert!(matches!(
        select_power_preference(Backend::Gpu(AdapterPreference::LowPower)),
        Ok(wgpu::PowerPreference::LowPower)
    ));
}

#[test]
fn missing_limit_is_reported_by_validator() {
    let required = wgpu::Limits::defaults();
    assert!(validate_adapter_limits(&required, &required).is_ok());

    let mut small = required.clone();
    small.max_storage_buffers_per_shader_stage = 4;
    match validate_adapter_limits(&required, &small) {
        Err(WgMeshError::BackendUnsupported(msg)) => {
            assert!(
                msg.contains("max_storage_buffers_per_shader_stage"),
                "unexpected message: {msg}"
            );
        }
        other => panic!("expected BackendUnsupported, got {other:?}"),
    }
}

#[test]
fn context_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<GpuContext>();
}

#[test]
fn cpu_context_debug_reports_backends() {
    let ctx = GpuContext::cpu_context(Backend::Auto);
    let debug = format!("{ctx:?}");
    assert!(!debug.is_empty());
    assert!(debug.contains("Auto"), "unexpected debug: {debug}");
    assert!(debug.contains("Cpu"), "unexpected debug: {debug}");
    assert_eq!(ctx.requested_backend(), Backend::Auto);
    assert_eq!(ctx.backend(), Backend::Cpu);
    assert_eq!(ctx.wgpu_backend(), None);
    assert!(!ctx.supports_compute());
}

#[test]
fn gpu_unavailability_classification() {
    assert!(is_gpu_unavailable(&WgMeshError::NoAdapter(
        "none".to_owned()
    )));
    assert!(is_gpu_unavailable(&WgMeshError::BackendUnsupported(
        "none".to_owned()
    )));
    assert!(is_gpu_unavailable(&WgMeshError::DeviceLost(
        "lost".to_owned()
    )));
    assert!(!is_gpu_unavailable(&WgMeshError::InternalError(
        "internal".to_owned()
    )));
}
