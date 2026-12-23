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
