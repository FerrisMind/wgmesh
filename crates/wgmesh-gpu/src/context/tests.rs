use super::*;
use wgmesh_core::ErrorDetail;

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
                msg.message()
                    .contains("max_storage_buffers_per_shader_stage"),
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
        ErrorDetail::new("none".to_owned())
    )));
    assert!(is_gpu_unavailable(&WgMeshError::BackendUnsupported(
        ErrorDetail::new("none".to_owned())
    )));
    assert!(is_gpu_unavailable(&WgMeshError::DeviceLost(
        ErrorDetail::new("lost".to_owned())
    )));
    assert!(!is_gpu_unavailable(&WgMeshError::InternalError(
        ErrorDetail::new("internal".to_owned())
    )));
}

#[test]
fn adapter_filter_normalization_drops_blank_filters() {
    assert_eq!(normalize_adapter_filter(None), None);
    assert_eq!(normalize_adapter_filter(Some("")), None);
    assert_eq!(normalize_adapter_filter(Some("   \t")), None);
    assert_eq!(
        normalize_adapter_filter(Some("  Alpha GPU ")),
        Some("Alpha GPU")
    );
}

#[test]
fn adapter_name_matching_is_case_insensitive_substring() {
    let names = [
        "Generic Integrated Graphics",
        "Example Compute 100",
        "Sample Accelerator 200",
    ];
    assert_eq!(select_adapter_index(names, "compute 100").ok(), Some(1));
    assert_eq!(select_adapter_index(names, "EXAMPLE").ok(), Some(1));
    assert_eq!(select_adapter_index(names, "accelerator").ok(), Some(2));
    assert_eq!(select_adapter_index(names, "200").ok(), Some(2));
}

#[test]
fn adapter_name_matching_rejects_missing_and_ambiguous_filters() {
    let names = ["Example Compute 100", "Example Compute 200"];
    assert!(matches!(
        select_adapter_index(names, "absent"),
        Err(WgMeshError::NoAdapter(_))
    ));
    match select_adapter_index(names, "example") {
        Err(WgMeshError::NoAdapter(message)) => {
            assert!(
                message.message().contains("2 adapters"),
                "unexpected ambiguity message: {message}"
            );
        }
        other => panic!("expected NoAdapter for ambiguous filter, got {other:?}"),
    }
    assert!(matches!(
        select_adapter_index(std::iter::empty(), "anything"),
        Err(WgMeshError::NoAdapter(_))
    ));
}

#[test]
fn with_adapter_without_filter_preserves_default_behavior() {
    let auto_cpu = GpuContext::with_adapter(Backend::Auto, wgpu::Backends::empty(), None)
        .expect("Auto must still fall back to CPU without a filter");
    assert_eq!(auto_cpu.requested_backend(), Backend::Auto);
    assert_eq!(auto_cpu.backend(), Backend::Cpu);
    assert!(!auto_cpu.supports_compute());

    match GpuContext::with_adapter(
        Backend::Gpu(AdapterPreference::Auto),
        wgpu::Backends::empty(),
        Some("   "),
    ) {
        Err(WgMeshError::NoAdapter(_)) => {}
        other => panic!("expected NoAdapter without an effective filter, got {other:?}"),
    }
}

#[test]
fn with_adapter_filter_prevents_auto_cpu_fallback() {
    match GpuContext::with_adapter(
        Backend::Auto,
        wgpu::Backends::empty(),
        Some("nonexistent adapter"),
    ) {
        Err(WgMeshError::NoAdapter(_)) => {}
        other => panic!("expected NoAdapter for filtered Auto, got {other:?}"),
    }
}

#[test]
fn with_adapter_cpu_backend_ignores_filter() {
    let ctx = GpuContext::with_adapter(Backend::Cpu, wgpu::Backends::empty(), Some("anything"))
        .expect("CPU context never enumerates adapters");
    assert_eq!(ctx.requested_backend(), Backend::Cpu);
    assert_eq!(ctx.backend(), Backend::Cpu);
    assert!(!ctx.supports_compute());
}
