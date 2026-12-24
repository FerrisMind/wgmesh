use wgmesh_core::AdapterPreference;
use wgmesh_core::ErrorDetail;

use super::*;

fn resolved(result: Result<Backend>) -> Backend {
    match result {
        Ok(backend) => backend,
        Err(err) => panic!("expected resolved backend, got error: {err}"),
    }
}

#[test]
fn cpu_request_resolves_to_cpu() {
    assert_eq!(
        resolved(resolve_mesh_backend(Backend::Cpu, Backend::Cpu)),
        Backend::Cpu
    );
    assert_eq!(
        resolved(resolve_mesh_backend(
            Backend::Cpu,
            Backend::Gpu(AdapterPreference::Auto)
        )),
        Backend::Cpu
    );
}

#[test]
fn auto_request_resolves_to_gpu_only_with_gpu_context() {
    assert_eq!(
        resolved(resolve_mesh_backend(Backend::Auto, Backend::Cpu)),
        Backend::Cpu
    );
    assert_eq!(
        resolved(resolve_mesh_backend(
            Backend::Auto,
            Backend::Gpu(AdapterPreference::HighPerformance)
        )),
        Backend::Gpu(AdapterPreference::HighPerformance)
    );
}

#[test]
fn gpu_request_requires_gpu_context_and_never_falls_back() {
    assert_eq!(
        resolved(resolve_mesh_backend(
            Backend::Gpu(AdapterPreference::Auto),
            Backend::Gpu(AdapterPreference::Auto)
        )),
        Backend::Gpu(AdapterPreference::Auto)
    );

    let no_adapter = resolve_mesh_backend(Backend::Gpu(AdapterPreference::LowPower), Backend::Cpu);
    assert!(
        matches!(no_adapter, Err(WgMeshError::NoAdapter(_))),
        "expected NoAdapter, got {no_adapter:?}"
    );
}

#[test]
fn auto_fallback_only_covers_preflight_errors() {
    let unsupported = WgMeshError::BackendUnsupported(ErrorDetail::new("unsupported"));
    let limit = WgMeshError::LimitExceeded(ErrorDetail::new("limit"));
    let invalid = WgMeshError::InvalidInput(ErrorDetail::new("invalid"));
    let internal = WgMeshError::InternalError(ErrorDetail::new("internal"));

    assert!(should_fallback_to_cpu(Backend::Auto, &unsupported));
    assert!(should_fallback_to_cpu(Backend::Auto, &limit));
    assert!(!should_fallback_to_cpu(Backend::Auto, &invalid));
    assert!(!should_fallback_to_cpu(Backend::Auto, &internal));

    let gpu = Backend::Gpu(AdapterPreference::Auto);
    assert!(!should_fallback_to_cpu(gpu, &unsupported));
    assert!(!should_fallback_to_cpu(gpu, &limit));
    assert!(!should_fallback_to_cpu(Backend::Cpu, &limit));
}
