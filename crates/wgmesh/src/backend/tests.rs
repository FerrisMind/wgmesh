use wgmesh_core::AdapterPreference;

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
fn auto_request_resolves_to_cpu_in_m1() {
    assert_eq!(
        resolved(resolve_mesh_backend(Backend::Auto, Backend::Cpu)),
        Backend::Cpu
    );
    assert_eq!(
        resolved(resolve_mesh_backend(
            Backend::Auto,
            Backend::Gpu(AdapterPreference::HighPerformance)
        )),
        Backend::Cpu
    );
}

#[test]
fn gpu_request_errors_when_unavailable_or_unsupported() {
    let unsupported = resolve_mesh_backend(
        Backend::Gpu(AdapterPreference::Auto),
        Backend::Gpu(AdapterPreference::Auto),
    );
    assert!(
        matches!(unsupported, Err(WgMeshError::BackendUnsupported(_))),
        "expected BackendUnsupported, got {unsupported:?}"
    );

    let no_adapter = resolve_mesh_backend(Backend::Gpu(AdapterPreference::LowPower), Backend::Cpu);
    assert!(
        matches!(no_adapter, Err(WgMeshError::NoAdapter(_))),
        "expected NoAdapter, got {no_adapter:?}"
    );
}
