use super::*;

#[test]
fn testkit_initializes_or_reports_explicit_skip() {
    match TestGpu::new(wgpu::Backends::PRIMARY) {
        Ok(gpu) => assert!(!gpu.adapter_info.name.is_empty()),
        Err(err) if std::env::var_os("WGMESH_REQUIRE_GPU").is_some() => {
            panic!("GPU required but initialization failed: {err}");
        }
        Err(WgMeshError::NoAdapter(reason)) => {
            eprintln!("skipping GPU testkit smoke: no adapter ({reason})");
        }
        Err(other) => panic!("unexpected GPU testkit error: {other}"),
    }
}
