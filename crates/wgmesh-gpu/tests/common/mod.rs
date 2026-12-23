#![allow(dead_code)]

use wgmesh_core::{Backend, WgMeshError};
use wgmesh_gpu::GpuContext;
use wgmesh_gpu_testkit::TestGpu;

/// Return a `GpuContext` or print an explicit skip when no adapter is available.
/// Set `WGMESH_REQUIRE_GPU=1` to turn the skip into a failure (used on GPU machines/CI).
pub fn gpu_context() -> Option<GpuContext> {
    match TestGpu::new(wgpu::Backends::PRIMARY) {
        Ok(probe) => {
            drop(probe);
            Some(
                GpuContext::new(Backend::Auto)
                    .expect("context init must succeed after testkit probe"),
            )
        }
        Err(err) if std::env::var_os("WGMESH_REQUIRE_GPU").is_some() => {
            panic!("GPU required but testkit initialization failed: {err}");
        }
        Err(WgMeshError::NoAdapter(reason)) => {
            eprintln!("skipping GPU test: no adapter ({reason})");
            None
        }
        Err(other) => panic!("unexpected testkit error: {other}"),
    }
}
