//! Shared GPU context for `wgmesh-gpu` unit tests.

use std::sync::OnceLock;

use wgmesh_core::{Backend, WgMeshError};
use wgmesh_gpu_testkit::TestSelection;

use crate::GpuContext;

/// Returns whether an environment flag is enabled.
///
/// Any value except `0` or `false` (case-insensitive) enables the flag.
pub(crate) fn require_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| {
        let value = value.to_string_lossy();
        !matches!(value.to_ascii_lowercase().as_str(), "0" | "false")
    })
}

/// Process-wide GPU context shared by every unit test in the library binary.
///
/// Creating and dropping independent wgpu instances/devices concurrently from
/// parallel test threads can crash the Vulkan driver with a native access
/// violation. Sharing one context keeps a single device alive for the test
/// binary while still allowing test threads to run in parallel.
static SHARED_GPU_CONTEXT: OnceLock<Option<GpuContext>> = OnceLock::new();

/// Return the shared GPU context, or `None` with an explicit skip when no
/// adapter is available. Panics when `WGMESH_REQUIRE_GPU` is enabled.
pub(crate) fn shared_gpu_context() -> Option<GpuContext> {
    SHARED_GPU_CONTEXT.get_or_init(create_gpu_context).clone()
}

fn create_gpu_context() -> Option<GpuContext> {
    let selection =
        TestSelection::from_env().unwrap_or_else(|err| panic!("invalid GPU test selection: {err}"));
    match GpuContext::with_adapter(
        Backend::Auto,
        selection.backends,
        selection.adapter_filter.as_deref(),
    ) {
        Ok(ctx) if ctx.supports_compute() => {
            if let Ok(info) = ctx.adapter_info() {
                eprintln!(
                    "wgmesh-gpu unit test adapter: {} (wgpu backend: {:?})",
                    info.name,
                    ctx.wgpu_backend()
                );
            }
            Some(ctx)
        }
        Ok(_) if require_flag("WGMESH_REQUIRE_GPU") => {
            panic!("GPU required but no adapter is available (Auto fell back to CPU)");
        }
        Ok(_) => {
            eprintln!("skipping GPU test: no adapter (Auto fell back to CPU)");
            None
        }
        Err(err) if require_flag("WGMESH_REQUIRE_GPU") => {
            panic!("GPU required but context creation failed: {err}");
        }
        Err(err @ WgMeshError::NoAdapter(_)) => {
            eprintln!("skipping GPU test: no adapter ({err})");
            None
        }
        Err(other) => panic!("unexpected GPU context error: {other}"),
    }
}
