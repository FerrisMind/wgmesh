#![allow(dead_code)]

use std::sync::OnceLock;
use std::time::Duration;

use wgmesh_core::{Backend, WgMeshError};
use wgmesh_gpu::GpuContext;
use wgmesh_gpu_testkit::TestSelection;

/// Returns whether an environment flag is enabled.
///
/// Any value except `0` or `false` (case-insensitive) enables the flag.
pub fn require_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| {
        let value = value.to_string_lossy();
        !matches!(value.to_ascii_lowercase().as_str(), "0" | "false")
    })
}

/// Returns the per-operation elapsed limit for a GPU adapter.
///
/// Software rasterizers are validated for exact output but are orders of
/// magnitude slower than hardware, so they get a wider timeout. Hardware
/// adapters keep the tighter regression bound.
pub fn gpu_elapsed_limit(adapter: &str) -> Duration {
    let adapter = adapter.to_ascii_lowercase();
    let software = ["llvmpipe", "swiftshader", "basic render driver", "software"];
    if software.iter().any(|needle| adapter.contains(needle)) {
        Duration::from_secs(600)
    } else {
        Duration::from_secs(120)
    }
}

/// Process-wide GPU context shared by every test in this test binary.
///
/// Creating and dropping independent wgpu instances/devices concurrently from
/// parallel test threads can crash the Vulkan driver with a native access
/// violation. Sharing one context keeps a single device alive for the test
/// binary while still allowing test threads to run in parallel.
static SHARED_GPU_CONTEXT: OnceLock<Option<GpuContext>> = OnceLock::new();

/// Return a shared `GpuContext` or print an explicit skip when no adapter is
/// available. Set `WGMESH_REQUIRE_GPU=1` to turn the skip into a failure (used
/// on GPU machines/CI).
pub fn gpu_context() -> Option<GpuContext> {
    SHARED_GPU_CONTEXT.get_or_init(create_gpu_context).clone()
}

fn create_gpu_context() -> Option<GpuContext> {
    let selection =
        TestSelection::from_env().unwrap_or_else(|err| panic!("invalid GPU test selection: {err}"));
    let max_workgroups = selection
        .max_workgroups_per_dimension()
        .unwrap_or_else(|err| panic!("invalid GPU test selection: {err}"));
    create_gpu_context_with_limit(selection, max_workgroups)
}

/// Return a context with an explicit lowered
/// `max_compute_workgroups_per_dimension`, or print an explicit skip when no
/// adapter is available. Used by tests that force a small 2D grid on a tiny
/// mesh.
pub fn gpu_context_with_max_workgroups(max_workgroups: u32) -> Option<GpuContext> {
    let selection =
        TestSelection::from_env().unwrap_or_else(|err| panic!("invalid GPU test selection: {err}"));
    create_gpu_context_with_limit(selection, Some(max_workgroups))
}

fn create_gpu_context_with_limit(
    selection: TestSelection,
    max_workgroups: Option<u32>,
) -> Option<GpuContext> {
    match GpuContext::with_adapter_max_workgroups(
        Backend::Auto,
        selection.backends,
        selection.adapter_filter.as_deref(),
        max_workgroups,
    ) {
        Ok(ctx) if ctx.supports_compute() => {
            if let Ok(info) = ctx.adapter_info() {
                eprintln!(
                    "wgmesh-gpu integration test adapter: {} (wgpu backend: {:?})",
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
