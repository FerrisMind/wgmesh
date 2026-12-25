//! Shared helpers for CLI integration tests.

/// Returns whether a `WGMESH_REQUIRE_*` value enables fail-closed gating.
///
/// Any value except `0` or `false` (case-insensitive) enables the flag. This
/// matches the convention used by `parity_common::require_flag` and validation
/// scripts (`WGMESH_REQUIRE_GPU=1` / `true`).
pub fn flag_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|value| !matches!(value.to_ascii_lowercase().as_str(), "0" | "false"))
}

/// Returns whether the named environment flag requires the capability.
pub fn require_flag(name: &str) -> bool {
    flag_enabled(std::env::var(name).ok().as_deref())
}

/// Returns whether CLI GPU smoke tests must be skipped for this test run.
///
/// The CLI resolves GPU contexts through `wgpu::Backends::PRIMARY` and
/// intentionally ignores `WGMESH_TEST_BACKEND`/`WGMESH_TEST_ADAPTER`. A
/// CPU-only matrix (`WGMESH_TEST_BACKEND=none`) or a Windows software-adapter
/// selector would otherwise launch the CLI against a fallback adapter that
/// cannot satisfy the GPU smoke assertions (and WARP can crash the process).
#[cfg(windows)]
fn windows_software_adapter_selected() -> bool {
    std::env::var("WGMESH_TEST_ADAPTER").is_ok_and(|adapter| {
        let adapter = adapter.to_ascii_lowercase();
        ["llvmpipe", "swiftshader", "basic render driver", "software"]
            .iter()
            .any(|needle| adapter.contains(needle))
    })
}

#[cfg(not(windows))]
fn windows_software_adapter_selected() -> bool {
    false
}

pub fn cli_gpu_tests_disabled() -> bool {
    let backend_none = std::env::var("WGMESH_TEST_BACKEND")
        .ok()
        .is_some_and(|value| {
            value
                .split(',')
                .any(|token| token.trim().eq_ignore_ascii_case("none"))
        });
    backend_none || windows_software_adapter_selected()
}
