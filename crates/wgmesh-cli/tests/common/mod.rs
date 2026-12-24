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
