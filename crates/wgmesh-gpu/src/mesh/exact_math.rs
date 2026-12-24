//! Shared portable exact WGSL arithmetic fragment.
//!
//! [`MESH_EXACT_MATH_WGSL`] holds the `xm_`-prefixed held double-float and
//! exact integer helpers shared by mesh shaders. It declares no bindings or
//! entry points and can be prepended to any existing shader source. Callers
//! pass a runtime-loaded zero word (`z`) to the held helpers; see the fragment
//! header for the contract and exported helper list.

/// Shared `xm_`-prefixed exact arithmetic WGSL fragment.
#[allow(dead_code)]
pub(crate) const MESH_EXACT_MATH_WGSL: &str =
    include_str!("../shaders/fragments/mesh_exact_math.wgsl");

/// Returns the shared exact arithmetic WGSL fragment source.
#[allow(dead_code)]
pub(crate) fn exact_math_source() -> &'static str {
    MESH_EXACT_MATH_WGSL
}

#[cfg(test)]
mod tests;
