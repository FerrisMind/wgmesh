//! Deterministic cache for WGSL shader modules, bind group layouts and compute pipelines
//! (implemented in Task 3).
//!
//! The public types below are placeholder scaffolding so the crate skeleton and its doctest
//! compile before Task 3 replaces this module.

/// Kind of binding in a compute bind group layout (placeholder; finalized in Task 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindingKind {
    /// Read-write storage buffer.
    Storage,
    /// Read-only storage buffer.
    StorageReadOnly,
    /// Uniform buffer.
    Uniform,
}

/// Compute bind group binding description (placeholder; finalized in Task 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindingSpec {
    /// Binding index within `@group(0)`.
    pub binding: u32,
    /// Binding kind.
    pub kind: BindingKind,
}

/// Placeholder pipeline cache (implemented in Task 3).
pub struct PipelineCache;

impl PipelineCache {
    /// Create an empty cache bound to `device` (placeholder).
    pub fn new(_device: &wgpu::Device) -> Self {
        Self
    }
}
