//! Deterministic cache for WGSL shader modules, bind group layouts and compute pipelines.
//!
//! Caching is content-addressed: shader modules are keyed by their WGSL source text, bind group
//! layouts by the canonical (sorted) list of bindings, and compute pipelines by the full
//! `(source, entry_point, bindings)` tuple. Objects returned by the cache are cheap wgpu handle
//! clones that all share the same underlying GPU resource.

use std::collections::hash_map::Entry;
use wgmesh_core::ErrorDetail;

use rustc_hash::FxHashMap;
use wgmesh_core::{Result, WgMeshError};

use crate::error::capture_gpu_errors;

/// Kind of buffer binding in a compute bind group layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindingKind {
    /// Read-write storage buffer (`var<storage, read_write>`).
    Storage,
    /// Read-only storage buffer (`var<storage, read>`).
    StorageReadOnly,
    /// Uniform buffer (`var<uniform>`).
    Uniform,
}

/// Compute bind group binding description.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindingSpec {
    /// Binding index within `@group(0)`.
    pub binding: u32,
    /// Binding kind.
    pub kind: BindingKind,
}

impl BindingSpec {
    /// Read-write storage buffer binding at `binding`.
    pub const fn storage(binding: u32) -> Self {
        Self {
            binding,
            kind: BindingKind::Storage,
        }
    }

    /// Read-only storage buffer binding at `binding`.
    pub const fn storage_read_only(binding: u32) -> Self {
        Self {
            binding,
            kind: BindingKind::StorageReadOnly,
        }
    }

    /// Uniform buffer binding at `binding`.
    pub const fn uniform(binding: u32) -> Self {
        Self {
            binding,
            kind: BindingKind::Uniform,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PipelineKey {
    source: String,
    entry_point: String,
    bindings: Vec<BindingSpec>,
}

/// Cache of shader modules, bind group layouts and compute pipelines bound to one device.
///
/// The cache is intentionally not internally synchronized: callers hold `&mut PipelineCache` while
/// creating pipelines and clone the returned wgpu handles for later use.
pub struct PipelineCache {
    device: wgpu::Device,
    modules: FxHashMap<String, wgpu::ShaderModule>,
    layouts: FxHashMap<Vec<BindingSpec>, wgpu::BindGroupLayout>,
    pipeline_layouts: FxHashMap<Vec<BindingSpec>, wgpu::PipelineLayout>,
    pipelines: FxHashMap<PipelineKey, wgpu::ComputePipeline>,
}

impl PipelineCache {
    /// Create an empty cache bound to `device`.
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            device: device.clone(),
            modules: FxHashMap::default(),
            layouts: FxHashMap::default(),
            pipeline_layouts: FxHashMap::default(),
            pipelines: FxHashMap::default(),
        }
    }

    /// Return a cached shader module for `source`, creating it on first use.
    ///
    /// The cache key is the WGSL source text (content-addressed, independent of allocation address).
    ///
    /// # Errors
    /// `LimitExceeded` if wgpu runs out of memory; `InternalError` if wgpu rejects the WGSL module.
    pub fn shader_module(&mut self, source: &str) -> Result<wgpu::ShaderModule> {
        let device = &self.device;
        match self.modules.entry(source.to_owned()) {
            Entry::Occupied(entry) => Ok(entry.get().clone()),
            Entry::Vacant(entry) => {
                let module = capture_gpu_errors(device, || {
                    device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("wgmesh-shader"),
                        source: wgpu::ShaderSource::Wgsl(source.into()),
                    })
                })?;
                entry.insert(module.clone());
                Ok(module)
            }
        }
    }

    /// Return a cached compute bind group layout for `bindings`.
    ///
    /// Bindings are canonicalized by sorting on `binding`; duplicate binding indices are rejected.
    ///
    /// # Errors
    /// `InvalidInput` for duplicate binding indices; `LimitExceeded` for wgpu out-of-memory errors;
    /// `InternalError` for wgpu validation failures.
    pub fn bind_group_layout(&mut self, bindings: &[BindingSpec]) -> Result<wgpu::BindGroupLayout> {
        let canonical = canonical_bindings(bindings)?;
        let (layout, _) = self.ensure_layouts(&canonical)?;
        Ok(layout)
    }

    /// Return a cached compute pipeline for `(source, entry_point, bindings)`.
    ///
    /// # Errors
    /// Same as [`PipelineCache::bind_group_layout`] plus shader/pipeline validation errors as
    /// `InternalError`.
    pub fn compute_pipeline(
        &mut self,
        source: &str,
        entry_point: &str,
        bindings: &[BindingSpec],
    ) -> Result<wgpu::ComputePipeline> {
        let canonical = canonical_bindings(bindings)?;
        let key = PipelineKey {
            source: source.to_owned(),
            entry_point: entry_point.to_owned(),
            bindings: canonical,
        };
        if let Some(pipeline) = self.pipelines.get(&key) {
            return Ok(pipeline.clone());
        }

        let module = self.shader_module(source)?;
        let (_, layout) = self.ensure_layouts(&key.bindings)?;
        let device = &self.device;
        let pipeline = capture_gpu_errors(device, || {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("wgmesh-pipeline"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        })?;
        self.pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }

    /// Number of compute pipelines currently cached (diagnostics/tests).
    pub fn cached_pipeline_count(&self) -> usize {
        self.pipelines.len()
    }

    /// Drop all cached modules/layouts/pipelines.
    pub fn clear(&mut self) {
        self.modules.clear();
        self.layouts.clear();
        self.pipeline_layouts.clear();
        self.pipelines.clear();
    }

    /// Return clones of the bind group layout and pipeline layout for canonical `bindings`,
    /// creating and caching both together on first use.
    fn ensure_layouts(
        &mut self,
        canonical: &[BindingSpec],
    ) -> Result<(wgpu::BindGroupLayout, wgpu::PipelineLayout)> {
        if let (Some(layout), Some(pipeline_layout)) = (
            self.layouts.get(canonical),
            self.pipeline_layouts.get(canonical),
        ) {
            return Ok((layout.clone(), pipeline_layout.clone()));
        }

        let entries: Vec<wgpu::BindGroupLayoutEntry> = canonical
            .iter()
            .map(|spec| wgpu::BindGroupLayoutEntry {
                binding: spec.binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: match spec.kind {
                        BindingKind::Storage => {
                            wgpu::BufferBindingType::Storage { read_only: false }
                        }
                        BindingKind::StorageReadOnly => {
                            wgpu::BufferBindingType::Storage { read_only: true }
                        }
                        BindingKind::Uniform => wgpu::BufferBindingType::Uniform,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();

        let device = &self.device;
        let (layout, pipeline_layout) = capture_gpu_errors(device, || {
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wgmesh-bgl"),
                entries: &entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wgmesh-pl"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            (layout, pipeline_layout)
        })?;
        self.layouts.insert(canonical.to_vec(), layout.clone());
        self.pipeline_layouts
            .insert(canonical.to_vec(), pipeline_layout.clone());
        Ok((layout, pipeline_layout))
    }
}

fn canonical_bindings(bindings: &[BindingSpec]) -> Result<Vec<BindingSpec>> {
    let mut sorted = bindings.to_vec();
    sorted.sort_unstable_by_key(|spec| spec.binding);
    if sorted
        .windows(2)
        .any(|pair| pair[0].binding == pair[1].binding)
    {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(
            "duplicate binding index in layout".to_owned(),
        )));
    }
    Ok(sorted)
}

#[cfg(test)]
mod tests;
