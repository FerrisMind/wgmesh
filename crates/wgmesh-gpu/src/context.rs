//! GPU context: adapter selection, device/queue creation, limits and capabilities.

use std::sync::Arc;
use wgmesh_core::ErrorDetail;

use tracing::debug;
use wgmesh_core::{AdapterPreference, Backend, Result, WgMeshError};

use crate::error::{
    UncapturedErrorSink, install_uncaptured_error_handler, map_request_adapter_error,
    map_request_device_error,
};
use crate::pipeline_cache::PipelineCache;

/// Handle to a GPU device or a CPU-only execution context.
///
/// A CPU context owns no wgpu instance, adapter or device; GPU-only accessors return
/// `WgMeshError::BackendUnsupported` for it.
#[derive(Clone, Debug)]
pub struct GpuContext {
    inner: Arc<GpuContextInner>,
}

#[derive(Debug)]
struct GpuContextInner {
    requested: Backend,
    effective: Backend,
    gpu: Option<GpuResources>,
}

#[derive(Debug)]
struct GpuResources {
    _instance: wgpu::Instance,
    pipeline_cache: PipelineCache,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
    downlevel_flags: wgpu::DownlevelFlags,
    _error_sink: Arc<UncapturedErrorSink>,
}

impl GpuContext {
    /// Create an execution context for `backend`.
    ///
    /// `Backend::Auto` tries to select a compute-capable GPU adapter from the primary backends
    /// (DX12, Vulkan, Metal) and falls back to a CPU context when no usable GPU is available.
    /// `Backend::Gpu(pref)` selects a GPU adapter only and never falls back. `Backend::Cpu`
    /// creates a CPU context without creating a wgpu instance, adapter or device.
    ///
    /// # Errors
    /// - `BackendUnsupported` for `Backend::Gpu(_)` when adapters lack compute shaders or
    ///   WebGPU default limits.
    /// - `NoAdapter` for `Backend::Gpu(_)` when no adapter matches the request.
    /// - `DeviceLost` for `Backend::Gpu(_)` when device creation fails.
    pub fn new(backend: Backend) -> Result<Self> {
        Self::with_backends(backend, wgpu::Backends::PRIMARY)
    }

    /// Same as [`GpuContext::new`] with an explicit wgpu backend mask (backend matrix/tests).
    ///
    /// Passing `wgpu::Backends::empty()` produces a CPU context for `Backend::Auto` and
    /// `NoAdapter` for `Backend::Gpu(_)`.
    ///
    /// # Errors
    /// See [`GpuContext::new`]. Only `Backend::Gpu(_)` propagates adapter/device failures;
    /// `Backend::Auto` falls back to a CPU context on those failures.
    pub fn with_backends(backend: Backend, backends: wgpu::Backends) -> Result<Self> {
        Self::with_backends_and_limit(backend, backends, None)
    }

    /// Create an execution context with an explicit wgpu backend mask, optional adapter
    /// name filter, and optional lower
    /// `max_compute_workgroups_per_dimension` limit.
    ///
    /// With `max_compute_workgroups_per_dimension == None` this behaves exactly like
    /// [`GpuContext::with_adapter`]. With `Some(limit)`, every limit starts at
    /// `wgpu::Limits::defaults()` except `max_compute_workgroups_per_dimension`, which is set to
    /// `limit` (tests use this to exercise the 2D dispatch grid on small meshes; `limit` should
    /// not exceed the WebGPU default 65535). The requested limits are validated against the
    /// selected adapter, so a `limit` above the adapter's own limit fails with
    /// `BackendUnsupported`.
    ///
    /// # Errors
    /// Same as [`GpuContext::with_adapter`], including `BackendUnsupported` when the adapter
    /// cannot satisfy the requested workgroup limit.
    pub fn with_adapter_max_workgroups(
        backend: Backend,
        backends: wgpu::Backends,
        adapter_filter: Option<&str>,
        max_compute_workgroups_per_dimension: Option<u32>,
    ) -> Result<Self> {
        let Some(filter) = normalize_adapter_filter(adapter_filter) else {
            return Self::with_backends_and_limit(
                backend,
                backends,
                max_compute_workgroups_per_dimension,
            );
        };
        if backend == Backend::Cpu {
            return Ok(Self::cpu_context(Backend::Cpu));
        }

        let gpu =
            create_filtered_gpu_resources(backends, filter, max_compute_workgroups_per_dimension)?;
        let effective = match backend {
            Backend::Auto => Backend::Gpu(AdapterPreference::Auto),
            Backend::Gpu(_) => backend,
            Backend::Cpu => Backend::Cpu,
        };
        Ok(Self {
            inner: Arc::new(GpuContextInner {
                requested: backend,
                effective,
                gpu: Some(gpu),
            }),
        })
    }

    fn with_backends_and_limit(
        backend: Backend,
        backends: wgpu::Backends,
        max_compute_workgroups_per_dimension: Option<u32>,
    ) -> Result<Self> {
        if backend == Backend::Cpu {
            return Ok(Self::cpu_context(Backend::Cpu));
        }

        let power_preference = select_power_preference(backend)?;
        match create_gpu_resources(
            power_preference,
            backends,
            max_compute_workgroups_per_dimension,
        ) {
            Ok(gpu) => {
                let effective = match backend {
                    Backend::Auto => Backend::Gpu(AdapterPreference::Auto),
                    Backend::Gpu(_) => backend,
                    Backend::Cpu => Backend::Cpu,
                };
                Ok(Self {
                    inner: Arc::new(GpuContextInner {
                        requested: backend,
                        effective,
                        gpu: Some(gpu),
                    }),
                })
            }
            Err(err) if backend == Backend::Auto && is_gpu_unavailable(&err) => {
                debug!(error = %err, "no usable GPU adapter; falling back to CPU context");
                Ok(Self::cpu_context(Backend::Auto))
            }
            Err(err) => Err(err),
        }
    }

    /// Create an execution context with an explicit wgpu backend mask and optional adapter
    /// name filter.
    ///
    /// When `adapter_filter` is `None` or blank, this behaves exactly like
    /// [`GpuContext::with_backends`] (including `Backend::Auto` CPU fallback).
    ///
    /// When a non-blank filter is supplied, adapters for `backends` are enumerated and their
    /// reported names are matched by case-insensitive substring against the trimmed filter.
    /// Exactly one matching adapter is required and no CPU fallback is performed, including for
    /// `Backend::Auto`. The selected adapter must support compute shaders and the WebGPU default
    /// limits; the device is created with the same descriptor and validation as other GPU
    /// contexts.
    ///
    /// # Errors
    /// - `BackendUnsupported` when the selected adapter lacks compute shaders or default limits.
    /// - `NoAdapter` when no adapter matches the filter, when more than one adapter matches it,
    ///   or when device/backend setup cannot yield an adapter.
    /// - `DeviceLost` when device creation fails.
    pub fn with_adapter(
        backend: Backend,
        backends: wgpu::Backends,
        adapter_filter: Option<&str>,
    ) -> Result<Self> {
        Self::with_adapter_max_workgroups(backend, backends, adapter_filter, None)
    }

    fn cpu_context(requested: Backend) -> Self {
        Self {
            inner: Arc::new(GpuContextInner {
                requested,
                effective: Backend::Cpu,
                gpu: None,
            }),
        }
    }

    /// Backend originally requested by the caller.
    pub fn requested_backend(&self) -> Backend {
        self.inner.requested
    }

    /// Effective backend in use: `Backend::Cpu` for a CPU context, `Backend::Gpu(_)` for a GPU
    /// context.
    pub fn backend(&self) -> Backend {
        self.inner.effective
    }

    /// Raw wgpu backend of the selected adapter, or `None` for a CPU context.
    pub fn wgpu_backend(&self) -> Option<wgpu::Backend> {
        self.inner.gpu.as_ref().map(|gpu| gpu.adapter_info.backend)
    }

    fn gpu_resources(&self) -> Result<&GpuResources> {
        self.inner.gpu.as_ref().ok_or_else(|| {
            WgMeshError::BackendUnsupported(ErrorDetail::new(
                "CPU context has no GPU device".to_owned(),
            ))
        })
    }

    /// Logical GPU device.
    ///
    /// # Errors
    /// Returns `BackendUnsupported` when this is a CPU context.
    pub fn device(&self) -> Result<&wgpu::Device> {
        Ok(&self.gpu_resources()?.device)
    }

    /// Queue associated with the device.
    ///
    /// # Errors
    /// Returns `BackendUnsupported` when this is a CPU context.
    pub fn queue(&self) -> Result<&wgpu::Queue> {
        Ok(&self.gpu_resources()?.queue)
    }

    /// Returns a handle to the pipeline cache shared by every executor created from this context.
    ///
    /// The handle shares modules, layouts and pipelines with all other handles from the same
    /// context, so executors created for fresh meshes reuse previously compiled pipelines.
    ///
    /// # Errors
    /// Returns `BackendUnsupported` when this is a CPU context.
    pub fn pipeline_cache(&self) -> Result<PipelineCache> {
        Ok(self.gpu_resources()?.pipeline_cache.share())
    }

    /// Selected adapter information.
    ///
    /// # Errors
    /// Returns `BackendUnsupported` when this is a CPU context.
    pub fn adapter_info(&self) -> Result<&wgpu::AdapterInfo> {
        Ok(&self.gpu_resources()?.adapter_info)
    }

    /// Device limits (requested WebGPU defaults).
    ///
    /// # Errors
    /// Returns `BackendUnsupported` when this is a CPU context.
    pub fn limits(&self) -> Result<&wgpu::Limits> {
        Ok(&self.gpu_resources()?.limits)
    }

    /// Downlevel capability flags reported by the adapter.
    ///
    /// # Errors
    /// Returns `BackendUnsupported` when this is a CPU context.
    pub fn downlevel_flags(&self) -> Result<wgpu::DownlevelFlags> {
        Ok(self.gpu_resources()?.downlevel_flags)
    }

    /// Whether this context can run GPU compute shaders (false for a CPU context).
    pub fn supports_compute(&self) -> bool {
        self.inner.gpu.is_some()
    }
}

fn is_gpu_unavailable(err: &WgMeshError) -> bool {
    matches!(
        err,
        WgMeshError::NoAdapter(_) | WgMeshError::BackendUnsupported(_) | WgMeshError::DeviceLost(_)
    )
}

fn create_gpu_resources(
    power_preference: wgpu::PowerPreference,
    backends: wgpu::Backends,
    max_compute_workgroups_per_dimension: Option<u32>,
) -> Result<GpuResources> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    let instance = wgpu::Instance::new(desc);

    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .map_err(map_request_adapter_error)?;

    let adapter_info = adapter.get_info();
    let downlevel_flags = adapter.get_downlevel_capabilities().flags;
    if !downlevel_flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS) {
        return Err(WgMeshError::BackendUnsupported(ErrorDetail::new(
            "adapter does not support compute shaders".to_owned(),
        )));
    }

    let required = required_limits(max_compute_workgroups_per_dimension);
    validate_adapter_limits(&required, &adapter.limits())?;

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("wgmesh-gpu"),
        required_features: wgpu::Features::empty(),
        required_limits: required.clone(),
        ..Default::default()
    }))
    .map_err(map_request_device_error)?;
    let error_sink = install_uncaptured_error_handler(&device);

    debug!(?adapter_info, "created wgpu context");

    Ok(GpuResources {
        _instance: instance,
        pipeline_cache: PipelineCache::new(&device),
        device,
        queue,
        adapter_info,
        limits: required,
        downlevel_flags,
        _error_sink: error_sink,
    })
}

fn select_power_preference(backend: Backend) -> Result<wgpu::PowerPreference> {
    match backend {
        Backend::Cpu => Err(WgMeshError::BackendUnsupported(ErrorDetail::new(
            "CPU backend has no GPU context".to_owned(),
        ))),
        Backend::Auto => Ok(wgpu::PowerPreference::None),
        Backend::Gpu(AdapterPreference::Auto) => Ok(wgpu::PowerPreference::None),
        Backend::Gpu(AdapterPreference::HighPerformance) => {
            Ok(wgpu::PowerPreference::HighPerformance)
        }
        Backend::Gpu(AdapterPreference::LowPower) => Ok(wgpu::PowerPreference::LowPower),
    }
}

fn create_filtered_gpu_resources(
    backends: wgpu::Backends,
    filter: &str,
    max_compute_workgroups_per_dimension: Option<u32>,
) -> Result<GpuResources> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    let instance = wgpu::Instance::new(desc);

    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    let adapter_infos: Vec<wgpu::AdapterInfo> =
        adapters.iter().map(wgpu::Adapter::get_info).collect();
    let index = select_adapter_index(adapter_infos.iter().map(|info| info.name.as_str()), filter)?;
    let adapter_info = adapter_infos[index].clone();
    let adapter = &adapters[index];
    let downlevel_flags = adapter.get_downlevel_capabilities().flags;
    if !downlevel_flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS) {
        return Err(WgMeshError::BackendUnsupported(ErrorDetail::new(
            "adapter does not support compute shaders".to_owned(),
        )));
    }

    let required = required_limits(max_compute_workgroups_per_dimension);
    validate_adapter_limits(&required, &adapter.limits())?;

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("wgmesh-gpu"),
        required_features: wgpu::Features::empty(),
        required_limits: required.clone(),
        ..Default::default()
    }))
    .map_err(map_request_device_error)?;
    let error_sink = install_uncaptured_error_handler(&device);

    debug!(?adapter_info, "created filtered wgpu context");

    Ok(GpuResources {
        _instance: instance,
        pipeline_cache: PipelineCache::new(&device),
        device,
        queue,
        adapter_info,
        limits: required,
        downlevel_flags,
        _error_sink: error_sink,
    })
}

fn required_limits(max_compute_workgroups_per_dimension: Option<u32>) -> wgpu::Limits {
    let mut limits = wgpu::Limits::defaults();
    if let Some(max) = max_compute_workgroups_per_dimension {
        limits.max_compute_workgroups_per_dimension = max;
    }
    limits
}

fn normalize_adapter_filter(filter: Option<&str>) -> Option<&str> {
    filter.map(str::trim).filter(|filter| !filter.is_empty())
}

fn select_adapter_index<'a>(
    names: impl IntoIterator<Item = &'a str>,
    filter: &str,
) -> Result<usize> {
    let needle = filter.to_ascii_lowercase();
    let mut selected = None;
    let mut matched = 0usize;
    for (index, name) in names.into_iter().enumerate() {
        if name.to_ascii_lowercase().contains(&needle) {
            matched += 1;
            if selected.is_none() {
                selected = Some(index);
            }
        }
    }
    match (matched, selected) {
        (0, _) => Err(WgMeshError::NoAdapter(ErrorDetail::new(format!(
            "no adapter name contains {filter:?}"
        )))),
        (1, Some(index)) => Ok(index),
        _ => Err(WgMeshError::NoAdapter(ErrorDetail::new(format!(
            "adapter name filter {filter:?} matched {matched} adapters; require exactly one"
        )))),
    }
}

/// Validate that `adapter` satisfies every limit in `required`.
///
/// # Errors
/// Returns `BackendUnsupported` naming the first missing limit when the adapter is below
/// `required`.
pub(crate) fn validate_adapter_limits(
    required: &wgpu::Limits,
    adapter: &wgpu::Limits,
) -> Result<()> {
    let mut missing: Option<(&'static str, u64, u64)> = None;
    required.check_limits_with_fail_fn(adapter, false, |name, need, have| {
        if missing.is_none() {
            missing = Some((name, need, have));
        }
    });
    match missing {
        Some((name, need, have)) => Err(WgMeshError::BackendUnsupported(ErrorDetail::new(
            format!("adapter limit {name} is {have}, required {need}"),
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests;
