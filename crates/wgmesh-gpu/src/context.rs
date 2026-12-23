//! GPU context: adapter selection, device/queue creation, limits and capabilities.

use std::sync::Arc;

use tracing::debug;
use wgmesh_core::{AdapterPreference, Backend, Result, WgMeshError};

use crate::error::{map_request_adapter_error, map_request_device_error};

#[derive(Clone)]
pub struct GpuContext {
    inner: Arc<GpuContextInner>,
}

struct GpuContextInner {
    _instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
    downlevel_flags: wgpu::DownlevelFlags,
}

impl GpuContext {
    /// Create a GPU context for `backend`.
    ///
    /// `Backend::Auto` and `Backend::Gpu(pref)` select a compute-capable adapter from the
    /// primary backends (DX12, Vulkan, Metal). `Backend::Cpu` is not a GPU context and returns
    /// `WgMeshError::BackendUnsupported`; callers implementing CPU fallback handle `Backend::Cpu`
    /// before constructing a context (spec §4.2).
    ///
    /// # Errors
    /// - `BackendUnsupported` for `Backend::Cpu`, adapters without compute shaders, or adapters
    ///   missing WebGPU default limits.
    /// - `NoAdapter` when no adapter matches the request.
    /// - `DeviceLost` when device creation fails.
    pub fn new(backend: Backend) -> Result<Self> {
        Self::with_backends(backend, wgpu::Backends::PRIMARY)
    }

    /// Same as [`GpuContext::new`] with an explicit wgpu backend mask (backend matrix/tests).
    ///
    /// Passing `wgpu::Backends::empty()` deterministically produces `NoAdapter`.
    ///
    /// # Errors
    /// See [`GpuContext::new`].
    pub fn with_backends(backend: Backend, backends: wgpu::Backends) -> Result<Self> {
        let power_preference = select_power_preference(backend)?;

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
            return Err(WgMeshError::BackendUnsupported(
                "adapter does not support compute shaders".to_owned(),
            ));
        }

        let required = wgpu::Limits::defaults();
        validate_adapter_limits(&required, &adapter.limits())?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("wgmesh-gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: required.clone(),
            ..Default::default()
        }))
        .map_err(map_request_device_error)?;

        debug!(?adapter_info, "created wgpu context");

        Ok(Self {
            inner: Arc::new(GpuContextInner {
                _instance: instance,
                device,
                queue,
                adapter_info,
                limits: required,
                downlevel_flags,
            }),
        })
    }

    /// Logical GPU device.
    pub fn device(&self) -> &wgpu::Device {
        &self.inner.device
    }

    /// Queue associated with the device.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.inner.queue
    }

    /// Selected adapter information.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.inner.adapter_info
    }

    /// Device limits (requested WebGPU defaults).
    pub fn limits(&self) -> &wgpu::Limits {
        &self.inner.limits
    }

    /// Downlevel capability flags reported by the adapter.
    pub fn downlevel_flags(&self) -> wgpu::DownlevelFlags {
        self.inner.downlevel_flags
    }

    /// Graphics backend of the selected adapter.
    pub fn backend(&self) -> wgpu::Backend {
        self.inner.adapter_info.backend
    }

    /// Whether the selected adapter supports compute shaders.
    pub fn supports_compute(&self) -> bool {
        self.inner
            .downlevel_flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
    }
}

fn select_power_preference(backend: Backend) -> Result<wgpu::PowerPreference> {
    match backend {
        Backend::Cpu => Err(WgMeshError::BackendUnsupported(
            "CPU backend has no GPU context".to_owned(),
        )),
        Backend::Auto => Ok(wgpu::PowerPreference::None),
        Backend::Gpu(AdapterPreference::Auto) => Ok(wgpu::PowerPreference::None),
        Backend::Gpu(AdapterPreference::HighPerformance) => {
            Ok(wgpu::PowerPreference::HighPerformance)
        }
        Backend::Gpu(AdapterPreference::LowPower) => Ok(wgpu::PowerPreference::LowPower),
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
        Some((name, need, have)) => Err(WgMeshError::BackendUnsupported(format!(
            "adapter limit {name} is {have}, required {need}"
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests;
