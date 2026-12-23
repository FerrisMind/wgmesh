//! Headless wgpu test harness for WgMesh.

use wgmesh_core::{Result, WgMeshError};

/// Initialized GPU device for tests and diagnostics.
pub struct TestGpu {
    /// Information about the selected adapter.
    pub adapter_info: wgpu::AdapterInfo,
    /// Logical GPU device.
    pub device: wgpu::Device,
    /// Queue associated with the device.
    pub queue: wgpu::Queue,
}

impl TestGpu {
    /// Create a headless compute-capable device for the requested backends.
    pub fn new(backends: wgpu::Backends) -> Result<Self> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = backends;
        let instance = wgpu::Instance::new(desc);

        let adapter = pollster::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            },
        ))
        .map_err(|err| WgMeshError::NoAdapter(err.to_string()))?;

        if !adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        {
            return Err(WgMeshError::BackendUnsupported(
                "adapter does not support compute shaders".to_owned(),
            ));
        }

        let adapter_info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("wgmesh-gpu-testkit"),
            ..Default::default()
        }))
        .map_err(|err| WgMeshError::DeviceLost(err.to_string()))?;

        Ok(Self {
            adapter_info,
            device,
            queue,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn testkit_initializes_or_reports_explicit_skip() {
        match TestGpu::new(wgpu::Backends::PRIMARY) {
            Ok(gpu) => assert!(!gpu.adapter_info.name.is_empty()),
            Err(err) if std::env::var_os("WGMESH_REQUIRE_GPU").is_some() => {
                panic!("GPU required but initialization failed: {err}");
            }
            Err(WgMeshError::NoAdapter(reason)) => {
                eprintln!("skipping GPU testkit smoke: no adapter ({reason})");
            }
            Err(other) => panic!("unexpected GPU testkit error: {other}"),
        }
    }
}
