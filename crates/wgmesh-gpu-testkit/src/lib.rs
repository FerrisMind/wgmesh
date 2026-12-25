//! Headless wgpu test harness for WgMesh.
//!
//! This crate is an internal implementation detail. Use the `wgmesh` facade
//! for the supported public API.

#![forbid(unsafe_code)]

use wgmesh_core::{ErrorDetail, Result, WgMeshError};

/// Environment variable selecting the test backend mask.
pub const TEST_BACKEND_ENV: &str = "WGMESH_TEST_BACKEND";
/// Environment variable selecting an adapter-name substring.
pub const TEST_ADAPTER_ENV: &str = "WGMESH_TEST_ADAPTER";

/// Parsed GPU test selector from the test matrix environment.
///
/// `backends` defaults to [`wgpu::Backends::PRIMARY`] when
/// [`TEST_BACKEND_ENV`] is unset or blank. `adapter_filter` is the trimmed
/// [`TEST_ADAPTER_ENV`] value; unset or blank means no filter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestSelection {
    /// wgpu backend mask used to create the instance and enumerate adapters.
    pub backends: wgpu::Backends,
    /// Optional case-insensitive adapter-name substring filter.
    pub adapter_filter: Option<String>,
}

impl TestSelection {
    /// Creates a selector from an explicit backend mask and optional name filter.
    pub fn new(backends: wgpu::Backends, adapter_filter: Option<&str>) -> Self {
        let adapter_filter = adapter_filter
            .map(str::trim)
            .filter(|filter| !filter.is_empty())
            .map(str::to_owned);
        Self {
            backends,
            adapter_filter,
        }
    }

    /// Parses selector values, defaulting an absent backend spec to `primary`.
    ///
    /// # Errors
    /// Returns `InvalidInput` for an unknown backend name.
    pub fn from_parts(backend_spec: Option<&str>, adapter_filter: Option<&str>) -> Result<Self> {
        let backends = match backend_spec {
            Some(spec) => parse_test_backends(spec)?,
            None => wgpu::Backends::PRIMARY,
        };
        Ok(Self::new(backends, adapter_filter))
    }

    /// Reads the selector from [`TEST_BACKEND_ENV`] and [`TEST_ADAPTER_ENV`].
    ///
    /// # Errors
    /// Returns `InvalidInput` when either variable is not valid UTF-8 or
    /// `WGMESH_TEST_BACKEND` contains an unknown backend name.
    pub fn from_env() -> Result<Self> {
        let backend_spec = read_env(TEST_BACKEND_ENV)?;
        let adapter_filter = read_env(TEST_ADAPTER_ENV)?;
        Self::from_parts(backend_spec.as_deref(), adapter_filter.as_deref())
    }
}

/// Parses `WGMESH_TEST_BACKEND` syntax: `vulkan`, `dx12`, `metal`, `primary`,
/// `none`, or a comma-separated list of the backend names (case-insensitive).
///
/// A blank spec defaults to [`wgpu::Backends::PRIMARY`]. `none` disables
/// adapter selection (empty backend mask) and cannot be combined with backend
/// names.
///
/// # Errors
/// Returns `InvalidInput` for any unknown backend token or when `none` is
/// combined with backend names.
pub fn parse_test_backends(spec: &str) -> Result<wgpu::Backends> {
    let mut backends = wgpu::Backends::empty();
    let mut parsed_any = false;
    let mut parsed_none = false;
    for raw in spec.split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        if token.eq_ignore_ascii_case("none") {
            if parsed_any {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "{TEST_BACKEND_ENV}=none cannot be combined with backend names"
                ))));
            }
            parsed_none = true;
            continue;
        }
        if parsed_none {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "{TEST_BACKEND_ENV}=none cannot be combined with backend names"
            ))));
        }
        let backend = match token.to_ascii_lowercase().as_str() {
            "vulkan" => wgpu::Backends::VULKAN,
            "dx12" => wgpu::Backends::DX12,
            "metal" => wgpu::Backends::METAL,
            "primary" => wgpu::Backends::PRIMARY,
            _ => {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "unknown {TEST_BACKEND_ENV} backend {token:?}; expected vulkan, dx12, metal, primary or none"
                ))));
            }
        };
        backends |= backend;
        parsed_any = true;
    }
    if parsed_none {
        return Ok(wgpu::Backends::empty());
    }
    if !parsed_any {
        return Ok(wgpu::Backends::PRIMARY);
    }
    Ok(backends)
}

fn read_env(name: &str) -> Result<Option<String>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error @ std::env::VarError::NotUnicode(_)) => Err(env_error(name, error)),
    }
}

fn env_error(name: &str, error: std::env::VarError) -> WgMeshError {
    WgMeshError::InvalidInput(ErrorDetail::with_source(
        format!("{name} is not valid UTF-8"),
        error,
    ))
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
        Self::with_selection(&TestSelection::new(backends, None))
    }

    /// Create a headless compute-capable device for the current test matrix environment.
    ///
    /// # Errors
    /// Returns selector validation, adapter-selection, compute-support or
    /// device-creation errors. When an adapter filter is set, no adapter is
    /// chosen unless exactly one adapter name matches.
    pub fn from_env() -> Result<Self> {
        Self::with_selection(&TestSelection::from_env()?)
    }

    /// Create a headless compute-capable device using `selection`.
    ///
    /// Without an adapter filter the original high-performance adapter request
    /// is used. With a filter, matching adapters are enumerated and exactly one
    /// name match is required.
    ///
    /// # Errors
    /// Returns `NoAdapter` when no adapter or more than one filtered adapter
    /// matches, `BackendUnsupported` when compute shaders are unavailable, and
    /// `DeviceLost` when device creation fails.
    pub fn with_selection(selection: &TestSelection) -> Result<Self> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = selection.backends;
        let instance = wgpu::Instance::new(desc);

        let adapter = match selection.adapter_filter.as_deref() {
            None => pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            }))
            .map_err(|err| {
                WgMeshError::NoAdapter(ErrorDetail::with_source(err.to_string(), err))
            })?,
            Some(filter) => {
                let adapters = pollster::block_on(instance.enumerate_adapters(selection.backends));
                let names: Vec<String> = adapters
                    .iter()
                    .map(|adapter| adapter.get_info().name)
                    .collect();
                let index = select_adapter_index(names.iter().map(String::as_str), filter)?;
                adapters.into_iter().nth(index).ok_or_else(|| {
                    WgMeshError::NoAdapter(ErrorDetail::new(
                        "selected adapter disappeared".to_owned(),
                    ))
                })?
            }
        };

        if !adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        {
            return Err(WgMeshError::BackendUnsupported(ErrorDetail::new(
                "adapter does not support compute shaders".to_owned(),
            )));
        }

        let adapter_info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("wgmesh-gpu-testkit"),
            ..Default::default()
        }))
        .map_err(|err| WgMeshError::DeviceLost(ErrorDetail::with_source(err.to_string(), err)))?;

        Ok(Self {
            adapter_info,
            device,
            queue,
        })
    }
}

#[cfg(test)]
mod tests;
