use wgmesh_core::{Result, WgMeshError};

pub(crate) fn map_request_adapter_error(err: wgpu::RequestAdapterError) -> WgMeshError {
    WgMeshError::NoAdapter(err.to_string())
}

pub(crate) fn map_request_device_error(err: wgpu::RequestDeviceError) -> WgMeshError {
    WgMeshError::DeviceLost(err.to_string())
}

/// Run `f` inside wgpu validation + out-of-memory error scopes and map errors to `WgMeshError`.
///
/// # Errors
/// Returns `LimitExceeded` for out-of-memory errors and `InternalError` for validation errors.
#[allow(dead_code)] // used by buffer pool, pipeline cache and primitives in later tasks
pub(crate) fn capture_gpu_errors<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> Result<T> {
    let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = f();
    let validation = pollster::block_on(validation_scope.pop());
    let oom = pollster::block_on(oom_scope.pop());
    if let Some(err) = oom {
        return Err(WgMeshError::LimitExceeded(format!(
            "wgpu out-of-memory: {err}"
        )));
    }
    if let Some(err) = validation {
        return Err(WgMeshError::InternalError(format!(
            "wgpu validation error: {err}"
        )));
    }
    Ok(value)
}
