use std::sync::mpsc;
use std::time::{Duration, Instant};

use wgmesh_core::{ErrorDetail, Result, WgMeshError};

/// Bound for blocking GPU waits performed by the runtime (device polls and readbacks).
pub(crate) const GPU_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

pub(crate) fn map_request_adapter_error(err: wgpu::RequestAdapterError) -> WgMeshError {
    WgMeshError::NoAdapter(ErrorDetail::with_source(err.to_string(), err))
}

pub(crate) fn map_request_device_error(err: wgpu::RequestDeviceError) -> WgMeshError {
    map_device_error(err)
}

fn map_device_error(err: impl std::error::Error + Send + Sync + 'static) -> WgMeshError {
    WgMeshError::DeviceLost(ErrorDetail::with_source(err.to_string(), err))
}

pub(crate) fn map_poll_error(err: wgpu::PollError) -> WgMeshError {
    WgMeshError::BufferMapFailed(ErrorDetail::with_source(
        format!("device poll failed: {err}"),
        err,
    ))
}

pub(crate) fn map_buffer_async_error(err: wgpu::BufferAsyncError) -> WgMeshError {
    WgMeshError::BufferMapFailed(ErrorDetail::with_source(
        format!("buffer map failed: {err}"),
        err,
    ))
}

pub(crate) fn map_map_callback_wait_error(err: mpsc::RecvTimeoutError) -> WgMeshError {
    WgMeshError::BufferMapFailed(ErrorDetail::with_source(
        format!("map callback wait failed: {err}"),
        err,
    ))
}

pub(crate) fn map_map_range_error(err: wgpu::MapRangeError) -> WgMeshError {
    WgMeshError::InternalError(ErrorDetail::with_source(
        format!("mapped range failed: {err}"),
        err,
    ))
}

/// Run `f` inside wgpu out-of-memory, validation and internal error scopes and map errors to
/// `WgMeshError`.
///
/// Scopes are pushed in reverse filter order and popped in stack order so mismatched thread-local
/// scope state cannot leak into later operations. The captured wgpu error is preserved as the
/// mapped error's source.
///
/// # Errors
/// Returns `LimitExceeded` for out-of-memory errors and `InternalError` for validation or internal
/// errors.
pub(crate) fn capture_gpu_errors<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> Result<T> {
    let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let value = f();
    let internal = pollster::block_on(internal_scope.pop());
    let validation = pollster::block_on(validation_scope.pop());
    let oom = pollster::block_on(oom_scope.pop());
    if let Some(err) = oom {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::with_source(
            format!("wgpu out-of-memory: {err}"),
            err,
        )));
    }
    if let Some(err) = validation {
        return Err(WgMeshError::InternalError(ErrorDetail::with_source(
            format!("wgpu validation error: {err}"),
            err,
        )));
    }
    if let Some(err) = internal {
        return Err(WgMeshError::InternalError(ErrorDetail::with_source(
            format!("wgpu internal error: {err}"),
            err,
        )));
    }
    Ok(value)
}

/// Finish and submit `encoder`, capturing wgpu validation/internal errors as a `WgMeshError`.
///
/// # Errors
/// Returns the mapped error from [`capture_gpu_errors`].
pub(crate) fn submit_encoder(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: wgpu::CommandEncoder,
) -> Result<()> {
    capture_gpu_errors(device, || {
        let _ = queue.submit([encoder.finish()]);
    })
}

/// Wait for submitted GPU work with a bounded timeout, capturing wgpu errors.
///
/// The poll error is preserved as the source of the returned [`WgMeshError::BufferMapFailed`].
///
/// # Errors
/// Returns `LimitExceeded`/`InternalError` for captured wgpu errors, or `BufferMapFailed` when the
/// device poll times out or fails.
pub(crate) fn poll_device_bounded(device: &wgpu::Device) -> Result<()> {
    let status = capture_gpu_errors(device, || {
        device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(GPU_WAIT_TIMEOUT),
        })
    })?;
    status.map(|_| ()).map_err(map_poll_error)
}

/// Cancels any pending or active mapping when dropped.
struct UnmapOnDrop<'a> {
    buffer: &'a wgpu::Buffer,
}

impl Drop for UnmapOnDrop<'_> {
    fn drop(&mut self) {
        // wgpu's `unmap` is a no-op when idle and resolves pending maps with `MapAborted`, so this
        // is safe on every success and error path.
        self.buffer.unmap();
    }
}

/// Map `buffer[..len]` for reading, run `decode` on the mapped bytes, then unmap.
///
/// The returned guard unmaps even when mapping, polling, waiting or decoding fails, so a staging
/// buffer can never be left mapped or with a pending map after this function returns. Mapping,
/// poll, callback and range errors are preserved as the returned error's source.
///
/// # Errors
/// - `LimitExceeded`/`InternalError` from captured wgpu errors.
/// - `BufferMapFailed` when the device poll, map callback or timeout fails.
/// - `InternalError` when the mapped range cannot be read.
pub(crate) fn with_mapped_read<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    len: u64,
    decode: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    // Armed before `map_async` so timeout/error paths cancel any pending map.
    let _unmap_guard = UnmapOnDrop { buffer };
    let (tx, rx) = mpsc::sync_channel::<std::result::Result<(), wgpu::BufferAsyncError>>(1);
    capture_gpu_errors(device, || {
        buffer
            .slice(0..len)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
    })?;
    let started = Instant::now();
    poll_device_bounded(device)?;
    let remaining = GPU_WAIT_TIMEOUT.saturating_sub(started.elapsed());
    let wait = remaining.max(Duration::from_millis(1));
    match rx.recv_timeout(wait) {
        Ok(Ok(())) => {}
        Ok(Err(err)) => return Err(map_buffer_async_error(err)),
        Err(err) => return Err(map_map_callback_wait_error(err)),
    }
    let view = buffer
        .slice(0..len)
        .get_mapped_range()
        .map_err(map_map_range_error)?;
    decode(&view)
}

#[cfg(test)]
mod tests;
