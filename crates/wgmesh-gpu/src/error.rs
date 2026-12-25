use std::hash::{Hash, Hasher};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use rustc_hash::FxHashMap;

use wgmesh_core::{ErrorDetail, Result, WgMeshError};

use crate::buffer_pool::validate_mapped_range;

/// Bound for blocking GPU waits performed by the runtime (device polls and readbacks).
pub(crate) const GPU_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

/// Records the first wgpu error that escapes error scopes on a device.
///
/// wgpu's default uncaptured-error handler panics. Installing this sink through
/// [`install_uncaptured_error_handler`] keeps the device alive long enough for a later checked
/// operation (or explicit drain) to return the error as a [`WgMeshError`] while logging any
/// additional uncaptured errors.
#[derive(Debug, Default)]
pub(crate) struct UncapturedErrorSink {
    first: Mutex<Option<wgpu::Error>>,
}

impl UncapturedErrorSink {
    fn record(&self, err: wgpu::Error) {
        let mut first = self
            .first
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if first.is_none() {
            tracing::error!(error = %err, "wgpu uncaptured device error");
            *first = Some(err);
        } else {
            tracing::error!(
                error = %err,
                "additional wgpu uncaptured device error (first error retained)"
            );
        }
    }

    fn take(&self) -> Option<wgpu::Error> {
        self.first
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }
}

type SinkRegistry = Mutex<FxHashMap<u64, Weak<UncapturedErrorSink>>>;

fn sink_registry() -> &'static SinkRegistry {
    static REGISTRY: OnceLock<SinkRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(FxHashMap::default()))
}

fn device_key(device: &wgpu::Device) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    device.hash(&mut hasher);
    hasher.finish()
}

/// Install a device-level uncaptured-error handler that records the first error without
/// panicking.
///
/// Returns the shared sink owned by the caller (the device handler holds another reference).
/// Call this immediately after every wgpu device creation.
pub(crate) fn install_uncaptured_error_handler(device: &wgpu::Device) -> Arc<UncapturedErrorSink> {
    let sink = Arc::new(UncapturedErrorSink::default());
    let handler_sink = Arc::clone(&sink);
    device.on_uncaptured_error(Arc::new(move |err: wgpu::Error| {
        handler_sink.record(err);
    }));
    let key = device_key(device);
    let mut registry = sink_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    registry.retain(|_, entry| entry.strong_count() > 0);
    registry.insert(key, Arc::downgrade(&sink));
    sink
}

fn take_recorded_error(device: &wgpu::Device) -> Option<wgpu::Error> {
    let key = device_key(device);
    let sink = {
        let mut registry = sink_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sink = registry.get(&key).and_then(Weak::upgrade);
        if sink.is_none() {
            registry.remove(&key);
        }
        sink
    };
    sink.and_then(|sink| sink.take())
}

/// Drain a previously recorded uncaptured device error, if any.
///
/// # Errors
/// Returns the mapped recorded error (`LimitExceeded` for out-of-memory, `InternalError` for
/// validation or internal errors), preserving the wgpu error as its source.
pub(crate) fn take_recorded_gpu_error(device: &wgpu::Device) -> Result<()> {
    match take_recorded_error(device) {
        Some(err) => Err(map_gpu_error(err, Some("uncaptured GPU operation"))),
        None => Ok(()),
    }
}

fn map_gpu_error(err: wgpu::Error, context: Option<&str>) -> WgMeshError {
    let out_of_memory = matches!(&err, wgpu::Error::OutOfMemory { .. });
    let base = match &err {
        wgpu::Error::OutOfMemory { .. } => "wgpu out-of-memory",
        wgpu::Error::Validation { .. } => "wgpu validation error",
        wgpu::Error::Internal { .. } => "wgpu internal error",
    };
    let message = match context {
        Some(context) => format!("{context}: {base}: {err}"),
        None => format!("{base}: {err}"),
    };
    if out_of_memory {
        WgMeshError::LimitExceeded(ErrorDetail::with_source(message, err))
    } else {
        WgMeshError::InternalError(ErrorDetail::with_source(message, err))
    }
}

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
    let context = match &err {
        wgpu::PollError::Timeout => "GPU device poll timed out",
        wgpu::PollError::WrongSubmissionIndex(..) => {
            "GPU device poll used an unknown submission index"
        }
        wgpu::PollError::CantWait => "GPU device cannot wait synchronously during poll",
    };
    WgMeshError::external(context, err)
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
/// mapped error's source. Any previously recorded uncaptured device error is drained and returned
/// before `f` runs, and the sink is checked again after the scopes are popped so no error is lost.
///
/// # Errors
/// Returns `LimitExceeded` for out-of-memory errors and `InternalError` for validation or internal
/// errors.
pub(crate) fn capture_gpu_errors<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> Result<T> {
    capture_gpu_errors_with_context(device, None, f)
}

/// Run `f` inside wgpu error scopes, prefixing mapped errors with `context`.
///
/// # Errors
/// Same as [`capture_gpu_errors`], with `context` included in the diagnostic message.
pub(crate) fn capture_gpu_errors_labeled<T>(
    device: &wgpu::Device,
    context: &str,
    f: impl FnOnce() -> T,
) -> Result<T> {
    capture_gpu_errors_with_context(device, Some(context), f)
}

fn capture_gpu_errors_with_context<T>(
    device: &wgpu::Device,
    context: Option<&str>,
    f: impl FnOnce() -> T,
) -> Result<T> {
    take_recorded_gpu_error(device)?;
    let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let value = f();
    let internal = pollster::block_on(internal_scope.pop());
    let validation = pollster::block_on(validation_scope.pop());
    let oom = pollster::block_on(oom_scope.pop());
    if let Some(err) = oom {
        return Err(map_gpu_error(err, context));
    }
    if let Some(err) = validation {
        return Err(map_gpu_error(err, context));
    }
    if let Some(err) = internal {
        return Err(map_gpu_error(err, context));
    }
    take_recorded_gpu_error(device)?;
    Ok(value)
}

/// Finish and submit `encoder`, capturing wgpu errors and rejecting a missing submission index.
///
/// # Errors
/// Returns the mapped error from [`capture_gpu_errors`], or `DeviceLost` when wgpu reports the
/// submission did not start (`Queue::submit` returned `None`), which on native backends indicates
/// a failed submission or unavailable device.
pub(crate) fn submit_encoder(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: wgpu::CommandEncoder,
) -> Result<wgpu::SubmissionIndex> {
    submit_encoder_labeled(device, queue, encoder, "GPU submission")
}

/// Like [`submit_encoder`] with an operation context prefix for diagnostics.
///
/// # Errors
/// Same as [`submit_encoder`], with `context` included in mapped errors.
pub(crate) fn submit_encoder_labeled(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: wgpu::CommandEncoder,
    context: &str,
) -> Result<wgpu::SubmissionIndex> {
    let submission =
        capture_gpu_errors_labeled(device, context, || queue.submit([encoder.finish()]))?;
    submission.ok_or_else(|| {
        WgMeshError::DeviceLost(ErrorDetail::new(format!(
            "{context}: wgpu queue submission did not start (no submission index returned; device lost or backend error)"
        )))
    })
}

/// Wait for submitted GPU work with a bounded timeout, capturing wgpu errors.
///
/// When `submission_index` is available from the submit being waited on, pass `Some(index)` so
/// the poll targets that submission; otherwise `None` waits for the most recent submission.
/// Poll failures map to [`WgMeshError::External`] (distinct from buffer map failures) with the
/// original [`wgpu::PollError`] preserved as the source.
///
/// # Errors
/// Returns `LimitExceeded`/`InternalError` for captured wgpu errors, or `External` when the device
/// poll times out or fails.
pub(crate) fn poll_device_bounded(
    device: &wgpu::Device,
    submission_index: Option<wgpu::SubmissionIndex>,
) -> Result<()> {
    let status = capture_gpu_errors_labeled(device, "device poll", || {
        device.poll(wgpu::PollType::Wait {
            submission_index,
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
/// When `submission_index` is available from the submit being waited on, pass `Some(index)` so
/// the poll targets that submission; otherwise `None` waits for the most recent submission.
///
/// # Errors
/// - `InvalidInput` when the mapped request violates wgpu alignment/bounds or does not fit the
///   buffer.
/// - `LimitExceeded`/`InternalError` from captured wgpu errors.
/// - `External` when the device poll times out or fails.
/// - `BufferMapFailed` when the map callback or timeout fails.
/// - `InternalError` when the mapped range cannot be read.
pub(crate) fn with_mapped_read_after<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    len: u64,
    submission_index: Option<wgpu::SubmissionIndex>,
    decode: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    validate_mapped_range(0, len, buffer.size())?;
    // Armed before `map_async` so timeout/error paths cancel any pending map.
    let _unmap_guard = UnmapOnDrop { buffer };
    let (tx, rx) = mpsc::sync_channel::<std::result::Result<(), wgpu::BufferAsyncError>>(1);
    capture_gpu_errors_labeled(device, "buffer map", || {
        buffer
            .slice(0..len)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
    })?;
    let started = Instant::now();
    poll_device_bounded(device, submission_index)?;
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
