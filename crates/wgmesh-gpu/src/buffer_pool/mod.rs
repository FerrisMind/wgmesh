//! Reusable GPU buffer pool with upload/readback helpers.

use std::sync::mpsc;
use std::time::Duration;

use bytemuck::Pod;
use rustc_hash::FxHashMap;
use wgmesh_core::{Result, WgMeshError};

use crate::context::GpuContext;

/// Minimum alignment/size unit for pooled buffers (wgpu `COPY_BUFFER_ALIGNMENT`).
const ALIGNMENT: u64 = 4;

/// Kind of buffer managed by [`BufferPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferKind {
    /// `STORAGE | COPY_SRC | COPY_DST` buffer.
    Storage,
    /// `UNIFORM | COPY_DST | COPY_SRC` buffer for shader parameter blocks.
    Uniform,
    /// `MAP_READ | COPY_DST` staging buffer used only by `readback`.
    StagingRead,
}

impl BufferKind {
    /// wgpu usages for this buffer kind.
    pub const fn usages(self) -> wgpu::BufferUsages {
        match self {
            Self::Storage => wgpu::BufferUsages::STORAGE
                .union(wgpu::BufferUsages::COPY_SRC)
                .union(wgpu::BufferUsages::COPY_DST),
            Self::Uniform => wgpu::BufferUsages::UNIFORM
                .union(wgpu::BufferUsages::COPY_DST)
                .union(wgpu::BufferUsages::COPY_SRC),
            Self::StagingRead => wgpu::BufferUsages::MAP_READ.union(wgpu::BufferUsages::COPY_DST),
        }
    }
}

/// Round `size` up to the buffer alignment unit, with a minimum of one alignment unit.
///
/// # Errors
/// Returns `LimitExceeded` when rounding would overflow `u64`.
fn aligned_size(size: u64) -> Result<u64> {
    if size == 0 {
        return Ok(ALIGNMENT);
    }
    size.checked_next_multiple_of(ALIGNMENT).ok_or_else(|| {
        WgMeshError::LimitExceeded(format!("buffer size {size} overflows alignment rounding"))
    })
}

/// Validate an aligned buffer size against the device limits for `kind`.
fn check_size(kind: BufferKind, aligned: u64, limits: &wgpu::Limits) -> Result<()> {
    if aligned > limits.max_buffer_size {
        return Err(WgMeshError::LimitExceeded(format!(
            "buffer size {aligned} exceeds max_buffer_size {}",
            limits.max_buffer_size
        )));
    }
    match kind {
        BufferKind::Storage if aligned > limits.max_storage_buffer_binding_size => {
            Err(WgMeshError::LimitExceeded(format!(
                "buffer size {aligned} exceeds max_storage_buffer_binding_size {}",
                limits.max_storage_buffer_binding_size
            )))
        }
        BufferKind::Uniform if aligned > limits.max_uniform_buffer_binding_size => {
            Err(WgMeshError::LimitExceeded(format!(
                "buffer size {aligned} exceeds max_uniform_buffer_binding_size {}",
                limits.max_uniform_buffer_binding_size
            )))
        }
        _ => Ok(()),
    }
}

/// Reusable pool of GPU buffers keyed by kind and aligned size.
#[derive(Debug)]
pub struct BufferPool {
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: wgpu::Limits,
    free: FxHashMap<(BufferKind, u64), Vec<wgpu::Buffer>>,
    free_count: usize,
}

impl BufferPool {
    /// Create a pool bound to `ctx`'s device, queue and limits.
    ///
    /// # Errors
    /// Returns `BackendUnsupported` when `ctx` is a CPU context.
    pub fn from_context(ctx: &GpuContext) -> Result<Self> {
        Ok(Self {
            device: ctx.device()?.clone(),
            queue: ctx.queue()?.clone(),
            limits: ctx.limits()?.clone(),
            free: FxHashMap::default(),
            free_count: 0,
        })
    }

    /// Acquire a buffer of at least `size` bytes (rounded to 4, minimum 4), reusing a free one.
    ///
    /// # Errors
    /// - `LimitExceeded` if the aligned size exceeds `max_buffer_size`, or for `Storage` exceeds
    ///   `max_storage_buffer_binding_size`, or for `Uniform` exceeds `max_uniform_buffer_binding_size`.
    pub fn acquire(&mut self, kind: BufferKind, size: u64) -> Result<wgpu::Buffer> {
        let aligned = aligned_size(size)?;
        check_size(kind, aligned, &self.limits)?;
        let key = (kind, aligned);
        if let Some(buffer) = self.free.get_mut(&key).and_then(Vec::pop) {
            self.free_count -= 1;
            return Ok(buffer);
        }
        Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wgmesh-pool"),
            size: aligned,
            usage: kind.usages(),
            mapped_at_creation: false,
        }))
    }

    /// Return `buffer` to the free list for its kind. Must only be called after GPU work using it completed.
    pub fn release(&mut self, kind: BufferKind, buffer: wgpu::Buffer) {
        let key = (kind, buffer.size());
        self.free.entry(key).or_default().push(buffer);
        self.free_count += 1;
    }

    /// Upload `data` into a `Storage` buffer via `queue::write_buffer` (no host sync).
    ///
    /// # Errors
    /// `InvalidInput` if `T` is zero-sized or `data` byte length is not a multiple of 4;
    /// `LimitExceeded` per [`BufferPool::acquire`].
    pub fn upload<T: Pod>(&mut self, data: &[T]) -> Result<wgpu::Buffer> {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            return Err(WgMeshError::InvalidInput(
                "cannot upload a zero-sized type".to_owned(),
            ));
        }
        if elem_size.checked_mul(data.len()).is_none() {
            return Err(WgMeshError::InvalidInput(
                "upload byte length overflows usize".to_owned(),
            ));
        }
        let bytes = bytemuck::cast_slice(data);
        if !bytes.len().is_multiple_of(ALIGNMENT as usize) {
            return Err(WgMeshError::InvalidInput(format!(
                "upload byte length {} is not a multiple of {ALIGNMENT}",
                bytes.len()
            )));
        }
        self.upload_bytes(BufferKind::Storage, bytes)
    }

    /// Upload a uniform parameter block into a `Uniform` buffer.
    ///
    /// # Errors
    /// Same as [`BufferPool::upload`].
    pub fn upload_uniform<T: Pod>(&mut self, params: &T) -> Result<wgpu::Buffer> {
        if std::mem::size_of::<T>() == 0 {
            return Err(WgMeshError::InvalidInput(
                "cannot upload a zero-sized type".to_owned(),
            ));
        }
        self.upload_bytes(BufferKind::Uniform, bytemuck::bytes_of(params))
    }

    /// Upload raw bytes into a buffer of `kind` (empty slice yields a 4-byte zero-sized logical buffer).
    ///
    /// # Errors
    /// `InvalidInput` if `bytes.len() % 4 != 0`; `LimitExceeded` per [`BufferPool::acquire`].
    pub fn upload_bytes(&mut self, kind: BufferKind, bytes: &[u8]) -> Result<wgpu::Buffer> {
        if !bytes.len().is_multiple_of(ALIGNMENT as usize) {
            return Err(WgMeshError::InvalidInput(format!(
                "upload byte length {} is not a multiple of {ALIGNMENT}",
                bytes.len()
            )));
        }
        let buffer = self.acquire(kind, bytes.len() as u64)?;
        if !bytes.is_empty() {
            self.queue.write_buffer(&buffer, 0, bytes);
        }
        Ok(buffer)
    }

    /// Copy the first `len` elements of `buffer` back to the host (staging + `map_async` + `poll(Wait)`).
    ///
    /// # Errors
    /// - `InvalidInput` if `T` is zero-sized, `align_of::<T>() > 4`, `len * size_of::<T>()`
    ///   overflows `usize`, or the resulting byte length is not a multiple of 4 or exceeds
    ///   `buffer.size()`.
    /// - `BufferMapFailed` if the map callback, channel wait or device poll fails.
    /// - `InternalError` if mapped bytes cannot be reinterpreted as `T`.
    pub fn readback<T: Pod>(&mut self, buffer: &wgpu::Buffer, len: usize) -> Result<Vec<T>> {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            return Err(WgMeshError::InvalidInput(
                "cannot read back a zero-sized type".to_owned(),
            ));
        }
        if std::mem::align_of::<T>() > ALIGNMENT as usize {
            return Err(WgMeshError::InvalidInput(format!(
                "type alignment {} exceeds buffer alignment {ALIGNMENT}",
                std::mem::align_of::<T>()
            )));
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let byte_len = len.checked_mul(elem_size).ok_or_else(|| {
            WgMeshError::InvalidInput("readback byte length overflows usize".to_owned())
        })?;
        let bytes = self.readback_bytes(buffer, byte_len)?;
        bytemuck::try_cast_slice(&bytes)
            .map(<[T]>::to_vec)
            .map_err(|err| {
                WgMeshError::InternalError(format!(
                    "readback bytes cannot be reinterpreted as target type: {err}"
                ))
            })
    }

    /// Byte-wise variant of [`BufferPool::readback`]; `len == 0` returns an empty `Vec`.
    ///
    /// # Errors
    /// - `InvalidInput` if `len` exceeds `buffer.size()` or is not a multiple of 4.
    /// - `LimitExceeded` per [`BufferPool::acquire`].
    /// - `BufferMapFailed` if the map callback, channel wait or device poll fails.
    /// - `InternalError` if the mapped range cannot be read.
    pub fn readback_bytes(&mut self, buffer: &wgpu::Buffer, len: usize) -> Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let len_u64 = u64::try_from(len).map_err(|_| {
            WgMeshError::InvalidInput(format!("readback length {len} does not fit in u64"))
        })?;
        if len_u64 > buffer.size() {
            return Err(WgMeshError::InvalidInput(format!(
                "readback length {len} exceeds buffer size {}",
                buffer.size()
            )));
        }
        if !len_u64.is_multiple_of(ALIGNMENT) {
            return Err(WgMeshError::InvalidInput(format!(
                "readback length {len} is not a multiple of {ALIGNMENT}"
            )));
        }
        let staging = self.acquire(BufferKind::StagingRead, len_u64)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-pool-readback"),
            });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, len_u64);
        let _ = self.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::sync_channel::<std::result::Result<(), wgpu::BufferAsyncError>>(1);
        staging
            .slice(0..len_u64)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|err| WgMeshError::BufferMapFailed(format!("device poll failed: {err}")))?;
        match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return Err(WgMeshError::BufferMapFailed(err.to_string())),
            Err(err) => {
                return Err(WgMeshError::BufferMapFailed(format!(
                    "map callback wait failed: {err}"
                )));
            }
        }
        let view = staging
            .slice(0..len_u64)
            .get_mapped_range()
            .map_err(|err| WgMeshError::InternalError(format!("mapped range failed: {err}")))?;
        let bytes = view[..len].to_vec();
        drop(view);
        staging.unmap();
        self.release(BufferKind::StagingRead, staging);
        Ok(bytes)
    }

    /// Number of buffers currently parked in the free list (diagnostics/tests).
    pub fn free_buffer_count(&self) -> usize {
        self.free_count
    }

    /// Drop all parked buffers.
    pub fn clear(&mut self) {
        self.free.clear();
        self.free_count = 0;
    }
}

#[cfg(test)]
mod tests;
