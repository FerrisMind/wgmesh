//! Reusable GPU buffer pool with upload/readback helpers.

use std::collections::BTreeMap;
use wgmesh_core::ErrorDetail;

use bytemuck::Pod;
use wgmesh_core::{Result, WgMeshError};

use crate::context::GpuContext;
use crate::error::{
    capture_gpu_errors, poll_device_bounded, submit_encoder_labeled, with_mapped_read_after,
};

/// Minimum alignment/size unit for pooled buffers (wgpu `COPY_BUFFER_ALIGNMENT`).
///
/// Copy offsets and lengths must be multiples of this value; buffer mapping has a separate
/// [`MAP_ALIGNMENT`] start-offset requirement.
const ALIGNMENT: u64 = wgpu::COPY_BUFFER_ALIGNMENT;
/// Required alignment for the start offset of a mapped buffer range (wgpu `MAP_ALIGNMENT`).
const MAP_ALIGNMENT: u64 = wgpu::MAP_ALIGNMENT;

/// Validate a wgpu mapped-range request against mapping and copy alignment rules.
///
/// Mapping requires the start offset to be [`MAP_ALIGNMENT`]-aligned, the mapped length to be a
/// multiple of [`ALIGNMENT`], and the range to lie within the buffer.
pub(crate) fn validate_mapped_range(offset: u64, len: u64, buffer_size: u64) -> Result<()> {
    if !offset.is_multiple_of(MAP_ALIGNMENT) {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "mapped range offset {offset} is not aligned to {MAP_ALIGNMENT}"
        ))));
    }
    if !len.is_multiple_of(ALIGNMENT) {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "mapped range length {len} is not a multiple of {ALIGNMENT}"
        ))));
    }
    let end = offset.checked_add(len).ok_or_else(|| {
        WgMeshError::InvalidInput(ErrorDetail::new("mapped range overflows u64".to_owned()))
    })?;
    if end > buffer_size {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "mapped range {offset}..{end} exceeds buffer size {buffer_size}"
        ))));
    }
    Ok(())
}

/// Maximum number of buffers kept in the free list (diagnostics/eviction bound).
const MAX_FREE_BUFFERS: usize = 256;
/// Upper bound on cached device bytes retained by the free list.
const MAX_FREE_BYTES: u64 = 256 * 1024 * 1024;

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

    const fn slot(self) -> usize {
        match self {
            Self::Storage => 0,
            Self::Uniform => 1,
            Self::StagingRead => 2,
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
        WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "buffer size {size} overflows alignment rounding"
        )))
    })
}

/// Validate an aligned buffer size against the device limits for `kind`.
fn check_size(kind: BufferKind, aligned: u64, limits: &wgpu::Limits) -> Result<()> {
    if aligned > limits.max_buffer_size {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "buffer size {aligned} exceeds max_buffer_size {}",
            limits.max_buffer_size
        ))));
    }
    match kind {
        BufferKind::Storage if aligned > limits.max_storage_buffer_binding_size => {
            Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                "buffer size {aligned} exceeds max_storage_buffer_binding_size {}",
                limits.max_storage_buffer_binding_size
            ))))
        }
        BufferKind::Uniform if aligned > limits.max_uniform_buffer_binding_size => {
            Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                "buffer size {aligned} exceeds max_uniform_buffer_binding_size {}",
                limits.max_uniform_buffer_binding_size
            ))))
        }
        _ => Ok(()),
    }
}

/// Reusable pool of GPU buffers keyed by kind and aligned size.
///
/// Free buffers are reused best-fit: a request for `size` bytes picks the smallest free buffer of
/// the same kind whose size is at least the aligned request. The returned buffer may therefore be
/// larger than requested; callers must use logical counts/slice lengths rather than assuming
/// `buffer.size()` equals the request. Cached free buffers are bounded by count and bytes so long
/// running workloads with changing sizes do not retain unbounded peak device memory. Mesh
/// operations drop the parked buffers when they end successfully, returning device memory between
/// calls.
#[derive(Debug)]
pub struct BufferPool {
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: wgpu::Limits,
    free: [BTreeMap<u64, Vec<wgpu::Buffer>>; 3],
    free_count: usize,
    free_bytes: u64,
    max_free_bytes: u64,
}

impl BufferPool {
    /// Create a pool bound to `ctx`'s device, queue and limits.
    ///
    /// # Errors
    /// Returns `BackendUnsupported` when `ctx` is a CPU context.
    pub fn from_context(ctx: &GpuContext) -> Result<Self> {
        let limits = ctx.limits()?.clone();
        let max_free_bytes = limits.max_buffer_size.min(MAX_FREE_BYTES);
        Ok(Self {
            device: ctx.device()?.clone(),
            queue: ctx.queue()?.clone(),
            limits,
            free: std::array::from_fn(|_| BTreeMap::new()),
            free_count: 0,
            free_bytes: 0,
            max_free_bytes,
        })
    }

    /// Acquire a buffer of at least `size` bytes (rounded to 4, minimum 4), reusing a free one.
    ///
    /// Reuse is best-fit by aligned size: the smallest free buffer of `kind` that is at least the
    /// aligned request is returned. The returned buffer's `size()` can therefore exceed the
    /// requested size.
    ///
    /// # Errors
    /// - `LimitExceeded` if the aligned size exceeds `max_buffer_size`, or for `Storage` exceeds
    ///   `max_storage_buffer_binding_size`, or for `Uniform` exceeds `max_uniform_buffer_binding_size`.
    /// - `InternalError`/`LimitExceeded` if wgpu rejects buffer creation.
    pub fn acquire(&mut self, kind: BufferKind, size: u64) -> Result<wgpu::Buffer> {
        let aligned = aligned_size(size)?;
        check_size(kind, aligned, &self.limits)?;
        if let Some(buffer) = self.take_reusable(kind, aligned) {
            self.free_count -= 1;
            self.free_bytes -= buffer.size();
            return Ok(buffer);
        }
        capture_gpu_errors(&self.device, || {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wgmesh-pool"),
                size: aligned,
                usage: kind.usages(),
                mapped_at_creation: false,
            })
        })
    }

    /// Acquire a buffer of exactly `size` bytes (aligned/min 4), never using a larger cached buffer.
    fn acquire_exact(&mut self, kind: BufferKind, size: u64) -> Result<wgpu::Buffer> {
        let aligned = aligned_size(size)?;
        check_size(kind, aligned, &self.limits)?;
        if let Some(buffer) = self.take_exact(kind, aligned) {
            self.free_count -= 1;
            self.free_bytes -= buffer.size();
            return Ok(buffer);
        }
        capture_gpu_errors(&self.device, || {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wgmesh-pool"),
                size: aligned,
                usage: kind.usages(),
                mapped_at_creation: false,
            })
        })
    }

    fn take_reusable(&mut self, kind: BufferKind, aligned: u64) -> Option<wgpu::Buffer> {
        let slot = &mut self.free[kind.slot()];
        let bucket_size = slot.range(aligned..).next().map(|(&size, _)| size)?;
        let buffer = slot.get_mut(&bucket_size)?.pop()?;
        if slot
            .get(&bucket_size)
            .is_some_and(|bucket| bucket.is_empty())
        {
            slot.remove(&bucket_size);
        }
        Some(buffer)
    }

    fn take_exact(&mut self, kind: BufferKind, aligned: u64) -> Option<wgpu::Buffer> {
        let slot = &mut self.free[kind.slot()];
        let buffer = slot.get_mut(&aligned)?.pop()?;
        if slot.get(&aligned).is_some_and(|bucket| bucket.is_empty()) {
            slot.remove(&aligned);
        }
        Some(buffer)
    }

    /// Return `buffer` to the free list for its kind. Must only be called after GPU work using it completed.
    ///
    /// Buffers that would exceed the pool's cached count or byte budget are dropped instead of
    /// cached, releasing device memory.
    pub fn release(&mut self, kind: BufferKind, buffer: wgpu::Buffer) {
        let size = buffer.size();
        if self.free_count >= MAX_FREE_BUFFERS
            || self.free_bytes.saturating_add(size) > self.max_free_bytes
        {
            return;
        }
        self.free[kind.slot()].entry(size).or_default().push(buffer);
        self.free_count += 1;
        self.free_bytes += size;
    }

    /// Upload `data` into a `Storage` buffer via `queue::write_buffer` (no host sync).
    ///
    /// # Errors
    /// `InvalidInput` if `T` is zero-sized or `data` byte length is not a multiple of 4;
    /// `LimitExceeded` per [`BufferPool::acquire`].
    pub fn upload<T: Pod>(&mut self, data: &[T]) -> Result<wgpu::Buffer> {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                "cannot upload a zero-sized type".to_owned(),
            )));
        }
        if elem_size.checked_mul(data.len()).is_none() {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                "upload byte length overflows usize".to_owned(),
            )));
        }
        let bytes = bytemuck::cast_slice(data);
        if !bytes.len().is_multiple_of(ALIGNMENT as usize) {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "upload byte length {} is not a multiple of {ALIGNMENT}",
                bytes.len()
            ))));
        }
        self.upload_bytes(BufferKind::Storage, bytes)
    }

    /// Upload a uniform parameter block into a `Uniform` buffer.
    ///
    /// # Errors
    /// Same as [`BufferPool::upload`].
    pub fn upload_uniform<T: Pod>(&mut self, params: &T) -> Result<wgpu::Buffer> {
        if std::mem::size_of::<T>() == 0 {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                "cannot upload a zero-sized type".to_owned(),
            )));
        }
        self.upload_bytes(BufferKind::Uniform, bytemuck::bytes_of(params))
    }

    /// Upload raw bytes into a buffer of `kind`.
    ///
    /// An empty slice yields an exact 4-byte zeroed buffer so reused storage cannot leak stale
    /// bytes to callers that observe or bind the minimal buffer. Non-empty uploads write their
    /// bytes into a buffer of at least that size.
    ///
    /// # Errors
    /// `InvalidInput` if `bytes.len() % 4 != 0`; `LimitExceeded` per [`BufferPool::acquire`];
    /// mapped wgpu errors from buffer creation/write.
    pub fn upload_bytes(&mut self, kind: BufferKind, bytes: &[u8]) -> Result<wgpu::Buffer> {
        if !bytes.len().is_multiple_of(ALIGNMENT as usize) {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "upload byte length {} is not a multiple of {ALIGNMENT}",
                bytes.len()
            ))));
        }
        let buffer = if bytes.is_empty() {
            self.acquire_exact(kind, 0)?
        } else {
            self.acquire(kind, bytes.len() as u64)?
        };
        let data: &[u8] = if bytes.is_empty() { &[0u8; 4] } else { bytes };
        let write = capture_gpu_errors(&self.device, || {
            self.queue.write_buffer(&buffer, 0, data);
        });
        if let Err(err) = write {
            // Do not cache a buffer whose upload was rejected by wgpu.
            drop(buffer);
            return Err(err);
        }
        Ok(buffer)
    }

    /// Copy the first `len` elements of `buffer` back to the host (staging + `map_async` + `poll(Wait)`).
    ///
    /// # Errors
    /// - `InvalidInput` if `T` is zero-sized, `align_of::<T>() > 4`, `len * size_of::<T>()`
    ///   overflows `usize`, or the resulting byte length is not a multiple of 4 or exceeds
    ///   `buffer.size()`.
    /// - `BufferMapFailed` if the map callback or channel wait fails.
    /// - `External` if the device poll fails or times out.
    /// - `InternalError` if a wgpu error is captured or mapped bytes cannot be reinterpreted as
    ///   `T`.
    pub fn readback<T: Pod>(&mut self, buffer: &wgpu::Buffer, len: usize) -> Result<Vec<T>> {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                "cannot read back a zero-sized type".to_owned(),
            )));
        }
        if std::mem::align_of::<T>() > ALIGNMENT as usize {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "type alignment {} exceeds buffer alignment {ALIGNMENT}",
                std::mem::align_of::<T>()
            ))));
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let byte_len = len.checked_mul(elem_size).ok_or_else(|| {
            WgMeshError::InvalidInput(ErrorDetail::new(
                "readback byte length overflows usize".to_owned(),
            ))
        })?;
        self.readback_raw(buffer, byte_len, |bytes| {
            bytemuck::try_cast_slice::<u8, T>(bytes)
                .map(<[T]>::to_vec)
                .map_err(|err| {
                    WgMeshError::InternalError(ErrorDetail::new(format!(
                        "readback bytes cannot be reinterpreted as target type: {err}"
                    )))
                })
        })
    }

    /// Copy `len` elements starting at `offset_elems` back to the host.
    ///
    /// # Errors
    /// Same validation/mapping errors as [`BufferPool::readback`], plus `InvalidInput` when the
    /// offset range exceeds `buffer.size()`.
    pub(crate) fn readback_at<T: Pod>(
        &mut self,
        buffer: &wgpu::Buffer,
        offset_elems: usize,
        len: usize,
    ) -> Result<Vec<T>> {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                "cannot read back a zero-sized type".to_owned(),
            )));
        }
        if std::mem::align_of::<T>() > ALIGNMENT as usize {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "type alignment {} exceeds buffer alignment {ALIGNMENT}",
                std::mem::align_of::<T>()
            ))));
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let byte_offset = offset_elems.checked_mul(elem_size).ok_or_else(|| {
            WgMeshError::InvalidInput(ErrorDetail::new(
                "readback offset overflows usize".to_owned(),
            ))
        })?;
        let byte_len = len.checked_mul(elem_size).ok_or_else(|| {
            WgMeshError::InvalidInput(ErrorDetail::new(
                "readback byte length overflows usize".to_owned(),
            ))
        })?;
        let offset = u64::try_from(byte_offset).map_err(|_| {
            WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "readback offset {byte_offset} does not fit in u64"
            )))
        })?;
        self.readback_raw_at(buffer, offset, byte_len, |bytes| {
            bytemuck::try_cast_slice::<u8, T>(bytes)
                .map(<[T]>::to_vec)
                .map_err(|err| {
                    WgMeshError::InternalError(ErrorDetail::new(format!(
                        "readback bytes cannot be reinterpreted as target type: {err}"
                    )))
                })
        })
    }

    /// Byte-wise variant of [`BufferPool::readback`]; `len == 0` returns an empty `Vec`.
    ///
    /// # Errors
    /// - `InvalidInput` if `len` exceeds `buffer.size()` or is not a multiple of 4.
    /// - `LimitExceeded` per [`BufferPool::acquire`] or when a device allocation fails.
    /// - `BufferMapFailed` if the map callback or channel wait fails.
    /// - `External` if the device poll fails or times out.
    /// - `InternalError` if a wgpu error is captured or the mapped range cannot be read.
    pub fn readback_bytes(&mut self, buffer: &wgpu::Buffer, len: usize) -> Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        self.readback_raw(buffer, len, |bytes| Ok(bytes.to_vec()))
    }

    /// Read two same-type outputs with one staging copy, one submit, one map and one poll.
    ///
    /// # Errors
    /// Same validation/mapping errors as [`BufferPool::readback`].
    pub(crate) fn readback_pair<T: Pod>(
        &mut self,
        first: &wgpu::Buffer,
        first_len: usize,
        second: &wgpu::Buffer,
        second_len: usize,
    ) -> Result<(Vec<T>, Vec<T>)> {
        self.readback_pair_at(first, 0, first_len, second, 0, second_len)
    }

    /// Read two same-type ranges with one staging copy, one submit, one map and one poll.
    ///
    /// # Errors
    /// Same validation/mapping errors as [`BufferPool::readback`], plus `InvalidInput` when
    /// either offset is misaligned or either range exceeds its buffer.
    pub(crate) fn readback_pair_at<T: Pod>(
        &mut self,
        first: &wgpu::Buffer,
        first_offset: u64,
        first_len: usize,
        second: &wgpu::Buffer,
        second_offset: u64,
        second_len: usize,
    ) -> Result<(Vec<T>, Vec<T>)> {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                "cannot read back a zero-sized type".to_owned(),
            )));
        }
        if std::mem::align_of::<T>() > ALIGNMENT as usize {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "type alignment {} exceeds buffer alignment {ALIGNMENT}",
                std::mem::align_of::<T>()
            ))));
        }
        let first_bytes = first_len.checked_mul(elem_size).ok_or_else(|| {
            WgMeshError::InvalidInput(ErrorDetail::new(
                "readback byte length overflows usize".to_owned(),
            ))
        })?;
        let second_bytes = second_len.checked_mul(elem_size).ok_or_else(|| {
            WgMeshError::InvalidInput(ErrorDetail::new(
                "readback byte length overflows usize".to_owned(),
            ))
        })?;
        let first_bytes_u64 = u64::try_from(first_bytes).map_err(|_| {
            WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "readback length {first_bytes} does not fit in u64"
            )))
        })?;
        let second_bytes_u64 = u64::try_from(second_bytes).map_err(|_| {
            WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "readback length {second_bytes} does not fit in u64"
            )))
        })?;
        for (len, size, buffer, bytes, offset) in [
            (first_len, elem_size, first, first_bytes_u64, first_offset),
            (
                second_len,
                elem_size,
                second,
                second_bytes_u64,
                second_offset,
            ),
        ] {
            if !bytes.is_multiple_of(ALIGNMENT) {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "readback length {} is not a multiple of {ALIGNMENT}",
                    len * size
                ))));
            }
            if !offset.is_multiple_of(ALIGNMENT) || !offset.is_multiple_of(size as u64) {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "readback offset {offset} is not aligned to {ALIGNMENT} and element size {size}"
                ))));
            }
            let end = offset.checked_add(bytes).ok_or_else(|| {
                WgMeshError::InvalidInput(ErrorDetail::new(
                    "readback range overflows u64".to_owned(),
                ))
            })?;
            if end > buffer.size() {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "readback range {offset}..{end} exceeds buffer size {}",
                    buffer.size()
                ))));
            }
        }
        if first_bytes == 0 && second_bytes == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let total_u64 = first_bytes_u64
            .checked_add(second_bytes_u64)
            .ok_or_else(|| {
                WgMeshError::LimitExceeded(ErrorDetail::new(
                    "combined readback size overflows u64".to_owned(),
                ))
            })?;
        if total_u64 > self.limits.max_buffer_size {
            // A combined staging buffer would exceed the device limit even though each output
            // fits; fall back to two independent transfers to preserve single-readback limits.
            let first_elems = usize::try_from(first_offset / elem_size as u64).map_err(|_| {
                WgMeshError::LimitExceeded(ErrorDetail::new(
                    "readback offset overflows usize".to_owned(),
                ))
            })?;
            let second_elems = usize::try_from(second_offset / elem_size as u64).map_err(|_| {
                WgMeshError::LimitExceeded(ErrorDetail::new(
                    "readback offset overflows usize".to_owned(),
                ))
            })?;
            let first = self.readback_at::<T>(first, first_elems, first_len)?;
            let second = self.readback_at::<T>(second, second_elems, second_len)?;
            return Ok((first, second));
        }
        let total = usize::try_from(total_u64).map_err(|_| {
            WgMeshError::LimitExceeded(ErrorDetail::new(
                "combined readback size overflows usize".to_owned(),
            ))
        })?;
        let staging = self.acquire(BufferKind::StagingRead, total_u64)?;
        let copy_result = (|| -> Result<wgpu::SubmissionIndex> {
            validate_mapped_range(0, total_u64, staging.size())?;
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgmesh-pool-readback-pair"),
                });
            if first_bytes_u64 > 0 {
                encoder.copy_buffer_to_buffer(first, first_offset, &staging, 0, first_bytes_u64);
            }
            if second_bytes_u64 > 0 {
                encoder.copy_buffer_to_buffer(
                    second,
                    second_offset,
                    &staging,
                    first_bytes_u64,
                    second_bytes_u64,
                );
            }
            submit_encoder_labeled(
                &self.device,
                &self.queue,
                encoder,
                "buffer pool paired readback",
            )
        })();
        let result = match copy_result {
            Ok(submission) => with_mapped_read_after(
                &self.device,
                &staging,
                total_u64,
                Some(submission),
                |bytes| {
                    let first = bytemuck::try_cast_slice::<u8, T>(&bytes[..first_bytes])
                        .map(<[T]>::to_vec)
                        .map_err(|err| {
                            WgMeshError::InternalError(ErrorDetail::new(format!(
                                "readback bytes cannot be reinterpreted as target type: {err}"
                            )))
                        })?;
                    let second = bytemuck::try_cast_slice::<u8, T>(&bytes[first_bytes..total])
                        .map(<[T]>::to_vec)
                        .map_err(|err| {
                            WgMeshError::InternalError(ErrorDetail::new(format!(
                                "readback bytes cannot be reinterpreted as target type: {err}"
                            )))
                        })?;
                    Ok((first, second))
                },
            ),
            Err(err) => Err(err),
        };
        self.release(BufferKind::StagingRead, staging);
        result
    }

    fn readback_raw<T>(
        &mut self,
        buffer: &wgpu::Buffer,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        self.readback_raw_at(buffer, 0, len, decode)
    }

    fn readback_raw_at<T>(
        &mut self,
        buffer: &wgpu::Buffer,
        offset: u64,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        let len_u64 = u64::try_from(len).map_err(|_| {
            WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "readback length {len} does not fit in u64"
            )))
        })?;
        if !offset.is_multiple_of(ALIGNMENT) {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "readback offset {offset} is not aligned to {ALIGNMENT}"
            ))));
        }
        let end = offset.checked_add(len_u64).ok_or_else(|| {
            WgMeshError::InvalidInput(ErrorDetail::new("readback range overflows u64".to_owned()))
        })?;
        if end > buffer.size() {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "readback range {offset}..{end} exceeds buffer size {}",
                buffer.size()
            ))));
        }
        if !len_u64.is_multiple_of(ALIGNMENT) {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "readback length {len} is not a multiple of {ALIGNMENT}"
            ))));
        }
        let staging = self.acquire(BufferKind::StagingRead, len_u64)?;
        let copy_result = (|| -> Result<wgpu::SubmissionIndex> {
            // The staging buffer is always mapped from offset 0; wgpu requires that start offset
            // to be MAP_ALIGNMENT-aligned and the mapped length to be COPY_BUFFER_ALIGNMENT-aligned.
            validate_mapped_range(0, len_u64, staging.size())?;
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgmesh-pool-readback"),
                });
            encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, len_u64);
            submit_encoder_labeled(&self.device, &self.queue, encoder, "buffer pool readback")
        })();
        let result = match copy_result {
            Ok(submission) => {
                with_mapped_read_after(&self.device, &staging, len_u64, Some(submission), decode)
            }
            Err(err) => Err(err),
        };
        // `with_mapped_read_after` always unmaps before returning, so the staging buffer is safe
        // to return to the pool on every path.
        self.release(BufferKind::StagingRead, staging);
        result
    }

    /// Number of buffers currently parked in the free list (diagnostics/tests).
    pub fn free_buffer_count(&self) -> usize {
        self.free_count
    }

    /// Total bytes held by buffers currently parked in the free list (diagnostics/tests).
    pub fn free_buffer_bytes(&self) -> u64 {
        self.free_bytes
    }

    /// Drop all parked buffers.
    pub fn clear(&mut self) {
        for slot in &mut self.free {
            slot.clear();
        }
        self.free_count = 0;
        self.free_bytes = 0;
    }

    /// Drops every parked buffer and flushes deferred destruction through a bounded device poll.
    ///
    /// # Errors
    /// Returns an error when the device poll times out or fails.
    pub fn release_memory(&mut self) -> Result<()> {
        self.clear();
        poll_device_bounded(&self.device, None)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
