//! Canonical GPU mesh storage, upload/readback and per-operation accounting.
//!
//! Mesh data lives in two storage buffers: `positions` holds one `[f32; 4]`
//! vertex per element (see [`wgmesh_core::GpuVertex`]) and `faces` holds one
//! `[u32; 4]` face per element (see [`wgmesh_core::GpuFace`]). Only the first
//! three components are meaningful; the fourth component is zero padding that
//! is stripped when reading the mesh back to [`MeshData`].

use wgmesh_core::{ErrorDetail, MeshData, Result, WgMeshError};

use super::wgsl::{FACE_COMPONENTS, VERTEX_COMPONENTS};
use crate::GpuContext;
use crate::error::{
    capture_gpu_errors, poll_device_bounded, submit_encoder_labeled, with_mapped_read_after,
};

/// Bytes per canonical GPU vertex (`[f32; 4]`).
const VERTEX_BYTES_USIZE: usize = VERTEX_COMPONENTS as usize * 4;
const VERTEX_BYTES: u64 = VERTEX_BYTES_USIZE as u64;

/// Bytes per canonical GPU face (`[u32; 4]`).
const FACE_BYTES_USIZE: usize = FACE_COMPONENTS as usize * 4;
const FACE_BYTES: u64 = FACE_BYTES_USIZE as u64;

/// Minimal buffer size (in bytes) required by wgpu for an empty canonical buffer.
const MIN_BUFFER_BYTES: u64 = 4;

/// Storage-buffer usage required by every canonical mesh buffer.
const MESH_BUFFER_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

/// Length in bytes of a canonical buffer for `count` elements.
///
/// A count of zero yields the minimal 4-byte buffer required by wgpu; otherwise
/// the length is exactly `count * 16` bytes and never overflows `u64` because
/// `count` is a `u32`.
pub(crate) fn canonical_buffer_len(count: u32) -> u64 {
    if count == 0 {
        MIN_BUFFER_BYTES
    } else {
        u64::from(count) * VERTEX_BYTES
    }
}

/// Validates that a storage buffer of `bytes` fits the device limits.
///
/// # Errors
///
/// Returns [`WgMeshError::LimitExceeded`] when `bytes` exceeds `max_buffer_size`
/// or `max_storage_buffer_binding_size`.
pub(crate) fn validate_storage_buffer_len(
    bytes: u64,
    limits: &wgpu::Limits,
    what: &str,
) -> Result<()> {
    if bytes > limits.max_buffer_size {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "{what} buffer requires {bytes} bytes, exceeding max_buffer_size {}",
            limits.max_buffer_size
        ))));
    }
    if bytes > limits.max_storage_buffer_binding_size {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "{what} buffer requires {bytes} bytes, exceeding max_storage_buffer_binding_size {}",
            limits.max_storage_buffer_binding_size
        ))));
    }
    Ok(())
}

/// Validates that a readback staging buffer of `bytes` fits `max_buffer_size`.
///
/// Staging buffers are not bound as storage buffers, so only the device buffer
/// size limit applies; the combined positions + faces copy may legitimately be
/// larger than one storage binding.
///
/// # Errors
///
/// Returns [`WgMeshError::LimitExceeded`] when `bytes` exceeds `max_buffer_size`.
pub(crate) fn validate_staging_buffer_len(bytes: u64, limits: &wgpu::Limits) -> Result<()> {
    if bytes > limits.max_buffer_size {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "readback staging buffer requires {bytes} bytes, exceeding max_buffer_size {}",
            limits.max_buffer_size
        ))));
    }
    Ok(())
}

/// Validates canonical buffer lengths against logical element counts.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] when either buffer is smaller than the
/// required `count * 16` bytes (or the minimal 4 bytes for an empty count).
#[allow(dead_code)] // used by GPU mesh pipelines
pub(crate) fn validate_buffer_lengths(
    vertex_count: u32,
    face_count: u32,
    position_bytes: u64,
    face_bytes: u64,
) -> Result<()> {
    let required_positions = if vertex_count == 0 {
        MIN_BUFFER_BYTES
    } else {
        u64::from(vertex_count) * VERTEX_BYTES
    };
    let required_faces = if face_count == 0 {
        MIN_BUFFER_BYTES
    } else {
        u64::from(face_count) * FACE_BYTES
    };
    if position_bytes < required_positions {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "position buffer has {position_bytes} bytes, but {vertex_count} vertices require {required_positions}"
        ))));
    }
    if face_bytes < required_faces {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "face buffer has {face_bytes} bytes, but {face_count} faces require {required_faces}"
        ))));
    }
    Ok(())
}

/// Validates upload sizes for `vertex_count`/`face_count` against device limits.
///
/// Returns the exact byte lengths written for non-empty buffers.
///
/// # Errors
///
/// Returns [`WgMeshError::LimitExceeded`] when either canonical buffer exceeds
/// the device limits.
pub(crate) fn validate_upload_sizes(
    vertex_count: u32,
    face_count: u32,
    limits: &wgpu::Limits,
) -> Result<(u64, u64)> {
    let position_bytes = u64::from(vertex_count) * VERTEX_BYTES;
    let face_bytes = u64::from(face_count) * FACE_BYTES;
    validate_storage_buffer_len(position_bytes, limits, "position")?;
    validate_storage_buffer_len(face_bytes, limits, "face")?;
    Ok((position_bytes, face_bytes))
}

/// Canonical GPU mesh: padded vertex and face storage buffers plus logical counts.
///
/// The buffers are created with [`wgpu::BufferUsages::STORAGE`],
/// [`wgpu::BufferUsages::COPY_SRC`] and [`wgpu::BufferUsages::COPY_DST`].
#[derive(Debug)]
pub struct GpuMeshData {
    positions: wgpu::Buffer,
    faces: wgpu::Buffer,
    vertex_count: u32,
    face_count: u32,
}

impl GpuMeshData {
    /// Uploads `data` into canonical GPU storage buffers.
    ///
    /// Non-empty uploads write exactly `vertex_count * 16` and `face_count * 16`
    /// bytes. An empty mesh creates minimal 4-byte buffers and reports zero
    /// counts.
    ///
    /// # Errors
    ///
    /// - Propagates [`MeshData::validate`] errors (`InvalidInput`, `IndexOutOfBounds`,
    ///   `LimitExceeded`).
    /// - `BackendUnsupported` when `ctx` is a CPU context.
    /// - `LimitExceeded` when a buffer exceeds `max_buffer_size` or
    ///   `max_storage_buffer_binding_size`, or when device creation reports
    ///   out-of-memory.
    /// - `InternalError` when wgpu rejects buffer creation or upload.
    pub fn upload(ctx: &GpuContext, data: &MeshData) -> Result<Self> {
        data.validate()?;
        let vertex_count = u32::try_from(data.num_vertices()).map_err(|_| {
            WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                "vertex count {} exceeds u32 limits",
                data.num_vertices()
            )))
        })?;
        let face_count = u32::try_from(data.num_faces()).map_err(|_| {
            WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                "face count {} exceeds u32 limits",
                data.num_faces()
            )))
        })?;

        let device = ctx.device()?;
        let queue = ctx.queue()?;
        let limits = ctx.limits()?;
        let (position_bytes, face_bytes) = validate_upload_sizes(vertex_count, face_count, limits)?;

        let (vertex_data, face_data) = data.to_gpu_layout();
        let (positions, faces) = capture_gpu_errors(device, || {
            let positions = create_mesh_buffer(
                device,
                "wgmesh-mesh-positions",
                canonical_buffer_len(vertex_count),
            );
            let faces = create_mesh_buffer(
                device,
                "wgmesh-mesh-faces",
                canonical_buffer_len(face_count),
            );
            if !vertex_data.is_empty() {
                queue.write_buffer(&positions, 0, bytemuck::cast_slice(&vertex_data));
            }
            if !face_data.is_empty() {
                queue.write_buffer(&faces, 0, bytemuck::cast_slice(&face_data));
            }
            (positions, faces)
        })?;

        debug_assert_eq!(
            if vertex_count == 0 {
                0
            } else {
                positions.size()
            },
            position_bytes
        );
        debug_assert_eq!(if face_count == 0 { 0 } else { faces.size() }, face_bytes);

        Ok(Self {
            positions,
            faces,
            vertex_count,
            face_count,
        })
    }

    /// Constructs canonical GPU mesh data from existing buffers and validated counts.
    ///
    /// The buffers must use the canonical `[f32; 4]` / `[u32; 4]` layout and be
    /// created on the same device that later uploads or reads them (see
    /// [`GpuMeshData::to_mesh_data`]). Only buffer lengths are validated here.
    ///
    /// # Contract
    ///
    /// This constructor performs no GPU-to-host readback, so it cannot inspect the face buffer.
    /// Callers must guarantee that every face index stored in `faces[..face_count]` is less than
    /// `vertex_count` (for example by obtaining the buffers from a validated upload or a GPU
    /// pass whose face indices are known to be in range). Constructing a mesh from faces that
    /// reference out-of-range vertices violates the contract and lets downstream shaders read
    /// beyond the valid vertex prefix.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when either buffer is smaller than
    /// required for its logical count.
    pub(crate) fn from_buffers(
        positions: wgpu::Buffer,
        faces: wgpu::Buffer,
        vertex_count: u32,
        face_count: u32,
    ) -> Result<Self> {
        validate_buffer_lengths(vertex_count, face_count, positions.size(), faces.size())?;
        Ok(Self {
            positions,
            faces,
            vertex_count,
            face_count,
        })
    }

    /// Reads the mesh back to CPU [`MeshData`] with one staging readback.
    ///
    /// `ctx` must be the same GPU context (device) used to create or upload
    /// these buffers; passing another device's context is rejected by wgpu
    /// validation.
    ///
    /// The call validates that `ctx` is a GPU context, copies both buffers into
    /// one staging buffer in a single submit, maps it once, strips the fourth
    /// padding component and validates the result with [`MeshData::new`]. An
    /// empty mesh validates `ctx` and returns empty data without a transfer.
    ///
    /// # Errors
    ///
    /// - `BackendUnsupported` when `ctx` is a CPU context.
    /// - `BufferMapFailed` when buffer mapping or the map callback wait fails.
    /// - `External` when device polling times out or fails.
    /// - `LimitExceeded` when staging allocation runs out of memory.
    /// - `InternalError` when wgpu rejects the copy (including buffers created
    ///   on another device) or mapped bytes cannot be read.
    /// - Propagates [`MeshData::new`] validation errors if the GPU buffers hold
    ///   invalid values.
    pub fn to_mesh_data(&self, ctx: &GpuContext) -> Result<MeshData> {
        let device = ctx.device()?;
        let queue = ctx.queue()?;
        let vertex_count = self.vertex_count;
        let face_count = self.face_count;
        if vertex_count == 0 && face_count == 0 {
            return MeshData::new(Vec::new(), Vec::new());
        }

        let vertex_bytes = u64::from(vertex_count) * VERTEX_BYTES;
        let face_bytes = u64::from(face_count) * FACE_BYTES;
        let total_bytes = vertex_bytes + face_bytes;
        validate_staging_buffer_len(total_bytes, ctx.limits()?)?;

        let (staging, encoder) = capture_gpu_errors(device, || {
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wgmesh-mesh-readback"),
                size: total_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-mesh-readback"),
            });
            if vertex_bytes > 0 {
                encoder.copy_buffer_to_buffer(&self.positions, 0, &staging, 0, vertex_bytes);
            }
            if face_bytes > 0 {
                encoder.copy_buffer_to_buffer(&self.faces, 0, &staging, vertex_bytes, face_bytes);
            }
            (staging, encoder)
        })?;
        let submission = submit_encoder_labeled(device, queue, encoder, "mesh readback")?;

        let result =
            with_mapped_read_after(device, &staging, total_bytes, Some(submission), |bytes| {
                let vertex_len = usize::try_from(vertex_bytes).map_err(|_| {
                    WgMeshError::LimitExceeded(ErrorDetail::new(
                        "vertex readback byte length overflows usize",
                    ))
                })?;
                let positions = decode_positions(&bytes[..vertex_len]);
                let faces = decode_faces(&bytes[vertex_len..]);
                MeshData::new(positions, faces)
            });
        drop(staging);
        poll_device_bounded(device, None)?;
        result
    }

    /// Number of canonical vertices stored.
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    /// Number of canonical faces stored.
    pub fn face_count(&self) -> u32 {
        self.face_count
    }

    /// Canonical `[f32; 4]` vertex buffer.
    pub fn positions(&self) -> &wgpu::Buffer {
        &self.positions
    }

    /// Canonical `[u32; 4]` face buffer.
    pub fn faces(&self) -> &wgpu::Buffer {
        &self.faces
    }
}

fn create_mesh_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: MESH_BUFFER_USAGE,
        mapped_at_creation: false,
    })
}

fn decode_positions(bytes: &[u8]) -> Vec<[f32; 3]> {
    let mut positions = Vec::with_capacity(bytes.len() / VERTEX_BYTES_USIZE);
    for chunk in bytes.as_chunks::<VERTEX_BYTES_USIZE>().0 {
        positions.push([
            f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            f32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            f32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
        ]);
    }
    positions
}

fn decode_faces(bytes: &[u8]) -> Vec<[u32; 3]> {
    let mut faces = Vec::with_capacity(bytes.len() / FACE_BYTES_USIZE);
    for chunk in bytes.as_chunks::<FACE_BYTES_USIZE>().0 {
        faces.push([
            u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            u32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            u32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
        ]);
    }
    faces
}

/// Deterministic per-operation stage and dispatch accounting.
///
/// `stages` counts executed pipeline stages (each [`PassStats::record`] call
/// adds one) and `dispatches` counts compute dispatches issued across them.
/// All arithmetic saturates, so malformed accounting never panics or wraps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassStats {
    stages: u32,
    dispatches: u32,
}

impl PassStats {
    /// Creates zeroed accounting.
    pub const fn new() -> Self {
        Self {
            stages: 0,
            dispatches: 0,
        }
    }

    /// Returns the number of recorded stages.
    pub const fn stages(&self) -> u32 {
        self.stages
    }

    /// Returns the number of recorded compute dispatches.
    pub const fn dispatches(&self) -> u32 {
        self.dispatches
    }

    /// Records one executed stage that issued `dispatches` compute dispatches.
    pub fn record(&mut self, dispatches: u32) -> &mut Self {
        self.stages = self.stages.saturating_add(1);
        self.dispatches = self.dispatches.saturating_add(dispatches);
        self
    }

    /// Adds `other`'s stage and dispatch counts into `self`.
    pub fn merge(&mut self, other: PassStats) -> &mut Self {
        self.stages = self.stages.saturating_add(other.stages);
        self.dispatches = self.dispatches.saturating_add(other.dispatches);
        self
    }
}

/// Result of a GPU mesh operation: the new payload and its dispatch accounting.
#[derive(Debug)]
pub struct GpuOpResult {
    mesh: GpuMeshData,
    passes: PassStats,
}

impl GpuOpResult {
    /// Creates an operation result from a payload and its accounting.
    pub fn new(mesh: GpuMeshData, passes: PassStats) -> Self {
        Self { mesh, passes }
    }

    /// Returns the resulting GPU mesh payload.
    pub fn mesh(&self) -> &GpuMeshData {
        &self.mesh
    }

    /// Returns the stage and dispatch accounting for the operation.
    pub fn passes(&self) -> PassStats {
        self.passes
    }

    /// Consumes the result, returning the payload and accounting separately.
    pub fn into_parts(self) -> (GpuMeshData, PassStats) {
        (self.mesh, self.passes)
    }
}
