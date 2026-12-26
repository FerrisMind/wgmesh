//! GPU face and vertex geometry pipeline.
//!
//! Face crosses, areas and unit normals are computed one invocation per face.
//! Vertex normals walk the canonical vertex-to-face CSR row in ascending face
//! id order, summing unnormalized face crosses (area weighting) with no float
//! atomics, matching the deterministic CPU reference. Degenerate or non-finite
//! crosses and isolated vertices yield zero normals; canceling vertex-normal
//! sums fall back to the raw (unnormalized) first incident cross when that
//! cross has a valid direction.
//!
//! The reusable stages `build_face_geometry`, `build_vertex_normals` and
//! `build_geometry` keep their outputs GPU-resident for Tasks 3-5.

use std::sync::OnceLock;
use wgmesh_core::ErrorDetail;

use bytemuck::{Pod, Zeroable};
use wgmesh_core::{Geometry, Result, WgMeshError};

use super::connectivity::{GpuCsr, build_vert2face};
use super::exact_math::exact_math_source;
use super::storage::PassStats;
use super::wgsl::{MESH_WORKGROUP_SIZE, concatenate_sources};
use crate::error::{capture_gpu_errors, submit_encoder_labeled};
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const GEOMETRY_WGSL: &str = include_str!("../shaders/mesh_geometry.wgsl");

fn geometry_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| concatenate_sources(&[exact_math_source(), GEOMETRY_WGSL]))
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MeshGeometryParams {
    vertex_count: u32,
    face_count: u32,
    /// Runtime-loaded zero (`+0.0`), read by held exact WGSL helpers as `z`.
    zero: f32,
    _pad1: u32,
}

/// GPU-resident face geometry: raw crosses, areas and unit normals.
pub(crate) struct GpuFaceGeometry {
    /// `[f32; 4]` raw face crosses (`xyz`, fourth component zero).
    pub(crate) crosses: wgpu::Buffer,
    /// One `f32` area per face.
    pub(crate) areas: wgpu::Buffer,
    /// `[f32; 4]` unit face normals (`xyz`, fourth component zero).
    pub(crate) normals: wgpu::Buffer,
    pub(crate) passes: PassStats,
}

/// GPU-resident full geometry result.
pub(crate) struct GpuGeometry {
    pub(crate) face: GpuFaceGeometry,
    pub(crate) vertex_count: u32,
    /// `[f32; 4]` vertex normals (`xyz`, fourth component zero): normalized
    /// unit vectors when the area-weighted sum has a valid direction, zero for
    /// isolated vertices or when both the sum and the first incident cross
    /// lack a valid direction, and raw (unnormalized) first incident face
    /// crosses otherwise.
    pub(crate) vertex_normals: wgpu::Buffer,
    #[allow(dead_code)] // asserted by geometry tests
    pub(crate) passes: PassStats,
}

fn blocks_for(n: u32) -> u32 {
    n.div_ceil(MESH_WORKGROUP_SIZE)
}

fn zero_vec4_buffer(pool: &mut BufferPool) -> Result<wgpu::Buffer> {
    // A single zero `vec4<f32>` keeps empty outputs bindable as
    // `array<vec4<f32>>`, whose minimum binding size is 16 bytes.
    pool.upload(&[[0.0f32; 4]])
}

fn zero_f32_buffer(pool: &mut BufferPool) -> Result<wgpu::Buffer> {
    pool.upload(&[0.0f32])
}

fn validate_geometry_mesh(mesh: &super::GpuMeshData) -> Result<()> {
    if mesh.face_count() > 0 && mesh.vertex_count() == 0 {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "mesh has {} faces but no vertices",
            mesh.face_count()
        ))));
    }
    Ok(())
}

fn validate_dispatch(ctx: &GpuContext, n: u32, what: &str) -> Result<u32> {
    let blocks = blocks_for(n);
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    if blocks > max {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "geometry {what} requires {blocks} workgroups, exceeding max_compute_workgroups_per_dimension {max}"
        ))));
    }
    Ok(blocks)
}

fn create_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    entries: &[(u32, &wgpu::Buffer)],
) -> Result<wgpu::BindGroup> {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    capture_gpu_errors(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgmesh-mesh-geometry"),
            layout,
            entries: &entries,
        })
    })
}

#[allow(clippy::too_many_arguments)] // pipeline encode helper threads context, cache, bindings and dispatch size
fn encode_kernel(
    ctx: &GpuContext,
    cache: &mut PipelineCache,
    encoder: &mut wgpu::CommandEncoder,
    entry: &str,
    specs: &[BindingSpec],
    entries: &[(u32, &wgpu::Buffer)],
    blocks: u32,
) -> Result<()> {
    let device = ctx.device()?;
    let layout = cache.bind_group_layout(specs)?;
    let pipeline = cache.compute_pipeline(geometry_source(), entry, specs)?;
    let group = create_group(device, &layout, entries)?;
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgmesh-mesh-geometry-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(blocks, 1, 1);
    }
    Ok(())
}

fn build_face_geometry_inner(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &super::GpuMeshData,
) -> Result<(GpuFaceGeometry, Vec<(BufferKind, wgpu::Buffer)>)> {
    let _ = ctx.limits()?;
    validate_geometry_mesh(mesh)?;
    let face_count = mesh.face_count();
    let vertex_count = mesh.vertex_count();
    if face_count == 0 {
        return Ok((
            GpuFaceGeometry {
                crosses: zero_vec4_buffer(pool)?,
                areas: zero_f32_buffer(pool)?,
                normals: zero_vec4_buffer(pool)?,
                passes: PassStats::new(),
            },
            Vec::new(),
        ));
    }
    let limits = ctx.limits()?;
    let buffer_limit = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    if u64::from(face_count) * 16 > buffer_limit {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "geometry face buffers require {} bytes, exceeding device buffer limit {buffer_limit}",
            u64::from(face_count) * 16
        ))));
    }
    let blocks = validate_dispatch(ctx, face_count, "face geometry")?;
    let device = ctx.device()?;
    let queue = ctx.queue()?;
    let crosses = pool.acquire(BufferKind::Storage, u64::from(face_count) * 16)?;
    let areas = match pool.acquire(BufferKind::Storage, u64::from(face_count) * 4) {
        Ok(buffer) => buffer,
        Err(err) => {
            pool.release(BufferKind::Storage, crosses);
            return Err(err);
        }
    };
    let normals = match pool.acquire(BufferKind::Storage, u64::from(face_count) * 16) {
        Ok(buffer) => buffer,
        Err(err) => {
            pool.release(BufferKind::Storage, crosses);
            pool.release(BufferKind::Storage, areas);
            return Err(err);
        }
    };
    let params = MeshGeometryParams {
        vertex_count,
        face_count,
        zero: 0.0,
        _pad1: 0,
    };
    let params_buf = match pool.upload_uniform(&params) {
        Ok(buffer) => buffer,
        Err(err) => {
            pool.release(BufferKind::Storage, crosses);
            pool.release(BufferKind::Storage, areas);
            pool.release(BufferKind::Storage, normals);
            return Err(err);
        }
    };
    let specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage_read_only(2),
        BindingSpec::storage(3),
        BindingSpec::storage(4),
        BindingSpec::storage(5),
    ];
    let result = (|| -> Result<()> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-face-geometry"),
        });
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            "face_geometry",
            &specs,
            &[
                (0, &params_buf),
                (1, mesh.positions()),
                (2, mesh.faces()),
                (3, &crosses),
                (4, &areas),
                (5, &normals),
            ],
            blocks,
        )?;
        submit_encoder_labeled(device, queue, encoder, "geometry face")?;
        Ok(())
    })();
    pool.release(BufferKind::Uniform, params_buf);
    if let Err(err) = result {
        pool.release(BufferKind::Storage, crosses);
        pool.release(BufferKind::Storage, areas);
        pool.release(BufferKind::Storage, normals);
        return Err(err);
    }
    let mut passes = PassStats::new();
    passes.record(1);
    Ok((
        GpuFaceGeometry {
            crosses,
            areas,
            normals,
            passes,
        },
        Vec::new(),
    ))
}

/// Build GPU-resident face crosses, areas and unit normals.
///
/// No host readback is performed. An empty face list returns minimal buffers
/// with zero counts without dispatch.
pub(crate) fn build_face_geometry(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &super::GpuMeshData,
) -> Result<GpuFaceGeometry> {
    let (geometry, temps) = build_face_geometry_inner(ctx, pool, cache, mesh)?;
    debug_assert!(temps.is_empty());
    Ok(geometry)
}

/// Build GPU-resident area-weighted vertex normals from a `vert2face` CSR.
///
/// Returns the `[f32; 4]` vertex-normal buffer and stage accounting. Normals
/// are normalized unit vectors when the area-weighted sum has a valid
/// direction, zero for isolated vertices or when both the sum and the first
/// incident cross lack a valid direction, and raw (unnormalized) first
/// incident face crosses otherwise, matching the CPU reference. No host
/// readback is performed.
pub(crate) fn build_vertex_normals(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &super::GpuMeshData,
    vert2face: &GpuCsr,
) -> Result<(wgpu::Buffer, PassStats)> {
    let _ = ctx.limits()?;
    validate_geometry_mesh(mesh)?;
    let vertex_count = mesh.vertex_count();
    let face_count = mesh.face_count();
    if vertex_count == 0 {
        return Ok((zero_vec4_buffer(pool)?, PassStats::new()));
    }
    let limits = ctx.limits()?;
    let buffer_limit = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    if u64::from(vertex_count) * 16 > buffer_limit {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "geometry vertex-normal buffer requires {} bytes, exceeding device buffer limit {buffer_limit}",
            u64::from(vertex_count) * 16
        ))));
    }
    let blocks = validate_dispatch(ctx, vertex_count, "vertex normals")?;
    let device = ctx.device()?;
    let queue = ctx.queue()?;
    // Empty face buffers are 4 bytes in the mesh upload; the shader's binding
    // type is `array<vec4<u32>>` (16-byte element), so provide a dummy element
    // when there are no faces. Empty CSR rows never read it.
    let dummy_faces = if face_count == 0 {
        Some(pool.upload(&[[0u32; 4]])?)
    } else {
        None
    };
    let faces_binding = dummy_faces.as_ref().unwrap_or_else(|| mesh.faces());
    let vertex_normals = match pool.acquire(BufferKind::Storage, u64::from(vertex_count) * 16) {
        Ok(buffer) => buffer,
        Err(err) => {
            if let Some(dummy) = dummy_faces {
                pool.release(BufferKind::Storage, dummy);
            }
            return Err(err);
        }
    };
    let params = MeshGeometryParams {
        vertex_count,
        face_count,
        zero: 0.0,
        _pad1: 0,
    };
    let params_buf = match pool.upload_uniform(&params) {
        Ok(buffer) => buffer,
        Err(err) => {
            if let Some(dummy) = dummy_faces {
                pool.release(BufferKind::Storage, dummy);
            }
            pool.release(BufferKind::Storage, vertex_normals);
            return Err(err);
        }
    };
    let specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage_read_only(2),
        BindingSpec::storage_read_only(6),
        BindingSpec::storage_read_only(7),
        BindingSpec::storage(8),
    ];
    let result = (|| -> Result<()> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgmesh-mesh-vertex-normals"),
        });
        encode_kernel(
            ctx,
            cache,
            &mut encoder,
            "vertex_normals",
            &specs,
            &[
                (0, &params_buf),
                (1, mesh.positions()),
                (2, faces_binding),
                (6, &vert2face.offsets),
                (7, &vert2face.indices),
                (8, &vertex_normals),
            ],
            blocks,
        )?;
        submit_encoder_labeled(device, queue, encoder, "geometry vertex normals")?;
        Ok(())
    })();
    pool.release(BufferKind::Uniform, params_buf);
    if let Some(dummy) = dummy_faces {
        pool.release(BufferKind::Storage, dummy);
    }
    if let Err(err) = result {
        pool.release(BufferKind::Storage, vertex_normals);
        return Err(err);
    }
    let mut passes = PassStats::new();
    passes.record(1);
    Ok((vertex_normals, passes))
}

/// Build face geometry, vertex-to-face CSR and vertex normals on the GPU.
///
/// The returned buffers stay GPU-resident for downstream pipeline composition.
/// Empty meshes (zero vertices and zero faces) return minimal buffers without
/// any compute dispatch.
pub(crate) fn build_geometry(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mesh: &super::GpuMeshData,
) -> Result<GpuGeometry> {
    let _ = ctx.limits()?;
    validate_geometry_mesh(mesh)?;
    let vertex_count = mesh.vertex_count();
    let face_count = mesh.face_count();
    validate_dispatch(ctx, face_count, "face geometry")?;
    validate_dispatch(ctx, vertex_count, "vertex normals")?;
    if vertex_count == 0 && face_count == 0 {
        return Ok(GpuGeometry {
            face: GpuFaceGeometry {
                crosses: zero_vec4_buffer(pool)?,
                areas: zero_f32_buffer(pool)?,
                normals: zero_vec4_buffer(pool)?,
                passes: PassStats::new(),
            },
            vertex_count: 0,
            vertex_normals: zero_vec4_buffer(pool)?,
            passes: PassStats::new(),
        });
    }
    let face = build_face_geometry(ctx, pool, cache, mesh)?;
    let vert2face = match build_vert2face(ctx, pool, cache, mesh) {
        Ok(vert2face) => vert2face,
        Err(err) => {
            release_face_buffers(pool, &face);
            return Err(err);
        }
    };
    let (vertex_normals, vertex_passes) =
        match build_vertex_normals(ctx, pool, cache, mesh, &vert2face.csr) {
            Ok(result) => result,
            Err(err) => {
                pool.release(BufferKind::Storage, vert2face.csr.offsets);
                pool.release(BufferKind::Storage, vert2face.csr.indices);
                release_face_buffers(pool, &face);
                return Err(err);
            }
        };
    // The intermediate vert2face CSR is not part of GpuGeometry; return it to the pool now that
    // vertex normals are submitted.
    pool.release(BufferKind::Storage, vert2face.csr.offsets);
    pool.release(BufferKind::Storage, vert2face.csr.indices);
    let mut passes = PassStats::new();
    passes
        .merge(face.passes)
        .merge(vert2face.passes)
        .merge(vertex_passes);
    Ok(GpuGeometry {
        face,
        vertex_count,
        vertex_normals,
        passes,
    })
}

fn release_face_buffers(pool: &mut BufferPool, face: &GpuFaceGeometry) {
    pool.release(BufferKind::Storage, face.crosses.clone());
    pool.release(BufferKind::Storage, face.areas.clone());
    pool.release(BufferKind::Storage, face.normals.clone());
}

fn release_gpu_geometry(pool: &mut BufferPool, gpu: &GpuGeometry) {
    release_face_buffers(pool, &gpu.face);
    pool.release(BufferKind::Storage, gpu.vertex_normals.clone());
}

fn decode_vec3(values: &[[f32; 4]]) -> Vec<[f32; 3]> {
    values
        .iter()
        .map(|value| [value[0], value[1], value[2]])
        .collect()
}

/// Read back validated CPU `Geometry` from GPU-resident geometry buffers.
pub(crate) fn read_geometry(
    pool: &mut BufferPool,
    gpu: &GpuGeometry,
    face_count: u32,
) -> Result<Geometry> {
    if gpu.vertex_count == 0 && face_count == 0 {
        return Geometry::new(Vec::new(), Vec::new(), Vec::new());
    }
    let face_count = face_count as usize;
    let vertex_count = gpu.vertex_count as usize;
    let areas = pool.readback::<f32>(&gpu.face.areas, face_count)?;
    let normals = pool.readback::<[f32; 4]>(&gpu.face.normals, face_count)?;
    let vertex_normals = pool.readback::<[f32; 4]>(&gpu.vertex_normals, vertex_count)?;
    Geometry::new(areas, decode_vec3(&normals), decode_vec3(&vertex_normals))
}

impl super::GpuExecutor {
    /// Computes face areas, unit face normals and area-weighted vertex normals on the GPU.
    ///
    /// Zero or non-finite crosses produce zero normals, isolated vertices get
    /// zero normals and canceling vertex-normal sums fall back to the raw
    /// (unnormalized) first incident face cross when it has a valid direction,
    /// matching the CPU reference.
    ///
    /// # Errors
    ///
    /// - `BackendUnsupported` when the executor context is not a GPU context.
    /// - `LimitExceeded` when buffers or dispatches exceed device limits.
    /// - Propagates buffer allocation, pipeline and readback errors.
    pub fn geometry(&mut self, mesh: &super::GpuMeshData) -> Result<Geometry> {
        let ctx = self.context.clone();
        let _ = ctx.limits()?;
        if mesh.vertex_count() == 0 && mesh.face_count() == 0 {
            return Geometry::new(Vec::new(), Vec::new(), Vec::new());
        }
        let gpu = build_geometry(&ctx, &mut self.pool, &mut self.cache, mesh)?;
        let result = read_geometry(&mut self.pool, &gpu, mesh.face_count());
        release_gpu_geometry(&mut self.pool, &gpu);
        drop(gpu);
        let geometry = result?;
        self.pool.release_memory()?;
        Ok(geometry)
    }
}

#[cfg(test)]
mod tests;
