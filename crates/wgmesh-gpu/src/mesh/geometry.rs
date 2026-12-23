//! GPU face and vertex geometry pipeline.
//!
//! Face crosses, areas and unit normals are computed one invocation per face.
//! Vertex normals walk the canonical vertex-to-face CSR row in ascending face
//! id order, summing unnormalized face crosses (area weighting) with no float
//! atomics, matching the deterministic CPU reference. Degenerate or non-finite
//! crosses and isolated vertices yield zero normals; canceling vertex-normal
//! sums fall back to the normalized first incident cross.
//!
//! The reusable stages [`build_face_geometry`], [`build_vertex_normals`] and
//! [`build_geometry`] keep their outputs GPU-resident for Tasks 3-5.

use bytemuck::{Pod, Zeroable};
use wgmesh_core::{Geometry, Result, WgMeshError};

use super::connectivity::{GpuCsr, build_vert2face};
use super::storage::PassStats;
use super::wgsl::MESH_WORKGROUP_SIZE;
use crate::error::capture_gpu_errors;
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const GEOMETRY_WGSL: &str = include_str!("../shaders/mesh_geometry.wgsl");

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MeshGeometryParams {
    vertex_count: u32,
    face_count: u32,
    _pad0: u32,
    _pad1: u32,
}

/// GPU-resident face geometry: raw crosses, areas and unit normals.
#[allow(dead_code)]
pub(crate) struct GpuFaceGeometry {
    pub(crate) face_count: u32,
    /// `[f32; 4]` raw face crosses (`xyz`, fourth component zero).
    pub(crate) crosses: wgpu::Buffer,
    /// One `f32` area per face.
    pub(crate) areas: wgpu::Buffer,
    /// `[f32; 4]` unit face normals (`xyz`, fourth component zero).
    pub(crate) normals: wgpu::Buffer,
    pub(crate) passes: PassStats,
}

/// GPU-resident full geometry result.
#[allow(dead_code)]
pub(crate) struct GpuGeometry {
    pub(crate) face: GpuFaceGeometry,
    pub(crate) vertex_count: u32,
    /// `[f32; 4]` unit vertex normals (`xyz`, fourth component zero).
    pub(crate) vertex_normals: wgpu::Buffer,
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
        return Err(WgMeshError::InvalidInput(format!(
            "mesh has {} faces but no vertices",
            mesh.face_count()
        )));
    }
    Ok(())
}

fn validate_dispatch(ctx: &GpuContext, n: u32, what: &str) -> Result<u32> {
    let blocks = blocks_for(n);
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    if blocks > max {
        return Err(WgMeshError::LimitExceeded(format!(
            "geometry {what} requires {blocks} workgroups, exceeding max_compute_workgroups_per_dimension {max}"
        )));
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

#[allow(clippy::too_many_arguments)]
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
    let pipeline = cache.compute_pipeline(GEOMETRY_WGSL, entry, specs)?;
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
                face_count: 0,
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
        return Err(WgMeshError::LimitExceeded(format!(
            "geometry face buffers require {} bytes, exceeding device buffer limit {buffer_limit}",
            u64::from(face_count) * 16
        )));
    }
    let blocks = validate_dispatch(ctx, face_count, "face geometry")?;
    let device = ctx.device()?;
    let queue = ctx.queue()?;
    let crosses = pool.acquire(BufferKind::Storage, u64::from(face_count) * 16)?;
    let areas = pool.acquire(BufferKind::Storage, u64::from(face_count) * 4)?;
    let normals = pool.acquire(BufferKind::Storage, u64::from(face_count) * 16)?;
    let params = MeshGeometryParams {
        vertex_count,
        face_count,
        _pad0: 0,
        _pad1: 0,
    };
    let params_buf = pool.upload_uniform(&params)?;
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
        let _ = queue.submit([encoder.finish()]);
        Ok(())
    })();
    pool.release(BufferKind::Uniform, params_buf);
    result?;
    let mut passes = PassStats::new();
    passes.record(1);
    Ok((
        GpuFaceGeometry {
            face_count,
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

/// Build GPU-resident area-weighted unit vertex normals from a `vert2face` CSR.
///
/// Returns the `[f32; 4]` vertex-normal buffer and stage accounting. Isolated
/// vertices receive zero normals. No host readback is performed.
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
        return Err(WgMeshError::LimitExceeded(format!(
            "geometry vertex-normal buffer requires {} bytes, exceeding device buffer limit {buffer_limit}",
            u64::from(vertex_count) * 16
        )));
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
    let vertex_normals = pool.acquire(BufferKind::Storage, u64::from(vertex_count) * 16)?;
    let params = MeshGeometryParams {
        vertex_count,
        face_count,
        _pad0: 0,
        _pad1: 0,
    };
    let params_buf = pool.upload_uniform(&params)?;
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
        let _ = queue.submit([encoder.finish()]);
        Ok(())
    })();
    pool.release(BufferKind::Uniform, params_buf);
    if let Some(dummy) = dummy_faces {
        pool.release(BufferKind::Storage, dummy);
    }
    result?;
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
                face_count: 0,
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
    let vert2face = build_vert2face(ctx, pool, cache, mesh)?;
    let (vertex_normals, vertex_passes) =
        build_vertex_normals(ctx, pool, cache, mesh, &vert2face.csr)?;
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
    /// Computes face areas, unit face normals and area-weighted unit vertex normals on the GPU.
    ///
    /// Zero or non-finite crosses produce zero normals, isolated vertices get
    /// zero normals and canceling vertex-normal sums fall back to the normalized
    /// first incident face cross, matching the CPU reference.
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
        read_geometry(&mut self.pool, &gpu, mesh.face_count())
    }
}

#[cfg(test)]
mod helper_contract_tests {
    use super::*;
    use crate::mesh::GpuMeshData;
    use crate::mesh::connectivity::build_vert2face;
    use wgmesh_core::{Backend, MeshData, WgMeshError};

    fn gpu_context() -> Option<GpuContext> {
        match wgmesh_gpu_testkit::TestGpu::new(wgpu::Backends::PRIMARY) {
            Ok(probe) => {
                drop(probe);
                Some(GpuContext::new(Backend::Auto).expect("context init"))
            }
            Err(err) if std::env::var_os("WGMESH_REQUIRE_GPU").is_some() => {
                panic!("GPU required but testkit initialization failed: {err}");
            }
            Err(WgMeshError::NoAdapter(_)) => None,
            Err(other) => panic!("unexpected testkit error: {other}"),
        }
    }

    #[test]
    fn empty_vec4_outputs_are_bindably_sized_and_zeroed() {
        let Some(ctx) = gpu_context() else {
            return;
        };
        let mut pool = BufferPool::from_context(&ctx).expect("pool");
        let mut cache = PipelineCache::new(ctx.device().expect("device"));
        let empty = GpuMeshData::upload(&ctx, &MeshData::default()).expect("empty upload");

        let face = build_face_geometry(&ctx, &mut pool, &mut cache, &empty).expect("face");
        assert!(face.crosses.size() >= 16);
        assert!(face.normals.size() >= 16);
        assert!(face.areas.size() >= 4);
        assert_eq!(
            pool.readback::<u32>(&face.crosses, 4).expect("crosses"),
            vec![0; 4]
        );

        let vert2face = build_vert2face(&ctx, &mut pool, &mut cache, &empty).expect("vert2face");
        let (vertex_normals, _) =
            build_vertex_normals(&ctx, &mut pool, &mut cache, &empty, &vert2face.csr)
                .expect("vertex normals");
        assert!(vertex_normals.size() >= 16);
        assert_eq!(
            pool.readback::<u32>(&vertex_normals, 4)
                .expect("vertex normals readback"),
            vec![0; 4]
        );

        let geometry = build_geometry(&ctx, &mut pool, &mut cache, &empty).expect("geometry");
        assert!(geometry.face.crosses.size() >= 16);
        assert!(geometry.face.normals.size() >= 16);
        assert!(geometry.face.areas.size() >= 4);
        assert!(geometry.vertex_normals.size() >= 16);
        assert_eq!(geometry.passes.dispatches(), 0);

        let isolated = GpuMeshData::upload(
            &ctx,
            &MeshData::new(vec![[0.0; 3]; 3], Vec::new()).expect("isolated mesh"),
        )
        .expect("isolated upload");
        let face_only = build_face_geometry(&ctx, &mut pool, &mut cache, &isolated)
            .expect("isolated face geometry");
        assert!(face_only.crosses.size() >= 16);
        assert!(face_only.normals.size() >= 16);
        assert!(face_only.areas.size() >= 4);
        let isolated_geometry =
            build_geometry(&ctx, &mut pool, &mut cache, &isolated).expect("isolated geometry");
        assert!(isolated_geometry.face.crosses.size() >= 16);
        assert!(isolated_geometry.face.normals.size() >= 16);
        assert!(isolated_geometry.face.areas.size() >= 4);
        assert!(isolated_geometry.vertex_normals.size() >= 16);
    }

    #[test]
    fn geometry_helpers_reject_faces_without_vertices() {
        let Some(ctx) = gpu_context() else {
            return;
        };
        let mut pool = BufferPool::from_context(&ctx).expect("pool");
        let mut cache = PipelineCache::new(ctx.device().expect("device"));
        let mesh = GpuMeshData::from_buffers(
            pool.upload(&[0u32]).expect("positions"),
            pool.upload(&[[0u32, 1, 2, 0]]).expect("faces"),
            0,
            1,
        )
        .expect("from_buffers");
        let err = match build_face_geometry(&ctx, &mut pool, &mut cache, &mesh) {
            Ok(_) => panic!("faces without vertices must fail"),
            Err(err) => err,
        };
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
        let err = match build_geometry(&ctx, &mut pool, &mut cache, &mesh) {
            Ok(_) => panic!("faces without vertices must fail"),
            Err(err) => err,
        };
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    }
}
