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
