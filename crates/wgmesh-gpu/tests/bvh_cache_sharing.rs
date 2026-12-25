mod common;

use common::gpu_context;
use wgmesh_core::MeshData;
use wgmesh_gpu::mesh::GpuMeshData;
use wgmesh_gpu::mesh::bvh::GpuBvh;

fn fan_mesh(face_count: u32) -> MeshData {
    let vertex_count = 16u32;
    let positions: Vec<[f32; 3]> = (0..vertex_count)
        .map(|index| {
            let value = index as f32;
            [
                (value * 0.37).sin(),
                (value * 0.71).cos(),
                (value * 0.13) + value * 0.05,
            ]
        })
        .collect();
    let faces: Vec<[u32; 3]> = (0..face_count)
        .map(|index| [0, 1, 2 + (index % (vertex_count - 2))])
        .collect();
    MeshData::new(positions, faces).expect("fan mesh is valid")
}

#[test]
fn gpu_bvh_build_populates_shared_context_pipeline_cache() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cache = ctx.pipeline_cache().expect("shared pipeline cache");
    let initial = cache.cached_pipeline_count();
    assert_eq!(initial, 0, "a fresh GPU context starts with an empty cache");

    let first_mesh = fan_mesh(9);
    let first_data = GpuMeshData::upload(&ctx, &first_mesh).expect("upload first mesh");
    let first = GpuBvh::build(&ctx, &first_data).expect("first build");
    let after_first = cache.cached_pipeline_count();
    assert!(
        after_first > 0,
        "GpuBvh::build must populate the context-shared pipeline cache, got {after_first}"
    );

    let second_mesh = fan_mesh(65);
    let second_data = GpuMeshData::upload(&ctx, &second_mesh).expect("upload second mesh");
    let second = GpuBvh::build(&ctx, &second_data).expect("second build");
    assert!(second.triangle_count() > first.triangle_count());
    assert_eq!(
        cache.cached_pipeline_count(),
        after_first,
        "second GpuBvh::build must reuse the cached pipelines"
    );
}
