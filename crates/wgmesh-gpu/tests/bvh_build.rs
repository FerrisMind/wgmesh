mod common;

use common::gpu_context;
use wgmesh_core::{Backend, DistanceOptions, MeshData, WgMeshError};
use wgmesh_gpu::mesh::GpuMeshData;
use wgmesh_gpu::mesh::bvh::{BvhNode, BvhTriangle, GpuBvh};
use wgmesh_gpu::{BufferPool, GpuContext};

fn triangle_mesh() -> MeshData {
    MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .expect("triangle is valid")
}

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

fn cube_mesh() -> MeshData {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let faces = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    MeshData::new(positions, faces).expect("cube is valid")
}

fn expected_leaf_slots(face_count: u32) -> u32 {
    face_count.div_ceil(4).next_power_of_two()
}

fn cpu_aabb(mesh: &MeshData) -> [[f32; 3]; 2] {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for position in mesh.positions() {
        for axis in 0..3 {
            min[axis] = min[axis].min(position[axis]);
            max[axis] = max[axis].max(position[axis]);
        }
    }
    [min, max]
}

fn read_nodes(ctx: &GpuContext, bvh: &GpuBvh) -> Vec<BvhNode> {
    let mut pool = BufferPool::from_context(ctx).expect("pool");
    pool.readback::<BvhNode>(bvh.node_buffer(), bvh.node_count() as usize)
        .expect("node readback")
}

fn read_triangles(ctx: &GpuContext, bvh: &GpuBvh) -> Vec<BvhTriangle> {
    let mut pool = BufferPool::from_context(ctx).expect("pool");
    pool.readback::<BvhTriangle>(bvh.triangle_buffer(), bvh.triangle_count() as usize)
        .expect("triangle readback")
}

fn node_is_empty(node: &BvhNode) -> bool {
    (node.meta[2] == 1 && node.meta[1] == 0) || node.min[0] > node.max[0]
}

fn build_bvh(ctx: &GpuContext, mesh: &MeshData) -> (GpuBvh, Vec<BvhNode>, Vec<BvhTriangle>) {
    let data = GpuMeshData::upload(ctx, mesh).expect("upload");
    let bvh = GpuBvh::build(ctx, &data).expect("build");
    let nodes = read_nodes(ctx, &bvh);
    let triangles = read_triangles(ctx, &bvh);
    (bvh, nodes, triangles)
}

#[test]
fn build_smoke_reports_triangle_count_aabb_and_stats() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    assert!(matches!(ctx.backend(), Backend::Gpu(_)));
    let mesh = triangle_mesh();
    let (bvh, nodes, _) = build_bvh(&ctx, &mesh);
    assert_eq!(bvh.triangle_count(), 1);
    assert_eq!(bvh.node_count(), 1);
    assert_eq!(nodes.len(), 1);
    assert_eq!(bvh.aabb(), cpu_aabb(&mesh));
    assert!(bvh.build_stats().stages() > 0);
    assert!(bvh.build_stats().dispatches() > 0);
    assert!(bvh.node_buffer().size() >= 48);
    assert!(bvh.triangle_buffer().size() >= 64);
}

#[test]
fn build_boundary_face_counts_have_expected_tree_shape() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    for face_count in [1u32, 2, 4, 5, 9, 63, 64, 65] {
        let mesh = fan_mesh(face_count);
        let data = GpuMeshData::upload(&ctx, &mesh).expect("upload");
        let bvh = GpuBvh::build(&ctx, &data).expect("build");
        let leaf_slots = expected_leaf_slots(face_count);
        assert_eq!(bvh.triangle_count(), face_count, "F={face_count}");
        assert_eq!(
            bvh.node_count(),
            2 * leaf_slots - 1,
            "F={face_count} P={leaf_slots}"
        );
        assert_eq!(bvh.aabb(), cpu_aabb(&mesh), "F={face_count}");
        assert!(
            bvh.build_stats().dispatches() > 0,
            "F={face_count} must record GPU dispatches"
        );
    }
}

#[test]
fn padded_leaves_for_f9_and_f65_are_empty_and_skipped() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    for face_count in [9u32, 65] {
        let mesh = fan_mesh(face_count);
        let (mut bvh, nodes, _) = build_bvh(&ctx, &mesh);
        let leaf_slots = expected_leaf_slots(face_count);
        let leaf_base = leaf_slots - 1;
        let mut padded = 0u32;
        for slot in 0..leaf_slots {
            let node = nodes[(leaf_base + slot) as usize];
            let start = slot * 4;
            assert_eq!(node.meta[2], 1, "F={face_count} slot={slot} leaf flag");
            assert_eq!(node.meta[3], 0, "F={face_count} slot={slot} pad");
            if start >= face_count {
                padded += 1;
                assert_eq!(node.meta[0], face_count, "F={face_count} slot={slot} start");
                assert_eq!(node.meta[1], 0, "F={face_count} slot={slot} count 0");
                assert_eq!(
                    node.min,
                    [f32::INFINITY, f32::INFINITY, f32::INFINITY, 0.0],
                    "F={face_count} slot={slot} empty min sentinel"
                );
                assert_eq!(
                    node.max,
                    [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0],
                    "F={face_count} slot={slot} empty max sentinel"
                );
                assert!(node_is_empty(&node));
            } else {
                let expected_count = 4.min(face_count - start);
                assert_eq!(node.meta[0], start, "F={face_count} slot={slot} start");
                assert_eq!(node.meta[1], expected_count, "F={face_count} slot={slot}");
                assert!(node.meta[0] + node.meta[1] <= face_count);
                assert!(!node_is_empty(&node));
            }
        }
        assert!(padded > 0, "F={face_count} must have padded leaves");
        if face_count == 9 {
            assert_eq!(padded, 1);
        }
        if face_count == 65 {
            assert_eq!(padded, 15);
        }

        let points = [
            [0.0, 0.0, 0.0],
            [50.0, -40.0, 30.0],
            [0.5, 0.5, 0.5],
            [-10.0, 0.25, 0.25],
            [1.0, 0.0, 0.0],
        ];
        let result = bvh
            .unsigned_distance(&points, DistanceOptions::default().with_uvw(true))
            .expect("query");
        assert_eq!(result.face_ids().len(), points.len());
        for (index, &face_id) in result.face_ids().iter().enumerate() {
            assert!(
                face_id < face_count,
                "F={face_count} point {index} returned padded face id {face_id}"
            );
            assert!(result.distances()[index].is_finite());
        }
        let uvw = result.uvw().expect("uvw requested");
        for (index, weights) in uvw.iter().enumerate() {
            assert!(
                weights.iter().all(|value| value.is_finite()),
                "F={face_count} uvw {index} finite"
            );
            let sum = weights[0] + weights[1] + weights[2];
            assert!(
                (sum - 1.0).abs() <= 1e-4,
                "F={face_count} uvw {index} sum {sum}"
            );
        }
    }
}

#[test]
fn internal_node_bounds_union_ignores_empty_children() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    for face_count in [9u32, 65] {
        let mesh = fan_mesh(face_count);
        let (bvh, nodes, triangles) = build_bvh(&ctx, &mesh);
        let leaf_slots = expected_leaf_slots(face_count);
        for index in (0..leaf_slots - 1).rev() {
            let node = nodes[index as usize];
            let left = nodes[node.meta[0] as usize];
            let right = nodes[node.meta[1] as usize];
            assert_eq!(node.meta[2], 0, "F={face_count} node {index} internal");
            assert_eq!(node.meta[3], 0, "F={face_count} node {index} pad");
            assert_eq!(node.meta[0], 2 * index + 1);
            assert_eq!(node.meta[1], 2 * index + 2);
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for child in [left, right] {
                if node_is_empty(&child) {
                    continue;
                }
                for axis in 0..3 {
                    min[axis] = min[axis].min(child.min[axis]);
                    max[axis] = max[axis].max(child.max[axis]);
                }
            }
            assert_eq!(node.min, [min[0], min[1], min[2], 0.0]);
            assert_eq!(node.max, [max[0], max[1], max[2], 0.0]);
            if node_is_empty(&node) {
                assert_eq!(node.min[0], f32::INFINITY);
                assert_eq!(node.max[0], f32::NEG_INFINITY);
            }
        }
        assert!(!node_is_empty(&nodes[0]), "F={face_count} root not empty");
        let mut tri_min = [f32::INFINITY; 3];
        let mut tri_max = [f32::NEG_INFINITY; 3];
        for triangle in &triangles {
            for vertex in [triangle.a, triangle.b, triangle.c] {
                for axis in 0..3 {
                    tri_min[axis] = tri_min[axis].min(vertex[axis]);
                    tri_max[axis] = tri_max[axis].max(vertex[axis]);
                }
            }
        }
        assert_eq!(bvh.aabb(), cpu_aabb(&mesh));
        assert_eq!([nodes[0].min[0], nodes[0].min[1], nodes[0].min[2]], tri_min);
        assert_eq!([nodes[0].max[0], nodes[0].max[1], nodes[0].max[2]], tri_max);
    }
}

#[test]
fn leaf_and_internal_bounds_match_server_geometry() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = fan_mesh(65);
    let (bvh, nodes, triangles) = build_bvh(&ctx, &mesh);
    let leaf_slots = expected_leaf_slots(65);
    for slot in 0..leaf_slots {
        let node = nodes[(leaf_slots - 1 + slot) as usize];
        if node_is_empty(&node) {
            continue;
        }
        let start = node.meta[0] as usize;
        let count = node.meta[1] as usize;
        assert_eq!(start, slot as usize * 4);
        assert_eq!(count, 4.min(65usize - start));
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for triangle in &triangles[start..start + count] {
            for vertex in [triangle.a, triangle.b, triangle.c] {
                for axis in 0..3 {
                    min[axis] = min[axis].min(vertex[axis]);
                    max[axis] = max[axis].max(vertex[axis]);
                }
            }
        }
        assert_eq!(node.min, [min[0], min[1], min[2], 0.0]);
        assert_eq!(node.max, [max[0], max[1], max[2], 0.0]);
    }
    assert_eq!(bvh.aabb(), cpu_aabb(&mesh));
}

#[test]
fn triangle_buffer_contains_all_face_ids_and_original_geometry() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = fan_mesh(65);
    let (bvh, _, triangles) = build_bvh(&ctx, &mesh);
    assert_eq!(triangles.len(), 65);
    let mut seen = [false; 65];
    for triangle in &triangles {
        let face_id = triangle.face[0];
        assert!((face_id as usize) < 65);
        assert!(!seen[face_id as usize], "face {face_id} duplicated");
        seen[face_id as usize] = true;
        assert_eq!(triangle.face[1..], [0, 0, 0]);
        assert_eq!(triangle.a[3], 0.0);
        assert_eq!(triangle.b[3], 0.0);
        assert_eq!(triangle.c[3], 0.0);
        let face = mesh.faces()[face_id as usize];
        for (actual, vertex_index) in [
            (triangle.a, face[0]),
            (triangle.b, face[1]),
            (triangle.c, face[2]),
        ] {
            let expected = mesh.positions()[vertex_index as usize];
            assert_eq!(&actual[..3], &expected[..]);
        }
    }
    assert!(seen.iter().all(|&value| value));
    assert_eq!(bvh.triangle_count(), 65);
}

#[test]
fn build_is_deterministic_across_repeated_runs() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = fan_mesh(65);
    let data = GpuMeshData::upload(&ctx, &mesh).expect("upload");
    let first = GpuBvh::build(&ctx, &data).expect("build 1");
    let first_nodes = read_nodes(&ctx, &first);
    let first_triangles = read_triangles(&ctx, &first);
    let second = GpuBvh::build(&ctx, &data).expect("build 2");
    let second_nodes = read_nodes(&ctx, &second);
    let second_triangles = read_triangles(&ctx, &second);
    assert_eq!(first.aabb(), second.aabb());
    assert_eq!(first.node_count(), second.node_count());
    assert_eq!(first.triangle_count(), second.triangle_count());
    assert_eq!(first.build_stats(), second.build_stats());
    assert_eq!(first_nodes, second_nodes);
    assert_eq!(first_triangles, second_triangles);
}

#[test]
fn equal_centroid_triangles_preserve_face_id_order() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let vertices = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let faces = vec![[0u32, 1, 2]; 5];
    let mesh = MeshData::new(vertices, faces).expect("mesh");
    let (_, _, triangles) = build_bvh(&ctx, &mesh);
    let face_ids: Vec<u32> = triangles.iter().map(|triangle| triangle.face[0]).collect();
    assert_eq!(face_ids, [0, 1, 2, 3, 4]);
}

#[test]
fn flat_zero_extent_axis_builds_and_queries() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .expect("flat mesh");
    let (mut bvh, _, _) = build_bvh(&ctx, &mesh);
    assert_eq!(bvh.aabb(), [[0.0, 0.0, 0.0], [2.0, 2.0, 0.0]]);
    let result = bvh
        .unsigned_distance(
            &[[0.5, 0.5, 1.5], [5.0, 5.0, 0.0]],
            DistanceOptions::default(),
        )
        .expect("query");
    assert!((result.distances()[0] - 1.5).abs() <= 1e-4);
    assert!((result.distances()[1] - 18.0f32.sqrt()).abs() <= 1e-4);
    assert_eq!(result.face_ids()[0], 0);
}

#[test]
fn build_rejects_empty_meshes() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let empty = MeshData::new(Vec::new(), Vec::new()).expect("empty mesh valid");
    let data = GpuMeshData::upload(&ctx, &empty).expect("upload empty");
    let err = match GpuBvh::build(&ctx, &data) {
        Err(err) => err,
        Ok(_) => panic!("empty mesh must fail"),
    };
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");

    let no_faces = MeshData::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], Vec::new())
        .expect("vertices without faces valid");
    let data = GpuMeshData::upload(&ctx, &no_faces).expect("upload no faces");
    let err = match GpuBvh::build(&ctx, &data) {
        Err(err) => err,
        Ok(_) => panic!("zero faces must fail"),
    };
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
}

#[test]
fn build_accepts_cube_and_records_gpu_work() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let data = GpuMeshData::upload(&ctx, &mesh).expect("upload");
    let bvh = GpuBvh::build(&ctx, &data).expect("build");
    assert_eq!(bvh.triangle_count(), 12);
    assert_eq!(bvh.node_count(), 7);
    assert_eq!(bvh.aabb(), [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]);
    let stats = bvh.build_stats();
    assert!(stats.stages() >= 7, "stats {stats:?}");
    assert!(stats.dispatches() >= 24, "stats {stats:?}");
}

#[test]
fn build_reuses_shared_context_pipeline_cache() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let first_mesh = fan_mesh(9);
    let first_data = GpuMeshData::upload(&ctx, &first_mesh).expect("upload first");
    let mut first = GpuBvh::build(&ctx, &first_data).expect("first build");
    // Warm the unsigned-distance query pipeline used by other tests in this
    // binary so a concurrent query cannot grow the shared cache during the
    // second build.
    first
        .unsigned_distance(
            &[[0.0, 0.0, 1.0]],
            DistanceOptions::default().with_uvw(true),
        )
        .expect("warm query");
    let cache = ctx.pipeline_cache().expect("shared pipeline cache");
    let before = cache.cached_pipeline_count();
    let second_mesh = fan_mesh(65);
    let second_data = GpuMeshData::upload(&ctx, &second_mesh).expect("upload second");
    let second = GpuBvh::build(&ctx, &second_data).expect("second build");
    assert!(second.triangle_count() > first.triangle_count());
    assert_eq!(
        cache.cached_pipeline_count(),
        before,
        "second GpuBvh::build must reuse the shared context pipelines"
    );
}

#[test]
fn shared_gpu_context_is_reused_across_tests() {
    let first = gpu_context();
    let second = gpu_context();
    match (first, second) {
        (Some(first), Some(second)) => {
            assert_eq!(first.backend(), second.backend());
            assert_eq!(first.wgpu_backend(), second.wgpu_backend());
            assert_eq!(
                first.adapter_info().expect("adapter").name,
                second.adapter_info().expect("adapter").name
            );
            eprintln!(
                "shared GPU adapter: {}",
                first.adapter_info().expect("adapter").name
            );
        }
        (None, None) => {}
        _ => panic!("shared GPU context availability changed within one process"),
    }
}
