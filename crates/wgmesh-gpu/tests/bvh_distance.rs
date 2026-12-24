mod common;

use common::gpu_context;
use wgmesh_core::{Backend, DistanceOptions, MeshData, WgMeshError};
use wgmesh_cpu::bvh::MeshBvh;
use wgmesh_gpu::mesh::GpuMeshData;
use wgmesh_gpu::mesh::bvh::{BvhTriangle, GpuBvh};
use wgmesh_gpu::{BufferPool, GpuContext};

fn assert_close(actual: f32, expected: f32, what: &str) {
    let diff = (actual - expected).abs();
    let abs_tol = 1e-4f32;
    let rel_tol = 1e-4f32 * expected.abs();
    assert!(
        diff <= abs_tol || diff <= rel_tol,
        "{what}: actual {actual} expected {expected} diff {diff}"
    );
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

fn tetra_mesh() -> MeshData {
    MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
    .expect("tetra is valid")
}

fn torus_mesh(major: u32, minor: u32) -> MeshData {
    let major_radius = 1.0f32;
    let minor_radius = 0.35f32;
    let mut positions = Vec::with_capacity((major * minor) as usize);
    for i in 0..major {
        let theta = std::f32::consts::TAU * i as f32 / major as f32;
        for j in 0..minor {
            let phi = std::f32::consts::TAU * j as f32 / minor as f32;
            let ring = major_radius + minor_radius * phi.cos();
            positions.push([
                ring * theta.cos(),
                ring * theta.sin(),
                minor_radius * phi.sin(),
            ]);
        }
    }
    let mut faces = Vec::with_capacity((major * minor * 2) as usize);
    for i in 0..major {
        let next_i = (i + 1) % major;
        for j in 0..minor {
            let next_j = (j + 1) % minor;
            let a = i * minor + j;
            let b = next_i * minor + j;
            let c = next_i * minor + next_j;
            let d = i * minor + next_j;
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
    }
    MeshData::new(positions, faces).expect("torus is valid")
}

fn build_bvh(ctx: &GpuContext, mesh: &MeshData) -> GpuBvh {
    let data = GpuMeshData::upload(ctx, mesh).expect("upload");
    GpuBvh::build(ctx, &data).expect("build")
}

fn check_points_against_cpu(
    ctx: &GpuContext,
    mesh: &MeshData,
    points: &[[f32; 3]],
    strict_face_ids: bool,
) -> wgmesh_core::DistanceResult {
    let mut bvh = build_bvh(ctx, mesh);
    let cpu = MeshBvh::build(mesh.as_flat_vertices(), mesh.as_flat_faces()).expect("cpu bvh");
    let expected = cpu.closest_points(points);
    let result = bvh
        .unsigned_distance(points, DistanceOptions::default().with_uvw(true))
        .expect("gpu query");
    assert_eq!(result.distances().len(), points.len());
    assert_eq!(result.face_ids().len(), points.len());
    let uvw = result.uvw().expect("uvw requested");
    assert_eq!(uvw.len(), points.len());
    for (index, point) in points.iter().enumerate() {
        let cpu_hit = expected[index];
        let actual_distance = result.distances()[index];
        assert_close(
            actual_distance,
            cpu_hit.unsigned_distance,
            &format!("point {index} [{point:?}]"),
        );
        let same_face = result.face_ids()[index] == cpu_hit.tri_id;
        if strict_face_ids {
            assert_eq!(
                result.face_ids()[index],
                cpu_hit.tri_id,
                "point {index} [{point:?}] face id"
            );
        }
        let weights = uvw[index];
        if same_face {
            for axis in 0..3 {
                assert_close(
                    weights[axis],
                    cpu_hit.uvw[axis],
                    &format!("point {index} uvw"),
                );
            }
        }
        let sum = weights[0] + weights[1] + weights[2];
        assert_close(sum, 1.0, &format!("point {index} uvw sum"));
        let face = mesh.faces()[result.face_ids()[index] as usize];
        let mut reconstructed = [0.0f32; 3];
        for (weight, vertex) in weights.iter().zip(face.iter()) {
            let position = mesh.positions()[*vertex as usize];
            for axis in 0..3 {
                reconstructed[axis] += weight * position[axis];
            }
        }
        let mut reconstructed_distance_sq = 0.0f32;
        for axis in 0..3 {
            let delta = reconstructed[axis] - point[axis];
            reconstructed_distance_sq += delta * delta;
        }
        assert_close(
            reconstructed_distance_sq.sqrt(),
            actual_distance,
            &format!("point {index} reconstructed distance"),
        );
        if same_face {
            for axis in 0..3 {
                assert_close(
                    reconstructed[axis],
                    cpu_hit.position[axis],
                    &format!("point {index} position axis {axis}"),
                );
            }
        }
    }
    result
}

#[test]
fn cube_distance_matches_cpu_oracle() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let points = [
        [0.2, 0.3, 0.4],
        [2.0, 1.3, 0.4],
        [0.6, 1.8, 0.4],
        [-0.5, 0.2, 0.4],
        [0.3, 0.5, -0.7],
        [1.6, 0.4, 0.3],
    ];
    check_points_against_cpu(&ctx, &mesh, &points, true);
}

#[test]
fn tetra_distance_matches_cpu_oracle() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = tetra_mesh();
    let points = [
        [0.05, 0.15, 0.2],
        [-0.5, 0.2, 0.2],
        [0.2, -0.4, 0.2],
        [0.2, 0.2, -0.3],
        [1.2, 0.2, 0.2],
    ];
    check_points_against_cpu(&ctx, &mesh, &points, true);
}

#[test]
fn torus_distance_matches_cpu_oracle() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = torus_mesh(12, 8);
    let mut points = Vec::new();
    for index in 0..20i32 {
        let t = index as f32;
        points.push([
            (t * 0.73).sin() * 1.7,
            (t * 1.17).cos() * 1.7,
            (t * 0.41).sin() * 0.9,
        ]);
    }
    points.push([0.1, -0.2, 0.3]);
    points.push([0.4, 0.2, 0.25]);
    check_points_against_cpu(&ctx, &mesh, &points, false);
}

#[test]
fn edge_and_vertex_queries_reconstruct_surface_points() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let points = [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [1.0, 1.0, 1.0],
        [0.0, 0.5, 1.0],
    ];
    let result = bvh
        .unsigned_distance(&points, DistanceOptions::default().with_uvw(true))
        .expect("query");
    let uvw = result.uvw().expect("uvw");
    for (index, point) in points.iter().enumerate() {
        assert_close(result.distances()[index], 0.0, &format!("point {index}"));
        let face = mesh.faces()[result.face_ids()[index] as usize];
        let weights = uvw[index];
        let sum = weights[0] + weights[1] + weights[2];
        assert_close(sum, 1.0, &format!("point {index} uvw sum"));
        for weight in weights {
            assert!(
                (-1e-4..=1.0 + 1e-4).contains(&weight),
                "point {index} weight {weight}"
            );
        }
        let mut reconstructed = [0.0f32; 3];
        for (weight, vertex) in weights.iter().zip(face.iter()) {
            let position = mesh.positions()[*vertex as usize];
            for axis in 0..3 {
                reconstructed[axis] += weight * position[axis];
            }
        }
        for axis in 0..3 {
            assert_close(
                reconstructed[axis],
                point[axis],
                &format!("point {index} axis {axis}"),
            );
        }
    }
}

#[test]
fn single_triangle_uvw_matches_barycentric_convention() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .expect("triangle");
    let mut bvh = build_bvh(&ctx, &mesh);
    let result = bvh
        .unsigned_distance(
            &[[0.2, 0.3, 1.0]],
            DistanceOptions::default().with_uvw(true),
        )
        .expect("query");
    assert_eq!(result.face_ids(), &[0]);
    assert_close(result.distances()[0], 1.0, "distance");
    let uvw = result.uvw().expect("uvw")[0];
    assert_close(uvw[0], 0.5, "u");
    assert_close(uvw[1], 0.2, "v");
    assert_close(uvw[2], 0.3, "w");
    let position = [
        uvw[0] * 0.0 + uvw[1] * 1.0 + uvw[2] * 0.0,
        uvw[0] * 0.0 + uvw[1] * 0.0 + uvw[2] * 1.0,
        0.0,
    ];
    assert_close(position[0], 0.2, "x");
    assert_close(position[1], 0.3, "y");
}

#[test]
fn cross_leaf_equal_distance_tie_keeps_lower_face_id() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut positions = vec![
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 1.0, 0.0],
        [-1.0, 0.0, 1.0],
    ];
    let mut faces = vec![[0u32, 1, 2], [3, 4, 5]];
    for index in 0..7u32 {
        let base = positions.len() as u32;
        let center_x = -1.0 + index as f32 * 0.25;
        positions.push([center_x, -10.0, 0.2]);
        positions.push([center_x + 0.15, -10.0, 0.2]);
        positions.push([center_x, -10.0, 0.35]);
        faces.push([base, base + 1, base + 2]);
    }
    let mesh = MeshData::new(positions, faces).expect("tie mesh");
    let data = GpuMeshData::upload(&ctx, &mesh).expect("upload");
    let mut bvh = GpuBvh::build(&ctx, &data).expect("build");
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let triangles = pool
        .readback::<BvhTriangle>(bvh.triangle_buffer(), bvh.triangle_count() as usize)
        .expect("triangles");
    let pos0 = triangles
        .iter()
        .position(|triangle| triangle.face[0] == 0)
        .expect("face 0");
    let pos1 = triangles
        .iter()
        .position(|triangle| triangle.face[0] == 1)
        .expect("face 1");
    assert!(
        pos1 < pos0,
        "face 1 must sort before face 0 (pos1 {pos1}, pos0 {pos0})"
    );
    assert_ne!(
        pos1 / 4,
        pos0 / 4,
        "tied faces must live in different leaves"
    );

    let result = bvh
        .unsigned_distance(
            &[[0.0, 0.25, 0.25]],
            DistanceOptions::default().with_uvw(true),
        )
        .expect("query");
    assert_eq!(result.face_ids(), &[0]);
    assert_close(result.distances()[0], 1.0, "tie distance");
    let uvw = result.uvw().expect("uvw")[0];
    assert_close(uvw[0] + uvw[1] + uvw[2], 1.0, "uvw sum");
}

#[test]
fn collinear_degenerate_triangle_returns_finite_distance_and_valid_uvw() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [1.0, 10.0, 0.0],
            [0.0, 11.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .expect("degenerate mesh");
    let mut bvh = build_bvh(&ctx, &mesh);
    let points = [[0.5, 0.5, 0.0], [1.5, 0.5, 0.0], [0.5, -0.5, 0.0]];
    let result = bvh
        .unsigned_distance(&points, DistanceOptions::default().with_uvw(true))
        .expect("query");
    let uvw = result.uvw().expect("uvw");
    for (index, point) in points.iter().enumerate() {
        assert!(result.distances()[index].is_finite(), "{point:?}");
        assert_close(result.distances()[index], 0.5, &format!("point {index}"));
        assert_eq!(result.face_ids()[index], 0, "point {index} degenerate face");
        let weights = uvw[index];
        assert!(weights.iter().all(|value| value.is_finite()), "{point:?}");
        assert_close(
            weights[0] + weights[1] + weights[2],
            1.0,
            &format!("point {index} uvw sum"),
        );
    }
}

#[test]
fn uvw_is_optional_and_omitted_by_default() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let points = [[0.2, 0.3, 0.4], [2.0, 1.3, 0.4]];
    let without = bvh
        .unsigned_distance(&points, DistanceOptions::default())
        .expect("without uvw");
    assert!(without.uvw().is_none());
    let with = bvh
        .unsigned_distance(&points, DistanceOptions::default().with_uvw(true))
        .expect("with uvw");
    assert_eq!(with.uvw().expect("uvw").len(), points.len());
    for (a, b) in without.distances().iter().zip(with.distances().iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(without.face_ids(), with.face_ids());
}

#[test]
fn empty_query_returns_empty_result_with_zero_work() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let adapter_name = ctx.adapter_info().expect("adapter").name.clone();
    for return_uvw in [false, true] {
        let result = bvh
            .unsigned_distance(&[], DistanceOptions::default().with_uvw(return_uvw))
            .expect("empty query");
        assert!(result.distances().is_empty());
        assert!(result.face_ids().is_empty());
        if return_uvw {
            assert_eq!(result.uvw().expect("uvw"), &[] as &[[f32; 3]]);
        } else {
            assert!(result.uvw().is_none());
        }
        let stats = result.stats();
        assert_eq!(stats.backend(), ctx.backend());
        assert_eq!(stats.adapter_name(), Some(adapter_name.as_str()));
        assert_eq!(stats.stages(), 0);
        assert_eq!(stats.dispatches(), 0);
    }
}

#[test]
fn non_finite_query_points_are_rejected() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let bad_points = [
        [f32::NAN, 0.0, 0.0],
        [0.0, f32::INFINITY, 0.0],
        [0.0, 0.0, f32::NEG_INFINITY],
    ];
    for point in bad_points {
        let err = bvh
            .unsigned_distance(&[point], DistanceOptions::default())
            .expect_err("non-finite point must fail");
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    }
    let err = bvh
        .unsigned_distance(
            &[[0.5, 0.5, 0.5], [0.25, f32::NAN, 0.5]],
            DistanceOptions::default(),
        )
        .expect_err("mixed non-finite point must fail");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
}

#[test]
fn repeated_queries_are_bitwise_identical() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let points = [
        [0.2, 0.3, 0.4],
        [2.0, 1.3, 0.4],
        [0.6, 1.8, 0.4],
        [-0.5, 0.2, 0.4],
        [0.3, 0.5, -0.7],
    ];
    let options = DistanceOptions::default().with_uvw(true);
    let first = bvh.unsigned_distance(&points, options).expect("first");
    let second = bvh.unsigned_distance(&points, options).expect("second");
    assert_eq!(first.face_ids(), second.face_ids());
    for (a, b) in first.distances().iter().zip(second.distances().iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let first_uvw = first.uvw().expect("uvw");
    let second_uvw = second.uvw().expect("uvw");
    for (a, b) in first_uvw.iter().zip(second_uvw.iter()) {
        for axis in 0..3 {
            assert_eq!(a[axis].to_bits(), b[axis].to_bits());
        }
    }
}

#[test]
fn workgroup_boundaries_63_64_65_match_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let cpu = MeshBvh::build(mesh.as_flat_vertices(), mesh.as_flat_faces()).expect("cpu bvh");
    for count in [63usize, 64, 65] {
        let points: Vec<[f32; 3]> = (0..count)
            .map(|index| {
                let t = index as f32;
                [
                    0.2 + (t * 0.07).sin() * 0.5,
                    0.3 + (t * 0.11).cos() * 0.5,
                    0.4 + (t * 0.05).sin() * 0.6,
                ]
            })
            .collect();
        let expected = cpu.closest_points(&points);
        let result = bvh
            .unsigned_distance(&points, DistanceOptions::default())
            .expect("query");
        assert_eq!(result.distances().len(), count);
        assert_eq!(result.stats().stages(), 1);
        assert_eq!(result.stats().dispatches(), 1);
        for (index, point) in points.iter().enumerate() {
            assert_close(
                result.distances()[index],
                expected[index].unsigned_distance,
                &format!("count {count} point {index} {point:?}"),
            );
        }
    }
}

#[test]
fn far_point_query_is_unbounded_and_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .expect("triangle");
    let points = [[1000.0, 1000.0, 1000.0], [5000.0, 0.0, 0.0]];
    let result = check_points_against_cpu(&ctx, &mesh, &points, true);
    assert!(result.distances()[0] > 1000.0);
    assert!(result.distances()[1] > 1000.0);
}

#[test]
fn query_stats_report_backend_adapter_and_single_dispatch() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    assert!(matches!(ctx.backend(), Backend::Gpu(_)));
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let adapter_name = ctx.adapter_info().expect("adapter").name.clone();
    let result = bvh
        .unsigned_distance(&[[0.2, 0.3, 0.4]], DistanceOptions::default())
        .expect("query");
    let stats = result.stats();
    assert_eq!(stats.backend(), ctx.backend());
    assert_eq!(stats.adapter_name(), Some(adapter_name.as_str()));
    assert_eq!(stats.stages(), 1);
    assert_eq!(stats.dispatches(), 1);
}
