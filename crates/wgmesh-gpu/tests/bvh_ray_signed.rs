mod common;

use common::gpu_context;
use wgmesh_core::{
    Backend, DistanceOptions, DistanceResult, MeshData, RayTraceResult, SignedDistanceMode,
    SignedDistanceOptions, WgMeshError,
};
use wgmesh_cpu::bvh::MeshBvh;
use wgmesh_gpu::mesh::GpuMeshData;
use wgmesh_gpu::mesh::bvh::{BvhTriangle, GpuBvh};
use wgmesh_gpu::{BufferPool, GpuContext};

fn assert_close(actual: f32, expected: f32, what: &str) {
    assert!(
        actual.is_finite() || expected.is_finite(),
        "{what}: non-finite"
    );
    let diff = (actual - expected).abs();
    let abs_tol = 1e-4f32;
    let rel_tol = 1e-4f32 * expected.abs();
    assert!(
        diff <= abs_tol || diff <= rel_tol,
        "{what}: actual {actual} expected {expected} diff {diff}"
    );
}

fn sign_bit(value: f32) -> bool {
    value.to_bits() & 0x8000_0000 != 0
}

fn assert_signed_close(actual: f32, expected: f32, what: &str) {
    assert!(actual.is_finite(), "{what}: non-finite {actual}");
    assert_close(actual.abs(), expected.abs(), &format!("{what} magnitude"));
    if expected.abs() > 1e-3 {
        assert_eq!(
            sign_bit(actual),
            sign_bit(expected),
            "{what}: sign actual {actual} expected {expected}"
        );
    }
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

fn scaled_cube_mesh(scale: f32) -> MeshData {
    let base = cube_mesh();
    let positions: Vec<[f32; 3]> = base
        .positions()
        .iter()
        .map(|position| {
            [
                position[0] * scale,
                position[1] * scale,
                position[2] * scale,
            ]
        })
        .collect();
    MeshData::new(positions, base.faces().to_vec()).expect("scaled cube is valid")
}

fn octahedron_mesh() -> MeshData {
    let positions = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let faces = vec![
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [0, 3, 5],
        [3, 1, 5],
        [1, 2, 5],
        [2, 0, 5],
    ];
    MeshData::new(positions, faces).expect("octahedron is valid")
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

fn square_mesh() -> MeshData {
    MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .expect("square is valid")
}

fn single_triangle_mesh() -> MeshData {
    MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .expect("triangle is valid")
}

fn x_plane_mesh(x: f32) -> MeshData {
    MeshData::new(
        vec![[x, 0.0, 0.0], [x, 1.0, 0.0], [x, 0.0, 1.0]],
        vec![[0, 1, 2]],
    )
    .expect("x plane is valid")
}

fn sharp_edge_mesh() -> MeshData {
    MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.03, 0.03, 0.0],
            [0.03, 0.09, 0.0],
            [0.09, 0.03, 0.0],
            [0.04, 0.04, 0.0],
            [0.04, 0.09, 0.0],
            [0.09, 0.04, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5], [6, 7, 8]],
    )
    .expect("sharp edge mesh is valid")
}

fn parallel_layer_mesh(offset_z: f32) -> MeshData {
    MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.03, 0.03, offset_z],
            [0.03, 0.09, offset_z],
            [0.09, 0.03, offset_z],
            [0.04, 0.04, offset_z],
            [0.04, 0.09, offset_z],
            [0.09, 0.04, offset_z],
        ],
        vec![[0, 1, 2], [3, 4, 5], [6, 7, 8]],
    )
    .expect("parallel layer mesh is valid")
}

fn build_bvh(ctx: &GpuContext, mesh: &MeshData) -> GpuBvh {
    let data = GpuMeshData::upload(ctx, mesh).expect("upload");
    GpuBvh::build(ctx, &data).expect("build")
}

fn cpu_bvh<'a>(mesh: &'a MeshData) -> MeshBvh<'a> {
    MeshBvh::build(mesh.as_flat_vertices(), mesh.as_flat_faces()).expect("cpu bvh")
}

fn check_rays_against_cpu(
    bvh: &mut GpuBvh,
    mesh: &MeshData,
    origins: &[[f32; 3]],
    directions: &[[f32; 3]],
    strict_face_ids: bool,
) -> RayTraceResult {
    let cpu = cpu_bvh(mesh);
    let expected = cpu.ray_trace(origins, directions).expect("cpu rays");
    let result = bvh.ray_trace(origins, directions).expect("gpu rays");
    assert_eq!(result.len(), origins.len());
    assert_eq!(result.face_ids().len(), origins.len());
    assert_eq!(result.depths().len(), origins.len());
    for (index, expected_hit) in expected.iter().enumerate() {
        let what = format!(
            "ray {index} origin {:?} direction {:?}",
            origins[index], directions[index]
        );
        let gpu_face = result.face_ids()[index];
        if strict_face_ids {
            assert_eq!(gpu_face, expected_hit.face_id, "{what}: face id");
        } else {
            assert_eq!(
                gpu_face.is_some(),
                expected_hit.face_id.is_some(),
                "{what}: hit parity"
            );
        }
        match expected_hit.face_id {
            Some(_) => {
                let depth = result.depths()[index];
                assert!(
                    (0.0..1000.0).contains(&depth),
                    "{what}: hit depth {depth} out of range"
                );
                assert_close(depth, expected_hit.depth, &format!("{what} depth"));
                for (axis, (actual, expected_axis)) in result.positions()[index]
                    .into_iter()
                    .zip(expected_hit.position)
                    .enumerate()
                {
                    assert_close(
                        actual,
                        expected_axis,
                        &format!("{what} position axis {axis}"),
                    );
                }
            }
            None => {
                assert_eq!(gpu_face, None, "{what}: miss face");
                assert_eq!(result.depths()[index], 1000.0, "{what}: miss depth exact");
                for (axis, (actual, expected_axis)) in result.positions()[index]
                    .into_iter()
                    .zip(expected_hit.position)
                    .enumerate()
                {
                    assert_close(
                        actual,
                        expected_axis,
                        &format!("{what} miss position axis {axis}"),
                    );
                }
            }
        }
    }
    result
}

fn check_signed_against_cpu(
    bvh: &mut GpuBvh,
    mesh: &MeshData,
    points: &[[f32; 3]],
    mode: SignedDistanceMode,
    strict_face_ids: bool,
) -> DistanceResult {
    let cpu = cpu_bvh(mesh);
    let expected = cpu.signed_distance(points, mode).expect("cpu signed");
    let options = SignedDistanceOptions::default()
        .with_mode(mode)
        .with_uvw(true);
    let result = bvh.signed_distance(points, options).expect("gpu signed");
    assert_eq!(result.len(), points.len());
    assert_eq!(result.face_ids().len(), points.len());
    let uvw = result.uvw().expect("uvw requested");
    assert_eq!(uvw.len(), points.len());
    for (index, point) in points.iter().enumerate() {
        let what = format!("{mode:?} point {index} [{point:?}]");
        assert_signed_close(result.distances()[index], expected[index].distance, &what);
        let same_face = result.face_ids()[index] == expected[index].face_id;
        if strict_face_ids {
            assert_eq!(
                result.face_ids()[index],
                expected[index].face_id,
                "{what}: face id"
            );
        }
        let weights = uvw[index];
        assert!(
            weights.iter().all(|value| value.is_finite()),
            "{what}: non-finite uvw"
        );
        assert_close(
            weights[0] + weights[1] + weights[2],
            1.0,
            &format!("{what} uvw sum"),
        );
        if same_face {
            for axis in 0..3 {
                assert_close(
                    weights[axis],
                    expected[index].uvw[axis],
                    &format!("{what} uvw {axis}"),
                );
            }
        }
    }
    result
}

#[test]
fn cube_ray_hits_outside_and_inside_match_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let origins = [
        [-1.0, 0.25, 0.5],
        [2.0, 0.25, 0.5],
        [0.25, 2.0, 0.5],
        [0.25, 0.5, -1.0],
        [0.3, 0.25, 0.5],
        [0.3, 0.25, 0.5],
        [0.3, 0.25, 0.5],
        [0.3, 0.25, 0.5],
        [0.3, 0.25, 0.5],
        [0.3, 0.25, 0.5],
        [-1.0, 2.0, 2.0],
        [2.0, 2.0, 2.0],
    ];
    let directions = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ];
    let result = check_rays_against_cpu(&mut bvh, &mesh, &origins, &directions, true);
    for index in 0..10 {
        assert!(result.face_ids()[index].is_some(), "ray {index} must hit");
        assert!(result.depths()[index] > 0.0, "ray {index} depth positive");
    }
    assert_eq!(result.face_ids()[10], None);
    assert_eq!(result.face_ids()[11], None);
}

#[test]
fn ray_miss_sentinel_and_strict_1000_cap() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cube = cube_mesh();
    let mut cube_bvh = build_bvh(&ctx, &cube);
    let origins = [[-1.0, 2.0, 2.0], [-1.0, 0.5, 0.5]];
    let directions = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    let result = check_rays_against_cpu(&mut cube_bvh, &cube, &origins, &directions, true);
    for index in 0..2 {
        assert_eq!(result.face_ids()[index], None);
        assert_eq!(result.depths()[index], 1000.0);
        let expected_position = [
            origins[index][0] + 1000.0 * directions[index][0],
            origins[index][1] + 1000.0 * directions[index][1],
            origins[index][2] + 1000.0 * directions[index][2],
        ];
        for (axis, actual) in result.positions()[index].into_iter().enumerate() {
            assert_close(
                actual,
                expected_position[axis],
                &format!("miss {index} position axis {axis}"),
            );
            assert!(actual.is_finite());
        }
    }

    for (x, expect_hit) in [(999.0f32, true), (1000.0, false), (1001.0, false)] {
        let mesh = x_plane_mesh(x);
        let mut bvh = build_bvh(&ctx, &mesh);
        let origins = [[0.0, 0.25, 0.25]];
        let directions = [[1.0, 0.0, 0.0]];
        let result = check_rays_against_cpu(&mut bvh, &mesh, &origins, &directions, true);
        if expect_hit {
            assert_eq!(result.face_ids()[0], Some(0), "x={x}");
            assert_close(result.depths()[0], x, &format!("x={x} depth"));
            assert_close(result.positions()[0][0], x, &format!("x={x} position"));
        } else {
            assert_eq!(result.face_ids()[0], None, "x={x} strict cap");
            assert_eq!(result.depths()[0], 1000.0, "x={x} miss depth");
            assert_close(
                result.positions()[0][0],
                1000.0,
                &format!("x={x} miss position"),
            );
        }
    }
}

#[test]
fn ray_axis_parallel_grazing_and_parallel_face_rays() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let origins = [
        [0.25, 0.3, 0.5],
        [-1.0, 0.25, 0.5],
        [-1.0, 2.0, 0.5],
        [-1.0, 0.5, 0.0],
        [-1.0, 0.0, 0.5],
        [-1.0, 1.0, 0.5],
    ];
    let directions = [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ];
    let result = check_rays_against_cpu(&mut bvh, &mesh, &origins, &directions, false);
    assert!(result.face_ids()[0].is_some(), "axis-parallel ray must hit");
    assert!(
        result.face_ids()[1].is_some(),
        "zero-component ray must hit"
    );
    assert_eq!(
        result.face_ids()[2],
        None,
        "zero direction outside slab misses"
    );
    for index in 3..6 {
        let depth = result.depths()[index];
        assert!(depth.is_finite(), "grazing ray {index} depth finite");
        assert!(!depth.is_nan(), "grazing ray {index} depth not NaN");
    }
}

#[test]
fn ray_equal_t_tie_prefers_lower_face_id_visited_later() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut push_triangle = |vertices: [[f32; 3]; 3]| {
        let base = positions.len() as u32;
        positions.extend_from_slice(&vertices);
        faces.push([base, base + 1, base + 2]);
    };
    // Face 0: higher centroid (sorted later).
    push_triangle([[1.0, 0.2, 0.2], [1.0, 1.0, 0.2], [1.0, 0.2, 1.0]]);
    // Face 1: lower centroid (sorted earlier, in the earlier leaf).
    push_triangle([[1.0, 0.1, 0.1], [1.0, 0.9, 0.1], [1.0, 0.1, 0.9]]);
    // Filler triangles with the lowest Morton codes so the tied faces land
    // at sorted positions 3 and 4 (different leaves).
    push_triangle([[0.5, 0.01, 0.01], [0.5, 0.03, 0.01], [0.5, 0.01, 0.03]]);
    push_triangle([
        [0.5, 0.012, 0.012],
        [0.5, 0.032, 0.012],
        [0.5, 0.012, 0.032],
    ]);
    push_triangle([
        [0.5, 0.014, 0.014],
        [0.5, 0.034, 0.014],
        [0.5, 0.014, 0.034],
    ]);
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
        "face 1 must sort before face 0 ({pos1} vs {pos0})"
    );
    assert_ne!(pos1 / 4, pos0 / 4, "tied faces must be in different leaves");

    let origins = [[0.0, 0.25, 0.25]];
    let directions = [[1.0, 0.0, 0.0]];
    let result = check_rays_against_cpu(&mut bvh, &mesh, &origins, &directions, true);
    assert_eq!(result.face_ids()[0], Some(0));
    assert_close(result.depths()[0], 1.0, "tie depth");
}

#[test]
fn ray_extreme_finite_inputs_are_rejected_and_accepted() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let rejected = [
        ([f32::MAX, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [1.0e38, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [f32::MAX, 0.0, 0.0]),
        ([1.0e38, 1.0e38, 1.0e38], [1.0e38, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [1.0, 1.0e38, 1.0e38]),
        ([2.0e38, 0.0, 0.0], [4.0e35, 0.0, 0.0]),
        ([3.0e38, 0.0, 0.0], [1.0e36, 0.0, 0.0]),
    ];
    for (origin, direction) in rejected {
        let err = bvh
            .ray_trace(&[origin], &[direction])
            .expect_err("overflowing finite ray must fail");
        assert!(
            matches!(err, WgMeshError::InvalidInput(_)),
            "{origin:?} {direction:?}: {err}"
        );
    }

    let origins = [[-1.0, 2.0, 2.0], [f32::MAX, 0.0, 0.0]];
    let directions = [[1.0e30, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let result = check_rays_against_cpu(&mut bvh, &mesh, &origins, &directions, true);
    for index in 0..2 {
        assert_eq!(result.face_ids()[index], None);
        assert_eq!(result.depths()[index], 1000.0);
        for axis in 0..3 {
            assert!(result.positions()[index][axis].is_finite());
        }
    }

    let octahedron = octahedron_mesh();
    let mut octahedron_bvh = build_bvh(&ctx, &octahedron);
    let boundary = check_rays_against_cpu(
        &mut octahedron_bvh,
        &octahedron,
        &[[1.0e38, 0.0, 0.0]],
        &[[1.0, 0.0, 0.0]],
        true,
    );
    assert_eq!(boundary.face_ids(), &[None]);
    assert_eq!(boundary.depths(), &[1000.0]);
    assert!(
        boundary.positions()[0]
            .iter()
            .all(|value| value.is_finite())
    );
}

#[test]
fn ray_input_validation_errors() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let mismatch = bvh
        .ray_trace(&[[0.0, 0.0, 0.0]], &[])
        .expect_err("mismatched lengths");
    assert!(
        matches!(mismatch, WgMeshError::InvalidInput(_)),
        "{mismatch}"
    );
    let mismatch = bvh
        .ray_trace(&[], &[[1.0, 0.0, 0.0]])
        .expect_err("mismatched lengths");
    assert!(
        matches!(mismatch, WgMeshError::InvalidInput(_)),
        "{mismatch}"
    );
    let zero_dir = bvh
        .ray_trace(&[[0.0, 0.0, 0.0]], &[[0.0, 0.0, 0.0]])
        .expect_err("zero direction");
    assert!(
        matches!(zero_dir, WgMeshError::InvalidInput(_)),
        "{zero_dir}"
    );
    let bad_batches = [
        (
            vec![[0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0]],
            vec![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ),
        (
            vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            vec![[1.0, 0.0, 0.0], [0.0, f32::INFINITY, 0.0]],
        ),
        (
            vec![[0.0, 0.0, 0.0], [0.0, 0.0, f32::NEG_INFINITY]],
            vec![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ),
        (
            vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            vec![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ),
    ];
    for (origins, directions) in bad_batches {
        let err = bvh
            .ray_trace(&origins, &directions)
            .expect_err("bad batch must fail");
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    }
}

#[test]
fn ray_empty_query_returns_empty_with_zero_work() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let adapter_name = ctx.adapter_info().expect("adapter").name.clone();
    let result = bvh.ray_trace(&[], &[]).expect("empty rays");
    assert!(result.is_empty());
    assert!(result.positions().is_empty());
    assert!(result.face_ids().is_empty());
    assert!(result.depths().is_empty());
    let stats = result.stats();
    assert_eq!(stats.backend(), ctx.backend());
    assert!(matches!(stats.backend(), Backend::Gpu(_)));
    assert_eq!(stats.adapter_name(), Some(adapter_name.as_str()));
    assert_eq!(stats.stages(), 0);
    assert_eq!(stats.dispatches(), 0);
    let err = bvh
        .ray_trace(&[], &[[1.0, 0.0, 0.0]])
        .expect_err("mismatch with empty");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
}

#[test]
fn ray_workgroup_boundaries_63_64_65_and_stats() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let adapter_name = ctx.adapter_info().expect("adapter").name.clone();
    for count in [63usize, 64, 65] {
        let origins: Vec<[f32; 3]> = (0..count)
            .map(|index| {
                if index % 3 == 0 {
                    [-1.0, 2.0, 2.0]
                } else {
                    [-1.0, 0.25, 0.5]
                }
            })
            .collect();
        let directions: Vec<[f32; 3]> = vec![[1.0, 0.0, 0.0]; count];
        let result = check_rays_against_cpu(&mut bvh, &mesh, &origins, &directions, true);
        assert_eq!(result.len(), count);
        let stats = result.stats();
        assert_eq!(stats.backend(), ctx.backend());
        assert_eq!(stats.adapter_name(), Some(adapter_name.as_str()));
        assert_eq!(stats.stages(), 1);
        assert_eq!(stats.dispatches(), 1);
        for index in 0..count {
            assert_eq!(result.face_ids()[index].is_some(), index % 3 != 0);
        }
    }
}

#[test]
fn ray_determinism_repeated_and_batch_independent() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let origins = [
        [-1.0, 0.25, 0.5],
        [2.0, 0.25, 0.5],
        [-1.0, 2.0, 2.0],
        [0.3, 0.25, 0.5],
        [0.25, 0.5, -1.0],
    ];
    let directions = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let first = bvh.ray_trace(&origins, &directions).expect("first");
    let second = bvh.ray_trace(&origins, &directions).expect("second");
    assert_eq!(first.face_ids(), second.face_ids());
    for (a, b) in first.depths().iter().zip(second.depths().iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in first.positions().iter().zip(second.positions().iter()) {
        for axis in 0..3 {
            assert_eq!(a[axis].to_bits(), b[axis].to_bits());
        }
    }
    for index in 0..origins.len() {
        let single = bvh
            .ray_trace(&origins[index..index + 1], &directions[index..index + 1])
            .expect("single");
        assert_eq!(single.face_ids()[0], first.face_ids()[index]);
        assert_eq!(
            single.depths()[0].to_bits(),
            first.depths()[index].to_bits()
        );
        for axis in 0..3 {
            assert_eq!(
                single.positions()[0][axis].to_bits(),
                first.positions()[index][axis].to_bits()
            );
        }
    }
}

#[test]
fn watertight_cube_inside_outside_surface_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let robust = [
        [0.25, 0.3, 0.4],
        [0.75, 0.35, 0.6],
        [-1.0, 0.25, 0.5],
        [2.0, 0.25, 0.5],
        [0.25, 2.0, 0.5],
        [0.25, 0.5, 2.0],
    ];
    let result = check_signed_against_cpu(
        &mut bvh,
        &mesh,
        &robust,
        SignedDistanceMode::Watertight,
        true,
    );
    for index in 0..2 {
        assert!(result.distances()[index] < 0.0, "inside {index} negative");
        let unsigned = bvh
            .unsigned_distance(&robust[index..index + 1], DistanceOptions::default())
            .expect("unsigned");
        assert_eq!(unsigned.face_ids()[0], result.face_ids()[index]);
        assert_close(
            result.distances()[index].abs(),
            unsigned.distances()[0],
            "signed magnitude equals unsigned",
        );
    }
    for index in 2..robust.len() {
        assert!(result.distances()[index] > 0.0, "outside {index} positive");
    }

    let surface = [
        [0.25, 0.4, 0.0],
        [1.0, 0.3, 0.6],
        [0.5, 0.0, 0.25],
        [0.5, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.0],
    ];
    let result = check_signed_against_cpu(
        &mut bvh,
        &mesh,
        &surface,
        SignedDistanceMode::Watertight,
        false,
    );
    for index in 0..3 {
        assert!(
            result.distances()[index].abs() <= 1e-5,
            "surface point {index} distance {}",
            result.distances()[index]
        );
    }
    for index in 3..surface.len() {
        assert!(
            result.distances()[index].abs() <= 1e-5,
            "edge/vertex point {index} distance {}",
            result.distances()[index]
        );
    }
}

#[test]
fn watertight_octahedron_and_torus_match_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let octa = octahedron_mesh();
    let mut octa_bvh = build_bvh(&ctx, &octa);
    let octa_points = [
        [0.2, 0.1, -0.3],
        [-0.1, 0.2, 0.2],
        [0.5, 0.5, 0.5],
        [1.5, 0.0, 0.0],
        [-2.0, 1.0, 0.0],
    ];
    let result = check_signed_against_cpu(
        &mut octa_bvh,
        &octa,
        &octa_points,
        SignedDistanceMode::Watertight,
        true,
    );
    assert!(result.distances()[0] < 0.0);
    assert!(result.distances()[1] < 0.0);
    for index in 2..octa_points.len() {
        assert!(result.distances()[index] > 0.0, "octa outside {index}");
    }

    let torus = torus_mesh(12, 8);
    let mut torus_bvh = build_bvh(&ctx, &torus);
    let torus_points = [
        [1.15, 0.1, 0.05],
        [0.0, -1.15, 0.08],
        [0.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [0.0, 0.0, 1.5],
    ];
    let result = check_signed_against_cpu(
        &mut torus_bvh,
        &torus,
        &torus_points,
        SignedDistanceMode::Watertight,
        false,
    );
    assert!(result.distances()[0] < 0.0, "torus inside tube");
    assert!(result.distances()[1] < 0.0, "torus inside tube 2");
    for index in 2..torus_points.len() {
        assert!(result.distances()[index] > 0.0, "torus outside {index}");
    }
}

#[test]
fn watertight_edge_vertex_and_unit_normal_averaging() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cube = cube_mesh();
    let mut cube_bvh = build_bvh(&ctx, &cube);
    let cube_points = [
        [-0.01, -0.01, -0.01],
        [0.02, 0.03, 0.04],
        [-0.01, 0.0, 0.0],
        [0.01, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.0],
    ];
    let result = check_signed_against_cpu(
        &mut cube_bvh,
        &cube,
        &cube_points,
        SignedDistanceMode::Watertight,
        false,
    );
    assert!(result.distances()[0] > 0.0, "outside near vertex");
    assert!(result.distances()[1] < 0.0, "inside near vertex");

    let sharp = sharp_edge_mesh();
    let mut sharp_bvh = build_bvh(&ctx, &sharp);
    let points = [[0.05, 0.05, 0.0005], [0.05, 0.05, -0.0005]];
    let result = check_signed_against_cpu(
        &mut sharp_bvh,
        &sharp,
        &points,
        SignedDistanceMode::Watertight,
        true,
    );
    assert_eq!(result.face_ids(), &[0, 0]);
    assert!(
        result.distances()[0] < 0.0,
        "unit normal average must flip above-plane sign: {}",
        result.distances()[0]
    );
    assert!(
        result.distances()[1] > 0.0,
        "unit normal average must flip below-plane sign: {}",
        result.distances()[1]
    );
}

#[test]
fn watertight_nearby_normal_threshold_inclusion() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let near = parallel_layer_mesh(0.0009);
    let mut near_bvh = build_bvh(&ctx, &near);
    let points = [[0.05, 0.05, -0.01]];
    let near_result = check_signed_against_cpu(
        &mut near_bvh,
        &near,
        &points,
        SignedDistanceMode::Watertight,
        true,
    );
    assert_eq!(near_result.face_ids(), &[0]);
    assert!(
        near_result.distances()[0] > 0.0,
        "nearby reversed layer must flip sign to positive: {}",
        near_result.distances()[0]
    );
    assert_close(near_result.distances()[0], 0.01, "near distance");

    let far = parallel_layer_mesh(0.0011);
    let mut far_bvh = build_bvh(&ctx, &far);
    let far_result = check_signed_against_cpu(
        &mut far_bvh,
        &far,
        &points,
        SignedDistanceMode::Watertight,
        true,
    );
    assert_eq!(far_result.face_ids(), &[0]);
    assert!(
        far_result.distances()[0] < 0.0,
        "outside-threshold layer must be excluded: {}",
        far_result.distances()[0]
    );
    assert_close(far_result.distances()[0], -0.01, "far distance");
}

#[test]
fn watertight_degenerate_and_no_valid_normal_fallback() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mixed = MeshData::new(
        vec![
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [12.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [1.0, 10.0, 0.0],
            [0.0, 11.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .expect("mixed mesh");
    let mut bvh = build_bvh(&ctx, &mixed);
    let points = [
        [11.0, 0.5, 0.0],
        [11.0, -0.5, 0.0],
        [0.2, 10.2, 0.1],
        [0.2, 10.2, -0.1],
    ];
    let result = check_signed_against_cpu(
        &mut bvh,
        &mixed,
        &points,
        SignedDistanceMode::Watertight,
        true,
    );
    assert!(result.distances()[0] > 0.0, "degenerate no-normal positive");
    assert!(
        result.distances()[1] > 0.0,
        "degenerate no-normal positive 2"
    );
    assert_close(result.distances()[0], 0.5, "degenerate distance");
    assert_close(result.distances()[1], 0.5, "degenerate distance 2");
    assert!(result.distances()[2] > 0.0, "valid face positive side");
    assert!(result.distances()[3] < 0.0, "valid face negative side");
    assert_eq!(result.face_ids()[2], 1);
    assert_eq!(result.face_ids()[3], 1);

    let all_degenerate = MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .expect("all-degenerate mesh");
    let mut bvh = build_bvh(&ctx, &all_degenerate);
    let points = [[0.5, 0.0, 0.5], [0.5, 0.0, -0.5], [0.5, 0.5, 0.5]];
    let result = check_signed_against_cpu(
        &mut bvh,
        &all_degenerate,
        &points,
        SignedDistanceMode::Watertight,
        false,
    );
    for index in 0..points.len() {
        let distance = result.distances()[index];
        assert!(distance.is_finite(), "point {index} finite");
        assert!(
            !sign_bit(distance),
            "point {index} positive fallback {distance}"
        );
    }
    assert_close(result.distances()[0], 0.5, "degenerate line distance");
    assert_close(result.distances()[1], 0.5, "degenerate line distance 2");
    assert_eq!(result.face_ids()[2], 0);
}

#[test]
fn watertight_signed_zero_sign_bits() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = single_triangle_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let cpu = cpu_bvh(&mesh);
    let points = [
        [-0.0, -0.0, -0.0],
        [0.0, 0.0, 0.0],
        [-0.0, 0.0, 0.0],
        [0.2, 0.2, 0.01],
        [0.2, 0.2, -0.01],
    ];
    let expected = cpu
        .signed_distance(&points, SignedDistanceMode::Watertight)
        .expect("cpu signed");
    let result = bvh
        .signed_distance(&points, SignedDistanceOptions::default())
        .expect("gpu signed");
    for (index, expected_hit) in expected.iter().enumerate().take(3) {
        assert_eq!(
            result.distances()[index].to_bits(),
            expected_hit.distance.to_bits(),
            "point {index} zero sign bits"
        );
        assert_eq!(result.distances()[index], 0.0, "point {index} magnitude");
    }
    assert_eq!(
        result.distances()[0].to_bits(),
        (-0.0f32).to_bits(),
        "negative-zero side must copy sign bit"
    );
    assert_eq!(result.distances()[1].to_bits(), 0.0f32.to_bits());
    assert!(sign_bit(result.distances()[3]) == sign_bit(expected[3].distance));
    assert!(!sign_bit(result.distances()[3]));
    assert!(sign_bit(result.distances()[4]) == sign_bit(expected[4].distance));
    assert!(sign_bit(result.distances()[4]));
    assert_close(result.distances()[3], 0.01, "above plane");
    assert_close(result.distances()[4], -0.01, "below plane");
}

#[test]
fn watertight_equal_distance_tie_cross_leaf_keeps_lower_face_id() {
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
    assert!(pos1 < pos0, "face 1 must sort before face 0");
    assert_ne!(pos1 / 4, pos0 / 4, "tied faces must be in different leaves");

    let points = [[0.0, 0.25, 0.25]];
    let result = check_signed_against_cpu(
        &mut bvh,
        &mesh,
        &points,
        SignedDistanceMode::Watertight,
        true,
    );
    assert_eq!(result.face_ids(), &[0]);
    assert_close(result.distances()[0], -1.0, "tie signed distance");
    assert!(result.distances()[0] < 0.0);
}

#[test]
fn raystab_cube_inside_outside_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let points = [
        [0.3, 0.25, 0.5],
        [0.65, 0.5, 0.35],
        [0.5, 0.3, 0.7],
        [-1.0, 0.5, 0.5],
        [2.0, 0.3, 0.5],
        [0.25, 2.0, 0.5],
        [0.25, 0.5, -1.0],
    ];
    let result =
        check_signed_against_cpu(&mut bvh, &mesh, &points, SignedDistanceMode::RayStab, true);
    for index in 0..3 {
        assert!(result.distances()[index] < 0.0, "cube inside {index}");
    }
    for index in 3..points.len() {
        assert!(result.distances()[index] > 0.0, "cube outside {index}");
    }
    let unsigned = bvh
        .unsigned_distance(&points, DistanceOptions::default().with_uvw(true))
        .expect("unsigned");
    assert_eq!(result.face_ids(), unsigned.face_ids());
    for index in 0..points.len() {
        assert_close(
            result.distances()[index].abs(),
            unsigned.distances()[index],
            "raystab magnitude equals unsigned",
        );
    }
}

#[test]
fn raystab_octahedron_and_torus_signs_match_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let octa = octahedron_mesh();
    let mut octa_bvh = build_bvh(&ctx, &octa);
    let octa_points = [
        [0.2, 0.1, -0.3],
        [-0.1, 0.2, 0.2],
        [0.5, 0.5, 0.5],
        [1.5, 0.0, 0.0],
        [-2.0, 1.0, 0.0],
    ];
    let result = check_signed_against_cpu(
        &mut octa_bvh,
        &octa,
        &octa_points,
        SignedDistanceMode::RayStab,
        false,
    );
    assert!(result.distances()[0] < 0.0);
    assert!(result.distances()[1] < 0.0);
    for index in 2..octa_points.len() {
        assert!(result.distances()[index] > 0.0, "octa outside {index}");
    }

    let torus = torus_mesh(12, 8);
    let mut torus_bvh = build_bvh(&ctx, &torus);
    let torus_points = [
        [1.15, 0.1, 0.05],
        [0.0, -1.15, 0.08],
        [0.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [0.0, 0.0, 1.5],
    ];
    let result = check_signed_against_cpu(
        &mut torus_bvh,
        &torus,
        &torus_points,
        SignedDistanceMode::RayStab,
        false,
    );
    assert!(result.distances()[0] < 0.0, "torus inside tube");
    assert!(result.distances()[1] < 0.0, "torus inside tube 2");
    for index in 2..torus_points.len() {
        assert!(result.distances()[index] > 0.0, "torus outside {index}");
    }
}

#[test]
fn raystab_open_square_and_plane_are_positive() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let square = square_mesh();
    let mut square_bvh = build_bvh(&ctx, &square);
    let points = [
        [0.5, 0.5, 0.5],
        [0.5, 0.5, -0.5],
        [2.0, 2.0, 2.0],
        [0.2, 0.8, 0.05],
    ];
    let result = check_signed_against_cpu(
        &mut square_bvh,
        &square,
        &points,
        SignedDistanceMode::RayStab,
        false,
    );
    for index in 0..points.len() {
        assert!(result.distances()[index] > 0.0, "open square {index}");
    }
    let unsigned = square_bvh
        .unsigned_distance(&points, DistanceOptions::default())
        .expect("unsigned");
    for index in 0..points.len() {
        assert_close(
            result.distances()[index],
            unsigned.distances()[index],
            "open square magnitude",
        );
    }

    let triangle = single_triangle_mesh();
    let mut triangle_bvh = build_bvh(&ctx, &triangle);
    let points = [[0.2, 0.2, 0.3], [0.2, 0.2, -0.3], [-1.0, 0.5, 0.1]];
    let result = check_signed_against_cpu(
        &mut triangle_bvh,
        &triangle,
        &points,
        SignedDistanceMode::RayStab,
        false,
    );
    for index in 0..points.len() {
        assert!(result.distances()[index] > 0.0, "open triangle {index}");
    }
}

#[test]
fn raystab_deterministic_and_batch_independent() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let points = [
        [0.3, 0.25, 0.5],
        [-1.0, 0.5, 0.5],
        [2.0, 0.3, 0.5],
        [0.65, 0.5, 0.35],
    ];
    let options = SignedDistanceOptions::default().with_mode(SignedDistanceMode::RayStab);
    let first = bvh.signed_distance(&points, options).expect("first");
    let second = bvh.signed_distance(&points, options).expect("second");
    assert_eq!(first.face_ids(), second.face_ids());
    for (a, b) in first.distances().iter().zip(second.distances().iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for index in 0..points.len() {
        let single = bvh
            .signed_distance(&points[index..index + 1], options)
            .expect("single");
        assert_eq!(single.face_ids()[0], first.face_ids()[index]);
        assert_eq!(
            single.distances()[0].to_bits(),
            first.distances()[index].to_bits()
        );
    }
    let unsigned = bvh
        .unsigned_distance(&points, DistanceOptions::default())
        .expect("unsigned");
    for index in 0..points.len() {
        assert_close(
            first.distances()[index].abs(),
            unsigned.distances()[index],
            "deterministic magnitude",
        );
    }
}

#[test]
fn watertight_large_coordinate_cube_closest_normal_fallback_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    // At large coordinates, f32 barycentric reconstruction can place the
    // closest-point sample outside the leaf AABB, so the thresholded normal
    // traversal prunes the closest face and leaves no triangle in the
    // accumulation. The valid closest normal alone must provide the fallback
    // sign, matching the CPU reference.
    for scale in [1.0e5f32, 1.0e6f32] {
        let mesh = scaled_cube_mesh(scale);
        let mut bvh = build_bvh(&ctx, &mesh);
        let points = [
            [0.3 * scale, 0.2 * scale, 0.999 * scale],
            [0.3 * scale, 0.2 * scale, 0.001 * scale],
            [0.999 * scale, 0.3 * scale, 0.2 * scale],
            [0.3 * scale, 0.5 * scale, 0.5 * scale],
        ];
        let result = check_signed_against_cpu(
            &mut bvh,
            &mesh,
            &points,
            SignedDistanceMode::Watertight,
            true,
        );
        for (index, distance) in result.distances().iter().enumerate() {
            assert!(
                *distance < 0.0,
                "scale {scale} point {index}: interior distance must be negative, got {distance}"
            );
        }
    }
}

#[test]
fn signed_uvw_optional_and_empty_queries() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    let adapter_name = ctx.adapter_info().expect("adapter").name.clone();
    let points = [[0.3, 0.25, 0.5], [-1.0, 0.25, 0.5], [0.25, 0.5, 2.0]];
    for mode in [SignedDistanceMode::Watertight, SignedDistanceMode::RayStab] {
        let without = bvh
            .signed_distance(&points, SignedDistanceOptions::default().with_mode(mode))
            .expect("without uvw");
        assert!(without.uvw().is_none());
        let with = bvh
            .signed_distance(
                &points,
                SignedDistanceOptions::default()
                    .with_mode(mode)
                    .with_uvw(true),
            )
            .expect("with uvw");
        let uvw = with.uvw().expect("uvw requested");
        assert_eq!(uvw.len(), points.len());
        for (a, b) in without.distances().iter().zip(with.distances().iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(without.face_ids(), with.face_ids());
        for weights in uvw {
            assert_close(weights[0] + weights[1] + weights[2], 1.0, "uvw sum");
        }

        for return_uvw in [false, true] {
            let empty = bvh
                .signed_distance(
                    &[],
                    SignedDistanceOptions::default()
                        .with_mode(mode)
                        .with_uvw(return_uvw),
                )
                .expect("empty signed");
            assert!(empty.is_empty());
            assert!(empty.distances().is_empty());
            assert!(empty.face_ids().is_empty());
            if return_uvw {
                assert_eq!(empty.uvw().expect("uvw"), &[] as &[[f32; 3]]);
            } else {
                assert!(empty.uvw().is_none());
            }
            let stats = empty.stats();
            assert_eq!(stats.backend(), ctx.backend());
            assert_eq!(stats.adapter_name(), Some(adapter_name.as_str()));
            assert_eq!(stats.stages(), 0);
            assert_eq!(stats.dispatches(), 0);
        }
    }
}

#[test]
fn signed_nonfinite_points_are_rejected() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    for mode in [SignedDistanceMode::Watertight, SignedDistanceMode::RayStab] {
        let options = SignedDistanceOptions::default().with_mode(mode);
        for point in [
            [f32::NAN, 0.0, 0.0],
            [0.0, f32::INFINITY, 0.0],
            [0.0, 0.0, f32::NEG_INFINITY],
        ] {
            let err = bvh
                .signed_distance(&[point], options)
                .expect_err("non-finite point must fail");
            assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
        }
        let err = bvh
            .signed_distance(&[[0.3, 0.25, 0.5], [0.5, f32::NAN, 0.5]], options)
            .expect_err("mixed non-finite point must fail");
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    }
}

#[test]
fn signed_workgroup_boundaries_63_64_65_match_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube_mesh();
    let mut bvh = build_bvh(&ctx, &mesh);
    for count in [63usize, 64, 65] {
        let points: Vec<[f32; 3]> = (0..count)
            .map(|index| {
                if index % 2 == 0 {
                    let t = index as f32;
                    [
                        -1.0 + (t * 0.3).sin() * 0.5,
                        0.3 + (t * 0.7).cos() * 0.5,
                        0.4 + (t * 0.2).sin() * 0.4,
                    ]
                } else {
                    [0.3, 0.25, 0.5]
                }
            })
            .collect();
        for mode in [SignedDistanceMode::Watertight, SignedDistanceMode::RayStab] {
            let result = check_signed_against_cpu(&mut bvh, &mesh, &points, mode, false);
            assert_eq!(result.len(), count);
            assert_eq!(result.stats().stages(), 1);
            assert_eq!(result.stats().dispatches(), 1);
        }
    }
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

    let ray = bvh
        .ray_trace(&[[-1.0, 0.25, 0.5]], &[[1.0, 0.0, 0.0]])
        .expect("ray");
    let stats = ray.stats();
    assert_eq!(stats.backend(), ctx.backend());
    assert_eq!(stats.adapter_name(), Some(adapter_name.as_str()));
    assert_eq!(stats.stages(), 1);
    assert_eq!(stats.dispatches(), 1);

    for mode in [SignedDistanceMode::Watertight, SignedDistanceMode::RayStab] {
        let result = bvh
            .signed_distance(
                &[[0.3, 0.25, 0.5], [-1.0, 0.25, 0.5]],
                SignedDistanceOptions::default().with_mode(mode),
            )
            .expect("signed");
        let stats = result.stats();
        assert_eq!(stats.backend(), ctx.backend());
        assert_eq!(stats.adapter_name(), Some(adapter_name.as_str()));
        assert_eq!(stats.stages(), 1);
        assert_eq!(stats.dispatches(), 1);
    }
}
