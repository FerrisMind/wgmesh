mod common;

use std::sync::Mutex;

use common::{
    assert_caches, cpu_ctx, cube, gpu_context, gpu_context_with_max_workgroups, gpu_elapsed_limit,
    mesh_from, populate_caches, tetra, torus,
};
use wgmesh::{
    AdapterPreference, Backend, DistanceOptions, DistanceResult, GpuContext, Mesh, MeshData,
    RayTraceResult, RemeshOptions, SignedDistanceMode, SignedDistanceOptions, WgMeshError,
};

static LIMIT_LOCK: Mutex<()> = Mutex::new(());

type RayPair<'a> = (&'a [[f32; 3]], &'a [[f32; 3]]);
type RayCase<'a> = (
    &'a str,
    &'a [f32],
    &'a [u32],
    &'a [[f32; 3]],
    &'a [[f32; 3]],
    &'a [bool],
);
type DistanceCase<'a> = (&'a str, &'a [f32], &'a [u32], &'a [[f32; 3]]);

fn adapter_name(ctx: &GpuContext) -> String {
    match ctx.adapter_info() {
        Ok(info) => info.name.clone(),
        Err(err) => panic!("adapter info failed: {err}"),
    }
}

fn assert_cpu_stats(stats: &wgmesh::OpStats, label: &str) {
    assert_eq!(stats.backend(), Backend::Cpu, "{label}: backend");
    assert_eq!(stats.adapter_name(), None, "{label}: adapter");
    assert_eq!(stats.stages(), 1, "{label}: stages");
    assert_eq!(stats.dispatches(), 0, "{label}: dispatches");
}

fn assert_gpu_stats(ctx: &GpuContext, stats: &wgmesh::OpStats, label: &str, expect_work: bool) {
    assert!(
        matches!(stats.backend(), Backend::Gpu(_)),
        "{label}: expected GPU backend, got {:?}",
        stats.backend()
    );
    let adapter = adapter_name(ctx);
    assert!(!adapter.is_empty(), "{label}: adapter name empty");
    assert_eq!(
        stats.adapter_name(),
        Some(adapter.as_str()),
        "{label}: adapter"
    );
    if expect_work {
        assert!(stats.stages() > 0, "{label}: stages {}", stats.stages());
        assert!(
            stats.dispatches() > 0,
            "{label}: dispatches {}",
            stats.dispatches()
        );
        assert!(
            stats.dispatches() >= stats.stages(),
            "{label}: dispatches {} < stages {}",
            stats.dispatches(),
            stats.stages()
        );
    }
    assert!(
        stats.elapsed() <= gpu_elapsed_limit(&adapter),
        "{label}: elapsed {:?}",
        stats.elapsed()
    );
}

fn close(got: f32, want: f32, label: &str) {
    let tolerance = 1e-4 + want.abs() * 1e-4;
    assert!(
        (got - want).abs() <= tolerance,
        "{label}: got {got} want {want} tolerance {tolerance}"
    );
}

fn close_vec(got: [f32; 3], want: [f32; 3], label: &str) {
    for axis in 0..3 {
        close(got[axis], want[axis], &format!("{label} axis {axis}"));
    }
}

fn assert_ray_matches(cpu: &RayTraceResult, gpu: &RayTraceResult, label: &str) {
    assert_eq!(cpu.len(), gpu.len(), "{label}: length");
    assert_eq!(
        cpu.face_ids().len(),
        cpu.len(),
        "{label}: CPU face id length"
    );
    assert_eq!(
        gpu.face_ids().len(),
        gpu.len(),
        "{label}: GPU face id length"
    );
    for index in 0..cpu.len() {
        let label = format!("{label} ray {index}");
        assert_eq!(
            cpu.face_ids()[index],
            gpu.face_ids()[index],
            "{label}: face id"
        );
        match cpu.face_ids()[index] {
            None => {
                assert_eq!(cpu.depths()[index], 1000.0, "{label}: CPU miss depth");
                assert_eq!(gpu.depths()[index], 1000.0, "{label}: GPU miss depth");
                close_vec(
                    gpu.positions()[index],
                    cpu.positions()[index],
                    &format!("{label} miss position"),
                );
            }
            Some(_) => {
                assert!(
                    cpu.depths()[index] >= 0.0 && cpu.depths()[index] < 1000.0,
                    "{label}: CPU hit depth {}",
                    cpu.depths()[index]
                );
                assert!(
                    gpu.depths()[index] >= 0.0 && gpu.depths()[index] < 1000.0,
                    "{label}: GPU hit depth {}",
                    gpu.depths()[index]
                );
                close(
                    gpu.depths()[index],
                    cpu.depths()[index],
                    &format!("{label} depth"),
                );
                close_vec(
                    gpu.positions()[index],
                    cpu.positions()[index],
                    &format!("{label} position"),
                );
            }
        }
    }
}

fn assert_distance_matches(cpu: &DistanceResult, gpu: &DistanceResult, label: &str, signed: bool) {
    assert_eq!(cpu.len(), gpu.len(), "{label}: length");
    assert_eq!(cpu.face_ids(), gpu.face_ids(), "{label}: face ids");
    assert_eq!(
        cpu.uvw().is_some(),
        gpu.uvw().is_some(),
        "{label}: UVW presence"
    );
    for index in 0..cpu.len() {
        let label = format!("{label} point {index}");
        let cpu_distance = cpu.distances()[index];
        let gpu_distance = gpu.distances()[index];
        close(gpu_distance, cpu_distance, &format!("{label} distance"));
        if signed && cpu_distance.abs() > 1e-3 {
            assert_eq!(
                gpu_distance.is_sign_negative(),
                cpu_distance.is_sign_negative(),
                "{label}: sign ({gpu_distance} vs {cpu_distance})"
            );
        }
        if let (Some(cpu_uvw), Some(gpu_uvw)) = (cpu.uvw(), gpu.uvw()) {
            for axis in 0..3 {
                close(
                    gpu_uvw[index][axis],
                    cpu_uvw[index][axis],
                    &format!("{label} uvw axis {axis}"),
                );
            }
            let sum: f32 = gpu_uvw[index].iter().sum();
            assert!((sum - 1.0).abs() <= 1e-4, "{label}: GPU UVW sum {sum} != 1");
        }
    }
}

fn assert_distance_bitwise_equal(first: &DistanceResult, second: &DistanceResult, label: &str) {
    assert_eq!(first.len(), second.len(), "{label}: length");
    assert_eq!(first.face_ids(), second.face_ids(), "{label}: face ids");
    assert_eq!(
        first.uvw().is_some(),
        second.uvw().is_some(),
        "{label}: UVW presence"
    );
    for index in 0..first.len() {
        assert_eq!(
            first.distances()[index].to_bits(),
            second.distances()[index].to_bits(),
            "{label}: distance {index}"
        );
        if let (Some(a), Some(b)) = (first.uvw(), second.uvw()) {
            for axis in 0..3 {
                assert_eq!(
                    a[index][axis].to_bits(),
                    b[index][axis].to_bits(),
                    "{label}: uvw {index} axis {axis}"
                );
            }
        }
    }
}

fn assert_ray_bitwise_equal(first: &RayTraceResult, second: &RayTraceResult, label: &str) {
    assert_eq!(first.len(), second.len(), "{label}: length");
    assert_eq!(first.face_ids(), second.face_ids(), "{label}: face ids");
    for index in 0..first.len() {
        assert_eq!(
            first.depths()[index].to_bits(),
            second.depths()[index].to_bits(),
            "{label}: depth {index}"
        );
        for axis in 0..3 {
            assert_eq!(
                first.positions()[index][axis].to_bits(),
                second.positions()[index][axis].to_bits(),
                "{label}: position {index} axis {axis}"
            );
        }
    }
}

fn huge_triangle_mesh(vertex_count: usize) -> MeshData {
    assert!(vertex_count >= 3, "huge mesh needs at least three vertices");
    let mut positions = vec![[0.0f32; 3]; vertex_count];
    positions[0] = [0.0, 0.0, 0.0];
    positions[1] = [1.0, 0.0, 0.0];
    positions[2] = [0.0, 1.0, 0.0];
    match MeshData::new(positions, vec![[0, 1, 2]]) {
        Ok(data) => data,
        Err(err) => panic!("huge triangle mesh failed: {err}"),
    }
}

#[test]
fn cpu_ray_trace_cube_hit_miss_tie_and_axis_parallel() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    let origins = [
        [0.25, 0.6, 2.0],
        [0.5, 0.5, 0.5],
        [2.0, 2.0, 2.0],
        [-1.0, 0.25, 0.6],
        [0.25, -1.0, 0.6],
        [0.25, 0.6, -1.0],
    ];
    let directions = [
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let result = mesh.ray_trace(&origins, &directions).expect("edge_cpu_ray");
    assert_cpu_stats(result.stats(), "cube rays");
    assert_eq!(result.len(), origins.len());
    assert_eq!(
        result.face_ids(),
        &[Some(3), Some(2), None, Some(8), Some(5), Some(1)]
    );
    let expected_depths = [1.0f32, 0.5, 1000.0, 1.0, 1.0, 1.0];
    for (index, want) in expected_depths.iter().enumerate() {
        close(result.depths()[index], *want, &format!("depth {index}"));
    }
    close_vec(result.positions()[0], [0.25, 0.6, 1.0], "top hit");
    close_vec(result.positions()[1], [0.5, 0.5, 1.0], "equal-t tie hit");
    close_vec(result.positions()[2], [2.0, 2.0, 1002.0], "miss sentinel");
    close_vec(result.positions()[3], [0.0, 0.25, 0.6], "left hit");
    close_vec(result.positions()[4], [0.25, 0.0, 0.6], "front hit");
    close_vec(result.positions()[5], [0.25, 0.6, 0.0], "bottom hit");
}

#[test]
fn cpu_ray_trace_extreme_finite_output_bounds() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);

    let rejected: [RayPair; 8] = [
        (&[[f32::MAX, 0.0, 0.0]], &[[1.0, 0.0, 0.0]]),
        (&[[-f32::MAX, 0.0, 0.0]], &[[-1.0, 0.0, 0.0]]),
        (&[[0.0, 0.0, 0.0]], &[[0.0, f32::MAX, 0.0]]),
        (&[[1e38, 0.0, 0.0]], &[[1e38, 0.0, 0.0]]),
        (&[[0.0, 0.0, 0.0]], &[[f32::INFINITY, 0.0, 0.0]]),
        (&[[0.0, f32::NAN, 0.0]], &[[0.0, 0.0, 1.0]]),
        (&[[0.0, 0.0, 0.0]], &[[0.0, 0.0, 0.0]]),
        (&[[0.0, 0.0, 0.0]], &[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
    ];
    for (origins, directions) in rejected {
        let result = mesh.ray_trace(origins, directions);
        assert!(
            matches!(result, Err(WgMeshError::InvalidInput(_))),
            "expected InvalidInput, got {result:?}"
        );
    }

    // Finite boundary: 1e38 + 1000 * 1 is finite in f32 and accepted.
    let accepted = mesh
        .ray_trace(&[[1e38, 0.0, 0.0]], &[[1.0, 0.0, 0.0]])
        .expect("near-boundary finite ray");
    assert_eq!(accepted.face_ids(), &[None]);
    assert_eq!(accepted.depths(), &[1000.0]);
    assert!(
        accepted.positions()[0]
            .iter()
            .all(|value| value.is_finite())
    );

    let negative = mesh
        .ray_trace(&[[-1e38, 0.25, 0.6]], &[[1.0, 0.0, 0.0]])
        .expect("far finite miss ray");
    assert_eq!(negative.face_ids(), &[None]);
    assert!(
        negative.positions()[0]
            .iter()
            .all(|value| value.is_finite())
    );
}

#[test]
fn cpu_distance_cube_values_uvw_and_signed_zero() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    let points = [[0.2, 0.6, 0.7], [2.0, 2.0, 2.0]];

    let unsigned = mesh
        .unsigned_distance(&points, DistanceOptions::default())
        .expect("unsigned cube");
    assert_cpu_stats(unsigned.stats(), "unsigned cube");
    assert_eq!(unsigned.face_ids(), &[8, 2]);
    close(unsigned.distances()[0], 0.2, "inside unsigned distance");
    close(
        unsigned.distances()[1],
        3.0f32.sqrt(),
        "outside unsigned distance",
    );
    assert_eq!(unsigned.uvw(), None);

    let unsigned_uvw = mesh
        .unsigned_distance(&points, DistanceOptions::default().with_uvw(true))
        .expect("unsigned cube uvw");
    assert_cpu_stats(unsigned_uvw.stats(), "unsigned cube uvw");
    let uvw = unsigned_uvw.uvw().expect("uvw present");
    assert_eq!(uvw.len(), 2);
    close_vec(uvw[0], [0.3, 0.1, 0.6], "left face barycentric");
    let sum: f32 = uvw[0].iter().sum();
    assert!((sum - 1.0).abs() <= 1e-6, "uvw sum {sum}");

    let watertight = mesh
        .signed_distance(&points, SignedDistanceOptions::default())
        .expect("watertight cube");
    assert_cpu_stats(watertight.stats(), "watertight cube");
    assert_eq!(watertight.face_ids(), &[8, 2]);
    assert!(watertight.distances()[0] < 0.0);
    close(watertight.distances()[0], -0.2, "inside watertight");
    assert!(watertight.distances()[1] > 0.0);
    close(
        watertight.distances()[1],
        3.0f32.sqrt(),
        "outside watertight",
    );

    let raystab = mesh
        .signed_distance(
            &points,
            SignedDistanceOptions::default().with_mode(SignedDistanceMode::RayStab),
        )
        .expect("raystab cube");
    assert_cpu_stats(raystab.stats(), "raystab cube");
    assert_eq!(raystab.face_ids(), &[8, 2]);
    assert!(raystab.distances()[0] < 0.0);
    close(raystab.distances()[0], -0.2, "inside raystab");
    assert!(raystab.distances()[1] > 0.0);
    close(raystab.distances()[1], 3.0f32.sqrt(), "outside raystab");

    // Single CCW triangle: valid-normal signed zero on the surface, with
    // negative zero preserved from the negative-zero vertex query.
    let triangle = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let mut triangle_mesh = mesh_from(&ctx, &triangle, &[0, 1, 2]);
    let zeros = triangle_mesh
        .signed_distance(
            &[[0.25, 0.25, 0.0], [-0.0, -0.0, -0.0]],
            SignedDistanceOptions::default(),
        )
        .expect("signed zero query");
    assert_eq!(zeros.distances()[0], 0.0);
    assert_eq!(
        zeros.distances()[0].to_bits(),
        0x0000_0000,
        "interior on-surface point must be +0.0"
    );
    assert_eq!(zeros.distances()[1], 0.0);
    assert_eq!(zeros.distances()[1].to_bits() & 0x7fff_ffff, 0);
    assert_eq!(
        zeros.distances()[1].to_bits() & 0x8000_0000,
        0x8000_0000,
        "negative-zero vertex query must preserve the sign bit"
    );
}

#[test]
fn cpu_signed_distance_modes_torus_and_degenerate_fallback() {
    let ctx = cpu_ctx();
    let (vertices, faces) = torus();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    let inside = [1.8, 0.4, 0.15];
    let outside = [0.3, 0.2, 0.4];
    let points = [inside, outside];

    let unsigned = mesh
        .unsigned_distance(&points, DistanceOptions::default())
        .expect("torus unsigned");
    assert_cpu_stats(unsigned.stats(), "torus unsigned");
    let watertight = mesh
        .signed_distance(&points, SignedDistanceOptions::default())
        .expect("torus watertight");
    let raystab = mesh
        .signed_distance(
            &points,
            SignedDistanceOptions::default().with_mode(SignedDistanceMode::RayStab),
        )
        .expect("torus raystab");
    assert_cpu_stats(watertight.stats(), "torus watertight");
    assert_cpu_stats(raystab.stats(), "torus raystab");
    assert_eq!(watertight.face_ids(), unsigned.face_ids());
    assert_eq!(raystab.face_ids(), unsigned.face_ids());
    assert!(
        watertight.distances()[0] < -0.2,
        "inside torus must be negative"
    );
    assert!(
        watertight.distances()[1] > 1.0,
        "outside torus must be positive"
    );
    assert!(raystab.distances()[0] < -0.2);
    assert!(raystab.distances()[1] > 1.0);
    for index in 0..2 {
        close(
            watertight.distances()[index].abs(),
            unsigned.distances()[index],
            &format!("watertight magnitude {index}"),
        );
        close(
            raystab.distances()[index].abs(),
            unsigned.distances()[index],
            &format!("raystab magnitude {index}"),
        );
    }

    // All-degenerate collinear triangle: no valid normal -> positive distance.
    let collinear = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    let mut degenerate = mesh_from(&ctx, &collinear, &[0, 1, 2]);
    let hit = degenerate
        .signed_distance(&[[-1.0, -1.0, -1.0]], SignedDistanceOptions::default())
        .expect("degenerate watertight");
    assert_cpu_stats(hit.stats(), "degenerate watertight");
    assert_eq!(hit.face_ids(), &[0]);
    assert!(hit.distances()[0] > 0.0);
    close(
        hit.distances()[0],
        3.0f32.sqrt(),
        "collinear fallback distance",
    );
    assert_eq!(hit.distances()[0].to_bits() & 0x8000_0000, 0);
    let stab = degenerate
        .signed_distance(
            &[[-1.0, -1.0, -1.0]],
            SignedDistanceOptions::default().with_mode(SignedDistanceMode::RayStab),
        )
        .expect("degenerate raystab");
    assert_cpu_stats(stab.stats(), "degenerate raystab");
    assert_eq!(stab.face_ids(), &[0]);
    assert!(stab.distances()[0] > 0.0);
    close(
        stab.distances()[0],
        3.0f32.sqrt(),
        "collinear raystab distance",
    );

    // Repeated-vertex triangle fallback.
    let point_triangle = [0.5f32, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
    let mut repeated = mesh_from(&ctx, &point_triangle, &[0, 1, 2]);
    let hit = repeated
        .signed_distance(&[[0.4, 0.4, 0.4]], SignedDistanceOptions::default())
        .expect("repeated-vertex watertight");
    assert_eq!(hit.face_ids(), &[0]);
    assert!(hit.distances()[0] > 0.0);
    close(
        hit.distances()[0],
        0.03f32.sqrt(),
        "point fallback distance",
    );
    assert_eq!(hit.distances()[0].to_bits() & 0x8000_0000, 0);
}

#[test]
fn gpu_ray_trace_matches_cpu_on_cube_tetra_and_torus() {
    let Some(gpu_ctx) = gpu_context() else {
        return;
    };
    let cpu_ctx = cpu_ctx();
    let (cube_vertices, cube_faces) = cube();
    let (tetra_vertices, tetra_faces) = tetra();
    let (torus_vertices, torus_faces) = torus();
    let cases: [RayCase; 3] = [
        (
            "cube",
            &cube_vertices,
            &cube_faces,
            &[
                [0.25, 0.6, 2.0],
                [0.5, 0.5, 0.5],
                [2.0, 2.0, 2.0],
                [-1.0, 0.25, 0.6],
                [0.25, -1.0, 0.6],
                [0.25, 0.6, -1.0],
                [2.5, 2.2, 2.1],
            ],
            &[
                [0.0, 0.0, -1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [-1.0, -1.05, -0.95],
            ],
            &[true, true, false, true, true, true, true],
        ),
        (
            "tetra",
            &tetra_vertices,
            &tetra_faces,
            &[
                [0.1, 0.1, 2.0],
                [2.0, 0.2, 0.2],
                [0.2, 2.0, 0.2],
                [0.2, 0.2, 2.0],
                [0.1, 0.1, 0.1],
                [2.0, 2.0, 2.0],
            ],
            &[
                [0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            &[true, true, true, true, true, false],
        ),
        (
            "torus",
            &torus_vertices,
            &torus_faces,
            &[
                [2.1, 0.1, 3.0],
                [0.0, 0.1, 0.0],
                [2.2, 0.1, 2.0],
                [0.0, 0.0, 2.0],
                [10.0, 10.0, 10.0],
            ],
            &[
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
            ],
            &[true, true, true, false, false],
        ),
    ];
    for (label, vertices, faces, origins, directions, expected_hits) in cases {
        let mut cpu_mesh = mesh_from(&cpu_ctx, vertices, faces);
        let mut gpu_mesh = mesh_from(&gpu_ctx, vertices, faces);
        let cpu = cpu_mesh
            .ray_trace(origins, directions)
            .unwrap_or_else(|err| panic!("{label}: cpu ray trace failed: {err}"));
        let gpu = gpu_mesh
            .ray_trace(origins, directions)
            .unwrap_or_else(|err| panic!("{label}: gpu ray trace failed: {err}"));
        assert_cpu_stats(cpu.stats(), &format!("{label} cpu"));
        assert_gpu_stats(&gpu_ctx, gpu.stats(), &format!("{label} gpu"), true);
        for (index, expected_hit) in expected_hits.iter().enumerate() {
            assert_eq!(
                cpu.face_ids()[index].is_some(),
                *expected_hit,
                "{label}: cpu ray {index} hit expectation"
            );
        }
        assert_ray_matches(&cpu, &gpu, label);
    }
}

#[test]
fn gpu_distance_queries_match_cpu_on_cube_tetra_and_torus() {
    let Some(gpu_ctx) = gpu_context() else {
        return;
    };
    let cpu_ctx = cpu_ctx();
    let (cube_vertices, cube_faces) = cube();
    let (tetra_vertices, tetra_faces) = tetra();
    let (torus_vertices, torus_faces) = torus();
    let cases: [DistanceCase; 3] = [
        (
            "cube",
            &cube_vertices,
            &cube_faces,
            &[
                [0.2, 0.6, 0.7],
                [0.15, 0.3, 0.85],
                [2.0, 2.0, 2.0],
                [1.5, 0.3, 0.7],
                [-0.3, 0.4, 0.5],
                [0.5, 0.5, 0.5],
            ],
        ),
        (
            "tetra",
            &tetra_vertices,
            &tetra_faces,
            &[
                [0.05, 0.1, 0.12],
                [0.08, 0.15, 0.2],
                [0.5, 0.2, 0.1],
                [2.0, 2.0, 2.0],
                [-0.4, 0.2, 0.2],
            ],
        ),
        (
            "torus",
            &torus_vertices,
            &torus_faces,
            &[
                [1.8, 0.4, 0.15],
                [0.3, 0.2, 0.4],
                [2.1, 0.3, 0.1],
                [2.3, 0.05, 0.45],
                [0.1, 0.1, 0.1],
            ],
        ),
    ];
    for (label, vertices, faces, points) in cases {
        let mut cpu_mesh = mesh_from(&cpu_ctx, vertices, faces);
        let mut gpu_mesh = mesh_from(&gpu_ctx, vertices, faces);
        for options in [
            DistanceOptions::default(),
            DistanceOptions::default().with_uvw(true),
        ] {
            let cpu = cpu_mesh
                .unsigned_distance(points, options)
                .unwrap_or_else(|err| panic!("{label}: cpu unsigned failed: {err}"));
            let gpu = gpu_mesh
                .unsigned_distance(points, options)
                .unwrap_or_else(|err| panic!("{label}: gpu unsigned failed: {err}"));
            assert_cpu_stats(cpu.stats(), &format!("{label} unsigned cpu"));
            assert_gpu_stats(
                &gpu_ctx,
                gpu.stats(),
                &format!("{label} unsigned gpu"),
                true,
            );
            assert_distance_matches(&cpu, &gpu, &format!("{label} unsigned {options:?}"), false);
        }
        for options in [
            SignedDistanceOptions::default(),
            SignedDistanceOptions::default().with_uvw(true),
            SignedDistanceOptions::default()
                .with_mode(SignedDistanceMode::RayStab)
                .with_uvw(true),
        ] {
            let cpu = cpu_mesh
                .signed_distance(points, options)
                .unwrap_or_else(|err| panic!("{label}: cpu signed failed: {err}"));
            let gpu = gpu_mesh
                .signed_distance(points, options)
                .unwrap_or_else(|err| panic!("{label}: gpu signed failed: {err}"));
            assert_cpu_stats(cpu.stats(), &format!("{label} signed cpu"));
            assert_gpu_stats(&gpu_ctx, gpu.stats(), &format!("{label} signed gpu"), true);
            assert_distance_matches(&cpu, &gpu, &format!("{label} signed {options:?}"), true);
        }
    }
}

#[test]
fn gpu_empty_query_has_zero_dispatch_and_no_build() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    assert_caches(&mesh, false, false);

    let empty_ray = mesh.ray_trace(&[], &[]).expect("gpu empty ray query");
    assert!(empty_ray.is_empty());
    assert_eq!(empty_ray.len(), 0);
    assert_gpu_stats(&ctx, empty_ray.stats(), "gpu empty ray", false);
    assert_eq!(empty_ray.stats().stages(), 0);
    assert_eq!(empty_ray.stats().dispatches(), 0);

    let empty_unsigned = mesh
        .unsigned_distance(&[], DistanceOptions::default().with_uvw(true))
        .expect("gpu empty unsigned query");
    assert!(empty_unsigned.is_empty());
    assert_eq!(empty_unsigned.uvw(), Some([].as_slice()));
    assert_eq!(empty_unsigned.stats().stages(), 0);
    assert_eq!(empty_unsigned.stats().dispatches(), 0);
    assert_eq!(empty_unsigned.stats().backend(), ctx.backend());

    let empty_signed = mesh
        .signed_distance(
            &[],
            SignedDistanceOptions::default().with_mode(SignedDistanceMode::RayStab),
        )
        .expect("gpu empty signed query");
    assert!(empty_signed.is_empty());
    assert_eq!(empty_signed.uvw(), None);
    assert_eq!(empty_signed.stats().stages(), 0);
    assert_eq!(empty_signed.stats().dispatches(), 0);

    // First real query must still include the lazy BVH build: the empty
    // queries neither built nor dispatched anything.
    let ray = mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("gpu ray after empty queries");
    assert_gpu_stats(&ctx, ray.stats(), "gpu ray after empty queries", true);
    assert!(
        ray.stats().stages() > 1 && ray.stats().dispatches() > 1,
        "first query must include build stats, got {} stages / {} dispatches",
        ray.stats().stages(),
        ray.stats().dispatches()
    );

    // Empty query after a cache exists still issues zero dispatches.
    let empty_after = mesh.ray_trace(&[], &[]).expect("gpu empty ray cached");
    assert_eq!(empty_after.stats().stages(), 0);
    assert_eq!(empty_after.stats().dispatches(), 0);
}

#[test]
fn gpu_lazy_bvh_stats_cache_reuse_and_invalidation() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    populate_caches(&mut mesh);
    assert_caches(&mesh, true, true);
    let ray_origin = [[0.25, 0.6, 2.0]];
    let ray_direction = [[0.0, 0.0, -1.0]];

    let first = mesh
        .ray_trace(&ray_origin, &ray_direction)
        .expect("first gpu ray");
    assert_gpu_stats(&ctx, first.stats(), "first gpu ray", true);
    assert!(
        first.stats().stages() > 1 && first.stats().dispatches() > 1,
        "lazy build must merge build stats: {} / {}",
        first.stats().stages(),
        first.stats().dispatches()
    );

    let second = mesh
        .ray_trace(&ray_origin, &ray_direction)
        .expect("second gpu ray");
    assert_eq!(second.stats().stages(), 1, "cached query stages");
    assert_eq!(second.stats().dispatches(), 1, "cached query dispatches");

    // The cached BVH is shared across query kinds.
    let unsigned = mesh
        .unsigned_distance(&[[0.2, 0.6, 0.7]], DistanceOptions::default())
        .expect("cached unsigned query");
    assert_eq!(unsigned.stats().stages(), 1);
    assert_eq!(unsigned.stats().dispatches(), 1);
    let signed = mesh
        .signed_distance(&[[0.2, 0.6, 0.7]], SignedDistanceOptions::default())
        .expect("cached signed query");
    assert_eq!(signed.stats().stages(), 1);
    assert_eq!(signed.stats().dispatches(), 1);

    mesh.clear_cache();
    assert_caches(&mesh, false, false);
    let after_clear = mesh
        .ray_trace(&ray_origin, &ray_direction)
        .expect("gpu ray after clear_cache");
    assert!(
        after_clear.stats().stages() > 1 && after_clear.stats().dispatches() > 1,
        "clear_cache must invalidate cached BVH"
    );

    let clean_stats = mesh
        .remove_duplicate_faces()
        .expect("gpu clean after cached query");
    assert_gpu_stats(&ctx, &clean_stats, "gpu clean", true);
    let after_clean = mesh
        .ray_trace(&ray_origin, &ray_direction)
        .expect("gpu ray after clean");
    assert!(
        after_clean.stats().stages() > 1 && after_clean.stats().dispatches() > 1,
        "mutation must invalidate cached BVH"
    );

    let mutation_stats = mesh
        .remove_unreferenced_vertices()
        .expect("gpu mutation after cached query");
    assert_gpu_stats(&ctx, &mutation_stats, "gpu mutation", true);
    let after_mutation = mesh
        .ray_trace(&ray_origin, &ray_direction)
        .expect("gpu ray after mutation");
    assert!(
        after_mutation.stats().stages() > 1 && after_mutation.stats().dispatches() > 1,
        "mutation must clear cached BVH"
    );
}

#[test]
fn gpu_remesh_invalidates_bvh_and_queries_new_mesh() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu_ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    populate_caches(&mut mesh);
    let ray_origin = [[0.25, 0.6, 2.0]];
    let ray_direction = [[0.0, 0.0, -1.0]];
    let _ = mesh
        .ray_trace(&ray_origin, &ray_direction)
        .expect("gpu ray before remesh");
    let cached = mesh
        .ray_trace(&ray_origin, &ray_direction)
        .expect("gpu cached ray before remesh");
    assert_eq!(cached.stats().stages(), 1);

    let options = RemeshOptions::default().with_resolution(8).with_band(1.0);
    let remesh_stats = mesh.remesh(options).expect("gpu remesh invalidating cache");
    assert_gpu_stats(&ctx, &remesh_stats, "gpu remesh invalidation", true);
    assert_caches(&mesh, false, false);

    let after_remesh = mesh
        .ray_trace(&ray_origin, &ray_direction)
        .expect("gpu ray after remesh");
    assert!(
        after_remesh.stats().stages() > 1 && after_remesh.stats().dispatches() > 1,
        "remesh must invalidate the cached BVH"
    );
    assert_eq!(after_remesh.stats().backend(), ctx.backend());

    // The GPU query must operate on the remeshed surface: compare with a fresh
    // CPU mesh built from the remeshed data.
    let remeshed_data = mesh.to_cpu().expect("remeshed to_cpu");
    let mut fresh_cpu = match Mesh::from_mesh_data(&cpu_ctx, remeshed_data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("fresh cpu mesh failed: {err}"),
    };
    let fresh_cpu_ray = fresh_cpu
        .ray_trace(&ray_origin, &ray_direction)
        .expect("fresh cpu ray");
    assert_ray_matches(&fresh_cpu_ray, &after_remesh, "query on remeshed mesh");
}

#[test]
fn gpu_queries_are_bitwise_deterministic_across_repeats_and_rebuild() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    let origins = [[0.25, 0.6, 2.0], [0.5, 0.5, 0.5], [2.0, 2.0, 2.0]];
    let directions = [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
    let points = [[0.2, 0.6, 0.7], [2.0, 2.0, 2.0], [0.5, 0.5, 0.5]];
    let options = DistanceOptions::default().with_uvw(true);
    let signed_options = SignedDistanceOptions::default()
        .with_mode(SignedDistanceMode::Watertight)
        .with_uvw(true);

    let ray_first = mesh.ray_trace(&origins, &directions).expect("ray first");
    let ray_second = mesh.ray_trace(&origins, &directions).expect("ray second");
    assert_ray_bitwise_equal(&ray_first, &ray_second, "repeated gpu ray");
    assert_eq!(ray_second.stats().stages(), 1);

    let unsigned_first = mesh
        .unsigned_distance(&points, options)
        .expect("unsigned first");
    let unsigned_second = mesh
        .unsigned_distance(&points, options)
        .expect("unsigned second");
    assert_distance_bitwise_equal(&unsigned_first, &unsigned_second, "repeated gpu unsigned");

    let signed_first = mesh
        .signed_distance(&points, signed_options)
        .expect("signed first");
    let signed_second = mesh
        .signed_distance(&points, signed_options)
        .expect("signed second");
    assert_distance_bitwise_equal(&signed_first, &signed_second, "repeated gpu signed");

    mesh.clear_cache();
    let ray_rebuilt = mesh.ray_trace(&origins, &directions).expect("ray rebuilt");
    assert_ray_bitwise_equal(&ray_first, &ray_rebuilt, "rebuilt gpu ray");
    assert!(ray_rebuilt.stats().stages() > 1);
    let unsigned_rebuilt = mesh
        .unsigned_distance(&points, options)
        .expect("unsigned rebuilt");
    assert_distance_bitwise_equal(&unsigned_first, &unsigned_rebuilt, "rebuilt gpu unsigned");
    let signed_rebuilt = mesh
        .signed_distance(&points, signed_options)
        .expect("signed rebuilt");
    assert_distance_bitwise_equal(&signed_first, &signed_rebuilt, "rebuilt gpu signed");
}

#[test]
fn gpu_signed_zero_and_degenerate_fallback_match_cpu() {
    let Some(gpu_ctx) = gpu_context() else {
        return;
    };
    let cpu_ctx = cpu_ctx();

    let triangle = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let mut cpu_triangle = mesh_from(&cpu_ctx, &triangle, &[0, 1, 2]);
    let mut gpu_triangle = mesh_from(&gpu_ctx, &triangle, &[0, 1, 2]);
    let points = [[0.25, 0.25, 0.0], [-0.0, -0.0, -0.0]];
    let cpu = cpu_triangle
        .signed_distance(&points, SignedDistanceOptions::default())
        .expect("cpu signed zero");
    let gpu = gpu_triangle
        .signed_distance(&points, SignedDistanceOptions::default())
        .expect("gpu signed zero");
    assert_eq!(cpu.face_ids(), gpu.face_ids());
    for index in 0..points.len() {
        assert_eq!(
            gpu.distances()[index].to_bits(),
            cpu.distances()[index].to_bits(),
            "signed zero bits point {index}: gpu {} cpu {}",
            gpu.distances()[index],
            cpu.distances()[index]
        );
        assert!(gpu.distances()[index].abs() == 0.0);
    }
    assert_eq!(
        gpu.distances()[1].to_bits() & 0x8000_0000,
        0x8000_0000,
        "negative zero must keep its sign on GPU"
    );

    let collinear = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    let mut cpu_degenerate = mesh_from(&cpu_ctx, &collinear, &[0, 1, 2]);
    let mut gpu_degenerate = mesh_from(&gpu_ctx, &collinear, &[0, 1, 2]);
    for options in [
        SignedDistanceOptions::default(),
        SignedDistanceOptions::default().with_mode(SignedDistanceMode::RayStab),
    ] {
        let cpu = cpu_degenerate
            .signed_distance(&[[-1.0, -1.0, -1.0]], options)
            .expect("cpu degenerate");
        let gpu = gpu_degenerate
            .signed_distance(&[[-1.0, -1.0, -1.0]], options)
            .expect("gpu degenerate");
        assert_eq!(cpu.face_ids(), &[0]);
        assert_eq!(gpu.face_ids(), &[0]);
        assert!(cpu.distances()[0] > 0.0);
        assert!(gpu.distances()[0] > 0.0);
        close(
            gpu.distances()[0],
            cpu.distances()[0],
            "degenerate distance",
        );
        assert_eq!(cpu.distances()[0].to_bits() & 0x8000_0000, 0);
        assert_eq!(gpu.distances()[0].to_bits() & 0x8000_0000, 0);
    }

    let point_triangle = [0.5f32, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
    let mut cpu_repeated = mesh_from(&cpu_ctx, &point_triangle, &[0, 1, 2]);
    let mut gpu_repeated = mesh_from(&gpu_ctx, &point_triangle, &[0, 1, 2]);
    let cpu = cpu_repeated
        .signed_distance(&[[0.4, 0.4, 0.4]], SignedDistanceOptions::default())
        .expect("cpu repeated");
    let gpu = gpu_repeated
        .signed_distance(&[[0.4, 0.4, 0.4]], SignedDistanceOptions::default())
        .expect("gpu repeated");
    assert_eq!(cpu.face_ids(), &[0]);
    assert_eq!(gpu.face_ids(), &[0]);
    assert!(cpu.distances()[0] > 0.0 && gpu.distances()[0] > 0.0);
    close(gpu.distances()[0], cpu.distances()[0], "repeated distance");
    assert_eq!(gpu.distances()[0].to_bits() & 0x8000_0000, 0);
}

#[test]
fn queries_reject_hostile_inputs_without_mutation() {
    let (vertices, faces) = cube();
    let cpu = cpu_ctx();
    let mut cpu_mesh = mesh_from(&cpu, &vertices, &faces);
    populate_caches(&mut cpu_mesh);
    let cpu_before = cpu_mesh.to_cpu().expect("cpu to_cpu");
    check_hostile_queries(&mut cpu_mesh, &cpu_before, "cpu");
    assert_caches(&cpu_mesh, true, true);
    assert_eq!(cpu_mesh.to_cpu().expect("cpu to_cpu"), cpu_before);

    let Some(gpu) = gpu_context() else {
        return;
    };
    let mut gpu_mesh = mesh_from(&gpu, &vertices, &faces);
    populate_caches(&mut gpu_mesh);
    let gpu_before = gpu_mesh.to_cpu().expect("gpu to_cpu");
    check_hostile_queries(&mut gpu_mesh, &gpu_before, "gpu");
    assert_eq!(gpu_mesh.backend(), gpu.backend());
    assert_caches(&gpu_mesh, true, true);
    assert_eq!(gpu_mesh.to_cpu().expect("gpu to_cpu"), gpu_before);

    // Rejected queries must not have built a BVH: the first valid query merges
    // the lazy build stats.
    let ray = gpu_mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("valid gpu ray");
    assert!(ray.stats().stages() > 1 && ray.stats().dispatches() > 1);
}

fn check_hostile_queries(mesh: &mut Mesh, before: &MeshData, label: &str) {
    let nan_ray = mesh.ray_trace(&[[f32::NAN, 0.0, 0.0]], &[[0.0, 0.0, 1.0]]);
    assert!(
        matches!(nan_ray, Err(WgMeshError::InvalidInput(_))),
        "{label}: nan origin"
    );
    let inf_direction = mesh.ray_trace(&[[0.0, 0.0, 0.0]], &[[f32::INFINITY, 0.0, 0.0]]);
    assert!(
        matches!(inf_direction, Err(WgMeshError::InvalidInput(_))),
        "{label}: inf direction"
    );
    let zero_direction = mesh.ray_trace(&[[0.0, 0.0, 0.0]], &[[0.0, 0.0, 0.0]]);
    assert!(
        matches!(zero_direction, Err(WgMeshError::InvalidInput(_))),
        "{label}: zero direction"
    );
    let mismatched = mesh.ray_trace(&[[0.0, 0.0, 0.0]], &[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]);
    assert!(
        matches!(mismatched, Err(WgMeshError::InvalidInput(_))),
        "{label}: mismatched lengths"
    );
    let extreme = mesh.ray_trace(&[[f32::MAX, 0.0, 0.0]], &[[1.0, 0.0, 0.0]]);
    assert!(
        matches!(extreme, Err(WgMeshError::InvalidInput(_))),
        "{label}: extreme finite output"
    );
    for points in [
        vec![[0.0, 0.0, f32::NAN]],
        vec![[0.0, 0.0, 0.0], [0.0, f32::INFINITY, 0.0]],
    ] {
        let unsigned = mesh.unsigned_distance(&points, DistanceOptions::default());
        assert!(
            matches!(unsigned, Err(WgMeshError::InvalidInput(_))),
            "{label}: hostile unsigned points"
        );
        let signed = mesh.signed_distance(&points, SignedDistanceOptions::default());
        assert!(
            matches!(signed, Err(WgMeshError::InvalidInput(_))),
            "{label}: hostile signed points"
        );
    }
    for point in [
        [1e20, 0.0, 0.0],
        [-f32::MAX, 0.0, 0.0],
        [0.0, 0.0, f32::MAX],
        [1e18, 1.000_001e18, 0.0],
    ] {
        let unsigned = mesh.unsigned_distance(&[point], DistanceOptions::default());
        assert!(
            matches!(unsigned, Err(WgMeshError::InvalidInput(_))),
            "{label}: extreme finite unsigned point {point:?} must be rejected"
        );
        let signed = mesh.signed_distance(&[point], SignedDistanceOptions::default());
        assert!(
            matches!(signed, Err(WgMeshError::InvalidInput(_))),
            "{label}: extreme finite signed point {point:?} must be rejected"
        );
    }
    assert_eq!(mesh.num_vertices(), before.num_vertices());
    assert_eq!(mesh.num_faces(), before.num_faces());
}

#[test]
fn cpu_distance_extreme_mesh_coordinates_are_rejected_without_panic() {
    let data = match MeshData::new(
        vec![[1e38, 0.0, 0.0], [1e38, 1.0, 0.0], [1e38, 0.0, 1.0]],
        vec![[0, 1, 2]],
    ) {
        Ok(data) => data,
        Err(err) => panic!("extreme coordinate mesh failed: {err}"),
    };
    let ctx = cpu_ctx();
    let mut mesh = match Mesh::from_mesh_data(&ctx, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("extreme coordinate mesh creation failed: {err}"),
    };
    let unsigned = mesh.unsigned_distance(&[[0.0, 0.0, 0.0]], DistanceOptions::default());
    assert!(
        matches!(unsigned, Err(WgMeshError::InvalidInput(_))),
        "extreme mesh unsigned distance expected InvalidInput, got {unsigned:?}"
    );
    let signed = mesh.signed_distance(&[[0.0, 0.0, 0.0]], SignedDistanceOptions::default());
    assert!(
        matches!(signed, Err(WgMeshError::InvalidInput(_))),
        "extreme mesh signed distance expected InvalidInput, got {signed:?}"
    );
    assert_eq!(mesh.num_vertices(), 3);
    assert_eq!(mesh.num_faces(), 1);
}

#[test]
fn empty_and_vertex_only_mesh_queries_are_rejected() {
    let vertex_only = match MeshData::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![]) {
        Ok(data) => data,
        Err(err) => panic!("vertex-only data failed: {err}"),
    };
    for (label, data) in [("empty", MeshData::default()), ("vertex-only", vertex_only)] {
        let cpu = cpu_ctx();
        let mut cpu_mesh = match Mesh::from_mesh_data(&cpu, data.clone()) {
            Ok(mesh) => mesh,
            Err(err) => panic!("{label}: cpu mesh failed: {err}"),
        };
        assert!(matches!(
            cpu_mesh.ray_trace(&[[0.0, 0.0, 0.0]], &[[0.0, 0.0, 1.0]]),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            cpu_mesh.unsigned_distance(&[[0.0, 0.0, 0.0]], DistanceOptions::default()),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            cpu_mesh.signed_distance(&[[0.0, 0.0, 0.0]], SignedDistanceOptions::default()),
            Err(WgMeshError::InvalidInput(_))
        ));

        let Some(gpu) = gpu_context() else {
            return;
        };
        let mut gpu_mesh = match Mesh::from_mesh_data(&gpu, data) {
            Ok(mesh) => mesh,
            Err(err) => panic!("{label}: gpu mesh failed: {err}"),
        };
        assert!(matches!(
            gpu_mesh.ray_trace(&[[0.0, 0.0, 0.0]], &[[0.0, 0.0, 1.0]]),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            gpu_mesh.ray_trace(&[], &[]),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            gpu_mesh.unsigned_distance(&[[0.0, 0.0, 0.0]], DistanceOptions::default()),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            gpu_mesh.signed_distance(&[[0.0, 0.0, 0.0]], SignedDistanceOptions::default()),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert_eq!(gpu_mesh.backend(), gpu.backend());
    }
}

#[test]
fn gpu_auto_limit_preflight_falls_back_to_cpu_stickily() {
    let _guard = LIMIT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(auto) = gpu_context_with_max_workgroups(Backend::Auto, 1) else {
        return;
    };
    assert!(
        matches!(auto.backend(), Backend::Gpu(_)),
        "auto context must resolve to GPU for fallback coverage"
    );
    let vertex_count = 65;
    let data = huge_triangle_mesh(vertex_count);
    let mut mesh = match Mesh::from_mesh_data(&auto, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("auto huge mesh creation failed: {err}"),
    };
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    assert!(
        matches!(mesh.backend(), Backend::Gpu(_)),
        "huge mesh must upload to GPU storage before query fallback"
    );
    assert_eq!(mesh.num_vertices(), vertex_count);
    assert_eq!(mesh.num_faces(), 1);

    let ray = mesh
        .ray_trace(&[[0.1, 0.1, 1.0]], &[[0.0, 0.0, -1.0]])
        .expect("auto limit fallback ray");
    assert_cpu_stats(ray.stats(), "fallback ray");
    assert_eq!(ray.face_ids(), &[Some(0)]);
    close(ray.depths()[0], 1.0, "fallback ray depth");
    close_vec(ray.positions()[0], [0.1, 0.1, 0.0], "fallback ray hit");
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    assert_eq!(mesh.backend(), Backend::Cpu);
    assert_eq!(mesh.num_vertices(), vertex_count);
    assert_eq!(mesh.num_faces(), 1);

    // Fallback is sticky: subsequent queries run on the CPU path.
    let unsigned = mesh
        .unsigned_distance(&[[0.1, 0.1, 0.5]], DistanceOptions::default())
        .expect("sticky cpu unsigned");
    assert_cpu_stats(unsigned.stats(), "sticky cpu unsigned");
    assert_eq!(mesh.backend(), Backend::Cpu);
    close(unsigned.distances()[0], 0.5, "sticky cpu distance");

    let signed = mesh
        .signed_distance(&[[0.1, 0.1, -0.5]], SignedDistanceOptions::default())
        .expect("sticky cpu signed");
    assert_cpu_stats(signed.stats(), "sticky cpu signed");
    close(signed.distances()[0], -0.5, "sticky cpu signed distance");
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    drop(mesh);
    drop(auto);

    // Positive twin: 16,500 rays need 258 blocks, exceeding the 256 cap but
    // fitting the 2D grid.
    let Some(positive_ctx) = gpu_context_with_max_workgroups(Backend::Auto, 256) else {
        return;
    };
    let (vertices, faces) = cube();
    let mut positive_mesh = mesh_from(&positive_ctx, &vertices, &faces);
    let origins = vec![[0.25, 0.6, 2.0]; 16_500];
    let directions = vec![[0.0, 0.0, -1.0]; 16_500];
    let ray = positive_mesh
        .ray_trace(&origins, &directions)
        .expect("auto query dispatch exceeding one dimension must fit the 2D grid");
    assert_gpu_stats(&positive_ctx, ray.stats(), "auto 2D grid ray_trace", true);
    assert_eq!(positive_mesh.requested_backend(), Backend::Auto);
    assert_eq!(positive_mesh.backend(), positive_ctx.backend());
    let mut cpu_mesh = mesh_from(&cpu_ctx(), &vertices, &faces);
    let cpu_ray = cpu_mesh
        .ray_trace(&origins, &directions)
        .expect("CPU ray_trace");
    assert_ray_matches(&cpu_ray, &ray, "auto 2D grid ray_trace");
}

#[test]
fn gpu_explicit_limit_preflight_returns_error_without_fallback() {
    let _guard = LIMIT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(ctx) = gpu_context_with_max_workgroups(Backend::Gpu(AdapterPreference::Auto), 1)
    else {
        return;
    };
    let vertex_count = 65;
    let data = huge_triangle_mesh(vertex_count);
    let mut mesh = match Mesh::from_mesh_data(&ctx, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("explicit huge mesh creation failed: {err}"),
    };
    assert_eq!(mesh.requested_backend(), ctx.requested_backend());
    assert_eq!(mesh.backend(), ctx.backend());
    assert_eq!(mesh.num_vertices(), vertex_count);

    let result = mesh.ray_trace(&[[0.1, 0.1, 1.0]], &[[0.0, 0.0, -1.0]]);
    let err = match result {
        Err(err) => err,
        Ok(_) => panic!("expected explicit LimitExceeded, got Ok"),
    };
    assert!(
        matches!(err, WgMeshError::LimitExceeded(_)),
        "expected explicit LimitExceeded, got {err:?}"
    );
    assert!(
        err.to_string().contains("grid capacity"),
        "error must mention the grid capacity: {err}"
    );
    assert_eq!(mesh.backend(), ctx.backend());
    assert_eq!(mesh.num_vertices(), vertex_count);
    assert_eq!(mesh.num_faces(), 1);

    // Explicit GPU never falls back and the mesh remains usable for work that
    // does not exceed the preflight.
    let empty = mesh
        .ray_trace(&[], &[])
        .expect("empty query after limit error");
    assert!(empty.is_empty());
    assert_eq!(empty.stats().stages(), 0);
    assert_eq!(empty.stats().dispatches(), 0);
    assert_eq!(empty.stats().backend(), ctx.backend());
    drop(mesh);
    drop(ctx);

    // Positive twin: 16,500 rays need 258 blocks, exceeding the 256 cap but
    // fitting the 2D grid.
    let Some(positive_ctx) =
        gpu_context_with_max_workgroups(Backend::Gpu(AdapterPreference::Auto), 256)
    else {
        return;
    };
    let (vertices, faces) = cube();
    let mut positive_mesh = mesh_from(&positive_ctx, &vertices, &faces);
    let origins = vec![[0.25, 0.6, 2.0]; 16_500];
    let directions = vec![[0.0, 0.0, -1.0]; 16_500];
    let ray = positive_mesh
        .ray_trace(&origins, &directions)
        .expect("explicit query dispatch exceeding one dimension must fit the 2D grid");
    assert_gpu_stats(
        &positive_ctx,
        ray.stats(),
        "explicit 2D grid ray_trace",
        true,
    );
    assert_eq!(
        positive_mesh.requested_backend(),
        positive_ctx.requested_backend()
    );
    assert_eq!(positive_mesh.backend(), positive_ctx.backend());
    let mut cpu_mesh = mesh_from(&cpu_ctx(), &vertices, &faces);
    let cpu_ray = cpu_mesh
        .ray_trace(&origins, &directions)
        .expect("CPU ray_trace");
    assert_ray_matches(&cpu_ray, &ray, "explicit 2D grid ray_trace");
}
