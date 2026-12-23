#![forbid(unsafe_code)]

mod parity_common;

use parity_common::{
    FIXTURE_NAMES, Json, apply_cleanup, assert_caches, assert_cleanup_matches_golden,
    assert_cpu_stats, assert_gpu_stats, assert_mesh_parity, assert_orientation_consistent,
    assert_positions_close, assert_simplified_valid, assert_valid_mesh, cpu_context,
    golden_cleanup, golden_simplify, gpu_context, load_fixture, load_fixture_mesh, load_goldens,
    mesh_from, populate_caches, remove_small_components, square,
};
use wgmesh::{Backend, FillHolesOptions, GpuContext, Mesh, OpStats, SimplifyOptions};

fn compare_cleanup_cpu_gpu(
    ctx: &GpuContext,
    goldens: &Json,
    fixture: &str,
    op: &str,
) -> (wgmesh::MeshData, wgmesh::MeshData) {
    let label = format!("{fixture}/{op}");
    let cpu_ctx = cpu_context();
    let mut cpu_mesh = load_fixture_mesh(&cpu_ctx, fixture);
    populate_caches(&mut cpu_mesh);
    let cpu_stats = apply_cleanup(&mut cpu_mesh, op, goldens);
    assert_cpu_stats(&cpu_stats, &label);
    let cpu_data = assert_valid_mesh(&mut cpu_mesh);
    let entry = golden_cleanup(goldens, fixture, op);
    assert_cleanup_matches_golden(&cpu_data, entry, &format!("{label} CPU"));

    let mut gpu_mesh = load_fixture_mesh(ctx, fixture);
    assert!(
        matches!(gpu_mesh.backend(), Backend::Gpu(_)),
        "{label}: expected GPU storage"
    );
    populate_caches(&mut gpu_mesh);
    assert_caches(&gpu_mesh, true, true);
    let gpu_stats = apply_cleanup(&mut gpu_mesh, op, goldens);
    assert_gpu_stats(ctx, &gpu_stats, &label, true);
    assert_caches(&gpu_mesh, false, false);
    let gpu_data = assert_valid_mesh(&mut gpu_mesh);
    assert_cleanup_matches_golden(&gpu_data, entry, &format!("{label} GPU"));
    assert_mesh_parity(&label, &gpu_data, &cpu_data);
    (cpu_data, gpu_data)
}

fn compare_op<F>(ctx: &GpuContext, label: &str, vertices: &[f32], faces: &[u32], op: F)
where
    F: Fn(&mut Mesh) -> wgmesh::Result<OpStats>,
{
    let cpu_ctx = cpu_context();
    let mut cpu_mesh = mesh_from(&cpu_ctx, vertices, faces);
    let cpu_stats = match op(&mut cpu_mesh) {
        Ok(stats) => stats,
        Err(err) => panic!("{label}: CPU operation failed: {err}"),
    };
    assert_cpu_stats(&cpu_stats, &format!("{label} CPU"));
    let cpu_data = assert_valid_mesh(&mut cpu_mesh);

    let mut gpu_mesh = mesh_from(ctx, vertices, faces);
    assert!(
        matches!(gpu_mesh.backend(), Backend::Gpu(_)),
        "{label}: expected GPU storage"
    );
    populate_caches(&mut gpu_mesh);
    assert_caches(&gpu_mesh, true, true);
    let gpu_stats = match op(&mut gpu_mesh) {
        Ok(stats) => stats,
        Err(err) => panic!("{label}: GPU operation failed: {err}"),
    };
    assert_gpu_stats(ctx, &gpu_stats, label, true);
    assert_caches(&gpu_mesh, false, false);
    let gpu_data = assert_valid_mesh(&mut gpu_mesh);
    assert_mesh_parity(label, &gpu_data, &cpu_data);
}

fn assert_bitwise_equal(label: &str, first: &wgmesh::MeshData, second: &wgmesh::MeshData) {
    assert_eq!(first.num_faces(), second.num_faces(), "{label}: face count");
    assert_eq!(first.faces(), second.faces(), "{label}: faces");
    assert_eq!(
        first.num_vertices(),
        second.num_vertices(),
        "{label}: vertex count"
    );
    for (vertex, (a, b)) in first.positions().iter().zip(second.positions()).enumerate() {
        for axis in 0..3 {
            assert_eq!(
                a[axis].to_bits(),
                b[axis].to_bits(),
                "{label}: vertex {vertex} axis {axis} differs: {a:?} vs {b:?}"
            );
        }
    }
}

#[test]
fn gpu_remove_duplicate_faces_matches_cpu_and_goldens() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let goldens = load_goldens();
    for fixture in FIXTURE_NAMES {
        let _ = compare_cleanup_cpu_gpu(&ctx, &goldens, fixture, "remove_duplicate_faces");
    }
}

#[test]
fn gpu_remove_degenerate_faces_matches_cpu_and_goldens() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let goldens = load_goldens();
    for fixture in FIXTURE_NAMES {
        let _ = compare_cleanup_cpu_gpu(&ctx, &goldens, fixture, "remove_degenerate_faces");
    }
}

#[test]
fn gpu_fill_holes_matches_cpu_and_goldens() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let goldens = load_goldens();
    for fixture in FIXTURE_NAMES {
        let _ = compare_cleanup_cpu_gpu(&ctx, &goldens, fixture, "fill_holes");
    }
}

#[test]
fn gpu_fill_holes_two_loop_exact_order_matches_cpu() {
    let side = 0.01f32;
    let vertices = [
        0.0f32,
        0.0,
        0.0, // 0
        side,
        0.0,
        0.0, // 1
        side,
        side,
        0.0, // 2
        0.0,
        side,
        0.0, // 3
        1.0,
        0.0,
        0.0, // 4
        1.0 + side,
        0.0,
        0.0, // 5
        1.0 + side,
        side,
        0.0, // 6
        1.0,
        side,
        0.0, // 7
    ];
    let faces = [0u32, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let expected_faces = [
        [0u32, 1, 2],
        [0, 2, 3],
        [4, 5, 6],
        [4, 6, 7],
        [1, 0, 8],
        [3, 0, 8],
        [2, 1, 8],
        [3, 2, 8],
        [5, 4, 9],
        [7, 4, 9],
        [6, 5, 9],
        [7, 6, 9],
    ];
    let expected_centroids = [
        [side * 0.5, side * 0.5, 0.0],
        [1.0 + side * 0.5, side * 0.5, 0.0],
    ];
    let options = FillHolesOptions::default().with_max_hole_perimeter(0.1);

    let cpu_ctx = cpu_context();
    let mut cpu_mesh = mesh_from(&cpu_ctx, &vertices, &faces);
    let cpu_stats = match cpu_mesh.fill_holes(options) {
        Ok(stats) => stats,
        Err(err) => panic!("two-loop fill CPU failed: {err}"),
    };
    assert_cpu_stats(&cpu_stats, "two-loop fill CPU");
    let cpu_data = assert_valid_mesh(&mut cpu_mesh);
    assert_eq!(
        cpu_data.num_vertices(),
        10,
        "two-loop fill CPU vertex count"
    );
    assert_eq!(
        cpu_data.faces(),
        &expected_faces,
        "two-loop fill CPU exact appended centroid/fan ordering"
    );
    assert_positions_close(
        "two-loop fill CPU centroids",
        &cpu_data.positions()[8..],
        &expected_centroids,
    );

    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut gpu_mesh = mesh_from(&ctx, &vertices, &faces);
    assert!(
        matches!(gpu_mesh.backend(), Backend::Gpu(_)),
        "two-loop fill: expected GPU storage"
    );
    let gpu_stats = match gpu_mesh.fill_holes(options) {
        Ok(stats) => stats,
        Err(err) => panic!("two-loop fill GPU failed: {err}"),
    };
    assert_gpu_stats(&ctx, &gpu_stats, "two-loop fill GPU", true);
    let gpu_data = assert_valid_mesh(&mut gpu_mesh);
    assert_eq!(
        gpu_data.num_vertices(),
        10,
        "two-loop fill GPU vertex count"
    );
    assert_eq!(
        gpu_data.faces(),
        &expected_faces,
        "two-loop fill GPU exact appended centroid/fan ordering"
    );
    assert_positions_close(
        "two-loop fill GPU centroids",
        &gpu_data.positions()[8..],
        &expected_centroids,
    );
    assert_mesh_parity("two-loop fill GPU/CPU", &gpu_data, &cpu_data);
}

#[test]
fn gpu_remove_non_manifold_faces_matches_cpu_and_goldens() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let goldens = load_goldens();
    for fixture in FIXTURE_NAMES {
        let _ = compare_cleanup_cpu_gpu(&ctx, &goldens, fixture, "remove_non_manifold_faces");
    }
}

#[test]
fn gpu_unify_face_orientations_matches_cpu_and_goldens() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let goldens = load_goldens();
    for fixture in FIXTURE_NAMES {
        let _ = compare_cleanup_cpu_gpu(&ctx, &goldens, fixture, "unify_face_orientations");
        let mut gpu_mesh = load_fixture_mesh(&ctx, fixture);
        apply_cleanup(&mut gpu_mesh, "unify_face_orientations", &goldens);
        assert_orientation_consistent(&mut gpu_mesh, &format!("{fixture} GPU unify"));
    }
}

#[test]
fn gpu_repair_non_manifold_edges_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let data = load_fixture("non_manifold.obj");
    compare_op(
        &ctx,
        "non_manifold.obj repair",
        data.as_flat_vertices(),
        data.as_flat_faces(),
        Mesh::repair_non_manifold_edges,
    );

    let fan_vertices: Vec<f32> = (0..6).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let fan_faces = [0u32, 1, 2, 0, 1, 3, 0, 1, 4, 0, 1, 5];
    compare_op(
        &ctx,
        "fan repair",
        &fan_vertices,
        &fan_faces,
        Mesh::repair_non_manifold_edges,
    );
}

#[test]
fn gpu_remove_small_connected_components_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let vertices = [
        0.0f32, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        1.0, 1.0, 0.0, // 3
        1.0, 1.1, 0.0, // 4
    ];
    let faces = [0u32, 1, 2, 2, 3, 4];
    compare_op(&ctx, "small components", &vertices, &faces, |mesh| {
        Ok(remove_small_components(mesh, 0.25))
    });
}

#[test]
fn gpu_remove_faces_and_unreferenced_vertices_match_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = square();
    compare_op(&ctx, "remove_faces", &vertices, &faces, |mesh| {
        mesh.remove_faces(&[false, true])
    });

    let mut with_unreferenced = vertices;
    with_unreferenced.extend_from_slice(&[9.0, 9.0, 9.0]);
    compare_op(
        &ctx,
        "remove_unreferenced_vertices",
        &with_unreferenced,
        &faces,
        Mesh::remove_unreferenced_vertices,
    );
}

#[test]
fn gpu_simplify_bounds_and_parity_policy() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let goldens = load_goldens();
    let cpu_ctx = cpu_context();
    for fixture in [
        "cube.obj",
        "square_with_hole.obj",
        "torus.obj",
        "xatlas/cube.obj",
    ] {
        let golden_bounds = golden_simplify(&goldens, fixture, "target_6_bounds");
        let target = golden_bounds
            .get("target_faces")
            .and_then(Json::as_usize)
            .unwrap_or_else(|| panic!("{fixture}: missing target_faces"));
        let min_faces = golden_bounds
            .get("min_faces")
            .and_then(Json::as_usize)
            .unwrap_or_else(|| panic!("{fixture}: missing min_faces"));
        let max_faces = golden_bounds
            .get("max_faces")
            .and_then(Json::as_usize)
            .unwrap_or_else(|| panic!("{fixture}: missing max_faces"));
        let options = SimplifyOptions::default().with_target_faces(target);

        let mut cpu_mesh = load_fixture_mesh(&cpu_ctx, fixture);
        let cpu_stats = match cpu_mesh.simplify(options) {
            Ok(stats) => stats,
            Err(err) => panic!("{fixture}: CPU simplify failed: {err}"),
        };
        assert_cpu_stats(&cpu_stats, &format!("{fixture} CPU simplify"));
        let cpu_data = assert_valid_mesh(&mut cpu_mesh);
        assert_simplified_valid(&cpu_data, target, &format!("{fixture} CPU simplify"));
        assert!(
            cpu_data.num_faces() >= min_faces && cpu_data.num_faces() <= max_faces,
            "{fixture}: CPU faces {} outside golden bounds {min_faces}..={max_faces}",
            cpu_data.num_faces()
        );

        let mut gpu_mesh = load_fixture_mesh(&ctx, fixture);
        let gpu_stats = match gpu_mesh.simplify(options) {
            Ok(stats) => stats,
            Err(err) => panic!("{fixture}: GPU simplify failed: {err}"),
        };
        assert_gpu_stats(&ctx, &gpu_stats, &format!("{fixture} GPU simplify"), true);
        let gpu_data = assert_valid_mesh(&mut gpu_mesh);
        assert_simplified_valid(&gpu_data, target, &format!("{fixture} GPU simplify"));
        assert!(
            gpu_data.num_faces() >= min_faces && gpu_data.num_faces() <= max_faces,
            "{fixture}: GPU faces {} outside golden bounds {min_faces}..={max_faces}",
            gpu_data.num_faces()
        );
        if fixture == "torus.obj" {
            // Torus target 6 exercises the positive-target fallback extension:
            // CPU and GPU f32 QEM cost tie paths select different valid
            // reductions (currently CPU 4V/4F, GPU 5V/6F), so exact backend
            // mesh parity is not required. Assert bitwise deterministic
            // repeated runs for both backends instead.
            let mut cpu_repeat = load_fixture_mesh(&cpu_ctx, fixture);
            cpu_repeat
                .simplify(options)
                .unwrap_or_else(|err| panic!("{fixture}: CPU repeat simplify failed: {err}"));
            let cpu_repeat_data = assert_valid_mesh(&mut cpu_repeat);
            assert_bitwise_equal(
                &format!("{fixture} CPU simplify repeat"),
                &cpu_data,
                &cpu_repeat_data,
            );

            let mut gpu_repeat = load_fixture_mesh(&ctx, fixture);
            gpu_repeat
                .simplify(options)
                .unwrap_or_else(|err| panic!("{fixture}: GPU repeat simplify failed: {err}"));
            let gpu_repeat_data = assert_valid_mesh(&mut gpu_repeat);
            assert_bitwise_equal(
                &format!("{fixture} GPU simplify repeat"),
                &gpu_data,
                &gpu_repeat_data,
            );
        } else {
            assert_mesh_parity(&format!("{fixture} simplify"), &gpu_data, &cpu_data);
        }
    }
}

#[test]
fn gpu_repeated_runs_are_bitwise_deterministic() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let goldens = load_goldens();

    // Every cleanup operation exercises a fixture that actually mutates so
    // repeated runs test changed outputs rather than no-op identity.
    let cases = [
        ("remove_duplicate_faces", "duplicate_faces.obj"),
        ("remove_degenerate_faces", "xatlas/zero_length_edge.obj"),
        ("fill_holes", "square_with_hole.obj"),
        ("remove_non_manifold_faces", "non_manifold.obj"),
        ("unify_face_orientations", "flipped_orientation.obj"),
    ];
    for (op, fixture) in cases {
        let input = load_fixture(fixture);
        let mut first = load_fixture_mesh(&ctx, fixture);
        let first_stats = apply_cleanup(&mut first, op, &goldens);
        let first_data = assert_valid_mesh(&mut first);
        assert!(
            first_data.faces() != input.faces()
                || first_data.num_vertices() != input.num_vertices(),
            "{fixture}/{op}: cleanup fixture must mutate the mesh"
        );

        let mut second = load_fixture_mesh(&ctx, fixture);
        let second_stats = apply_cleanup(&mut second, op, &goldens);
        let second_data = assert_valid_mesh(&mut second);

        assert_bitwise_equal(&format!("{fixture}/{op} repeat"), &first_data, &second_data);
        assert_eq!(
            first_stats.stages(),
            second_stats.stages(),
            "{fixture}/{op}: stages repeat"
        );
        assert_eq!(
            first_stats.dispatches(),
            second_stats.dispatches(),
            "{fixture}/{op}: dispatches repeat"
        );
    }

    // Simplify repeated runs must match bitwise and dispatch the same stages.
    let options = SimplifyOptions::default().with_target_faces(6);
    let mut simplify_first = load_fixture_mesh(&ctx, "cube.obj");
    let first_stats = match simplify_first.simplify(options) {
        Ok(stats) => stats,
        Err(err) => panic!("first simplify failed: {err}"),
    };
    let first_data = assert_valid_mesh(&mut simplify_first);
    let mut simplify_second = load_fixture_mesh(&ctx, "cube.obj");
    let second_stats = match simplify_second.simplify(options) {
        Ok(stats) => stats,
        Err(err) => panic!("second simplify failed: {err}"),
    };
    let second_data = assert_valid_mesh(&mut simplify_second);
    assert_bitwise_equal("cube simplify repeat", &first_data, &second_data);
    assert_eq!(first_stats.stages(), second_stats.stages());
    assert_eq!(first_stats.dispatches(), second_stats.dispatches());
}
