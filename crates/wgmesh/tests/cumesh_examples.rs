#![forbid(unsafe_code)]

mod parity_common;

use std::ffi::{OsStr, OsString};
use std::fs;

use parity_common::{
    CLEANUP_OPS, FIXTURE_NAMES, Json, TempDir, apply_cleanup, assert_clean_summary_json,
    assert_cleanup_matches_golden, assert_connectivity_parity, assert_cpu_stats,
    assert_geometry_parity, assert_golden_provenance, assert_gpu_stats, assert_mesh_parity,
    assert_positions_close, assert_simplified_valid, assert_simplify_summary_json,
    assert_topology_matches_golden, assert_valid_mesh, cli_binary, cpu_context, fixture_path,
    golden_cleanup, golden_fixture, golden_params, golden_simplify, gpu_context, load_bunny,
    load_fixture, load_fixture_mesh, load_goldens, mesh_from, orientation_conflicts, run_cli,
    test_backend_disabled,
};
use wgmesh::{
    Backend, FillHolesOptions, GpuContext, Mesh, MeshData, OpStats, RemoveDegenerateOptions,
    RemoveSmallComponentsOptions, SimplifyOptions,
};

fn run_cleanup_example(
    ctx: &GpuContext,
    fixture: &str,
    op: &str,
    goldens: &Json,
) -> (MeshData, OpStats) {
    let label = format!("{fixture}/{op}");
    let mut mesh = load_fixture_mesh(ctx, fixture);
    let stats = apply_cleanup(&mut mesh, op, goldens);
    match ctx.backend() {
        Backend::Cpu => assert_cpu_stats(&stats, &label),
        Backend::Gpu(_) => assert_gpu_stats(ctx, &stats, &label, true),
        Backend::Auto => panic!("{label}: unresolved Auto backend"),
    }
    let data = assert_valid_mesh(&mut mesh);
    let entry = golden_cleanup(goldens, fixture, op);
    assert_cleanup_matches_golden(&data, entry, &label);
    (data, stats)
}

fn run_simplify_example(
    ctx: &GpuContext,
    fixture: &str,
    target: usize,
    label: &str,
) -> (MeshData, OpStats) {
    let mut mesh = load_fixture_mesh(ctx, fixture);
    let stats = match mesh.simplify(SimplifyOptions::default().with_target_faces(target)) {
        Ok(stats) => stats,
        Err(err) => panic!("{label}: simplify failed: {err}"),
    };
    match ctx.backend() {
        Backend::Cpu => assert_cpu_stats(&stats, label),
        Backend::Gpu(_) => assert_gpu_stats(ctx, &stats, label, true),
        Backend::Auto => panic!("{label}: unresolved Auto backend"),
    }
    let data = assert_valid_mesh(&mut mesh);
    (data, stats)
}

fn mesh_from_data(ctx: &GpuContext, data: &MeshData, label: &str) -> Mesh {
    Mesh::from_mesh_data(ctx, data.clone())
        .unwrap_or_else(|err| panic!("{label}: from_mesh_data failed: {err}"))
}

fn boundary_loop_count(ctx: &GpuContext, data: &MeshData, label: &str) -> usize {
    let mut mesh = mesh_from_data(ctx, data, label);
    mesh.connectivity()
        .map(|connectivity| connectivity.num_boundary_loops())
        .unwrap_or_else(|err| panic!("{label}: connectivity failed: {err}"))
}

fn conflicts(ctx: &GpuContext, data: &MeshData, label: &str) -> usize {
    let mut mesh = mesh_from_data(ctx, data, label);
    let connectivity = mesh
        .connectivity()
        .cloned()
        .unwrap_or_else(|err| panic!("{label}: connectivity failed: {err}"));
    orientation_conflicts(data, &connectivity)
}

fn assert_gpu_caches_match_cpu(label: &str, gpu_mesh: &mut Mesh, cpu_mesh: &mut Mesh) {
    let gpu_geometry = gpu_mesh
        .geometry()
        .cloned()
        .unwrap_or_else(|err| panic!("{label}: GPU geometry failed: {err}"));
    let cpu_geometry = cpu_mesh
        .geometry()
        .cloned()
        .unwrap_or_else(|err| panic!("{label}: CPU geometry failed: {err}"));
    assert_geometry_parity(label, &gpu_geometry, &cpu_geometry);

    let gpu_connectivity = gpu_mesh
        .connectivity()
        .cloned()
        .unwrap_or_else(|err| panic!("{label}: GPU connectivity failed: {err}"));
    let cpu_connectivity = cpu_mesh
        .connectivity()
        .cloned()
        .unwrap_or_else(|err| panic!("{label}: CPU connectivity failed: {err}"));
    assert_connectivity_parity(label, &gpu_connectivity, &cpu_connectivity);
}

fn compare_basic_op<F>(ctx: &GpuContext, label: &str, vertices: &[f32], faces: &[u32], op: F)
where
    F: Fn(&mut Mesh) -> wgmesh::Result<OpStats>,
{
    let cpu_ctx = cpu_context();
    let mut cpu_mesh = mesh_from(&cpu_ctx, vertices, faces);
    let cpu_stats = match op(&mut cpu_mesh) {
        Ok(stats) => stats,
        Err(err) => panic!("{label}: CPU op failed: {err}"),
    };
    assert_cpu_stats(&cpu_stats, &format!("{label} CPU"));
    let cpu_data = assert_valid_mesh(&mut cpu_mesh);

    let mut gpu_mesh = mesh_from(ctx, vertices, faces);
    assert!(
        matches!(gpu_mesh.backend(), Backend::Gpu(_)),
        "{label}: expected GPU storage"
    );
    let gpu_stats = match op(&mut gpu_mesh) {
        Ok(stats) => stats,
        Err(err) => panic!("{label}: GPU op failed: {err}"),
    };
    assert_gpu_stats(ctx, &gpu_stats, label, true);
    let gpu_data = assert_valid_mesh(&mut gpu_mesh);
    assert_mesh_parity(label, &gpu_data, &cpu_data);
}

fn arg(value: impl AsRef<OsStr>) -> OsString {
    value.as_ref().to_os_string()
}

fn assert_usage_error(output: &parity_common::CliOutput, label: &str) {
    assert_eq!(
        output.status, 2,
        "{label}: expected usage exit 2\nstdout:\n{}\nstderr:\n{}",
        output.stdout, output.stderr
    );
    assert!(
        output.stdout.trim().is_empty(),
        "{label}: usage error wrote stdout: {}",
        output.stdout
    );
    assert!(
        !output.stderr.trim().is_empty(),
        "{label}: usage error wrote no stderr"
    );
}

#[test]
fn golden_provenance_and_fixture_manifest_are_pinned() {
    let goldens = load_goldens();
    assert_golden_provenance(&goldens);
    let fixtures = goldens
        .get("fixtures")
        .and_then(Json::as_object)
        .unwrap_or_else(|| panic!("goldens missing fixtures object"));
    assert_eq!(
        fixtures.len(),
        FIXTURE_NAMES.len(),
        "committed fixture count"
    );
    for fixture in FIXTURE_NAMES {
        let path = fixture_path(fixture);
        assert!(path.is_file(), "missing committed fixture {fixture}");
        let golden = golden_fixture(&goldens, fixture);
        assert!(
            golden
                .get("description")
                .and_then(Json::as_str)
                .is_some_and(|description| !description.is_empty()),
            "{fixture}: missing description"
        );
        assert!(
            golden.get("topology").is_some(),
            "{fixture}: missing topology"
        );
        for op in CLEANUP_OPS {
            assert!(
                golden
                    .get("cleanup")
                    .and_then(|cleanup| cleanup.get(op))
                    .is_some(),
                "{fixture}: missing cleanup golden {op}"
            );
        }
        assert!(
            golden
                .get("simplify")
                .and_then(|simplify| simplify.get("target_10000_noop"))
                .is_some(),
            "{fixture}: missing simplify target_10000_noop golden"
        );
    }
    let fill_entry = golden_cleanup(&goldens, "square_with_hole.obj", "fill_holes");
    assert!(
        (fill_entry
            .get("max_hole_perimeter")
            .and_then(Json::as_f64)
            .unwrap_or_else(|| panic!("fill golden missing max_hole_perimeter"))
            - 0.1)
            .abs()
            < 1e-9,
        "fill_holes golden must record max_hole_perimeter=0.1"
    );
    let params = golden_params(&goldens);
    assert_eq!(
        params.get("simplify_target_faces").and_then(Json::as_usize),
        Some(10_000)
    );
}

#[test]
fn fixture_topology_matches_golden_on_cpu() {
    let goldens = load_goldens();
    let cpu_ctx = cpu_context();
    for fixture in FIXTURE_NAMES {
        let mut mesh = load_fixture_mesh(&cpu_ctx, fixture);
        let golden = golden_fixture(&goldens, fixture);
        assert_topology_matches_golden(&mut mesh, golden, &format!("{fixture} CPU topology"));
    }
}

#[test]
fn all_cleanup_goldens_match_cpu_arrays() {
    let goldens = load_goldens();
    let cpu_ctx = cpu_context();
    for fixture in FIXTURE_NAMES {
        for op in CLEANUP_OPS {
            let _ = run_cleanup_example(&cpu_ctx, fixture, op, &goldens);
        }
    }
}

#[test]
fn example_remove_duplicate_faces_port_cpu_and_gpu() {
    let goldens = load_goldens();
    let fixture = "duplicate_faces.obj";
    let input = load_fixture(fixture);
    assert_eq!(input.num_faces(), 6);

    let cpu_ctx = cpu_context();
    let (cpu_data, _) = run_cleanup_example(&cpu_ctx, fixture, "remove_duplicate_faces", &goldens);
    assert_eq!(cpu_data.num_faces(), 2);
    assert_eq!(cpu_data.num_faces(), 6 - 4, "four duplicate faces dropped");
    assert_eq!(
        cpu_data.faces(),
        &[[0, 1, 2], [0, 2, 3]],
        "duplicate removal keeps first occurrence and winding"
    );

    let Some(gpu) = gpu_context() else {
        return;
    };
    let (gpu_data, _) = run_cleanup_example(&gpu, fixture, "remove_duplicate_faces", &goldens);
    assert_mesh_parity("duplicate_faces example", &gpu_data, &cpu_data);
}

#[test]
fn example_fill_holes_port_cpu_and_gpu() {
    let goldens = load_goldens();
    let fixture = "square_with_hole.obj";
    let input = load_fixture(fixture);
    let cpu_ctx = cpu_context();
    assert_eq!(
        boundary_loop_count(&cpu_ctx, &input, "square_with_hole input"),
        2
    );

    let (cpu_data, _) = run_cleanup_example(&cpu_ctx, fixture, "fill_holes", &goldens);
    assert_eq!(cpu_data.num_vertices(), 9);
    assert_eq!(cpu_data.num_faces(), 12);
    assert_eq!(
        boundary_loop_count(&cpu_ctx, &cpu_data, "square_with_hole filled"),
        1,
        "filling the inner hole decreases boundary loops from 2 to 1"
    );
    let centroid = cpu_data.positions()[8];
    for (got, want) in centroid.iter().zip([0.5f32, 0.5, 0.0]) {
        assert!(
            (got - want).abs() < 1e-5,
            "centroid mismatch: {centroid:?} vs [0.5, 0.5, 0.0]"
        );
    }

    let Some(gpu) = gpu_context() else {
        return;
    };
    let (gpu_data, _) = run_cleanup_example(&gpu, fixture, "fill_holes", &goldens);
    assert_eq!(
        boundary_loop_count(&cpu_ctx, &gpu_data, "square_with_hole GPU filled"),
        1
    );
    assert_mesh_parity("square_with_hole fill example", &gpu_data, &cpu_data);
}

#[test]
fn example_unify_orientations_port_cpu_and_gpu() {
    let goldens = load_goldens();
    let fixture = "flipped_orientation.obj";
    let input = load_fixture(fixture);
    let cpu_ctx = cpu_context();
    assert!(
        conflicts(&cpu_ctx, &input, "flipped input") > 0,
        "fixture must start with flipped faces"
    );

    let (cpu_data, _) = run_cleanup_example(&cpu_ctx, fixture, "unify_face_orientations", &goldens);
    assert_eq!(cpu_data.faces().len(), 4);
    assert_eq!(
        conflicts(&cpu_ctx, &cpu_data, "flipped unified CPU"),
        0,
        "unified mesh must have opposite winding on every manifold edge"
    );
    assert_eq!(
        cpu_data.faces()[0],
        input.faces()[0],
        "minimum face index anchors the component winding"
    );
    assert_ne!(cpu_data.faces(), input.faces());

    let Some(gpu) = gpu_context() else {
        return;
    };
    let (gpu_data, _) = run_cleanup_example(&gpu, fixture, "unify_face_orientations", &goldens);
    assert_eq!(conflicts(&cpu_ctx, &gpu_data, "flipped unified GPU"), 0);
    assert_mesh_parity("flipped unify example", &gpu_data, &cpu_data);
}

#[test]
fn example_simplify_target_10000_port_cpu_and_gpu() {
    let goldens = load_goldens();
    let target = golden_params(&goldens)
        .get("simplify_target_faces")
        .and_then(Json::as_usize)
        .unwrap_or_else(|| panic!("missing simplify target"));
    assert_eq!(target, 10_000);
    let cpu_ctx = cpu_context();
    let gpu = gpu_context();

    for fixture in FIXTURE_NAMES {
        let golden = golden_simplify(&goldens, fixture, "target_10000_noop");
        let expected_vertices = golden
            .get("vertex_count")
            .and_then(Json::as_usize)
            .unwrap_or_else(|| panic!("{fixture}: golden vertex_count"));
        let expected_faces = golden
            .get("face_count")
            .and_then(Json::as_usize)
            .unwrap_or_else(|| panic!("{fixture}: golden face_count"));
        let (cpu_data, _) = run_simplify_example(
            &cpu_ctx,
            fixture,
            target,
            &format!("{fixture} CPU simplify 10000"),
        );
        assert_eq!(cpu_data.num_vertices(), expected_vertices);
        assert_eq!(cpu_data.num_faces(), expected_faces);

        if let Some(gpu) = gpu.as_ref() {
            let (gpu_data, _) = run_simplify_example(
                gpu,
                fixture,
                target,
                &format!("{fixture} GPU simplify 10000"),
            );
            assert_eq!(gpu_data.num_vertices(), expected_vertices);
            assert_eq!(gpu_data.num_faces(), expected_faces);
            assert_mesh_parity(&format!("{fixture} simplify 10000"), &gpu_data, &cpu_data);
        }
    }
}

#[test]
fn example_basic_cleanup_ops_cpu_and_gpu() {
    let cpu_ctx = cpu_context();
    let gpu = gpu_context();

    let (vertices, faces) = parity_common::square();
    compare_basic_op_or_cpu(
        gpu.as_ref(),
        &cpu_ctx,
        "cleanup remove_faces",
        &vertices,
        &faces,
        &mut |mesh| mesh.remove_faces(&[false, true]),
    );
    let mut with_unreferenced = vertices.clone();
    with_unreferenced.extend_from_slice(&[9.0, 9.0, 9.0]);
    compare_basic_op_or_cpu(
        gpu.as_ref(),
        &cpu_ctx,
        "cleanup remove_unreferenced_vertices",
        &with_unreferenced,
        &faces,
        &mut |mesh| mesh.remove_unreferenced_vertices(),
    );

    let non_manifold = load_fixture("non_manifold.obj");
    let mut repaired = mesh_from(
        &cpu_ctx,
        non_manifold.as_flat_vertices(),
        non_manifold.as_flat_faces(),
    );
    repaired
        .repair_non_manifold_edges()
        .unwrap_or_else(|err| panic!("repair_non_manifold_edges failed: {err}"));
    let repaired_data = assert_valid_mesh(&mut repaired);
    assert_eq!(repaired_data.num_faces(), 3);
    if let Some(ctx) = gpu.as_ref() {
        compare_basic_op(
            ctx,
            "cleanup repair_non_manifold_edges",
            non_manifold.as_flat_vertices(),
            non_manifold.as_flat_faces(),
            Mesh::repair_non_manifold_edges,
        );
    }

    let component_vertices = [
        0.0f32, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        1.0, 1.0, 0.0, // 3
        1.0, 1.1, 0.0, // 4
    ];
    let component_faces = [0u32, 1, 2, 2, 3, 4];
    let mut small = mesh_from(&cpu_ctx, &component_vertices, &component_faces);
    small
        .remove_small_connected_components(
            RemoveSmallComponentsOptions::default().with_min_area(0.25),
        )
        .unwrap_or_else(|err| panic!("remove_small_connected_components failed: {err}"));
    let small_data = assert_valid_mesh(&mut small);
    assert_eq!(small_data.num_faces(), 1);
    if let Some(ctx) = gpu.as_ref() {
        compare_basic_op(
            ctx,
            "cleanup remove_small_connected_components",
            &component_vertices,
            &component_faces,
            |mesh| {
                mesh.remove_small_connected_components(
                    RemoveSmallComponentsOptions::default().with_min_area(0.25),
                )
            },
        );
    }
}

fn compare_basic_op_or_cpu<F>(
    gpu: Option<&GpuContext>,
    cpu_ctx: &GpuContext,
    label: &str,
    vertices: &[f32],
    faces: &[u32],
    op: &mut F,
) where
    F: FnMut(&mut Mesh) -> wgmesh::Result<OpStats>,
{
    let mut cpu_mesh = mesh_from(cpu_ctx, vertices, faces);
    let stats = match op(&mut cpu_mesh) {
        Ok(stats) => stats,
        Err(err) => panic!("{label}: CPU op failed: {err}"),
    };
    assert_cpu_stats(&stats, label);
    let cpu_data = assert_valid_mesh(&mut cpu_mesh);
    if let Some(ctx) = gpu {
        let mut gpu_mesh = mesh_from(ctx, vertices, faces);
        let stats = match op(&mut gpu_mesh) {
            Ok(stats) => stats,
            Err(err) => panic!("{label}: GPU op failed: {err}"),
        };
        assert_gpu_stats(ctx, &stats, label, true);
        let gpu_data = assert_valid_mesh(&mut gpu_mesh);
        assert_mesh_parity(label, &gpu_data, &cpu_data);
    }
}

#[test]
fn golden_ordering_semantics_match_committed_expectations() {
    let goldens = load_goldens();

    let duplicate = golden_cleanup(&goldens, "duplicate_faces.obj", "remove_duplicate_faces");
    assert_eq!(
        duplicate.get("vertex_count").and_then(Json::as_usize),
        Some(4)
    );
    assert_eq!(
        duplicate.get("face_count").and_then(Json::as_usize),
        Some(2)
    );
    assert_eq!(
        duplicate.get("faces"),
        Some(&Json::parse("[[0,1,2],[0,2,3]]")),
        "duplicate removal keeps first occurrence order"
    );

    let fill = golden_cleanup(&goldens, "square_with_hole.obj", "fill_holes");
    assert_eq!(fill.get("vertex_count").and_then(Json::as_usize), Some(9));
    assert_eq!(fill.get("face_count").and_then(Json::as_usize), Some(12));
    assert_eq!(
        fill.get("faces"),
        Some(&Json::parse(
            "[[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7],\
             [5,4,8],[7,4,8],[6,5,8],[7,6,8]]"
        )),
        "fill holes closes with sorted packed-edge fan using centroid vertex 8"
    );
    assert_eq!(
        fill.get("added_vertices"),
        Some(&Json::parse("[[0.5,0.5,0.0]]")),
        "fill holes appends one loop centroid"
    );

    let unify = golden_cleanup(
        &goldens,
        "flipped_orientation.obj",
        "unify_face_orientations",
    );
    assert_eq!(
        unify.get("faces"),
        Some(&Json::parse("[[0,2,1],[1,3,0],[0,3,2],[2,3,1]]")),
        "unify propagates from minimum face index without volume normalization"
    );

    let non_manifold = golden_cleanup(&goldens, "non_manifold.obj", "remove_non_manifold_faces");
    assert_eq!(
        non_manifold.get("vertex_count").and_then(Json::as_usize),
        Some(4)
    );
    assert_eq!(
        non_manifold.get("faces"),
        Some(&Json::parse("[[0,1,2],[0,1,3]]")),
        "non-manifold edge keeps first two incident faces"
    );
    assert_eq!(
        golden_cleanup(
            &goldens,
            "xatlas/zero_area_face.obj",
            "remove_degenerate_faces"
        )
        .get("face_count")
        .and_then(Json::as_usize),
        Some(0),
        "zero-area face is removed at default thresholds"
    );
}

#[test]
fn simplify_target_bounds_cpu() {
    let goldens = load_goldens();
    let cpu_ctx = cpu_context();
    for fixture in [
        "cube.obj",
        "square_with_hole.obj",
        "torus.obj",
        "xatlas/cube.obj",
    ] {
        let golden = golden_simplify(&goldens, fixture, "target_6_bounds");
        let target = golden
            .get("target_faces")
            .and_then(Json::as_usize)
            .unwrap_or_else(|| panic!("{fixture}: missing target_faces"));
        let min_faces = golden
            .get("min_faces")
            .and_then(Json::as_usize)
            .unwrap_or_else(|| panic!("{fixture}: missing min_faces"));
        let max_faces = golden
            .get("max_faces")
            .and_then(Json::as_usize)
            .unwrap_or_else(|| panic!("{fixture}: missing max_faces"));
        let label = format!("{fixture} CPU simplify bounds");
        let (data, _) = run_simplify_example(&cpu_ctx, fixture, target, &label);
        assert_simplified_valid(&data, target, &label);
        assert!(
            data.num_faces() >= min_faces && data.num_faces() <= max_faces,
            "{label}: faces {} outside golden bounds {min_faces}..={max_faces}",
            data.num_faces()
        );
    }
}

#[test]
fn simplify_target_bounds_gpu_and_policy() {
    let Some(gpu) = gpu_context() else {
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
        let golden = golden_simplify(&goldens, fixture, "target_6_bounds");
        let target = golden
            .get("target_faces")
            .and_then(Json::as_usize)
            .unwrap_or_else(|| panic!("{fixture}: missing target_faces"));
        let min_faces = golden
            .get("min_faces")
            .and_then(Json::as_usize)
            .unwrap_or_else(|| panic!("{fixture}: missing min_faces"));
        let max_faces = golden
            .get("max_faces")
            .and_then(Json::as_usize)
            .unwrap_or_else(|| panic!("{fixture}: missing max_faces"));
        let label = format!("{fixture} GPU simplify bounds");
        let cpu_label = format!("{label} CPU");
        let (cpu_data, _) = run_simplify_example(&cpu_ctx, fixture, target, &cpu_label);
        assert_simplified_valid(&cpu_data, target, &cpu_label);
        assert!(
            cpu_data.num_faces() >= min_faces && cpu_data.num_faces() <= max_faces,
            "{cpu_label}: faces {} outside golden bounds {min_faces}..={max_faces}",
            cpu_data.num_faces()
        );
        let (gpu_data, _) = run_simplify_example(&gpu, fixture, target, &label);
        assert_simplified_valid(&gpu_data, target, &label);
        assert!(
            gpu_data.num_faces() >= min_faces && gpu_data.num_faces() <= max_faces,
            "{label}: faces {} outside golden bounds {min_faces}..={max_faces}",
            gpu_data.num_faces()
        );
        if fixture == "torus.obj" {
            // Torus target 6 exercises the positive-target fallback extension:
            // CPU and GPU f32 QEM cost tie paths select different valid
            // reductions (currently CPU 4V/4F, GPU 5V/6F), so exact backend
            // mesh parity is not required. Assert deterministic repeated runs
            // for both backends instead.
            let (cpu_repeat, _) =
                run_simplify_example(&cpu_ctx, fixture, target, &format!("{cpu_label} repeat"));
            assert_eq!(
                cpu_data.faces(),
                cpu_repeat.faces(),
                "{label}: repeated CPU faces"
            );
            assert_eq!(
                cpu_data.positions(),
                cpu_repeat.positions(),
                "{label}: repeated CPU positions"
            );
            let (gpu_repeat, _) =
                run_simplify_example(&gpu, fixture, target, &format!("{label} repeat"));
            assert_eq!(
                gpu_data.faces(),
                gpu_repeat.faces(),
                "{label}: repeated GPU faces"
            );
            assert_eq!(
                gpu_data.positions(),
                gpu_repeat.positions(),
                "{label}: repeated GPU positions"
            );
        } else {
            assert_mesh_parity(&label, &gpu_data, &cpu_data);
        }
    }
}

#[test]
fn bunny_cleanup_metric_gates_cpu_and_gpu() {
    let Some(bunny) = load_bunny() else {
        return;
    };
    assert_eq!(bunny.num_vertices(), 35_947, "bunny vertex count");
    assert_eq!(bunny.num_faces(), 69_451, "bunny face count");
    let cpu_ctx = cpu_context();
    let initial_loops = boundary_loop_count(&cpu_ctx, &bunny, "bunny input");
    assert_eq!(initial_loops, 5, "bunny input boundary loops");
    let gpu = gpu_context();

    type OpCase = (&'static str, fn(&mut Mesh) -> wgmesh::Result<OpStats>);
    let cases: [OpCase; 5] = [
        ("remove_duplicate_faces", Mesh::remove_duplicate_faces),
        ("remove_degenerate_faces", |mesh| {
            mesh.remove_degenerate_faces(RemoveDegenerateOptions::default())
        }),
        ("fill_holes", |mesh| {
            mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(0.1))
        }),
        ("remove_non_manifold_faces", Mesh::remove_non_manifold_faces),
        ("unify_face_orientations", Mesh::unify_face_orientations),
    ];

    if let Some(ctx) = gpu.as_ref() {
        let mut cpu_direct = mesh_from(&cpu_ctx, bunny.as_flat_vertices(), bunny.as_flat_faces());
        let _ = assert_valid_mesh(&mut cpu_direct);
        let mut gpu_direct = mesh_from(ctx, bunny.as_flat_vertices(), bunny.as_flat_faces());
        let _ = assert_valid_mesh(&mut gpu_direct);
        assert_gpu_caches_match_cpu("bunny direct", &mut gpu_direct, &mut cpu_direct);
    }

    for (label, op) in cases {
        let mut cpu_mesh = mesh_from(&cpu_ctx, bunny.as_flat_vertices(), bunny.as_flat_faces());
        let cpu_stats = match op(&mut cpu_mesh) {
            Ok(stats) => stats,
            Err(err) => panic!("bunny CPU {label} failed: {err}"),
        };
        assert_cpu_stats(&cpu_stats, &format!("bunny CPU {label}"));
        let cpu_data = assert_valid_mesh(&mut cpu_mesh);
        let dropped = bunny.num_faces().saturating_sub(cpu_data.num_faces());
        let cpu_loops = boundary_loop_count(&cpu_ctx, &cpu_data, label);
        assert!(
            !cpu_data.is_empty(),
            "bunny CPU {label}: output became empty"
        );
        match label {
            "remove_duplicate_faces" | "remove_degenerate_faces" => {
                // Healthy bunny has no duplicates or degenerate faces.
                assert_eq!(
                    dropped, 0,
                    "bunny {label}: healthy input must drop exactly zero faces"
                );
            }
            "fill_holes" => {
                assert_eq!(
                    cpu_data.num_vertices(),
                    bunny.num_vertices() + 4,
                    "bunny fill_holes expected one appended centroid per eligible loop"
                );
                assert_eq!(
                    cpu_data.num_faces(),
                    bunny.num_faces() + 143,
                    "bunny fill_holes expected 143 added fan faces"
                );
                assert_eq!(
                    cpu_loops, 1,
                    "bunny fill_holes expected boundary loops to drop from {initial_loops} to 1"
                );
            }
            "remove_non_manifold_faces" => {
                assert_eq!(
                    dropped, 0,
                    "bunny remove_non_manifold_faces: healthy input must drop exactly zero faces"
                );
            }
            "unify_face_orientations" => {
                assert_eq!(
                    conflicts(&cpu_ctx, &cpu_data, "bunny unified CPU"),
                    0,
                    "bunny unify_face_orientations left orientation conflicts"
                );
            }
            _ => unreachable!(),
        }

        if let Some(ctx) = gpu.as_ref() {
            let mut gpu_mesh = mesh_from(ctx, bunny.as_flat_vertices(), bunny.as_flat_faces());
            let gpu_stats = match op(&mut gpu_mesh) {
                Ok(stats) => stats,
                Err(err) => panic!("bunny GPU {label} failed: {err}"),
            };
            assert_gpu_stats(ctx, &gpu_stats, &format!("bunny GPU {label}"), true);
            // Validate the readback payload and exercise lazy GPU geometry and
            // connectivity directly on bunny-scale output, then compare both
            // caches against the CPU reference.
            let gpu_data = assert_valid_mesh(&mut gpu_mesh);
            assert_gpu_caches_match_cpu(
                &format!("bunny GPU {label}"),
                &mut gpu_mesh,
                &mut cpu_mesh,
            );
            if label == "fill_holes" {
                // Multi-loop fill appends one centroid per eligible loop. After
                // the connectivity scratch-lifetime fix, GPU and CPU emit the
                // same appended centroid order and fan faces, so assert exact
                // face-order and centroid-position parity alongside counts and
                // the boundary-loop decrease.
                assert_eq!(gpu_data.num_vertices(), cpu_data.num_vertices());
                assert_eq!(gpu_data.num_faces(), cpu_data.num_faces());
                assert_eq!(
                    gpu_data.faces(),
                    cpu_data.faces(),
                    "bunny fill_holes GPU/CPU exact appended face order"
                );
                assert_positions_close(
                    "bunny fill_holes GPU/CPU appended centroids",
                    &gpu_data.positions()[bunny.num_vertices()..],
                    &cpu_data.positions()[bunny.num_vertices()..],
                );
                assert_positions_close(
                    "bunny fill_holes GPU/CPU original vertices",
                    &gpu_data.positions()[..bunny.num_vertices()],
                    &cpu_data.positions()[..bunny.num_vertices()],
                );
                let gpu_loops = boundary_loop_count(&cpu_ctx, &gpu_data, "bunny filled GPU");
                assert_eq!(gpu_loops, cpu_loops);
                assert!(gpu_loops < initial_loops);
            } else {
                assert_mesh_parity(&format!("bunny {label}"), &gpu_data, &cpu_data);
            }
            if label == "unify_face_orientations" {
                assert_eq!(conflicts(&cpu_ctx, &gpu_data, "bunny unified GPU"), 0);
            }
        }
    }
}

fn mesh_surface_area(data: &MeshData) -> f64 {
    let mut total = 0.0_f64;
    for face in data.faces() {
        let a = data.positions()[face[0] as usize];
        let b = data.positions()[face[1] as usize];
        let c = data.positions()[face[2] as usize];
        let ab = [
            f64::from(b[0]) - f64::from(a[0]),
            f64::from(b[1]) - f64::from(a[1]),
            f64::from(b[2]) - f64::from(a[2]),
        ];
        let ac = [
            f64::from(c[0]) - f64::from(a[0]),
            f64::from(c[1]) - f64::from(a[1]),
            f64::from(c[2]) - f64::from(a[2]),
        ];
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        total += 0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
    }
    total
}

fn mesh_bounds(data: &MeshData) -> ([f64; 3], [f64; 3]) {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for position in data.positions() {
        for axis in 0..3 {
            let value = f64::from(position[axis]);
            min[axis] = min[axis].min(value);
            max[axis] = max[axis].max(value);
        }
    }
    (min, max)
}

#[test]
fn bunny_simplify_face_target_gate_cpu_and_gpu() {
    let Some(bunny) = load_bunny() else {
        return;
    };
    let goldens = load_goldens();
    let target = golden_params(&goldens)
        .get("simplify_target_faces")
        .and_then(Json::as_usize)
        .unwrap_or_else(|| panic!("missing simplify target"));
    assert_eq!(target, 10_000);
    let cpu_ctx = cpu_context();
    let mut cpu_mesh = mesh_from(&cpu_ctx, bunny.as_flat_vertices(), bunny.as_flat_faces());
    let cpu_stats = match cpu_mesh.simplify(SimplifyOptions::default().with_target_faces(target)) {
        Ok(stats) => stats,
        Err(err) => panic!("bunny CPU simplify failed: {err}"),
    };
    assert_cpu_stats(&cpu_stats, "bunny CPU simplify");
    let cpu_data = assert_valid_mesh(&mut cpu_mesh);
    assert_simplified_valid(&cpu_data, target, "bunny CPU simplify");

    let Some(gpu) = gpu_context() else {
        return;
    };
    let mut gpu_mesh = mesh_from(&gpu, bunny.as_flat_vertices(), bunny.as_flat_faces());
    let gpu_stats = match gpu_mesh.simplify(SimplifyOptions::default().with_target_faces(target)) {
        Ok(stats) => stats,
        Err(err) => panic!("bunny GPU simplify failed: {err}"),
    };
    assert_gpu_stats(&gpu, &gpu_stats, "bunny GPU simplify", true);
    // Exercise GPU geometry and connectivity directly on simplified bunny
    // output as well as validating the readback payload.
    let gpu_data = assert_valid_mesh(&mut gpu_mesh);
    assert_simplified_valid(&gpu_data, target, "bunny GPU simplify");
    // Observed deterministic backend results on the committed bunny input:
    // CPU 4,699 vertices / 9,327 faces, GPU 4,802 vertices / 9,540 faces
    // (face difference 213). Simplify exact reduced counts are not part of the
    // Reference contract and floating QEM cost tie ordering may differ across
    // backends; allow CPU/GPU face counts to differ by at most 5% of the target
    // while both stay within the target bound and validity checks above.
    let tolerance = target / 20;
    let difference = cpu_data.num_faces().abs_diff(gpu_data.num_faces());
    assert!(
        difference <= tolerance,
        "bunny simplify CPU/GPU face count difference {difference} exceeds tolerance {tolerance} \
         (CPU {} vs GPU {})",
        cpu_data.num_faces(),
        gpu_data.num_faces()
    );

    // Geometric quality parity: face counts alone cannot detect a simplify
    // regression that preserves validity and target counts while moving the
    // surface. Compare total surface area and bounding extents.
    let cpu_area = mesh_surface_area(&cpu_data);
    let gpu_area = mesh_surface_area(&gpu_data);
    assert!(
        cpu_area.is_finite() && cpu_area > 0.0,
        "CPU area {cpu_area}"
    );
    assert!(
        gpu_area.is_finite() && gpu_area > 0.0,
        "GPU area {gpu_area}"
    );
    let area_difference = (cpu_area - gpu_area).abs();
    assert!(
        area_difference <= cpu_area * 0.02,
        "bunny simplify CPU/GPU surface area differs by {area_difference:.6} ({:.2}%): \
         CPU {cpu_area:.6}, GPU {gpu_area:.6}",
        area_difference / cpu_area * 100.0
    );
    let (cpu_min, cpu_max) = mesh_bounds(&cpu_data);
    let (gpu_min, gpu_max) = mesh_bounds(&gpu_data);
    let diagonal = (0..3)
        .map(|axis| cpu_max[axis] - cpu_min[axis])
        .map(|extent| extent * extent)
        .sum::<f64>()
        .sqrt();
    assert!(
        diagonal.is_finite() && diagonal > 0.0,
        "bbox diagonal {diagonal}"
    );
    let extent_tolerance = diagonal * 0.05;
    for axis in 0..3 {
        let min_difference = (cpu_min[axis] - gpu_min[axis]).abs();
        let max_difference = (cpu_max[axis] - gpu_max[axis]).abs();
        assert!(
            min_difference <= extent_tolerance && max_difference <= extent_tolerance,
            "bunny simplify axis {axis} bounds differ beyond {extent_tolerance:.6}: \
             CPU [{:.6}, {:.6}], GPU [{:.6}, {:.6}]",
            cpu_min[axis],
            cpu_max[axis],
            gpu_min[axis],
            gpu_max[axis]
        );
    }
}

#[test]
fn cli_info_json_cpu_reports_counts_and_stats() {
    let Some(binary) = cli_binary() else {
        return;
    };
    let output = run_cli(
        &binary,
        vec![
            arg("info"),
            arg(fixture_path("cube.obj")),
            arg("--backend"),
            arg("cpu"),
            arg("--adapter"),
            arg("auto"),
            arg("--json"),
        ],
    );
    output.assert_success("cli info cpu");
    let json = output.json_object("cli info cpu");
    let expected = [
        ("vertices", 8usize),
        ("faces", 12),
        ("edges", 18),
        ("boundaries", 0),
        ("face_components", 1),
        ("boundary_loops", 0),
        ("euler_characteristic", 2),
    ];
    for (key, value) in expected {
        assert_eq!(
            json.get(key).and_then(Json::as_usize),
            Some(value),
            "info JSON field {key}"
        );
    }
    for key in ["backend", "requested_backend"] {
        let reported = json
            .get(key)
            .and_then(Json::as_str)
            .unwrap_or_else(|| panic!("info JSON missing string field {key}"));
        assert!(
            reported.to_ascii_lowercase().contains("cpu"),
            "info JSON {key} = {reported:?}"
        );
    }
    for key in ["adapter", "wgpu_backend"] {
        let value = json
            .get(key)
            .unwrap_or_else(|| panic!("info JSON missing field {key}"));
        assert!(
            value.is_null() || value.as_str().is_some(),
            "info JSON {key} must be string or null, got {value:?}"
        );
    }
    for key in ["stages", "dispatches", "elapsed_ms"] {
        let value = json
            .get(key)
            .and_then(Json::as_f64)
            .unwrap_or_else(|| panic!("info JSON missing numeric field {key}"));
        assert!(value >= 0.0, "info JSON {key} = {value}");
    }
    assert_eq!(
        json.get("skipped_analysis").and_then(Json::as_bool),
        Some(false),
        "info JSON skipped_analysis"
    );
}

#[test]
fn cli_info_skip_analysis_cpu() {
    let Some(binary) = cli_binary() else {
        return;
    };
    let output = run_cli(
        &binary,
        vec![
            arg("info"),
            arg(fixture_path("square_with_hole.obj")),
            arg("--skip-analysis"),
            arg("--backend"),
            arg("cpu"),
            arg("--json"),
        ],
    );
    output.assert_success("cli info skip-analysis");
    let json = output.json_object("cli info skip-analysis");
    assert_eq!(json.get("vertices").and_then(Json::as_usize), Some(8));
    assert_eq!(json.get("faces").and_then(Json::as_usize), Some(8));
    assert_eq!(
        json.get("skipped_analysis").and_then(Json::as_bool),
        Some(true)
    );
    for key in [
        "edges",
        "boundaries",
        "face_components",
        "boundary_loops",
        "euler_characteristic",
        "backend",
        "requested_backend",
        "adapter",
        "wgpu_backend",
        "stages",
        "dispatches",
        "elapsed_ms",
    ] {
        assert!(
            json.get(key).is_some(),
            "skip-analysis JSON missing field {key}: {json:?}"
        );
    }
}

#[test]
fn cli_clean_outputs_loadable_mesh_and_matches_cpu_reference() {
    let Some(binary) = cli_binary() else {
        return;
    };
    let temp = TempDir::new("cli-clean");
    let input = fixture_path("square_with_hole.obj");
    let output_path = temp.path().join("cleaned.obj");
    let output = run_cli(
        &binary,
        vec![
            arg("--backend"),
            arg("cpu"),
            arg("--json"),
            arg("clean"),
            arg(&input),
            arg(&output_path),
            arg("--fill-holes"),
            arg("0.1"),
            arg("--unify-face-orientations"),
            arg("--remove-unreferenced-vertices"),
        ],
    );
    output.assert_success("cli clean cpu");
    let json = output.json_object("cli clean cpu");
    assert!(output_path.is_file(), "cli clean did not write output");

    let loaded = wgmesh::io::load_mesh(&output_path)
        .unwrap_or_else(|err| panic!("cli clean output failed to load: {err}"));
    let cpu_ctx = cpu_context();
    let mut reference = load_fixture_mesh(&cpu_ctx, "square_with_hole.obj");
    reference
        .fill_holes(FillHolesOptions::default().with_max_hole_perimeter(0.1))
        .unwrap_or_else(|err| panic!("reference fill_holes failed: {err}"));
    reference
        .unify_face_orientations()
        .unwrap_or_else(|err| panic!("reference unify failed: {err}"));
    reference
        .remove_unreferenced_vertices()
        .unwrap_or_else(|err| panic!("reference remove_unreferenced failed: {err}"));
    let reference = reference
        .to_cpu()
        .unwrap_or_else(|err| panic!("reference to_cpu failed: {err}"));
    assert_mesh_parity("cli clean cpu", &loaded, &reference);
    assert_eq!(loaded.num_vertices(), 9);
    assert_eq!(loaded.num_faces(), 12);
    assert_clean_summary_json(
        &json,
        "cpu",
        (8, 8),
        (loaded.num_vertices(), loaded.num_faces()),
        &[
            "fill_holes",
            "unify_face_orientations",
            "remove_unreferenced_vertices",
        ],
        "cli clean cpu",
    );
}

#[test]
fn cli_clean_no_flags_copies_mesh() {
    let Some(binary) = cli_binary() else {
        return;
    };
    let temp = TempDir::new("cli-clean-noop");
    let input = fixture_path("cube.obj");
    let output_path = temp.path().join("copied.ply");
    let output = run_cli(
        &binary,
        vec![
            arg("clean"),
            arg(&input),
            arg(&output_path),
            arg("--backend"),
            arg("cpu"),
            arg("--json"),
        ],
    );
    output.assert_success("cli clean no flags");
    let json = output.json_object("cli clean no flags");
    let loaded = wgmesh::io::load_mesh(&output_path)
        .unwrap_or_else(|err| panic!("cli clean no-flags output failed to load: {err}"));
    let source = load_fixture("cube.obj");
    assert_mesh_parity("cli clean no flags", &loaded, &source);
    assert_clean_summary_json(
        &json,
        "cpu",
        (source.num_vertices(), source.num_faces()),
        (loaded.num_vertices(), loaded.num_faces()),
        &[],
        "cli clean no flags",
    );
}

#[test]
fn cli_simplify_outputs_loadable_mesh_and_matches_cpu_reference() {
    let Some(binary) = cli_binary() else {
        return;
    };
    let temp = TempDir::new("cli-simplify");
    let input = fixture_path("cube.obj");
    let output_path = temp.path().join("simplified.obj");
    let output = run_cli(
        &binary,
        vec![
            arg("simplify"),
            arg(&input),
            arg(&output_path),
            arg("--target-faces"),
            arg("6"),
            arg("--backend"),
            arg("cpu"),
            arg("--json"),
        ],
    );
    output.assert_success("cli simplify cpu");
    let json = output.json_object("cli simplify cpu");
    assert!(output_path.is_file(), "cli simplify did not write output");

    let loaded = wgmesh::io::load_mesh(&output_path)
        .unwrap_or_else(|err| panic!("cli simplify output failed to load: {err}"));
    assert_simplified_valid(&loaded, 6, "cli simplify cpu");
    let source = load_fixture("cube.obj");
    assert_simplify_summary_json(
        &json,
        "cpu",
        source.num_vertices(),
        source.num_faces(),
        &loaded,
        6,
        "cli simplify cpu",
    );
    let cpu_ctx = cpu_context();
    let mut reference = load_fixture_mesh(&cpu_ctx, "cube.obj");
    reference
        .simplify(SimplifyOptions::default().with_target_faces(6))
        .unwrap_or_else(|err| panic!("reference simplify failed: {err}"));
    let reference = reference
        .to_cpu()
        .unwrap_or_else(|err| panic!("reference to_cpu failed: {err}"));
    assert_mesh_parity("cli simplify cpu", &loaded, &reference);
    let goldens = load_goldens();
    let bounds = golden_simplify(&goldens, "cube.obj", "target_6_bounds");
    let min_faces = bounds
        .get("min_faces")
        .and_then(Json::as_usize)
        .unwrap_or_else(|| panic!("missing min_faces"));
    let max_faces = bounds
        .get("max_faces")
        .and_then(Json::as_usize)
        .unwrap_or_else(|| panic!("missing max_faces"));
    assert!(loaded.num_faces() >= min_faces && loaded.num_faces() <= max_faces);
}

fn cli_gpu_software_selector() -> bool {
    #[cfg(windows)]
    {
        if let Ok(filter) = std::env::var("WGMESH_TEST_ADAPTER") {
            let filter = filter.to_ascii_lowercase();
            return ["llvmpipe", "swiftshader", "basic render driver", "software"]
                .iter()
                .any(|needle| filter.contains(needle));
        }
    }
    false
}

#[test]
fn cli_gpu_backend_runs_or_reports_no_adapter() {
    let Some(binary) = cli_binary() else {
        return;
    };
    if test_backend_disabled() || cli_gpu_software_selector() {
        eprintln!(
            "skipping CLI GPU backend test: GPU selector disabled or targets software adapter"
        );
        return;
    }
    let temp = TempDir::new("cli-gpu");
    let input = fixture_path("cube.obj");
    // The CLI ignores the testkit backend selector, so probe its own GPU
    // availability instead of consulting the harness context.
    let info = run_cli(
        &binary,
        vec![
            arg("info"),
            arg(&input),
            arg("--backend"),
            arg("gpu"),
            arg("--adapter"),
            arg("auto"),
            arg("--json"),
        ],
    );
    if info.status != 0 {
        info.assert_error(1, "cli info gpu without adapter");
        let clean_output = temp.path().join("gpu-cleaned.obj");
        let clean = run_cli(
            &binary,
            vec![
                arg("clean"),
                arg(&input),
                arg(&clean_output),
                arg("--backend"),
                arg("gpu"),
                arg("--json"),
            ],
        );
        clean.assert_error(1, "cli clean gpu without adapter");
        assert!(
            !clean_output.exists(),
            "cli clean gpu wrote output despite missing adapter"
        );
        return;
    }
    info.assert_success("cli info gpu");
    let json = info.json_object("cli info gpu");
    if json
        .get("adapter")
        .and_then(Json::as_str)
        .is_some_and(|name| {
            name.to_ascii_lowercase()
                .contains("microsoft basic render driver")
        })
    {
        eprintln!("skipping CLI GPU execution test: D3D12 WARP cannot run exact-math GPU stages");
        return;
    }
    assert_eq!(json.get("vertices").and_then(Json::as_usize), Some(8));
    assert_eq!(json.get("faces").and_then(Json::as_usize), Some(12));
    for key in ["backend", "requested_backend"] {
        let reported = json
            .get(key)
            .and_then(Json::as_str)
            .unwrap_or_else(|| panic!("gpu info missing {key}"));
        assert!(
            reported.to_ascii_lowercase().contains("gpu"),
            "gpu info {key} = {reported:?}"
        );
    }
    assert!(
        json.get("adapter")
            .and_then(Json::as_str)
            .is_some_and(|name| !name.is_empty()),
        "gpu info adapter must be a non-empty string"
    );

    let clean_output = temp.path().join("gpu-cleaned.obj");
    let clean = run_cli(
        &binary,
        vec![
            arg("--backend"),
            arg("gpu"),
            arg("--json"),
            arg("clean"),
            arg(&input),
            arg(&clean_output),
            arg("--remove-duplicate-faces"),
            arg("--unify-face-orientations"),
        ],
    );
    clean.assert_success("cli clean gpu");
    let clean_json = clean.json_object("cli clean gpu");
    let loaded = wgmesh::io::load_mesh(&clean_output)
        .unwrap_or_else(|err| panic!("cli clean gpu output failed to load: {err}"));
    let source = load_fixture("cube.obj");
    assert_clean_summary_json(
        &clean_json,
        "gpu",
        (source.num_vertices(), source.num_faces()),
        (loaded.num_vertices(), loaded.num_faces()),
        &["remove_duplicate_faces", "unify_face_orientations"],
        "cli clean gpu",
    );
    let cpu_ctx = cpu_context();
    let mut reference = load_fixture_mesh(&cpu_ctx, "cube.obj");
    reference
        .remove_duplicate_faces()
        .unwrap_or_else(|err| panic!("reference duplicate failed: {err}"));
    reference
        .unify_face_orientations()
        .unwrap_or_else(|err| panic!("reference unify failed: {err}"));
    let reference = reference
        .to_cpu()
        .unwrap_or_else(|err| panic!("reference to_cpu failed: {err}"));
    assert_mesh_parity("cli clean gpu", &loaded, &reference);

    let simplify_output = temp.path().join("gpu-simplified.obj");
    let simplify = run_cli(
        &binary,
        vec![
            arg("simplify"),
            arg(&input),
            arg(&simplify_output),
            arg("--target-faces"),
            arg("6"),
            arg("--backend"),
            arg("gpu"),
            arg("--json"),
        ],
    );
    simplify.assert_success("cli simplify gpu");
    let simplify_json = simplify.json_object("cli simplify gpu");
    let loaded = wgmesh::io::load_mesh(&simplify_output)
        .unwrap_or_else(|err| panic!("cli simplify gpu output failed to load: {err}"));
    assert_simplified_valid(&loaded, 6, "cli simplify gpu");
    assert_simplify_summary_json(
        &simplify_json,
        "gpu",
        source.num_vertices(),
        source.num_faces(),
        &loaded,
        6,
        "cli simplify gpu",
    );
    let mut simplify_reference = load_fixture_mesh(&cpu_ctx, "cube.obj");
    simplify_reference
        .simplify(SimplifyOptions::default().with_target_faces(6))
        .unwrap_or_else(|err| panic!("GPU CLI simplify reference failed: {err}"));
    let simplify_reference = simplify_reference
        .to_cpu()
        .unwrap_or_else(|err| panic!("GPU CLI simplify reference to_cpu failed: {err}"));
    assert_mesh_parity("cli simplify gpu", &loaded, &simplify_reference);
}

#[test]
fn cli_usage_errors_exit_2_without_output() {
    let Some(binary) = cli_binary() else {
        return;
    };
    let temp = TempDir::new("cli-usage");
    let input = fixture_path("cube.obj");
    let output_path = temp.path().join("should-not-exist.obj");

    let conflict = run_cli(
        &binary,
        vec![
            arg("clean"),
            arg(&input),
            arg(&output_path),
            arg("--repair-non-manifold-edges"),
            arg("--remove-non-manifold-faces"),
        ],
    );
    assert_usage_error(&conflict, "clean conflicting flags");
    assert!(
        !output_path.exists(),
        "conflicting clean flags wrote output"
    );

    let missing_target = run_cli(
        &binary,
        vec![
            arg("simplify"),
            arg(&input),
            arg(&output_path),
            arg("--backend"),
            arg("cpu"),
        ],
    );
    assert_usage_error(&missing_target, "simplify missing target");
    assert!(!output_path.exists(), "simplify usage error wrote output");

    let bad_backend = run_cli(
        &binary,
        vec![arg("info"), arg(&input), arg("--backend"), arg("nonsense")],
    );
    assert_usage_error(&bad_backend, "info invalid backend");
}

#[test]
fn cli_runtime_errors_exit_1_without_output() {
    let Some(binary) = cli_binary() else {
        return;
    };
    let temp = TempDir::new("cli-errors");
    let missing = temp.path().join("missing.obj");
    let info_missing = run_cli(
        &binary,
        vec![
            arg("info"),
            arg(&missing),
            arg("--backend"),
            arg("cpu"),
            arg("--json"),
        ],
    );
    info_missing.assert_error(1, "cli info missing input");

    let bad_mesh = temp.path().join("bad.obj");
    if let Err(err) = fs::write(&bad_mesh, b"v 0 0 0\nf 1 2 3\n") {
        panic!("failed to write malformed fixture: {err}");
    }
    let clean_output = temp.path().join("clean-output.obj");
    let clean_bad = run_cli(
        &binary,
        vec![
            arg("clean"),
            arg(&bad_mesh),
            arg(&clean_output),
            arg("--backend"),
            arg("cpu"),
            arg("--json"),
        ],
    );
    clean_bad.assert_error(1, "cli clean malformed input");
    assert!(
        !clean_output.exists(),
        "cli clean wrote output for malformed input"
    );

    let nan_mesh = temp.path().join("nan.obj");
    if let Err(err) = fs::write(&nan_mesh, b"v nan 0 0\nv 0 0 0\nv 0 1 0\nf 1 2 3\n") {
        panic!("failed to write NaN fixture: {err}");
    }
    let info_nan = run_cli(
        &binary,
        vec![
            arg("info"),
            arg(&nan_mesh),
            arg("--backend"),
            arg("cpu"),
            arg("--json"),
        ],
    );
    info_nan.assert_error(1, "cli info nan input");

    let simplify_output = temp.path().join("simplify-output.obj");
    let invalid_target = run_cli(
        &binary,
        vec![
            arg("simplify"),
            arg(fixture_path("cube.obj")),
            arg(&simplify_output),
            arg("--target-faces"),
            arg("0"),
            arg("--backend"),
            arg("cpu"),
            arg("--json"),
        ],
    );
    invalid_target.assert_error(1, "cli simplify target zero");
    assert!(
        !simplify_output.exists(),
        "cli simplify wrote output for invalid target"
    );
}

#[test]
fn cli_unsupported_stubs_exit_1_without_output() {
    let Some(binary) = cli_binary() else {
        return;
    };
    let temp = TempDir::new("cli-stubs");
    let input = fixture_path("cube.obj");
    for command in ["bench"] {
        let output_path = temp.path().join(format!("{command}-out.obj"));
        let candidates: Vec<Vec<OsString>> = vec![
            vec![arg(command)],
            vec![arg(command), arg(&input)],
            vec![arg(command), arg(&input), arg(&output_path)],
        ];
        let mut matched = false;
        let mut diagnostics = String::new();
        for args in candidates {
            let result = run_cli(&binary, args);
            if result.status == 1
                && result.stdout.trim().is_empty()
                && result.stderr.to_ascii_lowercase().contains("unsupported")
            {
                assert!(!output_path.exists(), "stub {command} created output file");
                matched = true;
                break;
            }
            diagnostics.push_str(&format!(
                "status {} stdout {:?} stderr {:?}\n",
                result.status, result.stdout, result.stderr
            ));
            if result.status != 2 {
                break;
            }
        }
        assert!(
            matched,
            "stub {command} did not exit 1 with unsupported message:\n{diagnostics}"
        );
    }
}
