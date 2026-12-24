#![forbid(unsafe_code)]

mod parity_common;

use std::path::{Path, PathBuf};
use std::time::Instant;

use parity_common::{
    assert_cpu_stats, assert_gpu_stats, bunny_path, cpu_context, gpu_context, load_bunny,
    require_flag,
};
use wgmesh::{GpuContext, Mesh, MeshData, RemeshGrid, RemeshOptions};

const EXAMPLE_RESOLUTION: u32 = 128;
const EXAMPLE_BAND: f32 = 1.0;
const EXAMPLE_PROJECT_BACK: f32 = 0.9;
const EXAMPLE_GRID_FACTOR: f32 = 1.05;
const BUNNY_VERTICES: usize = 35_947;
const BUNNY_FACES: usize = 69_451;

fn bunny_aabb(data: &MeshData) -> [[f32; 3]; 2] {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for position in data.positions() {
        for axis in 0..3 {
            min[axis] = min[axis].min(position[axis]);
            max[axis] = max[axis].max(position[axis]);
        }
    }
    [min, max]
}

/// Reference remesh example grid: explicit AABB midpoint and `1.05 *
/// max_extent` side length, resolution 128, band 1.0, project_back 0.9.
fn bunny_example_options(data: &MeshData) -> RemeshOptions {
    let [min, max] = bunny_aabb(data);
    let center = [
        (min[0] + max[0]) * 0.5,
        (min[1] + max[1]) * 0.5,
        (min[2] + max[2]) * 0.5,
    ];
    let extent = (max[0] - min[0]).max(max[1] - min[1]).max(max[2] - min[2]);
    let scale = EXAMPLE_GRID_FACTOR * extent;
    RemeshOptions::default()
        .with_resolution(EXAMPLE_RESOLUTION)
        .with_band(EXAMPLE_BAND)
        .with_project_back(EXAMPLE_PROJECT_BACK)
        .with_grid(center, scale)
}

fn assert_bunny_output_invariants(output: &MeshData, label: &str) {
    output
        .validate()
        .unwrap_or_else(|err| panic!("{label}: invalid output mesh: {err}"));
    assert!(
        output.num_vertices() > 0 && output.num_faces() > 0,
        "{label}: expected non-empty output, got {} vertices / {} faces",
        output.num_vertices(),
        output.num_faces()
    );
    assert!(
        output.num_faces() > 0,
        "{label}: face count must be positive"
    );
    for (vertex, position) in output.positions().iter().enumerate() {
        assert!(
            position.iter().all(|value| value.is_finite()),
            "{label}: vertex {vertex} has non-finite position {position:?}"
        );
    }
    for (face_id, face) in output.faces().iter().enumerate() {
        for &index in face {
            assert!(
                (index as usize) < output.num_vertices(),
                "{label}: face {face_id} index {index} outside {} vertices",
                output.num_vertices()
            );
        }
        assert!(
            face[0] != face[1] && face[1] != face[2] && face[0] != face[2],
            "{label}: face {face_id} repeats a vertex index: {face:?}"
        );
    }
}

fn assert_same_path(first: &Path, second: &Path, label: &str) {
    assert_eq!(first, second, "{label}: bunny path must be stable");
}

fn remesh_bunny(
    ctx: &GpuContext,
    bunny: &MeshData,
    options: RemeshOptions,
    label: &str,
) -> (MeshData, wgmesh::OpStats, std::time::Duration) {
    let started = Instant::now();
    let mut mesh = Mesh::from_mesh_data(ctx, bunny.clone())
        .unwrap_or_else(|err| panic!("{label}: from_mesh_data failed: {err}"));
    let stats = mesh
        .remesh(options)
        .unwrap_or_else(|err| panic!("{label}: remesh failed: {err}"));
    let output = mesh
        .to_cpu()
        .unwrap_or_else(|err| panic!("{label}: to_cpu failed: {err}"));
    assert_eq!(
        mesh.num_vertices(),
        output.num_vertices(),
        "{label}: to_cpu vertices"
    );
    assert_eq!(
        mesh.num_faces(),
        output.num_faces(),
        "{label}: to_cpu faces"
    );
    (output, stats, started.elapsed())
}

fn assert_bitwise_equal(first: &MeshData, second: &MeshData, label: &str) {
    assert_eq!(
        first.num_vertices(),
        second.num_vertices(),
        "{label}: vertices"
    );
    assert_eq!(first.num_faces(), second.num_faces(), "{label}: faces");
    assert_eq!(first.faces(), second.faces(), "{label}: face indices");
    for (vertex, (a, b)) in first
        .positions()
        .iter()
        .zip(second.positions().iter())
        .enumerate()
    {
        for axis in 0..3 {
            assert_eq!(
                a[axis].to_bits(),
                b[axis].to_bits(),
                "{label}: vertex {vertex} axis {axis} differs"
            );
        }
    }
}

#[test]
fn bunny_cache_path_resolution_and_skip_semantics() {
    let path = bunny_path();
    if let Some(path) = path {
        assert!(
            path.is_file(),
            "bunny_path returned a non-file path: {}",
            path.display()
        );
        assert_eq!(
            path.file_name().and_then(|name| name.to_str()),
            Some("bun_zipper.ply"),
            "bunny cache file name"
        );
        if let Some(configured) = std::env::var_os("WGMESH_BUNNY_PATH") {
            assert_eq!(
                path,
                PathBuf::from(configured),
                "WGMESH_BUNNY_PATH must be honored"
            );
        } else {
            assert!(
                path.ends_with("bunny/bun_zipper.ply"),
                "default cache path must end with bunny/bun_zipper.ply, got {}",
                path.display()
            );
        }
        let repeated = bunny_path().expect("cached bunny path must remain available");
        assert_same_path(&path, &repeated, "bunny cache path");
    } else {
        assert!(
            !require_flag("WGMESH_REQUIRE_BUNNY"),
            "bunny_path must panic, not return None, when WGMESH_REQUIRE_BUNNY is set"
        );
        assert!(
            load_bunny().is_none(),
            "load_bunny must follow bunny_path skip semantics"
        );
    }
}

#[test]
fn bunny_mesh_loads_for_gate_with_expected_counts() {
    let Some(bunny) = load_bunny() else {
        return;
    };
    assert_eq!(bunny.num_vertices(), BUNNY_VERTICES, "bunny vertex count");
    assert_eq!(bunny.num_faces(), BUNNY_FACES, "bunny face count");
    bunny.validate().expect("bunny mesh must validate");
    for (vertex, position) in bunny.positions().iter().enumerate() {
        assert!(
            position.iter().all(|value| value.is_finite()),
            "bunny vertex {vertex} is non-finite: {position:?}"
        );
    }
    assert!(
        bunny_path()
            .expect("loaded bunny implies cache path")
            .is_file(),
        "cache path must be a readable file"
    );
}

#[test]
fn bunny_example_grid_matches_aabb_center_and_1_05_max_extent() {
    let Some(bunny) = load_bunny() else {
        return;
    };
    let [min, max] = bunny_aabb(&bunny);
    let options = bunny_example_options(&bunny);
    assert_eq!(options.resolution(), EXAMPLE_RESOLUTION);
    assert_eq!(options.band(), EXAMPLE_BAND);
    assert_eq!(options.project_back(), EXAMPLE_PROJECT_BACK);
    let grid = options.grid().expect("example uses explicit with_grid");
    let center = grid.center();
    for axis in 0..3 {
        assert!(
            (center[axis] - (min[axis] + max[axis]) * 0.5).abs() <= 1e-4,
            "grid center axis {axis} {} is not AABB midpoint {}",
            center[axis],
            (min[axis] + max[axis]) * 0.5
        );
    }
    let extent = (max[0] - min[0]).max(max[1] - min[1]).max(max[2] - min[2]);
    assert!(extent > 0.0, "bunny AABB must have positive extent");
    assert!(
        (grid.scale() - EXAMPLE_GRID_FACTOR * extent).abs() <= 1e-4 * extent.max(1.0),
        "grid scale {} is not 1.05 * max_extent {}",
        grid.scale(),
        EXAMPLE_GRID_FACTOR * extent
    );
    assert_eq!(
        options.grid(),
        Some(RemeshGrid::new(center, grid.scale())),
        "explicit grid roundtrip"
    );
    // The reference example grid (1.05 * extent) differs from the default
    // default formula ((resolution + 3 * band) / resolution * extent).
    let derived = RemeshOptions::default()
        .with_resolution(EXAMPLE_RESOLUTION)
        .with_band(EXAMPLE_BAND)
        .with_project_back(EXAMPLE_PROJECT_BACK)
        .resolve_grid([min, max])
        .expect("derived grid");
    assert!(
        (derived.scale() - grid.scale()).abs() > 1e-3 * extent.max(1.0),
        "example explicit grid should differ from derived grid"
    );
    let half = grid.scale() * 0.5;
    for axis in 0..3 {
        assert!(
            center[axis] - half <= min[axis],
            "grid must cover AABB min axis {axis}"
        );
        assert!(
            center[axis] + half >= max[axis],
            "grid must cover AABB max axis {axis}"
        );
    }
    eprintln!(
        "bunny example grid: center={center:?} scale={} extent={extent} derived_scale={}",
        grid.scale(),
        derived.scale()
    );
}

#[test]
fn bunny_remesh_example_cpu_invariants() {
    let Some(bunny) = load_bunny() else {
        return;
    };
    let options = bunny_example_options(&bunny);
    let ctx = cpu_context();
    let (output, stats, elapsed) = remesh_bunny(&ctx, &bunny, options, "bunny cpu example");
    assert_cpu_stats(&stats, "bunny cpu example");
    assert_bunny_output_invariants(&output, "bunny cpu example");
    eprintln!(
        "bunny cpu example: vertices={} faces={} elapsed={elapsed:?} stats_elapsed={:?}",
        output.num_vertices(),
        output.num_faces(),
        stats.elapsed()
    );
}

#[test]
fn bunny_remesh_example_gpu_invariants() {
    let Some(bunny) = load_bunny() else {
        return;
    };
    let Some(ctx) = gpu_context() else {
        return;
    };
    let options = bunny_example_options(&bunny);
    let started = Instant::now();
    let mut mesh = Mesh::from_mesh_data(&ctx, bunny.clone())
        .unwrap_or_else(|err| panic!("bunny gpu example: from_mesh_data failed: {err}"));
    let stats = mesh
        .remesh(options)
        .unwrap_or_else(|err| panic!("bunny gpu example: remesh failed: {err}"));
    let output = mesh
        .to_cpu()
        .unwrap_or_else(|err| panic!("bunny gpu example: to_cpu failed: {err}"));
    let elapsed = started.elapsed();
    assert_eq!(mesh.num_vertices(), output.num_vertices());
    assert_eq!(mesh.num_faces(), output.num_faces());
    assert_gpu_stats(&ctx, &stats, "bunny gpu example", true);
    assert!(
        stats.stages() > 0 && stats.dispatches() > 0,
        "bunny gpu example: real stages/dispatches required, got {} / {}",
        stats.stages(),
        stats.dispatches()
    );
    assert_bunny_output_invariants(&output, "bunny gpu example");
    eprintln!(
        "bunny gpu example: vertices={} faces={} elapsed={elapsed:?} stats_elapsed={:?} stages={} dispatches={}",
        output.num_vertices(),
        output.num_faces(),
        stats.elapsed(),
        stats.stages(),
        stats.dispatches()
    );

    // Pool reuse on the same executor: remesh its own output again, then
    // compare against a fresh executor remeshing the same intermediate mesh.
    let reuse_started = Instant::now();
    let reuse_stats = mesh.remesh(options).expect("bunny gpu pool reuse remesh");
    assert_gpu_stats(&ctx, &reuse_stats, "bunny gpu pool reuse", true);
    let reused = mesh.to_cpu().expect("bunny gpu pool reuse to_cpu");
    let reuse_elapsed = reuse_started.elapsed();
    assert_bunny_output_invariants(&reused, "bunny gpu pool reuse");
    let (fresh_reuse, fresh_reuse_stats, fresh_reuse_elapsed) =
        remesh_bunny(&ctx, &output, options, "bunny gpu pool fresh");
    assert_gpu_stats(&ctx, &fresh_reuse_stats, "bunny gpu pool fresh", true);
    assert_bunny_output_invariants(&fresh_reuse, "bunny gpu pool fresh");
    assert_bitwise_equal(&reused, &fresh_reuse, "bunny gpu pool reuse deterministic");
    eprintln!(
        "bunny gpu pool reuse: vertices={} faces={} elapsed={reuse_elapsed:?} fresh_elapsed={fresh_reuse_elapsed:?} bitwise-identical=true",
        reused.num_vertices(),
        reused.num_faces()
    );

    // Deterministic repeat on a fresh executor with the same shared context.
    let (repeat, repeat_stats, repeat_elapsed) =
        remesh_bunny(&ctx, &bunny, options, "bunny gpu example repeat");
    assert_gpu_stats(&ctx, &repeat_stats, "bunny gpu example repeat", true);
    assert_bunny_output_invariants(&repeat, "bunny gpu example repeat");
    assert_bitwise_equal(&output, &repeat, "bunny gpu example repeat");
    eprintln!(
        "bunny gpu example repeat: vertices={} faces={} elapsed={repeat_elapsed:?} bitwise-identical=true",
        repeat.num_vertices(),
        repeat.num_faces()
    );
}
