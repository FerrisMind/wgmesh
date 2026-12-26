mod common;

use std::sync::Mutex;

use common::{
    assert_caches, auto_gpu_context, cpu_ctx, cube, gpu_context, gpu_context_with_max_workgroups,
    mesh_from, populate_caches,
};
use wgmesh::{
    AdapterPreference, Backend, DistanceOptions, GpuContext, Mesh, MeshData, OpStats,
    RemeshOptions, SignedDistanceOptions, WgMeshError,
};

/// Serializes the two large preflight-limit tests so their memory peaks do not
/// overlap on parallel test threads.
static HEAVY_LOCK: Mutex<()> = Mutex::new(());

const VERTEX_TOL: f32 = 1e-4;
const VOLUME_REL_TOL: f64 = 1e-4;

fn adapter_name(ctx: &GpuContext) -> String {
    match ctx.adapter_info() {
        Ok(info) => info.name.clone(),
        Err(err) => panic!("adapter info failed: {err}"),
    }
}

fn assert_cpu_stats(stats: &OpStats, label: &str) {
    assert_eq!(stats.backend(), Backend::Cpu, "{label}: backend");
    assert_eq!(stats.adapter_name(), None, "{label}: adapter");
    assert_eq!(stats.stages(), 1, "{label}: stages");
    assert_eq!(stats.dispatches(), 0, "{label}: dispatches");
}

fn assert_gpu_stats(ctx: &GpuContext, stats: &OpStats, label: &str) {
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

fn sphere(stacks: u32, slices: u32) -> MeshData {
    let mut positions = Vec::new();
    positions.push([0.5, 0.5, 1.5]);
    for i in 1..stacks {
        let theta = std::f32::consts::PI * i as f32 / stacks as f32;
        for j in 0..slices {
            let phi = std::f32::consts::TAU * j as f32 / slices as f32;
            positions.push([
                0.5 + 0.5 * theta.sin() * phi.cos(),
                0.5 + 0.5 * theta.sin() * phi.sin(),
                0.5 + 0.5 * theta.cos(),
            ]);
        }
    }
    let bottom = positions.len() as u32;
    positions.push([0.5, 0.5, -0.5]);
    let ring = |i: u32, j: u32| 1 + (i - 1) * slices + (j % slices);
    let mut faces = Vec::new();
    for j in 0..slices {
        faces.push([0, ring(1, j), ring(1, j + 1)]);
    }
    for i in 1..stacks - 1 {
        for j in 0..slices {
            let upper_j = ring(i, j);
            let upper_next = ring(i, j + 1);
            let lower_j = ring(i + 1, j);
            let lower_next = ring(i + 1, j + 1);
            faces.push([upper_j, lower_j, lower_next]);
            faces.push([upper_j, lower_next, upper_next]);
        }
    }
    for j in 0..slices {
        faces.push([bottom, ring(stacks - 1, j + 1), ring(stacks - 1, j)]);
    }
    match MeshData::new(positions, faces) {
        Ok(data) => data,
        Err(err) => panic!("sphere is invalid: {err}"),
    }
}

fn signed_volume(mesh: &MeshData) -> f64 {
    let mut volume = 0.0f64;
    for face in mesh.faces() {
        let a = mesh.positions()[face[0] as usize];
        let b = mesh.positions()[face[1] as usize];
        let c = mesh.positions()[face[2] as usize];
        let cross = [
            f64::from(b[1]) * f64::from(c[2]) - f64::from(b[2]) * f64::from(c[1]),
            f64::from(b[2]) * f64::from(c[0]) - f64::from(b[0]) * f64::from(c[2]),
            f64::from(b[0]) * f64::from(c[1]) - f64::from(b[1]) * f64::from(c[0]),
        ];
        volume +=
            (f64::from(a[0]) * cross[0] + f64::from(a[1]) * cross[1] + f64::from(a[2]) * cross[2])
                / 6.0;
    }
    volume
}

fn assert_valid_output(mesh: &MeshData, label: &str) {
    mesh.validate()
        .unwrap_or_else(|err| panic!("{label}: invalid output mesh: {err}"));
    let vertex_count = mesh.num_vertices();
    for (face_index, face) in mesh.faces().iter().enumerate() {
        for &index in face {
            assert!(
                (index as usize) < vertex_count,
                "{label}: face {face_index} index {index} outside {vertex_count} vertices"
            );
        }
        assert!(
            face[0] != face[1] && face[1] != face[2] && face[0] != face[2],
            "{label}: face {face_index} repeats a vertex index: {face:?}"
        );
    }
    for (vertex, position) in mesh.positions().iter().enumerate() {
        assert!(
            position.iter().all(|value| value.is_finite()),
            "{label}: vertex {vertex} non-finite: {position:?}"
        );
    }
}

fn positions_close(a: [f32; 3], b: [f32; 3]) -> bool {
    (0..3).all(|axis| (a[axis] - b[axis]).abs() <= VERTEX_TOL)
}

fn assert_vertex_sets_match(actual: &MeshData, expected: &MeshData, label: &str) {
    assert_eq!(
        actual.num_vertices(),
        expected.num_vertices(),
        "{label}: vertex count differs"
    );
    if actual
        .positions()
        .iter()
        .zip(expected.positions().iter())
        .all(|(a, b)| positions_close(*a, *b))
    {
        return;
    }
    let mut expected_positions = expected.positions().to_vec();
    expected_positions.sort_by(|a, b| {
        a[0].total_cmp(&b[0])
            .then(a[1].total_cmp(&b[1]).then(a[2].total_cmp(&b[2])))
    });
    for (vertex_index, position) in actual.positions().iter().enumerate() {
        let low = expected_positions.partition_point(|p| p[0] < position[0] - VERTEX_TOL);
        let mut cursor = low;
        let mut matched = false;
        while cursor < expected_positions.len()
            && expected_positions[cursor][0] <= position[0] + VERTEX_TOL
        {
            if positions_close(*position, expected_positions[cursor]) {
                matched = true;
                break;
            }
            cursor += 1;
        }
        if !matched {
            let mut nearest = expected_positions[0];
            let mut nearest_distance = f32::INFINITY;
            for candidate in &expected_positions {
                let delta = (0..3)
                    .map(|axis| (position[axis] - candidate[axis]).abs())
                    .fold(0.0f32, f32::max);
                if delta < nearest_distance {
                    nearest_distance = delta;
                    nearest = *candidate;
                }
            }
            panic!(
                "{label}: vertex {vertex_index} {position:?} has no reference within {VERTEX_TOL}; nearest {nearest:?} at {nearest_distance}"
            );
        }
    }
}

fn assert_volume_close(actual: &MeshData, expected: &MeshData, label: &str) {
    let actual_volume = signed_volume(actual);
    let expected_volume = signed_volume(expected);
    let tolerance = VOLUME_REL_TOL * expected_volume.abs().max(1.0);
    assert!(
        (actual_volume - expected_volume).abs() <= tolerance,
        "{label}: volume actual {actual_volume} expected {expected_volume} tolerance {tolerance}"
    );
}

fn assert_remesh_parity(actual: &MeshData, expected: &MeshData, label: &str, exact_faces: bool) {
    assert_valid_output(actual, &format!("{label} actual"));
    assert_valid_output(expected, &format!("{label} expected"));
    assert_eq!(
        actual.num_faces(),
        expected.num_faces(),
        "{label}: face count differs"
    );
    assert_vertex_sets_match(actual, expected, label);
    assert_volume_close(actual, expected, label);
    if exact_faces {
        assert_eq!(actual.faces(), expected.faces(), "{label}: faces differ");
    }
}

fn assert_data_bitwise_equal(first: &MeshData, second: &MeshData, label: &str) {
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

fn cpu_remesh_data(data: &MeshData, options: RemeshOptions) -> (MeshData, OpStats) {
    let ctx = cpu_ctx();
    let mut mesh = match Mesh::from_mesh_data(&ctx, data.clone()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("cpu remesh mesh failed: {err}"),
    };
    let stats = match mesh.remesh(options) {
        Ok(stats) => stats,
        Err(err) => panic!("cpu remesh failed: {err}"),
    };
    assert_cpu_stats(&stats, "cpu remesh");
    let output = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("cpu remesh to_cpu failed: {err}"),
    };
    (output, stats)
}

fn gpu_remesh_data(
    ctx: &GpuContext,
    data: &MeshData,
    options: RemeshOptions,
) -> (MeshData, OpStats, Mesh) {
    let mut mesh = match Mesh::from_mesh_data(ctx, data.clone()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("gpu remesh mesh failed: {err}"),
    };
    assert!(
        matches!(mesh.backend(), Backend::Gpu(_)),
        "expected GPU storage for gpu remesh"
    );
    let stats = match mesh.remesh(options) {
        Ok(stats) => stats,
        Err(err) => panic!("gpu remesh failed: {err}"),
    };
    assert_gpu_stats(ctx, &stats, "gpu remesh");
    let output = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("gpu remesh to_cpu failed: {err}"),
    };
    (output, stats, mesh)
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

fn small_triangle() -> MeshData {
    match MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    ) {
        Ok(data) => data,
        Err(err) => panic!("small triangle invalid: {err}"),
    }
}

fn base_options(resolution: u32, band: f32, project_back: f32) -> RemeshOptions {
    RemeshOptions::default()
        .with_resolution(resolution)
        .with_band(band)
        .with_project_back(project_back)
}

#[test]
fn cpu_remesh_cube_small_resolution_is_deterministic() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let options = base_options(8, 1.0, 0.0);
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    let stats = mesh.remesh(options).expect("cpu cube res8 remesh");
    assert_cpu_stats(&stats, "cpu cube res8");
    assert_eq!(mesh.requested_backend(), Backend::Cpu);
    assert_eq!(mesh.backend(), Backend::Cpu);
    let output = mesh.to_cpu().expect("to_cpu after cpu remesh");
    assert_valid_output(&output, "cpu cube res8");
    assert!(output.num_vertices() > 0);
    assert!(output.num_faces() > 0);
    assert_eq!(mesh.num_vertices(), output.num_vertices());
    assert_eq!(mesh.num_faces(), output.num_faces());
    let volume = signed_volume(&output);
    assert!(
        volume.is_finite() && volume > 0.0 && volume < 2.0,
        "unexpected cube volume {volume}"
    );

    let mut second_mesh = mesh_from(&ctx, &vertices, &faces);
    let second_stats = second_mesh.remesh(options).expect("second cpu remesh");
    assert_cpu_stats(&second_stats, "cpu cube res8 repeat");
    let second_output = second_mesh.to_cpu().expect("second to_cpu");
    assert_eq!(second_output, output, "cpu remesh must be deterministic");
}

#[test]
fn cpu_remesh_explicit_grid_and_project_back() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let base = base_options(8, 1.0, 0.0);
    let grid = base
        .resolve_grid([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        .expect("derive grid");
    let mut derived_mesh = mesh_from(&ctx, &vertices, &faces);
    derived_mesh.remesh(base).expect("derived grid remesh");
    let derived = derived_mesh.to_cpu().expect("derived to_cpu");

    let explicit = base.with_grid(grid.center(), grid.scale());
    let mut explicit_mesh = mesh_from(&ctx, &vertices, &faces);
    explicit_mesh
        .remesh(explicit)
        .expect("explicit grid remesh");
    let explicit_output = explicit_mesh.to_cpu().expect("explicit to_cpu");
    assert_eq!(
        explicit_output, derived,
        "explicit grid matching the derived grid must match exactly"
    );

    let projected_options = base.with_project_back(0.9);
    let mut projected_mesh = mesh_from(&ctx, &vertices, &faces);
    let projected_stats = projected_mesh
        .remesh(projected_options)
        .expect("project_back remesh");
    assert_cpu_stats(&projected_stats, "projected cpu remesh");
    let projected = projected_mesh.to_cpu().expect("projected to_cpu");
    assert_valid_output(&projected, "projected cpu remesh");
    assert_ne!(
        projected.positions(),
        derived.positions(),
        "project_back 0.9 must move vertices"
    );
    assert_eq!(
        projected.num_faces(),
        derived.num_faces(),
        "project_back keeps topology"
    );
}

#[test]
fn cpu_remesh_band_zero_is_empty_and_caches_are_invalidated() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();

    let mut zero_mesh = mesh_from(&ctx, &vertices, &faces);
    populate_caches(&mut zero_mesh);
    assert_caches(&zero_mesh, true, true);
    let zero_stats = zero_mesh
        .remesh(base_options(8, 0.0, 0.0))
        .expect("band zero remesh");
    assert_cpu_stats(&zero_stats, "band zero");
    assert!(zero_mesh.is_empty());
    assert_eq!(zero_mesh.num_vertices(), 0);
    assert_eq!(zero_mesh.num_faces(), 0);
    assert_caches(&zero_mesh, false, false);
    assert_eq!(
        zero_mesh.to_cpu().expect("empty to_cpu"),
        MeshData::default()
    );
    assert!(matches!(
        zero_mesh.ray_trace(&[[0.5, 0.5, 2.0]], &[[0.0, 0.0, -1.0]]),
        Err(WgMeshError::InvalidInput(_))
    ));

    let options = base_options(8, 1.0, 0.0);
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    populate_caches(&mut mesh);
    assert_caches(&mesh, true, true);
    mesh.remesh(options).expect("cpu res8 remesh");
    assert_caches(&mesh, false, false);
    assert_ne!(mesh.num_faces(), 12, "remesh must replace the cube mesh");

    let ray = mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("query after cpu remesh");
    assert_cpu_stats(ray.stats(), "query after cpu remesh");
    let remeshed = mesh.to_cpu().expect("remeshed to_cpu");
    let mut fresh = match Mesh::from_mesh_data(&ctx, remeshed) {
        Ok(mesh) => mesh,
        Err(err) => panic!("fresh mesh failed: {err}"),
    };
    let fresh_ray = fresh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("fresh query");
    assert_eq!(ray.face_ids(), fresh_ray.face_ids());
    assert_eq!(ray.positions(), fresh_ray.positions());
    assert_eq!(ray.depths(), fresh_ray.depths());
}

#[test]
fn cpu_remesh_invalid_options_and_empty_mesh_preserve_state() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    populate_caches(&mut mesh);
    let before = mesh.to_cpu().expect("to_cpu");
    let base = base_options(4, 1.0, 0.0);
    let invalid = [
        base.with_resolution(1),
        base.with_resolution(4097),
        base.with_resolution(33),
        base.with_band(-1.0),
        base.with_band(f32::NAN),
        base.with_project_back(-0.5),
        base.with_grid([0.0; 3], 0.0),
        base.with_grid([f32::NAN, 0.0, 0.0], 1.0),
        base.with_grid([f32::MAX, 0.0, 0.0], f32::MAX),
    ];
    for options in invalid {
        let result = mesh.remesh(options);
        assert!(
            matches!(result, Err(WgMeshError::InvalidInput(_))),
            "expected InvalidInput, got {result:?}"
        );
        assert_eq!(mesh.num_vertices(), before.num_vertices());
        assert_eq!(mesh.num_faces(), before.num_faces());
        assert_eq!(mesh.backend(), Backend::Cpu);
        assert_caches(&mesh, true, true);
        assert_eq!(mesh.to_cpu().expect("to_cpu"), before);
    }
    mesh.remesh(base).expect("valid remesh after failures");

    let mut empty = match Mesh::from_mesh_data(&ctx, MeshData::default()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("empty mesh failed: {err}"),
    };
    assert!(matches!(
        empty.remesh(base),
        Err(WgMeshError::InvalidInput(_))
    ));
    let vertex_only = match MeshData::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![]) {
        Ok(data) => data,
        Err(err) => panic!("vertex-only data failed: {err}"),
    };
    let mut no_faces = match Mesh::from_mesh_data(&ctx, vertex_only) {
        Ok(mesh) => mesh,
        Err(err) => panic!("no-face mesh failed: {err}"),
    };
    assert!(matches!(
        no_faces.remesh(base),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert_eq!(no_faces.num_faces(), 0);
}

#[test]
fn gpu_remesh_cube_matches_cpu_counts_faces_and_volume() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let data = match MeshData::from_flat(&vertices, &faces) {
        Ok(data) => data,
        Err(err) => panic!("cube data failed: {err}"),
    };
    let options = base_options(16, 1.0, 0.0);
    let (cpu_output, _) = cpu_remesh_data(&data, options);
    let (gpu_output, gpu_stats, gpu_mesh) = gpu_remesh_data(&ctx, &data, options);
    assert_gpu_stats(&ctx, &gpu_stats, "cube res16");
    assert!(
        gpu_stats.stages() > 1,
        "GPU remesh stats must include real passes: {}",
        gpu_stats.stages()
    );
    assert_remesh_parity(&gpu_output, &cpu_output, "cube res16", true);
    assert_eq!(gpu_mesh.num_vertices(), gpu_output.num_vertices());
    assert_eq!(gpu_mesh.num_faces(), gpu_output.num_faces());
    let volume = signed_volume(&gpu_output);
    assert!(
        (volume - 0.882510326).abs() < 1e-4 * volume.abs().max(1.0),
        "unexpected cube res16 volume {volume}"
    );
}

#[test]
fn gpu_remesh_sphere_matches_cpu_counts_vertices_and_volume() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let data = sphere(8, 12);
    let options = base_options(16, 1.0, 0.0);
    let (cpu_output, _) = cpu_remesh_data(&data, options);
    let (gpu_output, gpu_stats, _) = gpu_remesh_data(&ctx, &data, options);
    assert_gpu_stats(&ctx, &gpu_stats, "sphere res16");
    assert_remesh_parity(&gpu_output, &cpu_output, "sphere res16", false);
    assert!(gpu_output.num_faces() > 0);
}

#[test]
fn gpu_remesh_project_back_and_band_zero_match_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let data = match MeshData::from_flat(&vertices, &faces) {
        Ok(data) => data,
        Err(err) => panic!("cube data failed: {err}"),
    };
    let unprojected_options = base_options(16, 1.0, 0.0);
    let (unprojected, _) = cpu_remesh_data(&data, unprojected_options);

    let projected_options = base_options(16, 1.0, 0.9);
    let (cpu_projected, _) = cpu_remesh_data(&data, projected_options);
    let (gpu_projected, gpu_stats, _) = gpu_remesh_data(&ctx, &data, projected_options);
    assert_gpu_stats(&ctx, &gpu_stats, "cube res16 project_back 0.9");
    assert_remesh_parity(
        &gpu_projected,
        &cpu_projected,
        "cube res16 project_back 0.9",
        false,
    );
    assert_ne!(
        gpu_projected.positions(),
        unprojected.positions(),
        "project_back must move vertices"
    );

    let band_zero = base_options(8, 0.0, 0.0);
    let (cpu_empty, _) = cpu_remesh_data(&data, band_zero);
    assert!(cpu_empty.is_empty());
    let (gpu_empty, empty_stats, empty_mesh) = gpu_remesh_data(&ctx, &data, band_zero);
    assert!(gpu_empty.is_empty());
    assert_gpu_stats(&ctx, &empty_stats, "band zero");
    assert!(empty_stats.dispatches() > 0, "band zero still dispatches");
    assert!(empty_mesh.is_empty());
    assert_eq!(gpu_empty, cpu_empty);

    // Zero active voxels from a far explicit grid also produce an empty mesh.
    let far = base_options(8, 1.0, 0.0).with_grid([1000.0, 1000.0, 1000.0], 1.0);
    let (cpu_far, _) = cpu_remesh_data(&data, far);
    assert!(cpu_far.is_empty());
    let (gpu_far, far_stats, _) = gpu_remesh_data(&ctx, &data, far);
    assert!(gpu_far.is_empty());
    assert_gpu_stats(&ctx, &far_stats, "far zero active");
    assert!(far_stats.dispatches() > 0);
    assert_eq!(gpu_far, cpu_far);
}

#[test]
fn gpu_repeated_remesh_pool_reuse_and_topology_chain_is_deterministic() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let start = match MeshData::from_flat(&vertices, &faces) {
        Ok(data) => data,
        Err(err) => panic!("cube data failed: {err}"),
    };
    let steps = [
        base_options(4, 1.0, 0.0),
        base_options(8, 1.0, 0.0),
        base_options(16, 1.0, 0.0),
    ];

    let mut cpu_data = start.clone();
    let mut expected = Vec::new();
    for (index, options) in steps.iter().enumerate() {
        let (output, _) = cpu_remesh_data(&cpu_data, *options);
        assert!(
            output.num_vertices() > 0 && output.num_faces() > 0,
            "cpu chain step {index}: remesh output must stay non-empty"
        );
        assert_remesh_parity(&output, &output, &format!("cpu chain step {index}"), false);
        expected.push(output.clone());
        cpu_data = output;
    }

    let run_chain = |label: &str| -> Vec<MeshData> {
        let mut mesh = match Mesh::from_mesh_data(&ctx, start.clone()) {
            Ok(mesh) => mesh,
            Err(err) => panic!("{label}: chain mesh failed: {err}"),
        };
        let mut outputs = Vec::new();
        for (index, options) in steps.iter().enumerate() {
            let stats = mesh
                .remesh(*options)
                .unwrap_or_else(|err| panic!("{label}: chain step {index} failed: {err}"));
            assert_gpu_stats(&ctx, &stats, &format!("{label} step {index}"));
            let output = mesh.to_cpu().expect("chain to_cpu");
            assert_remesh_parity(
                &output,
                &expected[index],
                &format!("{label} step {index} parity"),
                index == 0,
            );
            outputs.push(output);
        }
        outputs
    };

    let first_chain = run_chain("first chain");
    let second_chain = run_chain("second chain");
    assert_eq!(first_chain.len(), second_chain.len());
    for (index, (first, second)) in first_chain.iter().zip(second_chain.iter()).enumerate() {
        assert_data_bitwise_equal(first, second, &format!("repeated pool chain step {index}"));
    }
}

#[test]
fn gpu_remesh_clears_caches_and_subsequent_queries_use_new_mesh() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu = cpu_ctx();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    populate_caches(&mut mesh);
    let _ = mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("gpu ray before remesh");
    let cached = mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("gpu cached ray before remesh");
    assert_eq!(cached.stats().stages(), 1);

    let stats = mesh
        .remesh(base_options(8, 1.0, 0.0))
        .expect("gpu remesh cache invalidation");
    assert_gpu_stats(&ctx, &stats, "gpu remesh cache invalidation");
    assert_caches(&mesh, false, false);
    assert_ne!(mesh.num_faces(), 12);

    let ray = mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("gpu ray after remesh");
    assert_gpu_stats(&ctx, &ray.stats().clone(), "gpu ray after remesh");
    assert!(
        ray.stats().stages() > 1 && ray.stats().dispatches() > 1,
        "remesh must invalidate cached BVH"
    );
    let remeshed = mesh.to_cpu().expect("remeshed to_cpu");
    let mut fresh = match Mesh::from_mesh_data(&cpu, remeshed) {
        Ok(mesh) => mesh,
        Err(err) => panic!("fresh cpu mesh failed: {err}"),
    };
    let cpu_ray = fresh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("fresh cpu ray");
    assert_eq!(ray.face_ids(), cpu_ray.face_ids());
    assert_eq!(ray.depths(), cpu_ray.depths());
    for (got, want) in ray.positions().iter().zip(cpu_ray.positions()) {
        for axis in 0..3 {
            let tolerance = 1e-4 + want[axis].abs() * 1e-4;
            assert!((got[axis] - want[axis]).abs() <= tolerance);
        }
    }
    let points = [[0.2, 0.6, 0.7], [2.0, 2.0, 2.0]];
    let _ = mesh
        .unsigned_distance(&points, DistanceOptions::default().with_uvw(true))
        .expect("gpu unsigned after remesh");
    let _ = mesh
        .signed_distance(&points, SignedDistanceOptions::default())
        .expect("gpu signed after remesh");
}

#[test]
fn gpu_auto_remesh_uses_gpu_when_available() {
    let Some(ctx) = auto_gpu_context() else {
        return;
    };
    assert!(
        matches!(ctx.backend(), Backend::Gpu(_)),
        "auto context must resolve to GPU here"
    );
    let (vertices, faces) = cube();
    let data = match MeshData::from_flat(&vertices, &faces) {
        Ok(data) => data,
        Err(err) => panic!("cube data failed: {err}"),
    };
    let options = base_options(8, 1.0, 0.0);
    let (cpu_output, _) = cpu_remesh_data(&data, options);
    let mut mesh = match Mesh::from_mesh_data(&ctx, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("auto gpu mesh failed: {err}"),
    };
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    assert!(
        matches!(mesh.backend(), Backend::Gpu(_)),
        "auto mesh must use GPU storage"
    );
    let cap = ctx
        .limits()
        .expect("GPU limits")
        .max_compute_workgroups_per_dimension;
    let stats = mesh.remesh(options).expect("auto gpu remesh");
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    if cap < 16 {
        // Radix sort needs 256 bins (16x16); Auto falls back to CPU below it.
        assert_cpu_stats(&stats, "auto gpu remesh fallback");
        assert_eq!(mesh.backend(), Backend::Cpu);
    } else {
        assert_gpu_stats(&ctx, &stats, "auto gpu remesh");
        assert!(
            matches!(mesh.backend(), Backend::Gpu(_)),
            "auto GPU remesh must stay on GPU"
        );
    }
    let gpu_output = mesh.to_cpu().expect("auto gpu to_cpu");
    assert_remesh_parity(&gpu_output, &cpu_output, "auto gpu cube res8", true);
}

#[test]
fn gpu_remesh_limit_preflight_boundary_and_auto_fallback() {
    let _guard = HEAVY_LOCK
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
    let options = base_options(4, 1.0, 0.0).with_grid([0.5, 0.5, 0.5], 2.0);
    let small = small_triangle();
    let (expected, _) = cpu_remesh_data(&small, options);

    // A 65-vertex mesh needs two workgroups, exceeding the cap of one: GPU
    // remesh preflight fails and Auto falls back stickily to CPU.
    let fallback_data = huge_triangle_mesh(vertex_count);
    let mut fallback_mesh = match Mesh::from_mesh_data(&auto, fallback_data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("fallback huge mesh creation failed: {err}"),
    };
    assert!(matches!(fallback_mesh.backend(), Backend::Gpu(_)));
    let fallback_stats = fallback_mesh
        .remesh(options)
        .expect("auto limit fallback remesh must succeed on CPU");
    assert_cpu_stats(&fallback_stats, "auto fallback remesh");
    assert_eq!(fallback_mesh.requested_backend(), Backend::Auto);
    assert_eq!(fallback_mesh.backend(), Backend::Cpu);
    let fallback_output = fallback_mesh.to_cpu().expect("fallback to_cpu");
    assert_remesh_parity(
        &fallback_output,
        &expected,
        "auto fallback remesh output",
        false,
    );
    assert!(
        fallback_mesh.num_vertices() <= 1024,
        "fallback must replace the oversized input with the remeshed output"
    );

    // Sticky CPU path: a non-empty query works without a GPU BVH build.
    if fallback_mesh.num_faces() > 0 {
        let ray = fallback_mesh
            .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
            .expect("query after remesh fallback");
        assert_cpu_stats(ray.stats(), "query after remesh fallback");
        assert_eq!(fallback_mesh.backend(), Backend::Cpu);
    }
    drop(fallback_mesh);
    drop(auto);

    // Positive twin: resolution 32 needs 32,768 cells (512 blocks), exceeding
    // the 256 cap but fitting the 256 x 256 grid and matching CPU remesh.
    let Some(positive_ctx) = gpu_context_with_max_workgroups(Backend::Auto, 256) else {
        return;
    };
    let positive_options = base_options(32, 1.0, 0.0).with_grid([0.5, 0.5, 0.5], 2.0);
    let (positive_expected, _) = cpu_remesh_data(&small, positive_options);
    let mut positive_mesh = match Mesh::from_mesh_data(&positive_ctx, small.clone()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("positive remesh mesh creation failed: {err}"),
    };
    assert!(matches!(positive_mesh.backend(), Backend::Gpu(_)));
    let positive_stats = positive_mesh
        .remesh(positive_options)
        .expect("remesh dispatch exceeding one dimension must fit the 2D grid");
    assert_gpu_stats(&positive_ctx, &positive_stats, "auto 2D grid remesh");
    assert_eq!(positive_mesh.requested_backend(), Backend::Auto);
    assert!(
        matches!(positive_mesh.backend(), Backend::Gpu(_)),
        "positive remesh must stay on GPU"
    );
    let positive_output = positive_mesh.to_cpu().expect("positive to_cpu");
    assert_remesh_parity(
        &positive_output,
        &positive_expected,
        "auto 2D grid remesh output",
        false,
    );
}

#[test]
fn gpu_explicit_limit_preflight_returns_error_without_fallback() {
    let _guard = HEAVY_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(ctx) = gpu_context_with_max_workgroups(Backend::Gpu(AdapterPreference::Auto), 1)
    else {
        return;
    };
    let vertex_count = 65;
    let data = huge_triangle_mesh(vertex_count);
    let options = base_options(4, 1.0, 0.0).with_grid([0.5, 0.5, 0.5], 2.0);
    let mut mesh = match Mesh::from_mesh_data(&ctx, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("explicit huge mesh creation failed: {err}"),
    };
    assert_eq!(mesh.requested_backend(), ctx.requested_backend());
    assert_eq!(mesh.backend(), ctx.backend());
    assert_eq!(mesh.num_vertices(), vertex_count);

    let result = mesh.remesh(options);
    let err = match result {
        Err(err) => err,
        Ok(_) => panic!("expected explicit GPU LimitExceeded, got Ok"),
    };
    assert!(
        matches!(err, WgMeshError::LimitExceeded(_)),
        "expected explicit GPU LimitExceeded, got {err:?}"
    );
    assert!(
        err.to_string().contains("grid capacity"),
        "error must mention the grid capacity: {err}"
    );
    assert_eq!(mesh.requested_backend(), ctx.requested_backend());
    assert_eq!(mesh.backend(), ctx.backend());
    assert_eq!(mesh.num_vertices(), vertex_count);
    assert_eq!(mesh.num_faces(), 1);

    // Explicit GPU never falls back; the unchanged mesh is still usable for
    // queries that do not exceed the preflight.
    let empty = mesh
        .ray_trace(&[], &[])
        .expect("empty query after remesh error");
    assert!(empty.is_empty());
    assert_eq!(empty.stats().stages(), 0);
    assert_eq!(empty.stats().backend(), ctx.backend());
    drop(mesh);
    drop(ctx);

    // Positive twin: resolution 32 needs 512 blocks, exceeding the 256 cap but
    // fitting the 256 x 256 grid and matching CPU remesh.
    let Some(positive_ctx) =
        gpu_context_with_max_workgroups(Backend::Gpu(AdapterPreference::Auto), 256)
    else {
        return;
    };
    let positive_options = base_options(32, 1.0, 0.0).with_grid([0.5, 0.5, 0.5], 2.0);
    let small = small_triangle();
    let (positive_expected, _) = cpu_remesh_data(&small, positive_options);
    let mut positive_mesh = match Mesh::from_mesh_data(&positive_ctx, small) {
        Ok(mesh) => mesh,
        Err(err) => panic!("positive explicit remesh mesh creation failed: {err}"),
    };
    assert_eq!(positive_mesh.backend(), positive_ctx.backend());
    let positive_stats = positive_mesh
        .remesh(positive_options)
        .expect("explicit remesh dispatch exceeding one dimension must fit the 2D grid");
    assert_gpu_stats(&positive_ctx, &positive_stats, "explicit 2D grid remesh");
    assert_eq!(
        positive_mesh.requested_backend(),
        positive_ctx.requested_backend()
    );
    assert_eq!(positive_mesh.backend(), positive_ctx.backend());
    let positive_output = positive_mesh.to_cpu().expect("positive to_cpu");
    assert_remesh_parity(
        &positive_output,
        &positive_expected,
        "explicit 2D grid remesh output",
        false,
    );
}

#[test]
fn backend_policy_cpu_context_and_no_adapter() {
    let (vertices, faces) = cube();
    let options = base_options(4, 1.0, 0.0);

    let cpu = cpu_ctx();
    let mut cpu_mesh = mesh_from(&cpu, &vertices, &faces);
    let cpu_stats = cpu_mesh.remesh(options).expect("cpu context remesh");
    assert_cpu_stats(&cpu_stats, "cpu context remesh");
    assert_eq!(cpu_mesh.backend(), Backend::Cpu);

    let auto_cpu = match GpuContext::with_backends(Backend::Auto, wgpu::Backends::empty()) {
        Ok(ctx) => ctx,
        Err(err) => panic!("auto empty-backend context failed: {err}"),
    };
    assert_eq!(auto_cpu.requested_backend(), Backend::Auto);
    assert_eq!(auto_cpu.backend(), Backend::Cpu);
    let mut auto_mesh = mesh_from(&auto_cpu, &vertices, &faces);
    let auto_stats = auto_mesh.remesh(options).expect("auto cpu context remesh");
    assert_cpu_stats(&auto_stats, "auto cpu context remesh");
    assert_eq!(auto_mesh.requested_backend(), Backend::Auto);
    assert_eq!(auto_mesh.backend(), Backend::Cpu);

    for preference in [
        AdapterPreference::Auto,
        AdapterPreference::HighPerformance,
        AdapterPreference::LowPower,
    ] {
        match GpuContext::with_backends(Backend::Gpu(preference), wgpu::Backends::empty()) {
            Err(WgMeshError::NoAdapter(_)) => {}
            other => panic!("expected NoAdapter for {preference:?}, got {other:?}"),
        }
    }
}
