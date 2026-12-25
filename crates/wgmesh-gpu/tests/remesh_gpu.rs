//! GPU narrow-band dual-contouring remesh integration tests.
//!
//! Every GPU test reuses the process-wide shared context from `common` and
//! compares the GPU result against the CPU reference (`wgmesh_cpu::ops::remesh`).

mod common;

use common::gpu_context;
use wgmesh_core::{MeshData, RemeshOptions, WgMeshError};
use wgmesh_cpu::ops::remesh as cpu_remesh;
use wgmesh_gpu::GpuContext;
use wgmesh_gpu::mesh::{GpuExecutor, GpuMeshData, PassStats};

const VERTEX_TOL: f32 = 1e-4;
const VOLUME_REL_TOL: f64 = 1e-4;

fn cube() -> MeshData {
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
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    MeshData::new(positions, faces).expect("cube is valid")
}

fn tetra() -> MeshData {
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
    MeshData::new(positions, faces).expect("sphere is valid")
}

fn torus(major: u32, minor: u32) -> MeshData {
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

fn run_gpu(
    ctx: &GpuContext,
    executor: &mut GpuExecutor,
    mesh: &MeshData,
    options: &RemeshOptions,
) -> (MeshData, PassStats) {
    let data = executor.upload(mesh).expect("upload input mesh");
    let result = executor.remesh(&data, options).expect("gpu remesh");
    let passes = result.passes();
    let output = result
        .mesh()
        .to_mesh_data(ctx)
        .expect("read back remesh output");
    (output, passes)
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
}

fn positions_close(a: [f32; 3], b: [f32; 3]) -> bool {
    (0..3).all(|axis| (a[axis] - b[axis]).abs() <= VERTEX_TOL)
}

fn assert_vertex_sets_match(gpu: &MeshData, cpu: &MeshData, label: &str) {
    assert_eq!(
        gpu.num_vertices(),
        cpu.num_vertices(),
        "{label}: vertex count differs"
    );
    if gpu
        .positions()
        .iter()
        .zip(cpu.positions().iter())
        .all(|(g, c)| positions_close(*g, *c))
    {
        return;
    }
    let mut cpu_positions = cpu.positions().to_vec();
    cpu_positions.sort_by(|a, b| {
        a[0].total_cmp(&b[0])
            .then(a[1].total_cmp(&b[1]).then(a[2].total_cmp(&b[2])))
    });
    for (vertex_index, gpu_position) in gpu.positions().iter().enumerate() {
        let low = cpu_positions.partition_point(|p| p[0] < gpu_position[0] - VERTEX_TOL);
        let mut matched = false;
        let mut cursor = low;
        while cursor < cpu_positions.len()
            && cpu_positions[cursor][0] <= gpu_position[0] + VERTEX_TOL
        {
            if positions_close(*gpu_position, cpu_positions[cursor]) {
                matched = true;
                break;
            }
            cursor += 1;
        }
        assert!(
            matched,
            "{label}: gpu vertex {vertex_index} {gpu_position:?} has no cpu vertex within {VERTEX_TOL}"
        );
    }
}

fn assert_volume_close(gpu: &MeshData, cpu: &MeshData, label: &str) {
    let gpu_volume = signed_volume(gpu);
    let cpu_volume = signed_volume(cpu);
    let tolerance = VOLUME_REL_TOL * cpu_volume.abs().max(1.0);
    assert!(
        (gpu_volume - cpu_volume).abs() <= tolerance,
        "{label}: volume gpu {gpu_volume} cpu {cpu_volume} tolerance {tolerance}"
    );
}

fn assert_cpu_parity(gpu: &MeshData, cpu: &MeshData, label: &str, exact_faces: bool) {
    assert_valid_output(gpu, label);
    assert_eq!(
        gpu.num_faces(),
        cpu.num_faces(),
        "{label}: face count differs"
    );
    assert_vertex_sets_match(gpu, cpu, label);
    assert_volume_close(gpu, cpu, label);
    if exact_faces {
        assert_eq!(gpu.faces(), cpu.faces(), "{label}: face indices differ");
    }
}

fn parity_case(
    ctx: &GpuContext,
    mesh: &MeshData,
    options: &RemeshOptions,
    label: &str,
    exact_faces: bool,
) {
    let cpu = cpu_remesh(mesh, options).unwrap_or_else(|err| panic!("{label}: cpu remesh: {err}"));
    let mut executor = GpuExecutor::new(ctx).expect("executor");
    let (gpu, _passes) = run_gpu(ctx, &mut executor, mesh, options);
    assert_cpu_parity(&gpu, &cpu, label, exact_faces);
}

fn base_options(resolution: u32, band: f32, project_back: f32) -> RemeshOptions {
    RemeshOptions::default()
        .with_resolution(resolution)
        .with_band(band)
        .with_project_back(project_back)
}

fn dirty_storage_pool(ctx: &GpuContext, executor: &mut GpuExecutor, max_bytes: u64) {
    let queue = ctx.queue().expect("queue");
    let mut dirty = Vec::new();
    let mut size = 4u64;
    while size <= max_bytes {
        let buffer = executor
            .buffer_pool_mut()
            .acquire(wgmesh_gpu::BufferKind::Storage, size)
            .expect("acquire pool buffer");
        queue.write_buffer(&buffer, 0, &vec![0xFFu8; size as usize]);
        dirty.push(buffer);
        size += 4;
    }
    for buffer in dirty {
        executor
            .buffer_pool_mut()
            .release(wgmesh_gpu::BufferKind::Storage, buffer);
    }
}

#[test]
fn cube_res8_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let options = base_options(8, 1.0, 0.0);
    parity_case(&ctx, &cube(), &options, "cube res8", true);
}

#[test]
fn cube_res16_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let options = base_options(16, 1.0, 0.0);
    parity_case(&ctx, &cube(), &options, "cube res16", true);
}

#[test]
fn cube_res32_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let options = base_options(32, 1.0, 0.0);
    parity_case(&ctx, &cube(), &options, "cube res32", true);
    // Public reference golden counts for the cube at resolution 32 (`cube_res32`
    // fixture); translation of the cube does not change them.
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, _) = run_gpu(&ctx, &mut executor, &cube(), &options);
    assert_eq!(gpu.num_vertices(), 10144, "CuMesh cube_res32 vertex count");
    assert_eq!(gpu.num_faces(), 20280, "CuMesh cube_res32 face count");
}

#[test]
fn cube_res16_project_back_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let mesh = cube();
    let unprojected_options = base_options(16, 1.0, 0.0);
    let (unprojected, _) = run_gpu(&ctx, &mut executor, &mesh, &unprojected_options);

    let options = base_options(16, 1.0, 0.9);
    let cpu = cpu_remesh(&mesh, &options).expect("cpu projected remesh");
    let (gpu, _) = run_gpu(&ctx, &mut executor, &mesh, &options);
    assert_cpu_parity(&gpu, &cpu, "cube res16 project_back 0.9", false);
    assert_ne!(
        gpu.positions(),
        unprojected.positions(),
        "project_back must move vertices"
    );
    assert!(
        gpu.positions()
            .iter()
            .flatten()
            .all(|value| value.is_finite()),
        "projected vertices must be finite"
    );
}

#[test]
fn cube_res16_project_back_threshold_produces_valid_output() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube();
    for project_back in [0.25f32, 0.5, 1.0] {
        let options = base_options(16, 1.0, project_back);
        let cpu = cpu_remesh(&mesh, &options).expect("cpu projected remesh");
        let mut executor = GpuExecutor::new(&ctx).expect("executor");
        let (gpu, _) = run_gpu(&ctx, &mut executor, &mesh, &options);
        assert_cpu_parity(
            &gpu,
            &cpu,
            &format!("cube res16 project_back {project_back}"),
            false,
        );
    }
}

#[test]
fn tetra_res16_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let options = base_options(16, 1.0, 0.0);
    parity_case(&ctx, &tetra(), &options, "tetra res16", true);
}

#[test]
fn sphere_res16_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let options = base_options(16, 1.0, 0.0);
    parity_case(&ctx, &sphere(8, 12), &options, "sphere res16", false);
}

#[test]
fn sphere_res32_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let options = base_options(32, 1.0, 0.0);
    parity_case(&ctx, &sphere(8, 12), &options, "sphere res32", false);
}

#[test]
fn torus_res16_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let options = base_options(16, 1.0, 0.0);
    parity_case(&ctx, &torus(16, 8), &options, "torus res16", false);
}

#[test]
fn sphere_res16_project_back_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let options = base_options(16, 1.0, 0.9);
    parity_case(
        &ctx,
        &sphere(8, 12),
        &options,
        "sphere res16 project_back 0.9",
        false,
    );
}

#[test]
fn explicit_grid_matches_cpu_and_derived_grid() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube();
    let aabb = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
    let base = base_options(16, 1.0, 0.0);
    let derived = base.resolve_grid(aabb).expect("resolve derived grid");
    let cpu_derived = cpu_remesh(&mesh, &base).expect("cpu derived");

    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu_derived, _) = run_gpu(&ctx, &mut executor, &mesh, &base);
    assert_cpu_parity(&gpu_derived, &cpu_derived, "derived grid", true);

    let matching = base.with_grid(derived.center(), derived.scale());
    let cpu_matching = cpu_remesh(&mesh, &matching).expect("cpu explicit matching");
    let (gpu_matching, _) = run_gpu(&ctx, &mut executor, &mesh, &matching);
    assert_eq!(
        gpu_matching, gpu_derived,
        "explicit matching grid must equal derived grid"
    );
    assert_eq!(cpu_matching, cpu_derived);

    let larger = base.with_grid([0.5, 0.5, 0.5], 2.0);
    let cpu_larger = cpu_remesh(&mesh, &larger).expect("cpu explicit larger");
    let (gpu_larger, _) = run_gpu(&ctx, &mut executor, &mesh, &larger);
    assert_cpu_parity(&gpu_larger, &cpu_larger, "explicit larger grid", false);
    assert_ne!(gpu_larger, gpu_derived);
    assert!(
        gpu_larger
            .positions()
            .iter()
            .flatten()
            .all(|&value| (-0.5 - 1e-4..=1.5 + 1e-4).contains(&value)),
        "explicit grid output must lie inside the grid cube"
    );
}

#[test]
fn non_power_of_two_resolution_48_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let options = base_options(48, 1.0, 0.0);
    parity_case(&ctx, &cube(), &options, "cube res48", false);
}

#[test]
fn non_power_of_two_resolution_100_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let options = base_options(100, 1.0, 0.0);
    parity_case(&ctx, &cube(), &options, "cube res100", false);
}

#[test]
fn band_zero_returns_empty_mesh() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube();
    let options = base_options(16, 0.0, 0.0);
    let cpu = cpu_remesh(&mesh, &options).expect("cpu band zero");
    assert!(cpu.is_empty());
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, passes) = run_gpu(&ctx, &mut executor, &mesh, &options);
    assert!(gpu.is_empty());
    assert_eq!(gpu, cpu);
    assert!(
        passes.dispatches() > 0,
        "band zero still executes build/filter/scan/clear"
    );
}

#[test]
fn zero_active_far_explicit_grid_returns_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube();
    let options = base_options(16, 1.0, 0.0).with_grid([1000.0, 1000.0, 1000.0], 1.0);
    let cpu = cpu_remesh(&mesh, &options).expect("cpu zero active");
    assert!(cpu.is_empty());
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, passes) = run_gpu(&ctx, &mut executor, &mesh, &options);
    assert!(gpu.is_empty());
    assert_eq!(gpu, cpu);
    assert!(passes.dispatches() > 0);
}

#[test]
fn empty_and_zero_face_inputs_are_rejected() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let options = base_options(16, 1.0, 0.0);

    let empty = GpuMeshData::upload(&ctx, &MeshData::default()).expect("upload empty");
    let err = executor.remesh(&empty, &options).expect_err("empty mesh");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");

    let no_faces = MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![],
    )
    .expect("valid mesh");
    let data = executor.upload(&no_faces).expect("upload no faces");
    let err = executor.remesh(&data, &options).expect_err("zero faces");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    let cpu_err = cpu_remesh(&no_faces, &options).expect_err("cpu zero faces");
    assert!(matches!(cpu_err, WgMeshError::InvalidInput(_)), "{cpu_err}");
}

#[test]
fn invalid_options_are_rejected() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube();
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let data = executor.upload(&mesh).expect("upload");
    let base = base_options(16, 1.0, 0.0);
    let cases = [
        (base.with_resolution(1), "resolution 1"),
        (base.with_resolution(4097), "resolution 4097"),
        (base.with_resolution(33), "odd halving"),
        (base.with_band(-1.0), "negative band"),
        (base.with_band(f32::NAN), "NaN band"),
        (base.with_band(f32::INFINITY), "infinite band"),
        (base.with_project_back(-0.5), "negative project_back"),
        (base.with_project_back(f32::NAN), "NaN project_back"),
        (
            base.with_project_back(f32::INFINITY),
            "infinite project_back",
        ),
        (base.with_grid([0.0; 3], 0.0), "zero grid scale"),
        (base.with_grid([f32::NAN, 0.0, 0.0], 1.0), "NaN grid center"),
        (base.with_grid([0.0; 3], f32::NAN), "NaN grid scale"),
        (
            base.with_grid([f32::MAX, 0.0, 0.0], f32::MAX),
            "non-finite grid cube",
        ),
        (
            base.with_grid([1000.0, 0.0, 0.0], 1.0),
            "far valid grid still finite",
        ),
    ];
    for (options, label) in cases {
        let gpu_result = executor.remesh(&data, &options);
        let cpu_result = cpu_remesh(&mesh, &options);
        match (gpu_result, cpu_result) {
            (Err(WgMeshError::InvalidInput(_)), Err(WgMeshError::InvalidInput(_))) => {}
            (Ok(_), Ok(_)) if label == "far valid grid still finite" => {}
            (gpu_result, cpu_result) => {
                panic!(
                    "{label}: expected matching InvalidInput, gpu {:?} cpu {:?}",
                    gpu_result.map(|result| result.passes()),
                    cpu_result.map(|_| ())
                );
            }
        }
    }
}

#[test]
fn non_finite_positions_are_rejected() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let invalid = MeshData::new(
        vec![[0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    );
    let err = invalid.expect_err("non-finite mesh");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");

    let invalid_inf = MeshData::new(
        vec![[0.0, 0.0, 0.0], [f32::INFINITY, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    );
    let err = invalid_inf.expect_err("infinite mesh");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    let _ = &ctx;
}

#[test]
fn single_triangle_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .expect("single triangle valid");
    let options = base_options(16, 1.0, 0.0);
    parity_case(&ctx, &mesh, &options, "single triangle res16", false);
}

#[test]
fn degenerate_flat_mesh_is_rejected_like_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let flat = MeshData::new(vec![[1.0, 2.0, 3.0]; 3], vec![[0, 1, 2]]).expect("flat valid mesh");
    let options = base_options(16, 1.0, 0.0);
    let cpu_err = cpu_remesh(&flat, &options).expect_err("cpu flat mesh");
    assert!(matches!(cpu_err, WgMeshError::InvalidInput(_)), "{cpu_err}");

    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let data = executor.upload(&flat).expect("upload flat");
    let gpu_err = executor.remesh(&data, &options).expect_err("gpu flat mesh");
    assert!(matches!(gpu_err, WgMeshError::InvalidInput(_)), "{gpu_err}");
}

#[test]
fn determinism_repeated_gpu_runs_are_bitwise_identical() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = sphere(8, 12);
    let options = base_options(16, 1.0, 0.5);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (first, first_passes) = run_gpu(&ctx, &mut executor, &mesh, &options);
    dirty_storage_pool(&ctx, &mut executor, 1024);
    let (second, second_passes) = run_gpu(&ctx, &mut executor, &mesh, &options);
    assert_valid_output(&first, "determinism first");
    assert_eq!(first, second);
    assert_eq!(first_passes, second_passes);
}

#[test]
fn pooled_reuse_without_zeroing_is_safe_after_clear_used() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cube_mesh = cube();
    let sphere_mesh = sphere(8, 12);
    let options = base_options(16, 1.0, 0.0);

    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    // Dirty every free storage size a resolution-16 remesh can reuse before
    // the first run, so stale bits would corrupt counts without clear_used.
    dirty_storage_pool(&ctx, &mut executor, 512);
    let cpu_cube = cpu_remesh(&cube_mesh, &options).expect("cpu cube");
    let (cube_output, cube_passes) = run_gpu(&ctx, &mut executor, &cube_mesh, &options);
    assert_cpu_parity(
        &cube_output,
        &cpu_cube,
        "pooled cube after dirty pool",
        false,
    );

    // Second run uses a different topology/used set; dirty all free buffers
    // again so pooled buffers come back non-zero.
    dirty_storage_pool(&ctx, &mut executor, 512);
    let cpu_sphere = cpu_remesh(&sphere_mesh, &options).expect("cpu sphere");
    let (sphere_output, sphere_passes) = run_gpu(&ctx, &mut executor, &sphere_mesh, &options);
    assert_cpu_parity(
        &sphere_output,
        &cpu_sphere,
        "pooled sphere after dirty pool",
        false,
    );
    assert_ne!(
        cube_output.num_vertices(),
        sphere_output.num_vertices(),
        "runs should exercise different used counts"
    );
    assert!(cube_passes.stages() > 0 && cube_passes.dispatches() > 0);
    assert!(sphere_passes.stages() > 0 && sphere_passes.dispatches() > 0);

    // Repeat the sphere with a freshly dirtied pool and require bitwise parity.
    dirty_storage_pool(&ctx, &mut executor, 512);
    let (sphere_repeat, repeat_passes) = run_gpu(&ctx, &mut executor, &sphere_mesh, &options);
    assert_eq!(sphere_output, sphere_repeat);
    assert_eq!(sphere_passes, repeat_passes);
}

#[test]
fn zero_quad_after_nonempty_with_dirty_pool_stays_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube();
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let nonempty_options = base_options(16, 1.0, 0.0);
    dirty_storage_pool(&ctx, &mut executor, 512);
    let (nonempty, _) = run_gpu(&ctx, &mut executor, &mesh, &nonempty_options);
    assert!(!nonempty.is_empty(), "first remesh must populate used bits");

    let zero_options = base_options(16, 0.0, 0.0);
    dirty_storage_pool(&ctx, &mut executor, 512);
    let (empty, empty_passes) = run_gpu(&ctx, &mut executor, &mesh, &zero_options);
    assert!(
        empty.is_empty(),
        "band-zero remesh must clear prior used bits"
    );
    assert_eq!(empty, MeshData::default());
    assert!(empty_passes.dispatches() > 0);

    dirty_storage_pool(&ctx, &mut executor, 512);
    let (empty_repeat, _) = run_gpu(&ctx, &mut executor, &mesh, &zero_options);
    assert_eq!(empty, empty_repeat);

    // A non-empty remesh after the empty runs still matches the earlier result.
    dirty_storage_pool(&ctx, &mut executor, 512);
    let (nonempty_again, _) = run_gpu(&ctx, &mut executor, &mesh, &nonempty_options);
    assert_eq!(nonempty, nonempty_again);
}

#[test]
fn stats_include_build_scan_radix_clear_and_payload_readback() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube();
    let options = base_options(16, 1.0, 0.0);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (output, passes) = run_gpu(&ctx, &mut executor, &mesh, &options);
    assert!(output.num_vertices() > 0);
    assert!(output.num_faces() > 0);
    if let Ok(info) = ctx.adapter_info() {
        eprintln!(
            "remesh gpu adapter: {} backend={:?} type={:?}",
            info.name, info.backend, info.device_type
        );
    }
    eprintln!(
        "cube res16: vertices={} faces={} volume={:.6} stages={} dispatches={}",
        output.num_vertices(),
        output.num_faces(),
        signed_volume(&output),
        passes.stages(),
        passes.dispatches()
    );
    // Expected kernel stages: BVH build (7 + height), init, filter/scan/compact,
    // corner keys, lex sort (radix), dedup flags/scan/scatter, corner values,
    // dual, voxel keys/iota, lex sort, quad candidates/flags/scan/compact,
    // clear_used, mark_used, used_to_u32, used scan, used_positions, triangulate.
    // Each lex sort records one stage.
    assert!(
        passes.stages() >= 32,
        "expected build + remesh stages, got {stages}",
        stages = passes.stages()
    );
    assert!(
        passes.dispatches() > passes.stages(),
        "expected multi-dispatch scan/radix stages: {passes:?}"
    );

    // Project-back adds its own stage when enabled.
    let projected_options = base_options(16, 1.0, 0.5);
    let (projected, projected_passes) = run_gpu(&ctx, &mut executor, &mesh, &projected_options);
    assert_eq!(projected.num_vertices(), output.num_vertices());
    assert_eq!(projected.num_faces(), output.num_faces());
    assert_eq!(
        projected_passes.stages(),
        passes.stages() + 1,
        "project_back adds exactly one stage"
    );
    assert_eq!(
        projected_passes.dispatches(),
        passes.dispatches() + 1,
        "project_back adds exactly one dispatch"
    );

    // Project-back disabled for a second run still reads back a valid payload.
    let (again, _) = run_gpu(&ctx, &mut executor, &mesh, &options);
    assert_eq!(again, output);
}

#[test]
fn empty_result_payload_reads_back_as_valid_empty_mesh() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube();
    let options = base_options(16, 0.0, 0.0);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let data = executor.upload(&mesh).expect("upload");
    let result = executor.remesh(&data, &options).expect("band zero remesh");
    let (mesh_out, passes) = result.into_parts();
    assert_eq!(mesh_out.vertex_count(), 0);
    assert_eq!(mesh_out.face_count(), 0);
    let readback = mesh_out.to_mesh_data(&ctx).expect("readback empty");
    assert!(readback.is_empty());
    assert!(passes.dispatches() > 0);
}
