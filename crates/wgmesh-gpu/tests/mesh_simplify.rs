mod common;

use common::{gpu_context, gpu_context_with_max_workgroups};
use wgmesh_core::{MeshData, SimplifyOptions, WgMeshError};
use wgmesh_gpu::mesh::{GpuExecutor, PassStats};

fn mesh(positions: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> MeshData {
    MeshData::new(positions, faces).expect("test mesh must be valid")
}

fn triangle() -> MeshData {
    mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
}

fn quad() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
}

fn cube() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        vec![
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
        ],
    )
}

fn tetrahedron() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
}

fn grid(rows: u32, cols: u32) -> MeshData {
    let mut positions = Vec::new();
    for y in 0..=rows {
        for x in 0..=cols {
            positions.push([
                x as f32 / cols.max(1) as f32,
                y as f32 / rows.max(1) as f32,
                ((x * 3 + y * 5) % 7) as f32 * 0.05,
            ]);
        }
    }
    let mut faces = Vec::new();
    for y in 0..rows {
        for x in 0..cols {
            let a = y * (cols + 1) + x;
            let b = a + 1;
            let d = a + (cols + 1);
            let c = d + 1;
            faces.push([a, c, b]);
            faces.push([a, d, c]);
        }
    }
    mesh(positions, faces)
}

fn fan() -> MeshData {
    // Interior center vertex 0 surrounded by four boundary ring vertices.
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]],
    )
}

fn round_fan(n: u32) -> MeshData {
    let mut positions = vec![[0.0, 0.0, 0.0]];
    for i in 0..n {
        let angle = i as f32 / n as f32 * std::f32::consts::TAU;
        positions.push([angle.cos(), angle.sin(), 0.0]);
    }
    let mut faces = Vec::new();
    for i in 0..n {
        faces.push([0, 1 + i, 1 + (i + 1) % n]);
    }
    mesh(positions, faces)
}

fn skinny_strip() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.01, 0.001],
            [3.0, 0.0, 0.002],
        ],
        vec![[0, 1, 2], [1, 2, 3]],
    )
}

fn nonplanar_ridge() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, -1.0, 0.0],
        ],
        vec![[0, 1, 3], [1, 2, 3]],
    )
}

fn run_simplify(
    executor: &mut GpuExecutor,
    data: &MeshData,
    options: SimplifyOptions,
) -> (MeshData, PassStats) {
    let gpu_mesh = executor.upload(data).expect("upload");
    let result = executor
        .simplify(&gpu_mesh, &options)
        .expect("simplify must succeed");
    let passes = result.passes();
    let mesh = result
        .mesh()
        .to_mesh_data(executor.context())
        .expect("readback");
    (mesh, passes)
}

fn assert_valid_mesh(data: &MeshData, label: &str) {
    for position in data.positions() {
        assert!(
            position.iter().all(|value| value.is_finite()),
            "{label}: non-finite position {position:?}"
        );
    }
    for face in data.faces() {
        for &index in face {
            assert!(
                (index as usize) < data.num_vertices(),
                "{label}: index {index} out of bounds for {} vertices",
                data.num_vertices()
            );
        }
    }
}

fn assert_positions_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: vertex count");
    for (index, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
        let tolerance = 1e-4 + want.abs() * 1e-4;
        assert!(
            (got - want).abs() <= tolerance,
            "{label}: coordinate {index} got {got} expected {want} (tolerance {tolerance})"
        );
    }
}

fn assert_matches_cpu(label: &str, data: &MeshData, options: SimplifyOptions) {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, passes) = run_simplify(&mut executor, data, options);
    assert_valid_mesh(&gpu, label);
    assert!(
        passes.stages() > 0 && passes.dispatches() > 0,
        "{label}: expected reported work, got {passes:?}"
    );
    let (cpu_positions, cpu_faces) = cpu_ref::simplify(data, &options);
    assert_eq!(
        gpu.faces(),
        cpu_faces.as_slice(),
        "{label}: face topology mismatch (gpu {} faces, cpu {} faces)",
        gpu.num_faces(),
        cpu_faces.len()
    );
    assert_eq!(
        gpu.num_vertices(),
        cpu_positions.len(),
        "{label}: vertex count mismatch"
    );
    assert_positions_close(gpu.as_flat_vertices(), &flatten(&cpu_positions), label);
}

fn flatten(positions: &[[f32; 3]]) -> Vec<f32> {
    positions
        .iter()
        .flat_map(|position| position.iter().copied())
        .collect()
}

#[test]
fn empty_mesh_simplify_returns_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&MeshData::default()).expect("upload");
    let result = executor
        .simplify(&gpu_mesh, &SimplifyOptions::default())
        .expect("empty simplify");
    assert_eq!(result.mesh().vertex_count(), 0);
    assert_eq!(result.mesh().face_count(), 0);
    assert_eq!(result.passes(), PassStats::default());
    let readback = result
        .mesh()
        .to_mesh_data(executor.context())
        .expect("readback");
    assert!(readback.is_empty());
}

#[test]
fn vertices_without_faces_return_empty_like_cpu() {
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        Vec::new(),
    );
    let options = SimplifyOptions::default().with_target_faces(4);
    let (cpu_positions, cpu_faces) = cpu_ref::simplify(&data, &options);
    assert!(cpu_positions.is_empty());
    assert!(cpu_faces.is_empty());
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, passes) = run_simplify(&mut executor, &data, options);
    assert!(gpu.is_empty());
    assert_eq!(passes, PassStats::default());
}

#[test]
fn noop_target_preserves_vertices_and_face_order() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [9.0, 9.0, 9.0],
        ],
        vec![[2, 1, 0], [0, 2, 1]],
    );
    let options = SimplifyOptions::default().with_target_faces(2);
    assert_matches_cpu("noop", &data, options);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, _) = run_simplify(&mut executor, &data, options);
    assert_eq!(gpu.positions(), data.positions());
    assert_eq!(gpu.faces(), data.faces());
}

#[test]
fn repeated_index_faces_are_filtered_before_target_check() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 5.0, 5.0],
        ],
        vec![[0, 1, 2], [0, 0, 1], [2, 2, 2]],
    );
    let options = SimplifyOptions::default().with_target_faces(10);
    assert_matches_cpu("repeated filtered", &data, options);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, _) = run_simplify(&mut executor, &data, options);
    assert_eq!(gpu.positions(), data.positions());
    assert_eq!(gpu.faces(), &[[0, 1, 2]]);
}

#[test]
fn all_repeated_faces_return_empty_like_cpu() {
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 0, 1], [1, 1, 1]],
    );
    let options = SimplifyOptions::default().with_target_faces(1);
    assert_matches_cpu("all repeated", &data, options);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, _) = run_simplify(&mut executor, &data, options);
    assert!(gpu.is_empty());
}

#[test]
fn quad_matches_cpu_reference() {
    assert_matches_cpu(
        "quad",
        &quad(),
        SimplifyOptions::default().with_target_faces(1),
    );
}

#[test]
fn cube_matches_cpu_reference() {
    assert_matches_cpu(
        "cube",
        &cube(),
        SimplifyOptions::default().with_target_faces(6),
    );
}

#[test]
fn tetrahedron_target_one_matches_cpu_reference() {
    assert_matches_cpu(
        "tetrahedron",
        &tetrahedron(),
        SimplifyOptions::default().with_target_faces(1),
    );
}

#[test]
fn ramped_grid_matches_cpu_reference() {
    assert_matches_cpu(
        "ramped grid",
        &grid(4, 4),
        SimplifyOptions::default().with_target_faces(8),
    );
}

#[test]
fn grid_threshold_escalation_reaches_target() {
    let data = grid(3, 3);
    let options = SimplifyOptions::default().with_target_faces(4);
    assert_matches_cpu("grid escalation", &data, options);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, passes) = run_simplify(&mut executor, &data, options);
    assert!(gpu.num_faces() <= 4, "faces {}", gpu.num_faces());
    // Default threshold 1e-8 requires many escalation passes on this fixture.
    assert!(
        passes.stages() > 100,
        "expected multiple threshold passes, got {} stages",
        passes.stages()
    );
}

#[test]
fn fan_keeps_boundary_endpoint_positions() {
    let data = fan();
    let options = SimplifyOptions::default().with_target_faces(2);
    assert_matches_cpu("fan boundary", &data, options);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, _) = run_simplify(&mut executor, &data, options);
    assert_eq!(gpu.num_faces(), 2);
    for position in gpu.positions() {
        assert!(
            (position[0].abs() - 1.0).abs() < 1e-4 || (position[1].abs() - 1.0).abs() < 1e-4,
            "boundary endpoint position was not preserved: {position:?}"
        );
        let distance_from_center = position[0] * position[0] + position[1] * position[1];
        assert!(
            (distance_from_center - 1.0).abs() < 1e-4,
            "interior center position survived: {position:?}"
        );
    }
}

#[test]
fn skinny_penalty_changes_collapse_order_like_cpu() {
    let data = skinny_strip();
    let base = SimplifyOptions::default()
        .with_target_faces(1)
        .with_thresh(1e-4)
        .with_lambda_edge_length(0.0);
    let zero_penalty = base.with_lambda_skinny(0.0);
    let default_penalty = base.with_lambda_skinny(1e-3);
    assert_matches_cpu("skinny zero", &data, zero_penalty);
    assert_matches_cpu("skinny default", &data, default_penalty);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (zero_gpu, _) = run_simplify(&mut executor, &data, zero_penalty);
    let (default_gpu, _) = run_simplify(&mut executor, &data, default_penalty);
    assert_ne!(
        zero_gpu.positions(),
        default_gpu.positions(),
        "skinny penalty must alter the collapse outcome"
    );
}

#[test]
fn nonplanar_flip_rejection_matches_cpu() {
    let data = nonplanar_ridge();
    let options = SimplifyOptions::default()
        .with_target_faces(1)
        .with_thresh(1e-4)
        .with_lambda_edge_length(0.0)
        .with_lambda_skinny(0.0);
    assert_matches_cpu("nonplanar ridge", &data, options);
}

#[test]
fn deterministic_repeated_runs_are_identical() {
    let data = grid(4, 4);
    let options = SimplifyOptions::default().with_target_faces(8);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (first, first_passes) = run_simplify(&mut executor, &data, options);
    let (second, second_passes) = run_simplify(&mut executor, &data, options);
    assert_eq!(first.positions(), second.positions());
    assert_eq!(first.faces(), second.faces());
    assert_eq!(first_passes, second_passes);
}

#[test]
fn passes_report_stages_and_dispatches() {
    let data = cube();
    let options = SimplifyOptions::default().with_target_faces(6);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (_, passes) = run_simplify(&mut executor, &data, options);
    assert!(passes.stages() > 0, "stages {}", passes.stages());
    assert!(
        passes.dispatches() > 0,
        "dispatches {}",
        passes.dispatches()
    );
    assert!(passes.dispatches() >= passes.stages());
}

#[test]
fn workgroup_boundary_fan_sizes_match_cpu() {
    for faces in [63u32, 64, 65] {
        let data = round_fan(faces);
        let options = SimplifyOptions::default().with_target_faces(16);
        assert_matches_cpu(&format!("fan {faces}"), &data, options);
    }
}

#[test]
fn invalid_options_are_rejected() {
    let data = cube();
    let invalid = [
        SimplifyOptions::default().with_target_faces(0),
        SimplifyOptions::default().with_thresh(-1.0),
        SimplifyOptions::default().with_thresh(f32::NAN),
        SimplifyOptions::default().with_lambda_edge_length(-0.1),
        SimplifyOptions::default().with_lambda_skinny(f32::INFINITY),
    ];
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    for options in invalid {
        let err = executor
            .simplify(&gpu_mesh, &options)
            .expect_err("invalid options must be rejected");
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    }
}

#[test]
fn oversized_dispatch_returns_limit_exceeded() {
    let Some(ctx) = gpu_context_with_max_workgroups(1) else {
        return;
    };
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]; 65],
    );
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let err = executor
        .simplify(&gpu_mesh, &SimplifyOptions::default().with_target_faces(1))
        .expect_err("oversized simplify must exceed dispatch limit");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)), "{err}");
    assert!(
        err.to_string().contains("grid capacity"),
        "error must mention the grid capacity: {err}"
    );

    // Positive twin: 350 faces need 1,050 face slots (17 blocks), exceeding
    // the cap of 16 but fitting the 16 x 16 grid, and matching the CPU
    // reference. The 17 blocks force y = 2 rather than a 1D grid.
    let Some(ctx) = gpu_context_with_max_workgroups(16) else {
        return;
    };
    let data = round_fan(350);
    assert_eq!(data.faces().len(), 350);
    let slot_blocks = (350u32 * 3).div_ceil(64);
    assert!(
        slot_blocks > 16 && slot_blocks <= 16 * 16,
        "fixture must exceed the 1D cap and fit 16x16: {slot_blocks} blocks"
    );
    let options = SimplifyOptions::default().with_target_faces(340);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, passes) = run_simplify(&mut executor, &data, options);
    assert_valid_mesh(&gpu, "2D grid fan 350");
    assert!(
        passes.stages() > 0 && passes.dispatches() > 0,
        "2D grid fan 350: expected reported work, got {passes:?}"
    );
    let (cpu_positions, cpu_faces) = cpu_ref::simplify(&data, &options);
    assert_eq!(
        gpu.faces(),
        cpu_faces.as_slice(),
        "2D grid fan 350: face topology mismatch"
    );
    assert_eq!(
        gpu.num_vertices(),
        cpu_positions.len(),
        "2D grid fan 350: vertex count mismatch"
    );
    assert_positions_close(
        gpu.as_flat_vertices(),
        &flatten(&cpu_positions),
        "2D grid fan 350",
    );
}

#[test]
fn triangle_noop_matches_cpu_and_keeps_input() {
    let data = triangle();
    let options = SimplifyOptions::default().with_target_faces(1);
    assert_matches_cpu("triangle noop", &data, options);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, _) = run_simplify(&mut executor, &data, options);
    assert_eq!(gpu.positions(), data.positions());
    assert_eq!(gpu.faces(), data.faces());
}

// ---------------------------------------------------------------------------
// Compact CPU reference used for differential tests. It mirrors
// `wgmesh-cpu::qem` (reference semantics) without external dependencies; tests
// compare GPU topology exactly and positions within tolerance.
// ---------------------------------------------------------------------------
mod cpu_ref {
    use wgmesh_core::{MeshData, SimplifyOptions};

    const MAX_PASSES: usize = 512;

    fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn norm2(a: [f32; 3]) -> f32 {
        dot(a, a)
    }

    fn add_plane(q: &mut [f32; 10], p: [f32; 4]) {
        let (a, b, c, d) = (p[0], p[1], p[2], p[3]);
        q[0] += a * a;
        q[1] += a * b;
        q[2] += a * c;
        q[3] += a * d;
        q[4] += b * b;
        q[5] += b * c;
        q[6] += b * d;
        q[7] += c * c;
        q[8] += c * d;
        q[9] += d * d;
    }

    fn evaluate(q: &[f32; 10], p: [f32; 3]) -> f32 {
        let (x, y, z) = (p[0], p[1], p[2]);
        q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9]
    }

    fn contains(face: [u32; 3], vertex: u32) -> bool {
        face[0] == vertex || face[1] == vertex || face[2] == vertex
    }

    /// Shared triangles disappear with the collapse and contribute neither a
    /// skinny term nor an averaged-triangle count; a flipped normal rejects
    /// the edge.
    enum Incident {
        Shared,
        Flip,
        Term(f32),
    }

    fn process_triangle(
        positions: &[[f32; 3]],
        faces: &[[u32; 3]],
        tri: usize,
        keep: u32,
        other: u32,
        v_new: [f32; 3],
    ) -> Incident {
        let f = faces[tri];
        if contains(f, other) {
            return Incident::Shared;
        }
        let a = positions[f[0] as usize];
        let b = positions[f[1] as usize];
        let c = positions[f[2] as usize];
        let old_normal = cross(sub(b, a), sub(c, a));
        let na = if f[0] == keep { v_new } else { a };
        let nb = if f[1] == keep { v_new } else { b };
        let nc = if f[2] == keep { v_new } else { c };
        let new_e1 = sub(nb, na);
        let new_e2 = sub(nc, na);
        let new_normal = cross(new_e1, new_e2);
        if dot(old_normal, new_normal) < 0.0 {
            return Incident::Flip;
        }
        let new_e0 = sub(nc, nb);
        let mut denom = norm2(new_e0) + norm2(new_e1) + norm2(new_e2);
        if denom < 1e-12 {
            denom = 1e-12;
        }
        let new_area = 0.5 * norm2(new_normal).sqrt();
        let shape = 4.0 * 3.0f32.sqrt() * new_area / denom;
        Incident::Term(1.0 - shape.clamp(0.0, 1.0))
    }

    struct PassOutcome {
        positions: Vec<[f32; 3]>,
        faces: Vec<[u32; 3]>,
        collapsed: usize,
    }

    fn simplify_pass(
        positions: &[[f32; 3]],
        faces: &[[u32; 3]],
        threshold: f32,
        lambda_edge_length: f32,
        lambda_skinny: f32,
    ) -> PassOutcome {
        let vertex_count = positions.len();
        let face_count = faces.len();
        if face_count == 0 || vertex_count == 0 {
            return PassOutcome {
                positions: positions.to_vec(),
                faces: faces.to_vec(),
                collapsed: 0,
            };
        }
        let mut offsets = vec![0u32; vertex_count + 1];
        for face in faces {
            for &v in face {
                offsets[v as usize + 1] += 1;
            }
        }
        for i in 0..vertex_count {
            offsets[i + 1] += offsets[i];
        }
        let mut cursor = offsets.clone();
        let mut vert2face = vec![0u32; face_count * 3];
        for (fi, face) in faces.iter().enumerate() {
            for &v in face {
                let slot = &mut cursor[v as usize];
                vert2face[*slot as usize] = fi as u32;
                *slot += 1;
            }
        }

        let mut planes = vec![[0.0f32; 4]; face_count];
        for (fi, face) in faces.iter().enumerate() {
            let a = positions[face[0] as usize];
            let b = positions[face[1] as usize];
            let c = positions[face[2] as usize];
            let mut n = cross(sub(b, a), sub(c, a));
            let len_sq = norm2(n);
            if len_sq > 0.0 && len_sq.is_finite() {
                let inv = 1.0 / len_sq.sqrt();
                n[0] *= inv;
                n[1] *= inv;
                n[2] *= inv;
                let d = -dot(n, a);
                planes[fi] = [n[0], n[1], n[2], d];
            } else {
                planes[fi] = [f32::NAN; 4];
            }
        }

        let mut edge_keys: Vec<(u32, u32)> = Vec::with_capacity(face_count * 3);
        for face in faces {
            for (u, v) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
                let (lo, hi) = if u <= v { (u, v) } else { (v, u) };
                edge_keys.push((lo, hi));
            }
        }
        edge_keys.sort_unstable();
        let mut boundary = vec![false; vertex_count];
        let mut unique_edges: Vec<(u32, u32)> = Vec::new();
        let mut read = 0;
        while read < edge_keys.len() {
            let key = edge_keys[read];
            let mut end = read + 1;
            while end < edge_keys.len() && edge_keys[end] == key {
                end += 1;
            }
            if end - read == 1 {
                boundary[key.0 as usize] = true;
                boundary[key.1 as usize] = true;
            }
            unique_edges.push(key);
            read = end;
        }

        let mut quadrics = vec![[0.0f32; 10]; vertex_count];
        for (v, quadric) in quadrics.iter_mut().enumerate() {
            let start = offsets[v] as usize;
            let end = offsets[v + 1] as usize;
            for &face_id in &vert2face[start..end] {
                add_plane(quadric, planes[face_id as usize]);
            }
        }

        let mut costs = vec![f32::INFINITY; unique_edges.len()];
        for (edge_index, &(e0, e1)) in unique_edges.iter().enumerate() {
            let (e0i, e1i) = (e0 as usize, e1 as usize);
            let p0 = positions[e0i];
            let p1 = positions[e1i];
            let b0 = boundary[e0i];
            let b1 = boundary[e1i];
            let w0 = if b0 && !b1 {
                1.0f32
            } else if !b0 && b1 {
                0.0f32
            } else {
                0.5f32
            };
            let v_new = [
                p0[0] * w0 + p1[0] * (1.0 - w0),
                p0[1] * w0 + p1[1] * (1.0 - w0),
                p0[2] * w0 + p1[2] * (1.0 - w0),
            ];
            let mut q = [0.0f32; 10];
            for i in 0..10 {
                q[i] = quadrics[e0i][i] + quadrics[e1i][i];
            }
            let mut cost = evaluate(&q, v_new);
            let edge_length2 = norm2(sub(p1, p0));
            cost += lambda_edge_length * edge_length2;
            let mut skinny = 0.0f32;
            let mut num_tri = 0u32;
            let mut ok = true;
            for &tri in &vert2face[offsets[e0i] as usize..offsets[e0i + 1] as usize] {
                match process_triangle(positions, faces, tri as usize, e0, e1, v_new) {
                    Incident::Shared => {}
                    Incident::Term(term) => {
                        skinny += term;
                        num_tri += 1;
                    }
                    Incident::Flip => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                for &tri in &vert2face[offsets[e1i] as usize..offsets[e1i + 1] as usize] {
                    match process_triangle(positions, faces, tri as usize, e1, e0, v_new) {
                        Incident::Shared => {}
                        Incident::Term(term) => {
                            skinny += term;
                            num_tri += 1;
                        }
                        Incident::Flip => {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if !ok {
                costs[edge_index] = f32::INFINITY;
                continue;
            }
            if num_tri > 0 {
                skinny /= num_tri as f32;
            }
            cost += lambda_skinny * skinny * edge_length2;
            costs[edge_index] = if cost.is_finite() {
                cost
            } else {
                f32::INFINITY
            };
        }

        let mut vertex_min = vec![(u32::MAX, u32::MAX); vertex_count];
        for (edge_index, &(e0, e1)) in unique_edges.iter().enumerate() {
            let pack = (costs[edge_index].to_bits(), edge_index as u32);
            for endpoint in [e0, e1] {
                if pack < vertex_min[endpoint as usize] {
                    vertex_min[endpoint as usize] = pack;
                }
            }
        }
        let propagated: Vec<(u32, u32)> = faces
            .iter()
            .map(|face| {
                vertex_min[face[0] as usize]
                    .min(vertex_min[face[1] as usize])
                    .min(vertex_min[face[2] as usize])
            })
            .collect();

        let mut selected = vec![false; unique_edges.len()];
        for (edge_index, &(e0, e1)) in unique_edges.iter().enumerate() {
            let cost = costs[edge_index];
            if cost.is_nan() || cost > threshold {
                continue;
            }
            let pack = (cost.to_bits(), edge_index as u32);
            let mut ok = true;
            for endpoint in [e0, e1] {
                for &face in &vert2face
                    [offsets[endpoint as usize] as usize..offsets[endpoint as usize + 1] as usize]
                {
                    if propagated[face as usize] != pack {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                selected[edge_index] = true;
            }
        }

        let mut used = vec![false; vertex_count];
        let mut redirect = vec![u32::MAX; vertex_count];
        let mut updated_positions = positions.to_vec();
        let mut collapsed = 0usize;
        for (edge_index, &(e0, e1)) in unique_edges.iter().enumerate() {
            if !selected[edge_index] {
                continue;
            }
            let (e0i, e1i) = (e0 as usize, e1 as usize);
            if e0 == e1 || used[e0i] || used[e1i] {
                continue;
            }
            let p0 = positions[e0i];
            let p1 = positions[e1i];
            let b0 = boundary[e0i];
            let b1 = boundary[e1i];
            let w0 = if b0 && !b1 {
                1.0f32
            } else if !b0 && b1 {
                0.0f32
            } else {
                0.5f32
            };
            let v_new = [
                p0[0] * w0 + p1[0] * (1.0 - w0),
                p0[1] * w0 + p1[1] * (1.0 - w0),
                p0[2] * w0 + p1[2] * (1.0 - w0),
            ];
            if !v_new.iter().all(|value| value.is_finite()) {
                continue;
            }
            used[e0i] = true;
            used[e1i] = true;
            redirect[e1i] = e0;
            updated_positions[e0i] = v_new;
            collapsed += 1;
        }
        if collapsed == 0 {
            return PassOutcome {
                positions: positions.to_vec(),
                faces: faces.to_vec(),
                collapsed: 0,
            };
        }
        let mut new_id = vec![u32::MAX; vertex_count];
        let mut out_positions = Vec::with_capacity(vertex_count - collapsed);
        for (v, &redirected) in redirect.iter().enumerate() {
            if redirected == u32::MAX {
                new_id[v] = out_positions.len() as u32;
                out_positions.push(updated_positions[v]);
            }
        }
        for (v, &redirected) in redirect.iter().enumerate() {
            if redirected != u32::MAX {
                new_id[v] = new_id[redirected as usize];
            }
        }
        let mut out_faces = Vec::with_capacity(faces.len());
        for face in faces {
            let a = new_id[face[0] as usize];
            let b = new_id[face[1] as usize];
            let c = new_id[face[2] as usize];
            if a != b && b != c && a != c {
                out_faces.push([a, b, c]);
            }
        }
        PassOutcome {
            positions: out_positions,
            faces: out_faces,
            collapsed,
        }
    }

    pub fn simplify(data: &MeshData, options: &SimplifyOptions) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let positions = data.positions();
        let vertex_count = positions.len();
        let mut valid_faces: Vec<[u32; 3]> = Vec::new();
        for &face in data.faces() {
            let (a, b, c) = (face[0], face[1], face[2]);
            if (a as usize) < vertex_count
                && (b as usize) < vertex_count
                && (c as usize) < vertex_count
                && a != b
                && b != c
                && a != c
            {
                valid_faces.push(face);
            }
        }
        if options.target_faces() == 0 || valid_faces.is_empty() {
            return (Vec::new(), Vec::new());
        }
        if valid_faces.len() <= options.target_faces() {
            return (positions.to_vec(), valid_faces);
        }
        let mut current_positions = positions.to_vec();
        let mut current_faces = valid_faces;
        let mut threshold = options.thresh();
        let mut passes = 0usize;
        let mut zero_streak = 0usize;
        while current_faces.len() > options.target_faces() && passes < MAX_PASSES {
            let before = current_faces.len();
            let output = simplify_pass(
                &current_positions,
                &current_faces,
                threshold,
                options.lambda_edge_length(),
                options.lambda_skinny(),
            );
            passes += 1;
            let after = output.faces.len();
            current_positions = output.positions;
            current_faces = output.faces;
            if current_faces.len() <= options.target_faces() {
                break;
            }
            if output.collapsed == 0 || after >= before {
                zero_streak += 1;
                threshold *= 10.0;
                if !threshold.is_finite() || threshold > 1e30 || zero_streak >= 64 {
                    break;
                }
                continue;
            }
            zero_streak = 0;
            let removed = (before - after) as f64 / before as f64;
            if removed < 1e-2 {
                threshold *= 10.0;
                if !threshold.is_finite() {
                    break;
                }
            }
        }
        let mut used = vec![false; current_positions.len()];
        for face in &current_faces {
            used[face[0] as usize] = true;
            used[face[1] as usize] = true;
            used[face[2] as usize] = true;
        }
        let mut final_id = vec![u32::MAX; current_positions.len()];
        let mut out_positions = Vec::new();
        for (v, position) in current_positions.iter().enumerate() {
            if used[v] {
                final_id[v] = out_positions.len() as u32;
                out_positions.push(*position);
            }
        }
        let out_faces = current_faces
            .iter()
            .map(|face| {
                [
                    final_id[face[0] as usize],
                    final_id[face[1] as usize],
                    final_id[face[2] as usize],
                ]
            })
            .collect();
        (out_positions, out_faces)
    }
}
