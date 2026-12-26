mod common;

use common::{gpu_context, gpu_context_with_max_workgroups};
use wgmesh_core::geometry as cpu_geometry;
use wgmesh_core::{Backend, MeshData, WgMeshError};
use wgmesh_gpu::GpuContext;
use wgmesh_gpu::mesh::GpuExecutor;

fn mesh(positions: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> MeshData {
    MeshData::new(positions, faces).expect("test mesh must be valid")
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

fn triangle() -> MeshData {
    mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
}

fn grid(rows: u32, cols: u32, bump: f32) -> MeshData {
    let mut positions = Vec::new();
    for y in 0..=rows {
        for x in 0..=cols {
            let fx = x as f32 / cols.max(1) as f32;
            let fy = y as f32 / rows.max(1) as f32;
            let fz = (fx * 6.283_185_5).sin() * (fy * 6.283_185_5).cos() * bump;
            positions.push([fx, fy, fz]);
        }
    }
    let mut faces = Vec::new();
    for y in 0..rows {
        for x in 0..cols {
            let a = y * (cols + 1) + x;
            let b = a + 1;
            let d = a + (cols + 1);
            let c = d + 1;
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
    }
    mesh(positions, faces)
}

fn torus(segments: u32, rings: u32) -> MeshData {
    let mut positions = Vec::new();
    for i in 0..rings {
        let v = i as f32 / rings as f32 * std::f32::consts::TAU;
        for j in 0..segments {
            let u = j as f32 / segments as f32 * std::f32::consts::TAU;
            let r = 1.0 + 0.25 * v.cos();
            positions.push([r * u.cos(), r * u.sin(), 0.25 * v.sin()]);
        }
    }
    let mut faces = Vec::new();
    for i in 0..rings {
        for j in 0..segments {
            let a = i * segments + j;
            let b = i * segments + (j + 1) % segments;
            let c = ((i + 1) % rings) * segments + j;
            let d = ((i + 1) % rings) * segments + (j + 1) % segments;
            faces.push([a, b, d]);
            faces.push([a, d, c]);
        }
    }
    mesh(positions, faces)
}

fn fan_mesh(vertex_count: u32, face_count: u32) -> MeshData {
    let mut positions = Vec::with_capacity(vertex_count as usize);
    for index in 0..vertex_count {
        let value = index as f32;
        positions.push([
            value * 0.1,
            (value * 0.7).sin() * 0.2,
            (value * 1.3).cos() * 0.3,
        ]);
    }
    let mut faces = Vec::with_capacity(face_count as usize);
    for index in 0..face_count {
        let tip = 2 + index % (vertex_count - 2);
        faces.push([0, 1, tip]);
    }
    mesh(positions, faces)
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    let tolerance = 1e-4_f32 + expected.abs() * 1e-5;
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual}"
    );
}

fn assert_geometry_matches_cpu(mesh: &MeshData, label: &str) {
    let Some(ctx) = gpu_context() else {
        return;
    };
    assert_geometry_matches_cpu_with_ctx(mesh, label, &ctx);
}

fn assert_geometry_matches_cpu_with_ctx(mesh: &MeshData, label: &str, ctx: &GpuContext) {
    let mut executor = GpuExecutor::new(ctx).expect("executor");
    let gpu_mesh = executor.upload(mesh).expect("upload");
    let gpu = executor.geometry(&gpu_mesh).expect("GPU geometry");
    let cpu = cpu_geometry::compute(mesh).expect("CPU geometry");

    assert_eq!(
        gpu.face_areas().len(),
        cpu.face_areas().len(),
        "{label}: face area count"
    );
    assert_eq!(
        gpu.face_normals().len(),
        cpu.face_normals().len(),
        "{label}: face normal count"
    );
    assert_eq!(
        gpu.vertex_normals().len(),
        cpu.vertex_normals().len(),
        "{label}: vertex normal count"
    );
    for (index, (&actual, &expected)) in gpu.face_areas().iter().zip(cpu.face_areas()).enumerate() {
        assert!(
            actual.is_finite(),
            "{label}: face area {index} must be finite"
        );
        assert_close(actual, expected, &format!("{label}: face area {index}"));
    }
    for (index, (actual, expected)) in gpu
        .face_normals()
        .iter()
        .zip(cpu.face_normals())
        .enumerate()
    {
        for axis in 0..3 {
            assert_close(
                actual[axis],
                expected[axis],
                &format!("{label}: face normal {index}.{axis}"),
            );
        }
        let length_sq = actual[0] * actual[0] + actual[1] * actual[1] + actual[2] * actual[2];
        let valid = length_sq > 0.0;
        if valid {
            assert!(
                (length_sq.sqrt() - 1.0).abs() < 1e-4,
                "{label}: face normal {index} must be unit"
            );
        }
    }
    for (index, (actual, expected)) in gpu
        .vertex_normals()
        .iter()
        .zip(cpu.vertex_normals())
        .enumerate()
    {
        for axis in 0..3 {
            assert_close(
                actual[axis],
                expected[axis],
                &format!("{label}: vertex normal {index}.{axis}"),
            );
        }
        assert!(
            actual.iter().all(|component| component.is_finite()),
            "{label}: vertex normal {index} must be finite"
        );
    }
}

#[test]
fn empty_mesh_geometry_is_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&MeshData::default()).expect("empty upload");
    let geometry = executor.geometry(&gpu_mesh).expect("empty geometry");
    assert!(geometry.face_areas().is_empty());
    assert!(geometry.face_normals().is_empty());
    assert!(geometry.vertex_normals().is_empty());
}

#[test]
fn single_triangle_matches_cpu() {
    assert_geometry_matches_cpu(&triangle(), "triangle");
}

#[test]
fn cube_matches_cpu() {
    assert_geometry_matches_cpu(&cube(), "cube");
}

#[test]
fn plane_grid_matches_cpu() {
    assert_geometry_matches_cpu(&grid(8, 8, 0.0), "plane grid");
}

#[test]
fn bumpy_grid_matches_cpu() {
    assert_geometry_matches_cpu(&grid(12, 9, 0.3), "bumpy grid");
}

#[test]
fn torus_matches_cpu() {
    assert_geometry_matches_cpu(&torus(16, 12), "torus");
}

#[test]
fn degenerate_faces_are_zero_and_finite() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [0, 0, 3]],
    );
    assert_geometry_matches_cpu(&data, "degenerate");
    let ctx = gpu_context().expect("GPU");
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let geometry = executor.geometry(&gpu_mesh).expect("geometry");
    assert_eq!(geometry.face_areas(), &[0.0, 0.0]);
    assert_eq!(geometry.face_normals(), &[[0.0; 3], [0.0; 3]]);
    assert!(geometry.face_areas().iter().all(|area| area.is_finite()));
    assert!(
        geometry
            .vertex_normals()
            .iter()
            .all(|normal| normal.iter().all(|component| component.is_finite()))
    );
}

#[test]
fn isolated_vertices_get_zero_normals() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 5.0, 5.0],
            [-3.0, 2.0, 1.0],
        ],
        vec![[0, 1, 2]],
    );
    assert_geometry_matches_cpu(&data, "isolated vertices");
    let ctx = gpu_context().expect("GPU");
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let geometry = executor.geometry(&gpu_mesh).expect("geometry");
    assert_eq!(geometry.vertex_normals()[3], [0.0, 0.0, 0.0]);
    assert_eq!(geometry.vertex_normals()[4], [0.0, 0.0, 0.0]);
}

#[test]
fn vertices_without_faces_get_zero_normals() {
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        Vec::new(),
    );
    assert_geometry_matches_cpu(&data, "faces empty");
    let ctx = gpu_context().expect("GPU");
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let geometry = executor.geometry(&gpu_mesh).expect("geometry");
    assert_eq!(geometry.vertex_normals().len(), 3);
    assert!(
        geometry
            .vertex_normals()
            .iter()
            .all(|normal| *normal == [0.0, 0.0, 0.0])
    );
}

#[test]
fn canceling_vertex_normals_fall_back_to_first_face() {
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        vec![[0, 1, 2], [0, 2, 1]],
    );
    assert_geometry_matches_cpu(&data, "canceling");
    let ctx = gpu_context().expect("GPU");
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let geometry = executor.geometry(&gpu_mesh).expect("geometry");
    // the reference's fallback keeps the raw first cross `(0, 0, 2)` without
    // normalizing it after the canceling sum normalizes to NaN.
    for normal in geometry.vertex_normals() {
        assert_close(normal[0], 0.0, "cancel x");
        assert_close(normal[1], 0.0, "cancel y");
        assert_close(normal[2], 2.0, "cancel z");
    }
}

#[test]
fn boundary_sizes_match_cpu() {
    for (rows, cols) in [(1u32, 1u32), (7, 9), (8, 8), (9, 7)] {
        let data = grid(rows, cols, 0.1);
        assert_geometry_matches_cpu(&data, &format!("grid {rows}x{cols}"));
    }
}

#[test]
fn boundary_vertex_face_slot_counts_around_64_match_cpu() {
    // Face slots are multiples of three, so 63 and 66 straddle the 64
    // workgroup boundary; vertex and face counts hit 63, 64 and 65 directly.
    for (vertices, faces) in [(63u32, 21u32), (64, 22), (65, 63), (65, 64), (65, 65)] {
        let data = fan_mesh(vertices, faces);
        assert_eq!(data.positions().len(), vertices as usize);
        assert_eq!(data.faces().len(), faces as usize);
        assert_geometry_matches_cpu(&data, &format!("fan v{vertices} f{faces}"));
    }
}

#[test]
fn repeated_geometry_runs_are_identical() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let data = torus(12, 10);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let first = executor.geometry(&gpu_mesh).expect("first");
    let second = executor.geometry(&gpu_mesh).expect("second");
    assert_eq!(first, second);
}

#[test]
fn vertex_normals_are_area_weighted() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 3.0],
        ],
        vec![[0, 1, 2], [0, 3, 1]],
    );
    assert_geometry_matches_cpu(&data, "area weighted");
    let ctx = gpu_context().expect("GPU");
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let geometry = executor.geometry(&gpu_mesh).expect("geometry");
    let expected = [0.0, 3.0 / 10.0_f32.sqrt(), 1.0 / 10.0_f32.sqrt()];
    for (axis, &expected_value) in expected.iter().enumerate() {
        assert_close(
            geometry.vertex_normals()[0][axis],
            expected_value,
            "weighted",
        );
    }
}

#[test]
fn cpu_context_is_rejected() {
    let ctx = GpuContext::new(Backend::Cpu).expect("CPU context");
    let err = GpuExecutor::new(&ctx).expect_err("CPU executor must be rejected");
    assert!(matches!(err, WgMeshError::BackendUnsupported(_)), "{err}");
}

#[test]
fn oversized_face_dispatch_returns_limit_exceeded() {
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
        .geometry(&gpu_mesh)
        .expect_err("oversized dispatch must fail");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)), "{err}");
    assert!(
        err.to_string().contains("grid capacity"),
        "error must mention the grid capacity: {err}"
    );

    // Positive twin: 16,600 faces need 260 workgroups, exceeding the 256
    // per-dimension cap but fitting the 2D grid and matching CPU geometry.
    let Some(ctx) = gpu_context_with_max_workgroups(256) else {
        return;
    };
    let data = grid(100, 83, 0.0);
    assert_eq!(data.num_faces(), 16_600);
    assert_geometry_matches_cpu_with_ctx(&data, "2D grid 16600 faces", &ctx);
}
