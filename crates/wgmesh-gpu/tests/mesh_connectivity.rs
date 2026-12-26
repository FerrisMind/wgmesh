mod common;

use common::{gpu_context, gpu_context_with_max_workgroups};
use wgmesh_core::connectivity as cpu_connectivity;
use wgmesh_core::{MeshData, WgMeshError};
use wgmesh_gpu::mesh::GpuExecutor;

fn mesh(positions: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> MeshData {
    MeshData::new(positions, faces).expect("test mesh must be valid")
}

fn square() -> MeshData {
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

fn grid(rows: u32, cols: u32, wrap: bool) -> MeshData {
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
            if wrap {
                faces.push([a, b, c]);
                faces.push([a, c, d]);
            } else {
                faces.push([a, c, b]);
                faces.push([a, d, c]);
            }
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

fn assert_connectivity_matches_cpu(mesh: &MeshData, label: &str) {
    let ctx = gpu_context().expect("GPU context required for connectivity comparison");
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(mesh).expect("upload");
    let gpu = executor
        .connectivity(&gpu_mesh)
        .unwrap_or_else(|err| panic!("{label}: GPU connectivity failed: {err}"));
    let cpu = cpu_connectivity::compute(mesh).expect("CPU connectivity");
    assert_eq!(gpu, cpu, "{label}: connectivity mismatch");
}

#[test]
fn empty_mesh_connectivity_matches_cpu() {
    assert_connectivity_matches_cpu(&MeshData::default(), "empty");
}

#[test]
fn isolated_vertices_match_cpu() {
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        Vec::new(),
    );
    assert_connectivity_matches_cpu(&data, "isolated");
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let connectivity = executor.connectivity(&gpu_mesh).expect("connectivity");
    assert_eq!(connectivity.vert_is_manifold(), &[true, true, true]);
    assert_eq!(connectivity.vert_is_boundary(), &[false, false, false]);
    assert_eq!(connectivity.vert2face().len(), 3);
}

#[test]
fn single_triangle_matches_cpu() {
    assert_connectivity_matches_cpu(
        &mesh(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        ),
        "triangle",
    );
}

#[test]
fn square_matches_cpu() {
    assert_connectivity_matches_cpu(&square(), "square");
}

#[test]
fn cube_matches_cpu() {
    assert_connectivity_matches_cpu(&cube(), "cube");
}

#[test]
fn tetrahedron_matches_cpu() {
    assert_connectivity_matches_cpu(&tetrahedron(), "tetrahedron");
}

#[test]
fn torus_matches_cpu() {
    assert_connectivity_matches_cpu(&torus(10, 8), "torus");
}

#[test]
fn open_grid_matches_cpu() {
    assert_connectivity_matches_cpu(&grid(5, 6, false), "open grid");
}

#[test]
fn wrapped_grid_matches_cpu() {
    assert_connectivity_matches_cpu(&grid(4, 7, true), "wrapped grid");
}

#[test]
fn degenerate_and_duplicate_faces_match_cpu() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 2, 1], [1, 2, 3], [2, 2, 3], [0, 2, 1], [0, 0, 1]],
    );
    assert_connectivity_matches_cpu(&data, "degenerate/duplicate");
}

#[test]
fn nonmanifold_edge_matches_cpu() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
    );
    assert_connectivity_matches_cpu(&data, "nonmanifold edge");
}

#[test]
fn bowtie_boundary_components_match_cpu() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    );
    assert_connectivity_matches_cpu(&data, "bowtie");
}

#[test]
fn separate_components_match_cpu() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    );
    assert_connectivity_matches_cpu(&data, "separate components");
}

#[test]
fn boundary_sizes_match_cpu() {
    for (rows, cols) in [(1u32, 1u32), (7, 9), (8, 8), (9, 7), (12, 5), (5, 12)] {
        let data = grid(rows, cols, false);
        assert_connectivity_matches_cpu(&data, &format!("grid {rows}x{cols}"));
    }
}

#[test]
fn multiple_components_multiple_loops_match_cpu() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [3.5, 1.0, 0.0],
            [6.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            [8.0, 0.0, 0.0],
            [7.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [7, 8, 9], [7, 9, 10]],
    );
    assert_connectivity_matches_cpu(&data, "multiple loops");
}

#[test]
fn invalid_triangle_index_is_rejected() {
    let err = MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 3]],
    )
    .expect_err("out-of-range index must fail");
    assert!(matches!(err, WgMeshError::IndexOutOfBounds { .. }), "{err}");
}

#[test]
fn oversized_edge_dispatch_returns_limit_exceeded() {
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
        .connectivity(&gpu_mesh)
        .expect_err("oversized dispatch must fail");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)), "{err}");
    assert!(
        err.to_string().contains("grid capacity"),
        "error must mention the grid capacity: {err}"
    );

    // Positive twin: edge dispatch exceeds the 256-workgroup dimension but
    // fits the 2D grid and matches the CPU reference.
    let Some(ctx) = gpu_context_with_max_workgroups(256) else {
        return;
    };
    let data = grid(40, 35, false);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let gpu = executor
        .connectivity(&gpu_mesh)
        .expect("edge dispatch exceeding one dimension must fit the 2D grid");
    let cpu = cpu_connectivity::compute(&data).expect("CPU connectivity");
    assert_eq!(gpu, cpu, "2D edge dispatch connectivity mismatch");
}

#[test]
fn boundary_vertex_face_slot_counts_around_64_match_cpu() {
    // Face slots are multiples of three, so 63 and 66 straddle the 64
    // workgroup boundary; vertex and face counts hit 63, 64 and 65 directly.
    for (vertices, faces) in [(63u32, 21u32), (64, 22), (65, 63), (65, 64), (65, 65)] {
        let data = fan_mesh(vertices, faces);
        assert_eq!(data.positions().len(), vertices as usize);
        assert_eq!(data.faces().len(), faces as usize);
        assert_connectivity_matches_cpu(&data, &format!("fan v{vertices} f{faces}"));
    }
}

#[test]
fn repeated_connectivity_runs_are_identical() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let data = torus(9, 7);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let first = executor.connectivity(&gpu_mesh).expect("first");
    let second = executor.connectivity(&gpu_mesh).expect("second");
    assert_eq!(first, second);
}
