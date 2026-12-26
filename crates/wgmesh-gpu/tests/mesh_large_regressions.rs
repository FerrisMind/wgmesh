mod common;

use common::gpu_context;
use wgmesh_core::MeshData;
use wgmesh_core::connectivity as cpu_connectivity;
use wgmesh_core::geometry as cpu_geometry;
use wgmesh_gpu::mesh::GpuExecutor;

fn grid(rows: u32, cols: u32) -> MeshData {
    let mut positions = Vec::new();
    for y in 0..=rows {
        for x in 0..=cols {
            let fx = x as f32 / cols as f32;
            let fy = y as f32 / rows as f32;
            let fz = (fx * 6.283_185_5).sin() * (fy * 6.283_185_5).cos() * 0.05;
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
            faces.push([a, c, b]);
            faces.push([a, d, c]);
        }
    }
    MeshData::new(positions, faces).expect("grid mesh")
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    let tolerance = 1e-4_f32 + expected.abs() * 1e-4;
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn assert_large_mesh_matches_cpu(rows: u32, cols: u32, label: &str) {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let data = grid(rows, cols);

    let gpu_mesh = executor.upload(&data).expect("upload");
    let gpu_connectivity = executor
        .connectivity(&gpu_mesh)
        .unwrap_or_else(|err| panic!("{label}: GPU connectivity failed: {err}"));
    let cpu_connectivity = cpu_connectivity::compute(&data).expect("CPU connectivity");
    assert!(
        gpu_connectivity == cpu_connectivity,
        "{label}: connectivity mismatch"
    );

    let gpu_geometry = executor
        .geometry(&gpu_mesh)
        .unwrap_or_else(|err| panic!("{label}: GPU geometry failed: {err}"));
    let cpu_geometry = cpu_geometry::compute(&data).expect("CPU geometry");
    assert_eq!(
        gpu_geometry.face_areas().len(),
        cpu_geometry.face_areas().len(),
        "{label}: face area count"
    );
    assert_eq!(
        gpu_geometry.face_normals().len(),
        cpu_geometry.face_normals().len(),
        "{label}: face normal count"
    );
    assert_eq!(
        gpu_geometry.vertex_normals().len(),
        cpu_geometry.vertex_normals().len(),
        "{label}: vertex normal count"
    );
    for (index, (&actual, &expected)) in gpu_geometry
        .face_areas()
        .iter()
        .zip(cpu_geometry.face_areas())
        .enumerate()
    {
        assert!(
            actual.is_finite(),
            "{label}: face area {index} must be finite"
        );
        assert_close(actual, expected, &format!("{label}: face area {index}"));
    }
    for (index, (actual, expected)) in gpu_geometry
        .face_normals()
        .iter()
        .zip(cpu_geometry.face_normals())
        .enumerate()
    {
        for axis in 0..3 {
            assert_close(
                actual[axis],
                expected[axis],
                &format!("{label}: face normal {index}.{axis}"),
            );
        }
    }
    for (index, (actual, expected)) in gpu_geometry
        .vertex_normals()
        .iter()
        .zip(cpu_geometry.vertex_normals())
        .enumerate()
    {
        for axis in 0..3 {
            assert_close(
                actual[axis],
                expected[axis],
                &format!("{label}: vertex normal {index}.{axis}"),
            );
        }
    }
}

#[test]
fn vertex_ids_above_one_byte_match_cpu() {
    // 441 vertices: edge keys exceed one byte, exposing radix parameter reuse.
    assert_large_mesh_matches_cpu(20, 20, "grid 20x20");
}

#[test]
fn large_grid_crossing_65k_and_200k_slots_matches_cpu() {
    // 130,000 faces / 390,000 directed slots crosses 65,536, 131,072 and
    // 208,352 slot boundaries and needs thousands of radix workgroups.
    assert_large_mesh_matches_cpu(260, 250, "grid 260x250");
}

#[test]
fn million_face_grid_matches_cpu() {
    let start = std::time::Instant::now();
    assert_large_mesh_matches_cpu(500, 1000, "grid 500x1000");
    eprintln!("1M-face regression duration: {:?}", start.elapsed());
}
