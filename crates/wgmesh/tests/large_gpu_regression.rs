//! Regression tests for large-mesh GPU connectivity and geometry pipelines.

use std::path::{Path, PathBuf};

use wgmesh::{
    AdapterPreference, Backend, Geometry, GpuContext, Mesh, MeshData, RemoveDegenerateOptions,
    WgMeshError,
};

fn gpu_context() -> Option<GpuContext> {
    match GpuContext::new(Backend::Gpu(AdapterPreference::Auto)) {
        Ok(ctx) => Some(ctx),
        Err(err) if std::env::var_os("WGMESH_REQUIRE_GPU").is_some() => {
            panic!("GPU required but context creation failed: {err}");
        }
        Err(
            err @ (WgMeshError::NoAdapter(_)
            | WgMeshError::BackendUnsupported(_)
            | WgMeshError::DeviceLost(_)),
        ) => {
            eprintln!("skipping GPU test: no adapter ({err})");
            None
        }
        Err(err) => panic!("unexpected GPU context error: {err}"),
    }
}

fn bunny_path() -> Option<PathBuf> {
    let path = if let Some(path) = std::env::var_os("WGMESH_BUNNY_PATH") {
        PathBuf::from(path)
    } else {
        let cache = std::env::var_os("WGMESH_TEST_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
                manifest_dir
                    .parent()
                    .and_then(Path::parent)
                    .expect("workspace root")
                    .join("target")
                    .join("test-cache")
            });
        cache.join("bunny").join("bun_zipper.ply")
    };
    if path.is_file() {
        return Some(path);
    }
    if std::env::var_os("WGMESH_REQUIRE_BUNNY").is_some() {
        panic!("bunny required but file is absent: {}", path.display());
    }
    eprintln!("skipping bunny test: fixture is absent");
    None
}

/// Grid with `rows * cols * 2` faces and `(rows + 1) * (cols + 1)` vertices.
fn grid(rows: u32, cols: u32) -> MeshData {
    let mut positions = Vec::new();
    for y in 0..=rows {
        for x in 0..=cols {
            let fx = x as f32 / cols.max(1) as f32;
            let fy = y as f32 / rows.max(1) as f32;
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

fn assert_close(actual: f32, expected: f32, label: &str) {
    let tolerance = 1e-4_f32 + expected.abs() * 1e-4;
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn assert_geometry_parity(actual: &Geometry, expected: &Geometry, label: &str) {
    assert_eq!(
        actual.face_areas().len(),
        expected.face_areas().len(),
        "{label}: face area count"
    );
    assert_eq!(
        actual.face_normals().len(),
        expected.face_normals().len(),
        "{label}: face normal count"
    );
    assert_eq!(
        actual.vertex_normals().len(),
        expected.vertex_normals().len(),
        "{label}: vertex normal count"
    );
    for (index, (&got, &want)) in actual
        .face_areas()
        .iter()
        .zip(expected.face_areas())
        .enumerate()
    {
        assert!(got.is_finite(), "{label}: face area {index} must be finite");
        assert_close(got, want, &format!("{label}: face area {index}"));
    }
    for (index, (got, want)) in actual
        .face_normals()
        .iter()
        .zip(expected.face_normals())
        .enumerate()
    {
        for axis in 0..3 {
            assert_close(
                got[axis],
                want[axis],
                &format!("{label}: face normal {index}.{axis}"),
            );
        }
    }
    for (index, (got, want)) in actual
        .vertex_normals()
        .iter()
        .zip(expected.vertex_normals())
        .enumerate()
    {
        for axis in 0..3 {
            assert_close(
                got[axis],
                want[axis],
                &format!("{label}: vertex normal {index}.{axis}"),
            );
        }
    }
}

fn assert_mesh_parity(gpu: &mut Mesh, cpu: &mut Mesh, label: &str) {
    let gpu_connectivity = gpu
        .connectivity()
        .unwrap_or_else(|err| panic!("{label}: GPU connectivity failed: {err}"))
        .clone();
    let cpu_connectivity = cpu
        .connectivity()
        .unwrap_or_else(|err| panic!("{label}: CPU connectivity failed: {err}"))
        .clone();
    assert_eq!(gpu_connectivity, cpu_connectivity, "{label}: connectivity");
    let gpu_geometry = gpu
        .geometry()
        .unwrap_or_else(|err| panic!("{label}: GPU geometry failed: {err}"))
        .clone();
    let cpu_geometry = cpu
        .geometry()
        .unwrap_or_else(|err| panic!("{label}: CPU geometry failed: {err}"))
        .clone();
    assert_geometry_parity(&gpu_geometry, &cpu_geometry, label);
}

#[test]
fn synthetic_large_mesh_connectivity_and_geometry_match_cpu() {
    let Some(gpu_ctx) = gpu_context() else {
        return;
    };
    let cpu_ctx = GpuContext::new(Backend::Cpu).expect("CPU context");
    for (rows, cols, label) in [(20_u32, 20_u32, "grid 20x20"), (260, 250, "grid 260x250")] {
        let data = grid(rows, cols);
        let expected_faces = data.num_faces();
        let mut gpu = Mesh::from_mesh_data(&gpu_ctx, data.clone()).expect("GPU mesh");
        let mut cpu = Mesh::from_mesh_data(&cpu_ctx, data).expect("CPU mesh");
        gpu.remove_duplicate_faces()
            .unwrap_or_else(|err| panic!("{label}: GPU duplicate cleanup failed: {err}"));
        cpu.remove_duplicate_faces()
            .unwrap_or_else(|err| panic!("{label}: CPU duplicate cleanup failed: {err}"));
        assert_eq!(gpu.num_faces(), expected_faces, "{label}: face count");
        assert_mesh_parity(&mut gpu, &mut cpu, label);
    }
}

#[test]
fn bunny_connectivity_and_geometry_direct_and_after_cleanup() {
    let Some(gpu_ctx) = gpu_context() else {
        return;
    };
    let Some(path) = bunny_path() else {
        return;
    };
    let cpu_ctx = GpuContext::new(Backend::Cpu).expect("CPU context");
    let data = wgmesh::io::load_mesh(&path).expect("bunny load");
    assert_eq!(data.num_vertices(), 35_947, "bunny vertex count");
    assert_eq!(data.num_faces(), 69_451, "bunny face count");

    enum Case {
        Direct,
        Duplicate,
        Degenerate,
        NonManifold,
    }

    let cases = [
        ("bunny direct", Case::Direct),
        ("bunny remove_duplicate_faces", Case::Duplicate),
        ("bunny remove_degenerate_faces", Case::Degenerate),
        ("bunny remove_non_manifold_faces", Case::NonManifold),
    ];
    for (label, case) in cases {
        let mut gpu = Mesh::from_mesh_data(&gpu_ctx, data.clone()).expect("GPU bunny");
        let mut cpu = Mesh::from_mesh_data(&cpu_ctx, data.clone()).expect("CPU bunny");
        match case {
            Case::Direct => {}
            Case::Duplicate => {
                gpu.remove_duplicate_faces()
                    .unwrap_or_else(|err| panic!("{label}: GPU op failed: {err}"));
                cpu.remove_duplicate_faces()
                    .unwrap_or_else(|err| panic!("{label}: CPU op failed: {err}"));
            }
            Case::Degenerate => {
                gpu.remove_degenerate_faces(RemoveDegenerateOptions::default())
                    .unwrap_or_else(|err| panic!("{label}: GPU op failed: {err}"));
                cpu.remove_degenerate_faces(RemoveDegenerateOptions::default())
                    .unwrap_or_else(|err| panic!("{label}: CPU op failed: {err}"));
            }
            Case::NonManifold => {
                gpu.remove_non_manifold_faces()
                    .unwrap_or_else(|err| panic!("{label}: GPU op failed: {err}"));
                cpu.remove_non_manifold_faces()
                    .unwrap_or_else(|err| panic!("{label}: CPU op failed: {err}"));
            }
        }
        assert_mesh_parity(&mut gpu, &mut cpu, label);
    }
}
