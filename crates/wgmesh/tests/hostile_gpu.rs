#![forbid(unsafe_code)]

mod parity_common;

use parity_common::{
    TempDir, apply_cleanup, assert_caches, assert_cpu_stats, assert_gpu_stats, assert_mesh_parity,
    assert_simplified_valid, assert_valid_mesh, cpu_context, gpu_context, load_fixture,
    load_fixture_mesh, load_goldens, mesh_from, populate_caches,
};
use wgmesh::io::{MeshFormat, parse_mesh};
use wgmesh::{
    Backend, FillHolesOptions, GpuContext, Mesh, MeshData, OpStats, RemoveDegenerateOptions,
    RemoveSmallComponentsOptions, SimplifyOptions, WgMeshError,
};

type MeshOp = fn(&mut Mesh) -> wgmesh::Result<OpStats>;

fn op_fill_holes_ten(mesh: &mut Mesh) -> wgmesh::Result<OpStats> {
    mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(10.0))
}

fn op_simplify_default(mesh: &mut Mesh) -> wgmesh::Result<OpStats> {
    mesh.simplify(SimplifyOptions::default())
}

fn op_simplify_one(mesh: &mut Mesh) -> wgmesh::Result<OpStats> {
    mesh.simplify(SimplifyOptions::default().with_target_faces(1))
}

fn op_simplify_four(mesh: &mut Mesh) -> wgmesh::Result<OpStats> {
    mesh.simplify(SimplifyOptions::default().with_target_faces(4))
}

fn op_remove_degenerate_default(mesh: &mut Mesh) -> wgmesh::Result<OpStats> {
    mesh.remove_degenerate_faces(RemoveDegenerateOptions::default())
}

fn op_remove_small_default(mesh: &mut Mesh) -> wgmesh::Result<OpStats> {
    mesh.remove_small_connected_components(RemoveSmallComponentsOptions::default())
}

fn all_ops() -> [(&'static str, MeshOp); 10] {
    [
        ("remove_duplicate_faces", Mesh::remove_duplicate_faces),
        ("remove_degenerate_faces", op_remove_degenerate_default),
        ("fill_holes", op_fill_holes_ten),
        ("repair_non_manifold_edges", Mesh::repair_non_manifold_edges),
        ("remove_non_manifold_faces", Mesh::remove_non_manifold_faces),
        ("remove_small_components", op_remove_small_default),
        ("unify_face_orientations", Mesh::unify_face_orientations),
        (
            "remove_unreferenced_vertices",
            Mesh::remove_unreferenced_vertices,
        ),
        ("simplify_target_one", op_simplify_one),
        ("simplify_default", op_simplify_default),
    ]
}

fn compare_hostile_op(
    ctx: &GpuContext,
    label: &str,
    vertices: &[f32],
    faces: &[u32],
    op: MeshOp,
) -> MeshData {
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
    gpu_data
}

fn strip(triangles: usize) -> (Vec<f32>, Vec<u32>) {
    let mut vertices = Vec::with_capacity((triangles + 2) * 3);
    for i in 0..triangles + 2 {
        vertices.push(i as f32);
        vertices.push((i % 2) as f32);
        vertices.push(0.01 * (i % 3) as f32);
    }
    let mut faces = Vec::with_capacity(triangles * 3);
    for i in 0..triangles {
        faces.extend_from_slice(&[i as u32, (i + 1) as u32, (i + 2) as u32]);
    }
    (vertices, faces)
}

#[test]
fn empty_mesh_all_ops_cpu_and_gpu() {
    let cpu_ctx = cpu_context();
    for (label, op) in all_ops() {
        let mut mesh = mesh_from(&cpu_ctx, &[], &[]);
        let stats = match op(&mut mesh) {
            Ok(stats) => stats,
            Err(err) => panic!("empty CPU {label} failed: {err}"),
        };
        assert_cpu_stats(&stats, &format!("empty CPU {label}"));
        assert!(assert_valid_mesh(&mut mesh).is_empty(), "empty CPU {label}");
    }

    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut mesh = mesh_from(&ctx, &[], &[]);
    for (label, op) in all_ops() {
        let stats = match op(&mut mesh) {
            Ok(stats) => stats,
            Err(err) => panic!("empty GPU {label} failed: {err}"),
        };
        assert_gpu_stats(&ctx, &stats, &format!("empty GPU {label}"), false);
        assert!(mesh.is_empty(), "empty GPU {label} changed mesh");
    }
    assert!(assert_valid_mesh(&mut mesh).is_empty());
}

#[test]
fn zero_face_vertices_only_mesh_ops_cpu_and_gpu() {
    let vertices = [
        0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 9.0, 9.0, 9.0, 4.0, 4.0, 4.0,
    ];
    let faces: [u32; 0] = [];
    let cpu_ctx = cpu_context();
    for (label, op) in all_ops() {
        let mut mesh = mesh_from(&cpu_ctx, &vertices, &faces);
        let stats = match op(&mut mesh) {
            Ok(stats) => stats,
            Err(err) => panic!("vertices-only CPU {label} failed: {err}"),
        };
        assert_cpu_stats(&stats, &format!("vertices-only CPU {label}"));
        let data = assert_valid_mesh(&mut mesh);
        assert_eq!(data.num_faces(), 0, "vertices-only CPU {label} added faces");
    }
    let mut cpu_mesh = mesh_from(&cpu_ctx, &vertices, &faces);
    cpu_mesh
        .remove_unreferenced_vertices()
        .unwrap_or_else(|err| panic!("CPU remove_unreferenced failed: {err}"));
    assert!(assert_valid_mesh(&mut cpu_mesh).is_empty());

    let Some(ctx) = gpu_context() else {
        return;
    };
    for (label, op) in all_ops() {
        let mut mesh = mesh_from(&ctx, &vertices, &faces);
        let stats = match op(&mut mesh) {
            Ok(stats) => stats,
            Err(err) => panic!("vertices-only GPU {label} failed: {err}"),
        };
        assert_gpu_stats(&ctx, &stats, &format!("vertices-only GPU {label}"), false);
        let data = assert_valid_mesh(&mut mesh);
        assert_eq!(data.num_faces(), 0, "vertices-only GPU {label} added faces");
    }
    let mut gpu_mesh = mesh_from(&ctx, &vertices, &faces);
    let stats = match gpu_mesh.remove_unreferenced_vertices() {
        Ok(stats) => stats,
        Err(err) => panic!("GPU remove_unreferenced failed: {err}"),
    };
    assert_gpu_stats(&ctx, &stats, "vertices-only GPU remove_unreferenced", true);
    assert!(assert_valid_mesh(&mut gpu_mesh).is_empty());
}

#[test]
fn single_triangle_ops_cpu_and_gpu() {
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0u32, 1, 2];
    let cpu_ctx = cpu_context();

    for (label, op) in all_ops() {
        let mut mesh = mesh_from(&cpu_ctx, &vertices, &faces);
        let stats = match op(&mut mesh) {
            Ok(stats) => stats,
            Err(err) => panic!("single triangle CPU {label} failed: {err}"),
        };
        assert_cpu_stats(&stats, &format!("single triangle CPU {label}"));
        let _ = assert_valid_mesh(&mut mesh);
    }

    let mut filled = mesh_from(&cpu_ctx, &vertices, &faces);
    filled
        .fill_holes(FillHolesOptions::default().with_max_hole_perimeter(10.0))
        .unwrap_or_else(|err| panic!("single triangle fill_holes failed: {err}"));
    let data = assert_valid_mesh(&mut filled);
    assert_eq!(data.num_vertices(), 4);
    assert_eq!(data.num_faces(), 4);

    let Some(ctx) = gpu_context() else {
        return;
    };
    for (label, op) in all_ops() {
        let _ = compare_hostile_op(
            &ctx,
            &format!("single triangle GPU {label}"),
            &vertices,
            &faces,
            op,
        );
    }
}

#[test]
fn duplicate_degenerate_and_xatlas_edge_fixtures_are_safe() {
    let goldens = load_goldens();
    let fixtures = [
        "duplicate_faces.obj",
        "xatlas/degenerate_edge.obj",
        "xatlas/zero_area_face.obj",
        "xatlas/duplicate_edge.obj",
        "xatlas/zero_length_edge.obj",
        "xatlas/double_sided.obj",
    ];
    let cpu_ctx = cpu_context();
    for fixture in fixtures {
        let data = load_fixture(fixture);
        for (label, op) in all_ops() {
            let mut mesh = mesh_from(&cpu_ctx, data.as_flat_vertices(), data.as_flat_faces());
            let stats = match op(&mut mesh) {
                Ok(stats) => stats,
                Err(err) => panic!("{fixture} CPU {label} failed: {err}"),
            };
            assert_cpu_stats(&stats, &format!("{fixture} CPU {label}"));
            let _ = assert_valid_mesh(&mut mesh);
        }
    }

    let Some(ctx) = gpu_context() else {
        return;
    };
    for fixture in fixtures {
        for op in [
            "remove_duplicate_faces",
            "remove_degenerate_faces",
            "unify_face_orientations",
        ] {
            let mut cpu_mesh = load_fixture_mesh(&cpu_ctx, fixture);
            apply_cleanup(&mut cpu_mesh, op, &goldens);
            let cpu_data = assert_valid_mesh(&mut cpu_mesh);
            let mut gpu_mesh = load_fixture_mesh(&ctx, fixture);
            apply_cleanup(&mut gpu_mesh, op, &goldens);
            let gpu_data = assert_valid_mesh(&mut gpu_mesh);
            assert_mesh_parity(&format!("{fixture} GPU {op}"), &gpu_data, &cpu_data);
        }
    }
}

#[test]
fn non_manifold_fan_operations_cpu_and_gpu() {
    let vertices: Vec<f32> = (0..6).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let faces = [0u32, 1, 2, 0, 1, 3, 0, 1, 4, 0, 1, 5];
    let cpu_ctx = cpu_context();

    let mut repaired = mesh_from(&cpu_ctx, &vertices, &faces);
    repaired
        .repair_non_manifold_edges()
        .unwrap_or_else(|err| panic!("fan repair failed: {err}"));
    let repaired_data = assert_valid_mesh(&mut repaired);
    assert_eq!(repaired_data.num_faces(), 4);
    let connectivity = repaired
        .connectivity()
        .cloned()
        .unwrap_or_else(|err| panic!("repaired connectivity failed: {err}"));
    for edge_id in 0..connectivity.num_edges() {
        let incident = connectivity
            .edge2face()
            .row(edge_id)
            .map_or(0, <[u32]>::len);
        assert!(
            incident <= 2,
            "repaired fan edge {edge_id} still has {incident} incident faces"
        );
    }

    let mut removed = mesh_from(&cpu_ctx, &vertices, &faces);
    removed
        .remove_non_manifold_faces()
        .unwrap_or_else(|err| panic!("fan remove_non_manifold_faces failed: {err}"));
    let removed_data = assert_valid_mesh(&mut removed);
    assert_eq!(removed_data.num_faces(), 2);
    assert_eq!(removed_data.as_flat_faces(), &[0, 1, 2, 0, 1, 3]);

    let Some(ctx) = gpu_context() else {
        return;
    };
    let _ = compare_hostile_op(
        &ctx,
        "fan GPU repair",
        &vertices,
        &faces,
        Mesh::repair_non_manifold_edges,
    );
    let _ = compare_hostile_op(
        &ctx,
        "fan GPU remove_non_manifold",
        &vertices,
        &faces,
        Mesh::remove_non_manifold_faces,
    );
}

#[test]
fn non_finite_inputs_rejected_at_io_and_mesh_data() {
    let valid_faces = [0u32, 1, 2];
    let cpu_ctx = cpu_context();
    let gpu = gpu_context();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let vertices = [0.0f32, 0.0, 0.0, bad, 0.0, 0.0, 0.0, 1.0, 0.0];
        assert!(matches!(
            MeshData::from_flat(&vertices, &valid_faces),
            Err(WgMeshError::InvalidInput(_))
        ));
        let positions = vec![[0.0, 0.0, 0.0], [bad, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(matches!(
            MeshData::new(positions, vec![[0, 1, 2]]),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            Mesh::from_cpu(&cpu_ctx, &vertices, &valid_faces),
            Err(WgMeshError::InvalidInput(_))
        ));
        if let Some(ctx) = gpu.as_ref() {
            assert!(matches!(
                Mesh::from_cpu(ctx, &vertices, &valid_faces),
                Err(WgMeshError::InvalidInput(_))
            ));
        }
    }

    let obj_nan = b"v 0 0 0\nv nan 0 0\nv 0 1 0\nf 1 2 3\n";
    assert!(matches!(
        parse_mesh(obj_nan, MeshFormat::Obj),
        Err(WgMeshError::InvalidInput(_))
    ));
    let obj_inf = b"v 0 0 0\nv inf 0 0\nv 0 1 0\nf 1 2 3\n";
    assert!(matches!(
        parse_mesh(obj_inf, MeshFormat::Obj),
        Err(WgMeshError::InvalidInput(_))
    ));
    let ply_nan = b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\nnan 0 0\n0 1 0\n3 0 1 2\n";
    assert!(matches!(
        parse_mesh(ply_nan, MeshFormat::Ply),
        Err(WgMeshError::InvalidInput(_))
    ));
}

#[test]
fn malformed_io_inputs_rejected_without_panic() {
    assert!(
        parse_mesh(b"", MeshFormat::Obj).is_ok_and(|data| data.is_empty()),
        "empty OBJ is the empty mesh"
    );
    for format in [MeshFormat::Ply, MeshFormat::Stl] {
        assert!(
            parse_mesh(b"", format).is_err(),
            "empty {format:?} input must be rejected"
        );
    }
    assert!(parse_mesh(b"f 1 2 3\n", MeshFormat::Obj).is_err());
    assert!(parse_mesh(b"v 0 0 0\nf 1 2 3\n", MeshFormat::Obj).is_err());
    assert!(parse_mesh(b"v 0 0 0\nf 1 2\n", MeshFormat::Obj).is_err());
    assert!(parse_mesh(b"not a ply file\n", MeshFormat::Ply).is_err());
    assert!(parse_mesh(b"ply\nformat ascii 1.0\n", MeshFormat::Ply).is_err());
    assert!(
        parse_mesh(
            b"solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nendloop\nendfacet\nendsolid x\n",
            MeshFormat::Stl
        )
        .is_err()
    );
    assert!(parse_mesh(b"not an stl", MeshFormat::Stl).is_err());

    let temp = TempDir::new("malformed-io");
    let missing = temp.path().join("missing.obj");
    assert!(matches!(
        wgmesh::io::load_mesh(&missing),
        Err(WgMeshError::IoError(_))
    ));
    let unknown = temp.path().join("mesh.xyz");
    assert!(matches!(
        wgmesh::io::load_mesh(&unknown),
        Err(WgMeshError::InvalidInput(_))
    ));
}

#[test]
fn boundary_sizes_63_64_65_cpu_and_gpu() {
    let cpu_ctx = cpu_context();
    let gpu = gpu_context();
    for triangles in [63usize, 64, 65] {
        let (vertices, faces) = strip(triangles);
        let mut cpu_mesh = mesh_from(&cpu_ctx, &vertices, &faces);
        let cpu_geometry = cpu_mesh
            .geometry()
            .cloned()
            .unwrap_or_else(|err| panic!("strip {triangles} CPU geometry failed: {err}"));
        assert_eq!(cpu_geometry.face_areas().len(), triangles);
        let cpu_connectivity = cpu_mesh
            .connectivity()
            .cloned()
            .unwrap_or_else(|err| panic!("strip {triangles} CPU connectivity failed: {err}"));
        assert_eq!(cpu_connectivity.num_edges(), 2 * triangles + 1);

        let stats = match cpu_mesh.remove_duplicate_faces() {
            Ok(stats) => stats,
            Err(err) => panic!("strip {triangles} CPU duplicate failed: {err}"),
        };
        assert_cpu_stats(&stats, "strip duplicate");
        let cpu_after = assert_valid_mesh(&mut cpu_mesh);
        assert_eq!(cpu_after.num_faces(), triangles);

        let mut simplified = mesh_from(&cpu_ctx, &vertices, &faces);
        simplified
            .simplify(SimplifyOptions::default().with_target_faces(16))
            .unwrap_or_else(|err| panic!("strip {triangles} CPU simplify failed: {err}"));
        let simplified_data = assert_valid_mesh(&mut simplified);
        assert_simplified_valid(&simplified_data, 16, &format!("strip {triangles} simplify"));

        let Some(ctx) = gpu.as_ref() else {
            continue;
        };
        let _ = compare_hostile_op(
            ctx,
            &format!("strip {triangles} GPU duplicate"),
            &vertices,
            &faces,
            Mesh::remove_duplicate_faces,
        );
        let mut gpu_mesh = mesh_from(ctx, &vertices, &faces);
        let gpu_stats = match gpu_mesh.simplify(SimplifyOptions::default().with_target_faces(16)) {
            Ok(stats) => stats,
            Err(err) => panic!("strip {triangles} GPU simplify failed: {err}"),
        };
        assert_gpu_stats(
            ctx,
            &gpu_stats,
            &format!("strip {triangles} GPU simplify"),
            true,
        );
        let gpu_data = assert_valid_mesh(&mut gpu_mesh);
        assert_simplified_valid(&gpu_data, 16, &format!("strip {triangles} GPU simplify"));
    }
}

#[test]
fn index_limits_and_malformed_shape_inputs() {
    let valid_vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    assert!(matches!(
        MeshData::from_flat(&[0.0, 0.0], &[0, 1, 2]),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        MeshData::from_flat(&valid_vertices, &[0, 1]),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        MeshData::from_flat(&valid_vertices, &[0, 1, 3]),
        Err(WgMeshError::IndexOutOfBounds { index: 3, len: 3 })
    ));
    assert!(matches!(
        MeshData::from_flat(&valid_vertices, &[0, 1, u32::MAX]),
        Err(WgMeshError::IndexOutOfBounds {
            index: 4_294_967_295,
            len: 3
        })
    ));
    assert!(matches!(
        MeshData::from_flat(&[], &[0, 1, 2]),
        Err(WgMeshError::IndexOutOfBounds { .. })
    ));
    assert!(matches!(
        MeshData::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 5]]
        ),
        Err(WgMeshError::IndexOutOfBounds { index: 5, len: 3 })
    ));

    let repeated = MeshData::from_flat(&valid_vertices, &[0, 0, 1]);
    assert!(
        repeated.is_ok(),
        "repeated-index faces are valid MeshData, got {repeated:?}"
    );

    let cpu_ctx = cpu_context();
    assert!(matches!(
        Mesh::from_cpu(&cpu_ctx, &valid_vertices, &[0, 1, 3]),
        Err(WgMeshError::IndexOutOfBounds { index: 3, len: 3 })
    ));
    let gpu = gpu_context();
    if let Some(ctx) = gpu.as_ref() {
        assert!(matches!(
            Mesh::from_cpu(ctx, &valid_vertices, &[0, 1, 3]),
            Err(WgMeshError::IndexOutOfBounds { index: 3, len: 3 })
        ));
        assert!(matches!(
            Mesh::from_cpu(ctx, &valid_vertices, &[0, 1, u32::MAX]),
            Err(WgMeshError::IndexOutOfBounds {
                index: 4_294_967_295,
                len: 3
            })
        ));
    }
}

fn assert_invalid_options(mesh: &mut Mesh) {
    assert!(matches!(
        mesh.remove_faces(&[false]),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.simplify(SimplifyOptions::default().with_target_faces(0)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.simplify(SimplifyOptions::default().with_thresh(f32::NAN)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(-1.0)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(f32::NAN)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.remove_degenerate_faces(RemoveDegenerateOptions::default().with_abs_thresh(-1.0)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.remove_degenerate_faces(RemoveDegenerateOptions::default().with_rel_thresh(f32::NAN)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.remove_small_connected_components(
            RemoveSmallComponentsOptions::default().with_min_area(-1.0)
        ),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.remove_small_connected_components(
            RemoveSmallComponentsOptions::default().with_min_area(f32::NAN)
        ),
        Err(WgMeshError::InvalidInput(_))
    ));
}

#[test]
fn invalid_options_leave_cpu_and_gpu_meshes_unchanged() {
    let vertices = [
        0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0,
    ];
    let faces = [0u32, 1, 2, 0, 2, 3];

    let cpu_ctx = cpu_context();
    let mut cpu_mesh = mesh_from(&cpu_ctx, &vertices, &faces);
    populate_caches(&mut cpu_mesh);
    assert_caches(&cpu_mesh, true, true);
    let cpu_before = cpu_mesh
        .to_cpu()
        .unwrap_or_else(|err| panic!("CPU to_cpu failed: {err}"));
    assert_invalid_options(&mut cpu_mesh);
    assert_caches(&cpu_mesh, true, true);
    assert_eq!(
        cpu_mesh
            .to_cpu()
            .unwrap_or_else(|err| panic!("CPU to_cpu after errors failed: {err}")),
        cpu_before
    );
    assert_eq!(cpu_mesh.backend(), Backend::Cpu);

    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut gpu_mesh = mesh_from(&ctx, &vertices, &faces);
    populate_caches(&mut gpu_mesh);
    assert_caches(&gpu_mesh, true, true);
    let gpu_before = gpu_mesh
        .to_cpu()
        .unwrap_or_else(|err| panic!("GPU to_cpu failed: {err}"));
    assert_invalid_options(&mut gpu_mesh);
    assert_caches(&gpu_mesh, true, true);
    assert_eq!(
        gpu_mesh
            .to_cpu()
            .unwrap_or_else(|err| panic!("GPU to_cpu after errors failed: {err}")),
        gpu_before
    );
    assert!(matches!(gpu_mesh.backend(), Backend::Gpu(_)));
    let stats = match gpu_mesh.remove_duplicate_faces() {
        Ok(stats) => stats,
        Err(err) => panic!("GPU op after rejected options failed: {err}"),
    };
    assert_gpu_stats(&ctx, &stats, "GPU after rejected options", true);
}

#[test]
fn mixed_hostile_pipeline_cpu_and_gpu_valid_after_every_step() {
    let vertices = [
        0.0f32, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        0.0, 0.0, 1.0, // 3
        2.0, 0.0, 0.0, // 4
        0.0, 2.0, 0.0, // 5
        0.0, 0.0, 2.0, // 6
        9.0, 9.0, 9.0, // 7 unreferenced
    ];
    let faces = [
        0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3, // tetra
        0, 2, 1, // duplicate of face 0
        1, 0, 2, // rotated duplicate
        0, 0, 1, // repeated index
        0, 1, 4, 0, 1, 5, 0, 1, 6, // non-manifold fan
        3, 4, 5, // separate component
    ];
    let steps: [(&str, MeshOp); 8] = [
        ("remove_duplicate_faces", Mesh::remove_duplicate_faces),
        ("remove_degenerate_faces", op_remove_degenerate_default),
        ("repair_non_manifold_edges", Mesh::repair_non_manifold_edges),
        ("fill_holes", op_fill_holes_ten),
        ("remove_small_components", op_remove_small_default),
        ("unify_face_orientations", Mesh::unify_face_orientations),
        ("simplify_target_four", op_simplify_four),
        (
            "remove_unreferenced_vertices",
            Mesh::remove_unreferenced_vertices,
        ),
    ];

    let cpu_ctx = cpu_context();
    let gpu = gpu_context();
    let mut cpu_mesh = mesh_from(&cpu_ctx, &vertices, &faces);
    let mut gpu_mesh = gpu.as_ref().map(|ctx| mesh_from(ctx, &vertices, &faces));
    let _ = assert_valid_mesh(&mut cpu_mesh);

    for (label, op) in steps {
        let cpu_stats = match op(&mut cpu_mesh) {
            Ok(stats) => stats,
            Err(err) => panic!("hostile CPU {label} failed: {err}"),
        };
        assert_cpu_stats(&cpu_stats, &format!("hostile CPU {label}"));
        let cpu_data = assert_valid_mesh(&mut cpu_mesh);
        if let (Some(ctx), Some(gpu_mesh)) = (gpu.as_ref(), gpu_mesh.as_mut()) {
            let gpu_stats = match op(gpu_mesh) {
                Ok(stats) => stats,
                Err(err) => panic!("hostile GPU {label} failed: {err}"),
            };
            assert_gpu_stats(ctx, &gpu_stats, &format!("hostile GPU {label}"), true);
            let gpu_data = assert_valid_mesh(gpu_mesh);
            assert_mesh_parity(&format!("hostile {label}"), &gpu_data, &cpu_data);
        }
    }

    let mask: Vec<bool> = (0..cpu_mesh.num_faces())
        .map(|face| face % 2 == 0)
        .collect();
    let cpu_stats = match cpu_mesh.remove_faces(&mask) {
        Ok(stats) => stats,
        Err(err) => panic!("hostile CPU remove_faces failed: {err}"),
    };
    assert_cpu_stats(&cpu_stats, "hostile CPU remove_faces");
    let cpu_data = assert_valid_mesh(&mut cpu_mesh);
    if let (Some(ctx), Some(gpu_mesh)) = (gpu.as_ref(), gpu_mesh.as_mut()) {
        let gpu_stats = match gpu_mesh.remove_faces(&mask) {
            Ok(stats) => stats,
            Err(err) => panic!("hostile GPU remove_faces failed: {err}"),
        };
        assert_gpu_stats(ctx, &gpu_stats, "hostile GPU remove_faces", true);
        let gpu_data = assert_valid_mesh(gpu_mesh);
        assert_mesh_parity("hostile remove_faces", &gpu_data, &cpu_data);
    }
}
