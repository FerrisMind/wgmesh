mod common;

use std::time::Duration;

use common::{
    assert_caches, assert_valid_mesh, cpu_ctx, cube, grid, mesh_from, populate_caches, square,
    tetra, torus,
};
use wgmesh::{
    AdapterPreference, Backend, FillHolesOptions, Geometry, GpuContext, Mesh, MeshData, OpStats,
    RemoveDegenerateOptions, RemoveSmallComponentsOptions, SimplifyOptions, WgMeshError,
};

type MeshOp = fn(&mut Mesh) -> wgmesh::Result<OpStats>;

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

fn assert_gpu_stats(ctx: &GpuContext, stats: &OpStats, label: &str, expect_work: bool) {
    assert!(
        matches!(stats.backend(), Backend::Gpu(_)),
        "{label}: expected GPU backend, got {:?}",
        stats.backend()
    );
    let expected_adapter = adapter_name(ctx);
    assert!(!expected_adapter.is_empty(), "{label}: adapter name empty");
    assert_eq!(
        stats.adapter_name(),
        Some(expected_adapter.as_str()),
        "{label}: adapter"
    );
    if expect_work {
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
    assert!(
        stats.elapsed() <= Duration::from_secs(60),
        "{label}: elapsed {:?}",
        stats.elapsed()
    );
}

fn assert_positions_close(actual: &[[f32; 3]], expected: &[[f32; 3]], label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: vertex count mismatch"
    );
    for (vertex, (got, want)) in actual.iter().zip(expected).enumerate() {
        for axis in 0..3 {
            let tolerance = 1e-4 + want[axis].abs() * 1e-4;
            assert!(
                (got[axis] - want[axis]).abs() <= tolerance,
                "{label}: vertex {vertex} axis {axis} got {} expected {} (tolerance {tolerance})",
                got[axis],
                want[axis]
            );
        }
    }
}

fn assert_mesh_parity(label: &str, gpu: &MeshData, cpu: &MeshData) {
    assert_eq!(gpu.num_faces(), cpu.num_faces(), "{label}: face count");
    assert_eq!(gpu.faces(), cpu.faces(), "{label}: faces");
    assert_positions_close(gpu.positions(), cpu.positions(), label);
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
        let tolerance = 1e-4 + want.abs() * 1e-4;
        assert!(
            (got - want).abs() <= tolerance,
            "{label}: face area {index} got {got} expected {want}"
        );
    }
    for (index, (got, want)) in actual
        .face_normals()
        .iter()
        .zip(expected.face_normals())
        .enumerate()
    {
        for axis in 0..3 {
            let tolerance = 1e-4 + want[axis].abs() * 1e-4;
            assert!(
                (got[axis] - want[axis]).abs() <= tolerance,
                "{label}: face normal {index} axis {axis} got {} expected {}",
                got[axis],
                want[axis]
            );
        }
    }
    for (vertex, (got, want)) in actual
        .vertex_normals()
        .iter()
        .zip(expected.vertex_normals())
        .enumerate()
    {
        for axis in 0..3 {
            let tolerance = 1e-4 + want[axis].abs() * 1e-4;
            assert!(
                (got[axis] - want[axis]).abs() <= tolerance,
                "{label}: vertex normal {vertex} axis {axis} got {} expected {}",
                got[axis],
                want[axis]
            );
        }
    }
}

fn compare_gpu_cpu_op<F>(ctx: &GpuContext, label: &str, vertices: &[f32], faces: &[u32], op: F)
where
    F: Fn(&mut Mesh) -> wgmesh::Result<OpStats>,
{
    let cpu_context = cpu_ctx();
    let mut cpu_mesh = mesh_from(&cpu_context, vertices, faces);
    let cpu_stats = match op(&mut cpu_mesh) {
        Ok(stats) => stats,
        Err(err) => panic!("{label}: CPU operation failed: {err}"),
    };
    assert_cpu_stats(&cpu_stats, label);
    let cpu_data = match cpu_mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("{label}: CPU to_cpu failed: {err}"),
    };

    let mut gpu_mesh = mesh_from(ctx, vertices, faces);
    assert!(
        matches!(gpu_mesh.backend(), Backend::Gpu(_)),
        "{label}: expected GPU storage"
    );
    populate_caches(&mut gpu_mesh);
    assert_caches(&gpu_mesh, true, true);

    let gpu_stats = match op(&mut gpu_mesh) {
        Ok(stats) => stats,
        Err(err) => panic!("{label}: GPU operation failed: {err}"),
    };
    assert_gpu_stats(ctx, &gpu_stats, label, true);
    assert_caches(&gpu_mesh, false, false);

    let gpu_data = assert_valid_mesh(&mut gpu_mesh);
    assert_caches(&gpu_mesh, true, true);
    assert_eq!(gpu_mesh.num_vertices(), gpu_data.num_vertices());
    assert_eq!(gpu_mesh.num_faces(), gpu_data.num_faces());
    assert_eq!(gpu_mesh.is_empty(), gpu_data.is_empty());
    assert_mesh_parity(label, &gpu_data, &cpu_data);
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
fn gpu_mesh_upload_roundtrip_preserves_data() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = tetra();
    let mesh = mesh_from(&ctx, &vertices, &faces);

    assert_eq!(mesh.backend(), ctx.backend());
    assert!(matches!(mesh.backend(), Backend::Gpu(_)));
    assert_eq!(mesh.requested_backend(), ctx.requested_backend());
    assert_eq!(mesh.num_vertices(), 4);
    assert_eq!(mesh.num_faces(), 4);
    assert!(!mesh.is_empty());
    assert_caches(&mesh, false, false);

    let data = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu failed: {err}"),
    };
    let expected = match MeshData::from_flat(&vertices, &faces) {
        Ok(data) => data,
        Err(err) => panic!("from_flat failed: {err}"),
    };
    assert_eq!(data, expected);

    // A second readback is deterministic and leaves the mesh valid.
    let again = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("second to_cpu failed: {err}"),
    };
    assert_eq!(again, expected);
}

#[test]
fn gpu_empty_mesh_roundtrip_and_empty_ops() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut mesh = mesh_from(&ctx, &[], &[]);
    assert!(matches!(mesh.backend(), Backend::Gpu(_)));
    assert!(mesh.is_empty());
    assert_eq!(mesh.num_vertices(), 0);
    assert_eq!(mesh.num_faces(), 0);
    let data = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("empty to_cpu failed: {err}"),
    };
    assert_eq!(data, MeshData::default());

    let geometry = match mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("empty geometry failed: {err}"),
    };
    assert!(geometry.face_areas().is_empty());
    assert!(geometry.face_normals().is_empty());
    assert!(geometry.vertex_normals().is_empty());
    let connectivity = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("empty connectivity failed: {err}"),
    };
    assert_eq!(connectivity.num_edges(), 0);
    assert_caches(&mesh, true, true);

    let ops: [(&str, MeshOp); 5] = [
        ("remove_faces", |mesh| mesh.remove_faces(&[])),
        ("remove_unreferenced", Mesh::remove_unreferenced_vertices),
        ("simplify", |mesh| mesh.simplify(SimplifyOptions::default())),
        ("fill_holes", |mesh| {
            mesh.fill_holes(FillHolesOptions::default())
        }),
        ("unify", Mesh::unify_face_orientations),
    ];
    for (label, op) in ops {
        let stats = match op(&mut mesh) {
            Ok(stats) => stats,
            Err(err) => panic!("{label}: empty GPU op failed: {err}"),
        };
        assert_gpu_stats(&ctx, &stats, label, false);
        assert_eq!(stats.stages(), 0, "{label}: empty stages");
        assert_eq!(stats.dispatches(), 0, "{label}: empty dispatches");
        assert_caches(&mesh, false, false);
        assert!(mesh.is_empty(), "{label}: empty mesh changed");
    }
}

#[test]
fn gpu_geometry_populates_connectivity_cache_and_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu_context = cpu_ctx();
    let (vertices, faces) = torus();
    let mut cpu_mesh = mesh_from(&cpu_context, &vertices, &faces);
    let cpu_geometry = match cpu_mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("CPU geometry failed: {err}"),
    };
    let cpu_connectivity = match cpu_mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("CPU connectivity failed: {err}"),
    };

    let mut gpu_mesh = mesh_from(&ctx, &vertices, &faces);
    assert_caches(&gpu_mesh, false, false);
    let gpu_geometry = match gpu_mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("GPU geometry failed: {err}"),
    };
    assert_caches(&gpu_mesh, true, true);
    assert_geometry_parity(&gpu_geometry, &cpu_geometry, "torus geometry");
    let gpu_connectivity = match gpu_mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("GPU connectivity failed: {err}"),
    };
    assert_eq!(gpu_connectivity, cpu_connectivity, "torus connectivity");
}

#[test]
fn gpu_connectivity_matches_cpu_without_geometry_cache() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu_context = cpu_ctx();
    let (vertices, faces) = grid(4);
    let mut cpu_mesh = mesh_from(&cpu_context, &vertices, &faces);
    let cpu_connectivity = match cpu_mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("CPU connectivity failed: {err}"),
    };

    let mut gpu_mesh = mesh_from(&ctx, &vertices, &faces);
    let gpu_connectivity = match gpu_mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("GPU connectivity failed: {err}"),
    };
    assert_eq!(gpu_connectivity, cpu_connectivity, "grid connectivity");
    assert_caches(&gpu_mesh, false, true);
}

#[test]
fn gpu_clear_cache_preserves_data_and_recomputes() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = torus();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    let before = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu failed: {err}"),
    };
    populate_caches(&mut mesh);
    assert_caches(&mesh, true, true);
    let geometry_before = match mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("geometry failed: {err}"),
    };
    let connectivity_before = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("connectivity failed: {err}"),
    };

    mesh.clear_cache();
    assert_caches(&mesh, false, false);
    let after = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu after clear failed: {err}"),
    };
    assert_eq!(after, before);
    assert!(matches!(mesh.backend(), Backend::Gpu(_)));

    let geometry_after = match mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("geometry recompute failed: {err}"),
    };
    assert_eq!(geometry_after, geometry_before);
    let connectivity_after = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("connectivity recompute failed: {err}"),
    };
    assert_eq!(connectivity_after, connectivity_before);
    assert_caches(&mesh, true, true);
}

#[test]
fn gpu_remove_faces_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = square();
    compare_gpu_cpu_op(&ctx, "remove_faces", &vertices, &faces, |mesh| {
        mesh.remove_faces(&[false, true])
    });
}

#[test]
fn gpu_remove_unreferenced_vertices_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = square();
    let mut with_extra = vertices;
    with_extra.extend_from_slice(&[9.0, 9.0, 9.0]);
    compare_gpu_cpu_op(
        &ctx,
        "remove_unreferenced_vertices",
        &with_extra,
        &faces,
        Mesh::remove_unreferenced_vertices,
    );
}

#[test]
fn gpu_remove_duplicate_faces_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = square();
    let mut duplicates = faces;
    duplicates.extend_from_slice(&[0, 2, 1]);
    compare_gpu_cpu_op(
        &ctx,
        "remove_duplicate_faces",
        &vertices,
        &duplicates,
        Mesh::remove_duplicate_faces,
    );
}

#[test]
fn gpu_remove_degenerate_faces_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = square();
    let mut degenerate = faces;
    degenerate.extend_from_slice(&[0, 0, 1]);
    compare_gpu_cpu_op(
        &ctx,
        "remove_degenerate_faces",
        &vertices,
        &degenerate,
        |mesh| mesh.remove_degenerate_faces(RemoveDegenerateOptions::default()),
    );
}

#[test]
fn gpu_fill_holes_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = square();
    compare_gpu_cpu_op(&ctx, "fill_holes", &vertices, &faces, |mesh| {
        mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(10.0))
    });
}

#[test]
fn gpu_repair_non_manifold_edges_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let vertices: Vec<f32> = (0..5).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let faces = [0u32, 1, 2, 0, 1, 3, 0, 1, 4];
    compare_gpu_cpu_op(
        &ctx,
        "repair_non_manifold_edges",
        &vertices,
        &faces,
        Mesh::repair_non_manifold_edges,
    );
}

#[test]
fn gpu_remove_non_manifold_faces_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let vertices: Vec<f32> = (0..5).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let faces = [0u32, 1, 2, 0, 1, 3, 0, 1, 4];
    compare_gpu_cpu_op(
        &ctx,
        "remove_non_manifold_faces",
        &vertices,
        &faces,
        Mesh::remove_non_manifold_faces,
    );
}

#[test]
fn gpu_remove_small_connected_components_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let vertices = [
        0.0f32, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        1.0, 1.0, 0.0, // 3
        1.0, 1.1, 0.0, // 4
    ];
    let faces = [0u32, 1, 2, 2, 3, 4];
    compare_gpu_cpu_op(
        &ctx,
        "remove_small_connected_components",
        &vertices,
        &faces,
        |mesh| {
            mesh.remove_small_connected_components(
                RemoveSmallComponentsOptions::default().with_min_area(0.25),
            )
        },
    );
}

#[test]
fn gpu_unify_face_orientations_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let vertices = [
        0.0f32, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        0.0, 0.0, 1.0, // 3
    ];
    let faces = [0u32, 1, 2, 0, 1, 3];
    compare_gpu_cpu_op(
        &ctx,
        "unify_face_orientations",
        &vertices,
        &faces,
        Mesh::unify_face_orientations,
    );
}

#[test]
fn gpu_simplify_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    compare_gpu_cpu_op(&ctx, "simplify", &vertices, &faces, |mesh| {
        mesh.simplify(SimplifyOptions::default().with_target_faces(6))
    });
}

#[test]
fn gpu_op_stats_report_backend_adapter_and_counts() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    let stats = match mesh.remove_duplicate_faces() {
        Ok(stats) => stats,
        Err(err) => panic!("remove_duplicate_faces failed: {err}"),
    };
    assert_gpu_stats(&ctx, &stats, "remove_duplicate_faces", true);
    assert!(stats.stages() > 0);
    assert!(stats.dispatches() >= stats.stages());

    let mut simplify_mesh = mesh_from(&ctx, &vertices, &faces);
    let simplify_stats =
        match simplify_mesh.simplify(SimplifyOptions::default().with_target_faces(6)) {
            Ok(stats) => stats,
            Err(err) => panic!("simplify failed: {err}"),
        };
    assert_gpu_stats(&ctx, &simplify_stats, "simplify", true);
}

#[test]
fn gpu_repeated_operations_are_deterministic() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let options = SimplifyOptions::default().with_target_faces(6);
    let mut first = mesh_from(&ctx, &vertices, &faces);
    let first_stats = match first.simplify(options) {
        Ok(stats) => stats,
        Err(err) => panic!("first simplify failed: {err}"),
    };
    let first_data = match first.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("first to_cpu failed: {err}"),
    };
    let mut second = mesh_from(&ctx, &vertices, &faces);
    let second_stats = match second.simplify(options) {
        Ok(stats) => stats,
        Err(err) => panic!("second simplify failed: {err}"),
    };
    let second_data = match second.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("second to_cpu failed: {err}"),
    };
    assert_eq!(first_data, second_data);
    assert_eq!(first_stats.stages(), second_stats.stages());
    assert_eq!(first_stats.dispatches(), second_stats.dispatches());
}

#[test]
fn auto_context_with_gpu_resolves_gpu_and_executes() {
    let Some(_probe) = gpu_context() else {
        return;
    };
    let auto_ctx = match GpuContext::new(Backend::Auto) {
        Ok(ctx) => ctx,
        Err(err) => panic!("auto context creation failed: {err}"),
    };
    assert_eq!(auto_ctx.requested_backend(), Backend::Auto);
    assert!(
        matches!(auto_ctx.backend(), Backend::Gpu(_)),
        "expected GPU Auto context, got {:?}",
        auto_ctx.backend()
    );
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&auto_ctx, &vertices, &faces);
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    assert_eq!(mesh.backend(), auto_ctx.backend());
    assert!(matches!(mesh.backend(), Backend::Gpu(_)));
    populate_caches(&mut mesh);
    let stats = match mesh.remove_duplicate_faces() {
        Ok(stats) => stats,
        Err(err) => panic!("auto GPU operation failed: {err}"),
    };
    assert_gpu_stats(&auto_ctx, &stats, "auto", true);
    assert_caches(&mesh, false, false);
    let data = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("auto to_cpu failed: {err}"),
    };
    assert!(data.validate().is_ok());
}

#[test]
fn cpu_context_stays_cpu() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    assert_eq!(mesh.backend(), Backend::Cpu);
    assert_eq!(mesh.requested_backend(), Backend::Cpu);
    let stats = match mesh.remove_unreferenced_vertices() {
        Ok(stats) => stats,
        Err(err) => panic!("CPU operation failed: {err}"),
    };
    assert_cpu_stats(&stats, "cpu");
}

#[test]
fn auto_context_without_gpu_falls_back_to_cpu() {
    let ctx = match GpuContext::with_backends(Backend::Auto, wgpu::Backends::empty()) {
        Ok(ctx) => ctx,
        Err(err) => panic!("empty-backend auto context failed: {err}"),
    };
    assert_eq!(ctx.requested_backend(), Backend::Auto);
    assert_eq!(ctx.backend(), Backend::Cpu);
    let (vertices, faces) = square();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    assert_eq!(mesh.backend(), Backend::Cpu);
    let stats = match mesh.remove_unreferenced_vertices() {
        Ok(stats) => stats,
        Err(err) => panic!("auto CPU operation failed: {err}"),
    };
    assert_cpu_stats(&stats, "auto cpu");
    let data = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("auto CPU to_cpu failed: {err}"),
    };
    assert_eq!(data.num_faces(), 2);
}

#[test]
fn explicit_gpu_without_adapter_returns_no_adapter() {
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

#[test]
fn explicit_gpu_context_uploads_and_runs() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = square();
    let data = match MeshData::from_flat(&vertices, &faces) {
        Ok(data) => data,
        Err(err) => panic!("from_flat failed: {err}"),
    };
    let mut mesh = match Mesh::from_mesh_data(&ctx, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("explicit GPU mesh from data failed: {err}"),
    };
    assert_eq!(
        mesh.requested_backend(),
        Backend::Gpu(AdapterPreference::Auto)
    );
    assert_eq!(mesh.backend(), ctx.backend());
    let stats = match mesh.remove_duplicate_faces() {
        Ok(stats) => stats,
        Err(err) => panic!("explicit GPU operation failed: {err}"),
    };
    assert_gpu_stats(&ctx, &stats, "explicit gpu", true);
}

#[test]
fn auto_upload_limit_falls_back_while_explicit_gpu_errors() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let auto_ctx = match GpuContext::new(Backend::Auto) {
        Ok(ctx) => ctx,
        Err(err) => panic!("auto context creation failed: {err}"),
    };
    assert!(matches!(auto_ctx.backend(), Backend::Gpu(_)));
    let limits = match ctx.limits() {
        Ok(limits) => limits,
        Err(err) => panic!("limits failed: {err}"),
    };
    let byte_limit = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size) as usize;
    let vertex_count = byte_limit / 16 + 1;

    let auto_data = match MeshData::new(vec![[0.0, 0.0, 0.0]; vertex_count], Vec::new()) {
        Ok(data) => data,
        Err(err) => panic!("oversize auto mesh data failed: {err}"),
    };
    let auto_mesh = match Mesh::from_mesh_data(&auto_ctx, auto_data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("auto upload fallback failed: {err}"),
    };
    assert_eq!(auto_mesh.requested_backend(), Backend::Auto);
    assert_eq!(auto_mesh.backend(), Backend::Cpu);
    assert_eq!(auto_mesh.num_vertices(), vertex_count);
    assert_eq!(auto_mesh.num_faces(), 0);
    assert!(!auto_mesh.is_empty());
    drop(auto_mesh);

    let gpu_data = match MeshData::new(vec![[0.0, 0.0, 0.0]; vertex_count], Vec::new()) {
        Ok(data) => data,
        Err(err) => panic!("oversize explicit mesh data failed: {err}"),
    };
    match Mesh::from_mesh_data(&ctx, gpu_data) {
        Err(WgMeshError::LimitExceeded(_)) => {}
        other => panic!("expected explicit GPU LimitExceeded, got {other:?}"),
    }
}

#[test]
fn gpu_error_atomicity_preserves_data_and_caches() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    populate_caches(&mut mesh);
    assert_caches(&mesh, true, true);
    let before = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu failed: {err}"),
    };
    let geometry_before = match mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("geometry failed: {err}"),
    };
    let connectivity_before = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("connectivity failed: {err}"),
    };

    assert!(matches!(
        mesh.remove_faces(&[false]),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.simplify(SimplifyOptions::default().with_target_faces(0)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(-1.0)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.remove_degenerate_faces(RemoveDegenerateOptions::default().with_abs_thresh(f32::NAN)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.remove_small_connected_components(
            RemoveSmallComponentsOptions::default().with_min_area(-1.0)
        ),
        Err(WgMeshError::InvalidInput(_))
    ));

    assert_caches(&mesh, true, true);
    assert!(matches!(mesh.backend(), Backend::Gpu(_)));
    assert_eq!(
        match mesh.to_cpu() {
            Ok(data) => data,
            Err(err) => panic!("to_cpu after errors failed: {err}"),
        },
        before
    );
    assert_eq!(
        match mesh.geometry() {
            Ok(geometry) => geometry,
            Err(err) => panic!("geometry after errors failed: {err}"),
        },
        &geometry_before
    );
    assert_eq!(
        match mesh.connectivity() {
            Ok(connectivity) => connectivity,
            Err(err) => panic!("connectivity after errors failed: {err}"),
        },
        &connectivity_before
    );

    let stats = match mesh.remove_duplicate_faces() {
        Ok(stats) => stats,
        Err(err) => panic!("successful GPU op failed: {err}"),
    };
    assert_gpu_stats(&ctx, &stats, "after errors", true);
    assert_caches(&mesh, false, false);
}

#[test]
fn gpu_hostile_mesh_sequence_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu_context = cpu_ctx();
    let (vertices, faces) = square();
    let mut hostile_vertices = vertices;
    hostile_vertices.extend_from_slice(&[9.0, 9.0, 9.0]);
    let mut hostile_faces = faces;
    hostile_faces.extend_from_slice(&[0, 0, 1, 0, 2, 1, 0, 1, 2]);

    let mut cpu_mesh = mesh_from(&cpu_context, &hostile_vertices, &hostile_faces);
    let mut gpu_mesh = mesh_from(&ctx, &hostile_vertices, &hostile_faces);
    populate_caches(&mut gpu_mesh);
    assert_caches(&gpu_mesh, true, true);

    let steps: [(&str, MeshOp); 5] = [
        ("degenerate", |mesh| {
            mesh.remove_degenerate_faces(RemoveDegenerateOptions::default())
        }),
        ("duplicate", Mesh::remove_duplicate_faces),
        ("unreferenced", Mesh::remove_unreferenced_vertices),
        ("fill_holes", |mesh| {
            mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(10.0))
        }),
        ("unify", Mesh::unify_face_orientations),
    ];
    for (label, op) in steps {
        let cpu_stats = match op(&mut cpu_mesh) {
            Ok(stats) => stats,
            Err(err) => panic!("{label}: CPU failed: {err}"),
        };
        assert_cpu_stats(&cpu_stats, label);
        let gpu_stats = match op(&mut gpu_mesh) {
            Ok(stats) => stats,
            Err(err) => panic!("{label}: GPU failed: {err}"),
        };
        assert_gpu_stats(&ctx, &gpu_stats, label, true);
        assert_caches(&gpu_mesh, false, false);
        let gpu_data = assert_valid_mesh(&mut gpu_mesh);
        assert_caches(&gpu_mesh, true, true);
        let cpu_data = match cpu_mesh.to_cpu() {
            Ok(data) => data,
            Err(err) => panic!("{label}: CPU to_cpu failed: {err}"),
        };
        assert_mesh_parity(label, &gpu_data, &cpu_data);
    }
}

#[test]
fn gpu_vertices_only_mesh_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu_context = cpu_ctx();
    let vertices = [
        0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 9.0, 9.0, 9.0, 4.0, 4.0, 4.0,
    ];
    let faces: [u32; 0] = [];
    let mut cpu_mesh = mesh_from(&cpu_context, &vertices, &faces);
    let cpu_geometry = match cpu_mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("CPU vertices-only geometry failed: {err}"),
    };
    let cpu_connectivity = match cpu_mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("CPU vertices-only connectivity failed: {err}"),
    };

    let mut gpu_mesh = mesh_from(&ctx, &vertices, &faces);
    let gpu_geometry = match gpu_mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("GPU vertices-only geometry failed: {err}"),
    };
    assert_geometry_parity(&gpu_geometry, &cpu_geometry, "vertices-only geometry");
    let gpu_connectivity = match gpu_mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("GPU vertices-only connectivity failed: {err}"),
    };
    assert_eq!(gpu_connectivity, cpu_connectivity);

    let cpu_stats = match cpu_mesh.remove_unreferenced_vertices() {
        Ok(stats) => stats,
        Err(err) => panic!("CPU vertices-only op failed: {err}"),
    };
    assert_cpu_stats(&cpu_stats, "vertices-only");
    let gpu_stats = match gpu_mesh.remove_unreferenced_vertices() {
        Ok(stats) => stats,
        Err(err) => panic!("GPU vertices-only op failed: {err}"),
    };
    assert_gpu_stats(&ctx, &gpu_stats, "vertices-only", true);
    let gpu_data = assert_valid_mesh(&mut gpu_mesh);
    let cpu_data = match cpu_mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("CPU vertices-only to_cpu failed: {err}"),
    };
    assert_mesh_parity("vertices-only", &gpu_data, &cpu_data);
    assert!(gpu_mesh.is_empty());
}

#[test]
fn gpu_boundary_sizes_match_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu_context = cpu_ctx();
    for triangles in [63usize, 64, 65] {
        let (vertices, faces) = strip(triangles);
        let mut cpu_mesh = mesh_from(&cpu_context, &vertices, &faces);
        let cpu_geometry = match cpu_mesh.geometry() {
            Ok(geometry) => geometry.clone(),
            Err(err) => panic!("CPU strip {triangles} geometry failed: {err}"),
        };
        let cpu_connectivity = match cpu_mesh.connectivity() {
            Ok(connectivity) => connectivity.clone(),
            Err(err) => panic!("CPU strip {triangles} connectivity failed: {err}"),
        };

        let mut gpu_mesh = mesh_from(&ctx, &vertices, &faces);
        assert_eq!(gpu_mesh.num_vertices(), triangles + 2);
        assert_eq!(gpu_mesh.num_faces(), triangles);
        let gpu_data = match gpu_mesh.to_cpu() {
            Ok(data) => data,
            Err(err) => panic!("GPU strip {triangles} to_cpu failed: {err}"),
        };
        assert_eq!(gpu_data.num_faces(), triangles);
        let gpu_geometry = match gpu_mesh.geometry() {
            Ok(geometry) => geometry.clone(),
            Err(err) => panic!("GPU strip {triangles} geometry failed: {err}"),
        };
        assert_geometry_parity(&gpu_geometry, &cpu_geometry, "strip geometry");
        let gpu_connectivity = match gpu_mesh.connectivity() {
            Ok(connectivity) => connectivity.clone(),
            Err(err) => panic!("GPU strip {triangles} connectivity failed: {err}"),
        };
        assert_eq!(gpu_connectivity, cpu_connectivity, "strip connectivity");

        let cpu_stats = match cpu_mesh.remove_duplicate_faces() {
            Ok(stats) => stats,
            Err(err) => panic!("CPU strip {triangles} op failed: {err}"),
        };
        assert_cpu_stats(&cpu_stats, "strip");
        let gpu_stats = match gpu_mesh.remove_duplicate_faces() {
            Ok(stats) => stats,
            Err(err) => panic!("GPU strip {triangles} op failed: {err}"),
        };
        assert_gpu_stats(&ctx, &gpu_stats, "strip", true);
        let gpu_after = assert_valid_mesh(&mut gpu_mesh);
        let cpu_after = match cpu_mesh.to_cpu() {
            Ok(data) => data,
            Err(err) => panic!("CPU strip {triangles} to_cpu failed: {err}"),
        };
        assert_mesh_parity("strip", &gpu_after, &cpu_after);
    }
}

#[test]
fn gpu_debug_reports_backend_counts_and_flags_without_data() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let vertices = [1.0, 2.0, 3.0, 14.25, 5.0, 6.0, 7.0, 8.0, 9.0];
    let mut mesh = mesh_from(&ctx, &vertices, &[0, 1, 2]);
    let debug = format!("{mesh:?}");
    assert!(debug.contains("Mesh"), "debug: {debug}");
    assert!(debug.contains("backend: Gpu("), "debug: {debug}");
    assert!(debug.contains("vertices: 3"), "debug: {debug}");
    assert!(debug.contains("faces: 1"), "debug: {debug}");
    assert!(debug.contains("geometry_cached: false"), "debug: {debug}");
    assert!(
        debug.contains("connectivity_cached: false"),
        "debug: {debug}"
    );
    assert!(
        !debug.contains("14.25"),
        "debug should not dump vertex data: {debug}"
    );

    populate_caches(&mut mesh);
    let debug = format!("{mesh:?}");
    assert!(debug.contains("geometry_cached: true"), "debug: {debug}");
    assert!(
        debug.contains("connectivity_cached: true"),
        "debug: {debug}"
    );
}
