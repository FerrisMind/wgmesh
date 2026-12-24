mod common;

use std::sync::{Mutex, OnceLock};

use wgmesh::{
    AdapterPreference, Backend, FillHolesOptions, GpuContext, Mesh, MeshData,
    RemoveDegenerateOptions, RemoveSmallComponentsOptions, SimplifyOptions, WgMeshError,
};

fn cpu_context() -> GpuContext {
    match GpuContext::new(Backend::Cpu) {
        Ok(ctx) => ctx,
        Err(err) => panic!("CPU context creation failed: {err}"),
    }
}

/// Serializes lazy creation of the shared GPU contexts for this test binary.
static GPU_INIT_LOCK: Mutex<()> = Mutex::new(());

/// Shared `Backend::Auto` context for the tests in this binary.
///
/// Creating and dropping independent wgpu instances/devices concurrently from
/// parallel test threads can crash the Vulkan driver with a native access
/// violation, so GPU contexts are created once and kept alive for the process.
fn shared_auto_context() -> &'static GpuContext {
    static AUTO_CONTEXT: OnceLock<GpuContext> = OnceLock::new();
    let _guard = GPU_INIT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    AUTO_CONTEXT.get_or_init(
        || match common::create_selected_gpu_context(Backend::Auto) {
            Ok(ctx) => ctx,
            Err(err) => panic!("auto context creation failed: {err}"),
        },
    )
}

/// Cached result of creating the shared explicit-GPU context.
#[derive(Clone)]
enum ExplicitGpuOutcome {
    Ready(GpuContext),
    NoAdapter,
    BackendUnsupported,
    DeviceLost(String),
    Unexpected(String),
}

fn shared_explicit_gpu_context() -> ExplicitGpuOutcome {
    static GPU_CONTEXT: OnceLock<ExplicitGpuOutcome> = OnceLock::new();
    let _guard = GPU_INIT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    GPU_CONTEXT
        .get_or_init(|| {
            match common::create_selected_gpu_context(Backend::Gpu(AdapterPreference::Auto)) {
                Ok(ctx) => ExplicitGpuOutcome::Ready(ctx),
                Err(WgMeshError::NoAdapter(_)) => ExplicitGpuOutcome::NoAdapter,
                Err(WgMeshError::BackendUnsupported(_)) => ExplicitGpuOutcome::BackendUnsupported,
                Err(WgMeshError::DeviceLost(message)) => {
                    ExplicitGpuOutcome::DeviceLost(message.to_string())
                }
                Err(err) => ExplicitGpuOutcome::Unexpected(err.to_string()),
            }
        })
        .clone()
}

fn triangle_mesh(ctx: &GpuContext) -> Mesh {
    let vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0, 1, 2];
    match Mesh::from_cpu(ctx, &vertices, &faces) {
        Ok(mesh) => mesh,
        Err(err) => panic!("triangle mesh creation failed: {err}"),
    }
}

fn quad_mesh(ctx: &GpuContext) -> Mesh {
    let vertices = [
        0.0, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        1.0, 1.0, 0.0, // 2
        0.0, 1.0, 0.0, // 3
    ];
    let faces = [0, 1, 2, 0, 2, 3];
    match Mesh::from_cpu(ctx, &vertices, &faces) {
        Ok(mesh) => mesh,
        Err(err) => panic!("quad mesh creation failed: {err}"),
    }
}

fn fresh_cache(vertices: &[f32], faces: &[u32]) -> Mesh {
    let ctx = cpu_context();
    match Mesh::from_cpu(&ctx, vertices, faces) {
        Ok(mesh) => mesh,
        Err(err) => panic!("mesh creation failed: {err}"),
    }
}

fn populate_caches(mesh: &mut Mesh) {
    if let Err(err) = mesh.geometry() {
        panic!("geometry failed: {err}");
    }
    if let Err(err) = mesh.connectivity() {
        panic!("connectivity failed: {err}");
    }
}

fn assert_op_stats(stats: &wgmesh::OpStats) {
    assert_eq!(stats.backend(), Backend::Cpu);
    assert_eq!(stats.adapter_name(), None);
    assert_eq!(stats.stages(), 1);
    assert_eq!(stats.dispatches(), 0);
}

fn assert_caches(mesh: &Mesh, geometry_cached: bool, connectivity_cached: bool) {
    let debug = format!("{mesh:?}");
    assert!(
        debug.contains(&format!("geometry_cached: {geometry_cached}")),
        "unexpected debug: {debug}"
    );
    assert!(
        debug.contains(&format!("connectivity_cached: {connectivity_cached}")),
        "unexpected debug: {debug}"
    );
}

fn run_checked_op<F>(mesh: &mut Mesh, op: F, expected_vertices: usize, expected_faces: usize)
where
    F: FnOnce(&mut Mesh) -> wgmesh::Result<wgmesh::OpStats>,
{
    populate_caches(mesh);
    assert_caches(mesh, true, true);

    let stats = match op(mesh) {
        Ok(stats) => stats,
        Err(err) => panic!("operation failed: {err}"),
    };
    assert_op_stats(&stats);
    assert_caches(mesh, false, false);
    assert_eq!(mesh.num_vertices(), expected_vertices);
    assert_eq!(mesh.num_faces(), expected_faces);

    populate_caches(mesh);
    assert_caches(mesh, true, true);
}

#[test]
fn mesh_implements_send_sync_and_nonempty_debug() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_debug<T: std::fmt::Debug>() {}
    assert_send_sync::<Mesh>();
    assert_debug::<Mesh>();

    let ctx = cpu_context();
    let vertices = [1.0, 2.0, 3.0, 14.25, 5.0, 6.0, 7.0, 8.0, 9.0];
    let mesh = match Mesh::from_cpu(&ctx, &vertices, &[0, 1, 2]) {
        Ok(mesh) => mesh,
        Err(err) => panic!("mesh creation failed: {err}"),
    };

    let debug = format!("{mesh:?}");
    assert!(!debug.is_empty());
    assert!(debug.contains("Mesh"), "debug: {debug}");
    assert!(debug.contains("backend: Cpu"), "debug: {debug}");
    assert!(debug.contains("vertices: 3"), "debug: {debug}");
    assert!(debug.contains("faces: 1"), "debug: {debug}");
    assert!(
        !debug.contains("14.25"),
        "debug should not dump vertex data: {debug}"
    );
}

#[test]
fn mesh_from_cpu_and_to_cpu_roundtrip() {
    let ctx = cpu_context();
    let vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0, 1, 2, 0, 2, 3];
    let mesh = match Mesh::from_cpu(&ctx, &vertices, &faces) {
        Ok(mesh) => mesh,
        Err(err) => panic!("mesh creation failed: {err}"),
    };

    assert_eq!(mesh.num_vertices(), 4);
    assert_eq!(mesh.num_faces(), 2);
    assert!(!mesh.is_empty());
    assert_eq!(mesh.backend(), Backend::Cpu);
    assert_eq!(mesh.requested_backend(), Backend::Cpu);

    let data = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu failed: {err}"),
    };
    assert_eq!(data.as_flat_vertices(), &vertices);
    assert_eq!(data.as_flat_faces(), &faces);

    let expected = match MeshData::from_flat(&vertices, &faces) {
        Ok(data) => data,
        Err(err) => panic!("from_flat failed: {err}"),
    };
    assert_eq!(data, expected);
}

#[test]
fn mesh_from_mesh_data_takes_ownership() {
    let ctx = cpu_context();
    let data = match MeshData::new(
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        vec![[0, 1, 2]],
    ) {
        Ok(data) => data,
        Err(err) => panic!("mesh data creation failed: {err}"),
    };
    let expected = data.clone();

    let mesh = match Mesh::from_mesh_data(&ctx, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("from_mesh_data failed: {err}"),
    };
    assert_eq!(mesh.num_vertices(), 3);
    assert_eq!(mesh.num_faces(), 1);
    let roundtrip = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu failed: {err}"),
    };
    assert_eq!(roundtrip, expected);
}

#[test]
fn mesh_from_cpu_rejects_invalid_inputs() {
    let ctx = cpu_context();
    let valid_vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

    let nan = [0.0, 0.0, 0.0, f32::NAN, 0.0, 0.0, 0.0, 1.0, 0.0];
    assert!(matches!(
        Mesh::from_cpu(&ctx, &nan, &[0, 1, 2]),
        Err(WgMeshError::InvalidInput(_))
    ));

    assert!(matches!(
        Mesh::from_cpu(&ctx, &valid_vertices, &[0, 1, 3]),
        Err(WgMeshError::IndexOutOfBounds { index: 3, len: 3 })
    ));

    assert!(matches!(
        Mesh::from_cpu(&ctx, &[0.0, 0.0], &[0, 1, 2]),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        Mesh::from_cpu(&ctx, &valid_vertices, &[0, 1]),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        Mesh::from_cpu(&ctx, &[], &[0, 1, 2]),
        Err(WgMeshError::IndexOutOfBounds { .. })
    ));
}

#[test]
fn empty_mesh_is_valid_and_ops_are_noops() {
    let ctx = cpu_context();
    let mut mesh = match Mesh::from_cpu(&ctx, &[], &[]) {
        Ok(mesh) => mesh,
        Err(err) => panic!("empty mesh creation failed: {err}"),
    };

    assert!(mesh.is_empty());
    assert_eq!(mesh.num_vertices(), 0);
    assert_eq!(mesh.num_faces(), 0);

    let geometry = match mesh.geometry() {
        Ok(geometry) => geometry,
        Err(err) => panic!("empty geometry failed: {err}"),
    };
    assert!(geometry.face_areas().is_empty());
    assert!(geometry.face_normals().is_empty());
    assert!(geometry.vertex_normals().is_empty());

    let connectivity = match mesh.connectivity() {
        Ok(connectivity) => connectivity,
        Err(err) => panic!("empty connectivity failed: {err}"),
    };
    assert_eq!(connectivity.num_edges(), 0);
    assert_eq!(connectivity.num_face_components(), 0);

    let stats = match mesh.simplify(SimplifyOptions::default()) {
        Ok(stats) => stats,
        Err(err) => panic!("empty simplify failed: {err}"),
    };
    assert_op_stats(&stats);
    let stats = match mesh.remove_faces(&[]) {
        Ok(stats) => stats,
        Err(err) => panic!("empty remove_faces failed: {err}"),
    };
    assert_op_stats(&stats);
    let stats = match mesh.remove_unreferenced_vertices() {
        Ok(stats) => stats,
        Err(err) => panic!("empty remove_unreferenced_vertices failed: {err}"),
    };
    assert_op_stats(&stats);
    let stats = match mesh.remove_duplicate_faces() {
        Ok(stats) => stats,
        Err(err) => panic!("empty remove_duplicate_faces failed: {err}"),
    };
    assert_op_stats(&stats);
    let stats = match mesh.unify_face_orientations() {
        Ok(stats) => stats,
        Err(err) => panic!("empty unify_face_orientations failed: {err}"),
    };
    assert_op_stats(&stats);

    assert!(mesh.is_empty());
    assert_eq!(mesh.num_vertices(), 0);
    assert_eq!(mesh.num_faces(), 0);
}

#[test]
fn geometry_populates_connectivity_cache() {
    let ctx = cpu_context();
    let mut mesh = triangle_mesh(&ctx);
    assert_caches(&mesh, false, false);

    let mut connectivity_only = triangle_mesh(&ctx);
    let conn = match connectivity_only.connectivity() {
        Ok(conn) => conn.clone(),
        Err(err) => panic!("connectivity failed: {err}"),
    };
    assert_eq!(conn.num_edges(), 3);
    assert_caches(&connectivity_only, false, true);

    let geometry = match mesh.geometry() {
        Ok(geometry) => geometry,
        Err(err) => panic!("geometry failed: {err}"),
    };
    assert_eq!(geometry.face_areas().len(), 1);
    assert!((geometry.face_areas()[0] - 0.5).abs() < 1e-6);
    assert_eq!(geometry.face_normals()[0], [0.0, 0.0, 1.0]);
    assert!(
        geometry
            .vertex_normals()
            .iter()
            .all(|normal| normal[2] > 0.0)
    );
    assert_caches(&mesh, true, true);
    let edges = match mesh.connectivity() {
        Ok(connectivity) => connectivity.num_edges(),
        Err(err) => panic!("connectivity failed: {err}"),
    };
    assert_eq!(edges, 3);
}

#[test]
fn clear_cache_preserves_data_and_recomputes() {
    let ctx = cpu_context();
    let mut mesh = quad_mesh(&ctx);
    let before = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu failed: {err}"),
    };
    populate_caches(&mut mesh);
    assert_caches(&mesh, true, true);
    let areas_before = match mesh.geometry() {
        Ok(geometry) => geometry.face_areas().to_vec(),
        Err(err) => panic!("geometry failed: {err}"),
    };
    let conn_before = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("connectivity failed: {err}"),
    };

    mesh.clear_cache();
    assert_caches(&mesh, false, false);
    let after = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu failed: {err}"),
    };
    assert_eq!(after, before);
    assert_eq!(mesh.num_vertices(), 4);
    assert_eq!(mesh.num_faces(), 2);

    let areas_after = match mesh.geometry() {
        Ok(geometry) => geometry.face_areas().to_vec(),
        Err(err) => panic!("geometry recompute failed: {err}"),
    };
    assert_eq!(areas_after, areas_before);
    assert_caches(&mesh, true, true);
    let conn_after = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("connectivity recompute failed: {err}"),
    };
    assert_eq!(conn_after, conn_before);
}

#[test]
fn mutation_invalidates_geometry_and_connectivity() {
    let ctx = cpu_context();
    let mut mesh = quad_mesh(&ctx);
    populate_caches(&mut mesh);
    assert_caches(&mesh, true, true);
    let before = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu failed: {err}"),
    };
    let areas_before = match mesh.geometry() {
        Ok(geometry) => geometry.face_areas().to_vec(),
        Err(err) => panic!("geometry failed: {err}"),
    };
    let conn_before = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("connectivity failed: {err}"),
    };

    // A failing operation leaves the mesh and both caches untouched.
    assert!(matches!(
        mesh.remove_faces(&[true]),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert_caches(&mesh, true, true);
    assert_eq!(
        match mesh.to_cpu() {
            Ok(data) => data,
            Err(err) => panic!("to_cpu failed: {err}"),
        },
        before
    );
    assert_eq!(
        match mesh.geometry() {
            Ok(geometry) => geometry.face_areas().to_vec(),
            Err(err) => panic!("geometry failed: {err}"),
        },
        areas_before
    );
    assert_eq!(
        match mesh.connectivity() {
            Ok(connectivity) => connectivity.clone(),
            Err(err) => panic!("connectivity failed: {err}"),
        },
        conn_before
    );

    // A successful mutation replaces data and invalidates both caches.
    let stats = match mesh.remove_faces(&[false, true]) {
        Ok(stats) => stats,
        Err(err) => panic!("remove_faces failed: {err}"),
    };
    assert_op_stats(&stats);
    assert_caches(&mesh, false, false);
    assert_eq!(mesh.num_faces(), 1);
    assert_eq!(mesh.num_vertices(), 3);
    let geometry = match mesh.geometry() {
        Ok(geometry) => geometry,
        Err(err) => panic!("geometry recompute failed: {err}"),
    };
    assert_eq!(geometry.face_areas().len(), 1);
    assert!((geometry.face_areas()[0] - 0.5).abs() < 1e-6);
    assert_caches(&mesh, true, true);
}

#[test]
fn simplify_default_is_noop_and_reports_cpu() {
    let ctx = cpu_context();
    let mut mesh = quad_mesh(&ctx);
    populate_caches(&mut mesh);
    let before = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu failed: {err}"),
    };

    let stats = match mesh.simplify(SimplifyOptions::default()) {
        Ok(stats) => stats,
        Err(err) => panic!("simplify failed: {err}"),
    };
    assert_op_stats(&stats);
    assert_caches(&mesh, false, false);
    let after = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu failed: {err}"),
    };
    assert_eq!(after, before);
    assert_eq!(mesh.num_vertices(), 4);
    assert_eq!(mesh.num_faces(), 2);

    // Invalid options fail without touching mesh data or caches.
    populate_caches(&mut mesh);
    assert!(matches!(
        mesh.simplify(SimplifyOptions::default().with_target_faces(0)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert_caches(&mesh, true, true);
    assert_eq!(
        match mesh.to_cpu() {
            Ok(data) => data,
            Err(err) => panic!("to_cpu failed: {err}"),
        },
        before
    );
}

#[test]
fn cleanup_ops_update_mesh_and_clear_caches() {
    // remove_faces: keep first triangle of the quad and compact vertices.
    let mut mesh = fresh_cache(
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
        &[0, 1, 2, 0, 2, 3],
    );
    run_checked_op(&mut mesh, |mesh| mesh.remove_faces(&[false, true]), 3, 1);

    // remove_unreferenced_vertices: drop the unused fourth vertex.
    let mut mesh = fresh_cache(
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 9.0, 9.0, 9.0],
        &[0, 1, 2],
    );
    run_checked_op(&mut mesh, |mesh| mesh.remove_unreferenced_vertices(), 3, 1);

    // remove_duplicate_faces: collapse duplicate faces and compact.
    let mut mesh = fresh_cache(
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        &[0, 1, 2, 0, 1, 2],
    );
    run_checked_op(&mut mesh, |mesh| mesh.remove_duplicate_faces(), 3, 1);

    // remove_degenerate_faces: drop the repeated-index face.
    let mut mesh = fresh_cache(
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        &[0, 1, 2, 0, 0, 1],
    );
    run_checked_op(
        &mut mesh,
        |mesh| mesh.remove_degenerate_faces(RemoveDegenerateOptions::default()),
        3,
        1,
    );

    // fill_holes: append a centroid and fan the open boundary loop.
    let mut mesh = fresh_cache(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[0, 1, 2]);
    run_checked_op(
        &mut mesh,
        |mesh| mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(10.0)),
        4,
        4,
    );

    // repair_non_manifold_edges: split vertices, keep all three faces.
    let manifold_vertices = [
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 4.0, 0.0, 0.0,
    ];
    let manifold_faces = [0, 1, 2, 0, 1, 3, 0, 1, 4];
    let mut mesh = fresh_cache(&manifold_vertices, &manifold_faces);
    run_checked_op(&mut mesh, Mesh::repair_non_manifold_edges, 9, 3);

    // remove_non_manifold_faces: keep the first two faces per edge and compact.
    let mut mesh = fresh_cache(&manifold_vertices, &manifold_faces);
    run_checked_op(&mut mesh, Mesh::remove_non_manifold_faces, 4, 2);

    // remove_small_connected_components: drop the small second triangle.
    let component_vertices = [
        0.0, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        1.0, 1.0, 0.0, // 3
        1.0, 1.1, 0.0, // 4
    ];
    let mut mesh = fresh_cache(&component_vertices, &[0, 1, 2, 2, 3, 4]);
    run_checked_op(
        &mut mesh,
        |mesh| {
            mesh.remove_small_connected_components(
                RemoveSmallComponentsOptions::default().with_min_area(0.25),
            )
        },
        3,
        1,
    );

    // unify_face_orientations: flip the second face to share edge 0-1 oppositely.
    let mut mesh = fresh_cache(
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        &[0, 1, 2, 0, 1, 3],
    );
    run_checked_op(&mut mesh, Mesh::unify_face_orientations, 4, 2);
    let data = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu failed: {err}"),
    };
    let mut forward = 0;
    let mut backward = 0;
    for face in data.faces() {
        for corner in 0..3 {
            let from = face[corner];
            let to = face[(corner + 1) % 3];
            if from == 0 && to == 1 {
                forward += 1;
            }
            if from == 1 && to == 0 {
                backward += 1;
            }
        }
    }
    assert_eq!((forward, backward), (1, 1));
}

#[test]
fn auto_and_gpu_backend_behavior() {
    let vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0, 1, 2];

    // Auto always succeeds: CPU storage on a CPU context, GPU storage when the
    // context selected a GPU adapter and uploaded the mesh.
    let auto_ctx = shared_auto_context();
    assert_eq!(auto_ctx.requested_backend(), Backend::Auto);
    let auto_mesh = match Mesh::from_cpu(auto_ctx, &vertices, &faces) {
        Ok(mesh) => mesh,
        Err(err) => panic!("auto mesh creation failed: {err}"),
    };
    assert_eq!(auto_mesh.backend(), auto_ctx.backend());
    assert_eq!(auto_mesh.requested_backend(), Backend::Auto);

    // Explicit GPU requests construct and execute on a GPU adapter. When no
    // adapter is available, context creation itself fails with NoAdapter or
    // BackendUnsupported.
    match shared_explicit_gpu_context() {
        ExplicitGpuOutcome::Ready(gpu_ctx) => {
            assert!(matches!(gpu_ctx.backend(), Backend::Gpu(_)));
            let mut gpu_mesh = match Mesh::from_cpu(&gpu_ctx, &vertices, &faces) {
                Ok(mesh) => mesh,
                Err(err) => panic!("GPU mesh creation failed: {err}"),
            };
            assert_eq!(gpu_mesh.backend(), gpu_ctx.backend());
            assert_eq!(
                gpu_mesh.requested_backend(),
                Backend::Gpu(AdapterPreference::Auto)
            );
            let stats = match gpu_mesh.remove_unreferenced_vertices() {
                Ok(stats) => stats,
                Err(err) => panic!("GPU operation failed: {err}"),
            };
            assert!(matches!(stats.backend(), Backend::Gpu(_)));
            assert!(stats.adapter_name().is_some());

            let data = match MeshData::from_flat(&vertices, &faces) {
                Ok(data) => data,
                Err(err) => panic!("from_flat failed: {err}"),
            };
            let owned = match Mesh::from_mesh_data(&gpu_ctx, data) {
                Ok(mesh) => mesh,
                Err(err) => panic!("GPU mesh from data failed: {err}"),
            };
            assert_eq!(owned.backend(), gpu_ctx.backend());
        }
        ExplicitGpuOutcome::NoAdapter | ExplicitGpuOutcome::BackendUnsupported => {}
        ExplicitGpuOutcome::DeviceLost(message) | ExplicitGpuOutcome::Unexpected(message) => {
            panic!("unexpected GPU context error: {message}");
        }
    }
}

#[test]
fn op_stats_reports_effective_backend_and_counts() {
    let cpu_ctx = cpu_context();
    let mut mesh = quad_mesh(&cpu_ctx);
    let stats = match mesh.remove_unreferenced_vertices() {
        Ok(stats) => stats,
        Err(err) => panic!("op failed: {err}"),
    };
    assert_op_stats(&stats);
    assert!(stats.elapsed() <= std::time::Duration::from_secs(60));

    // An Auto-requested context reports the backend actually selected: CPU on
    // a CPU context and GPU when a GPU adapter was uploaded and used.
    let auto_ctx = shared_auto_context();
    let mut auto_mesh = quad_mesh(auto_ctx);
    let stats = match auto_mesh.simplify(SimplifyOptions::default()) {
        Ok(stats) => stats,
        Err(err) => panic!("simplify failed: {err}"),
    };
    match auto_ctx.backend() {
        Backend::Cpu => {
            assert_op_stats(&stats);
            assert_eq!(auto_mesh.backend(), Backend::Cpu);
        }
        Backend::Gpu(_) => {
            assert_eq!(auto_mesh.backend(), auto_ctx.backend());
            assert!(matches!(stats.backend(), Backend::Gpu(_)));
            let adapter = match auto_ctx.adapter_info() {
                Ok(info) => info,
                Err(err) => panic!("adapter info failed: {err}"),
            };
            assert_eq!(stats.adapter_name(), Some(adapter.name.as_str()));
        }
        Backend::Auto => panic!("context reported unresolved Auto backend"),
    }
    assert_eq!(auto_mesh.requested_backend(), Backend::Auto);
}
