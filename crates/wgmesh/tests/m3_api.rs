mod common;

use std::time::Duration;

use common::{assert_caches, cpu_ctx, cube, gpu_context, mesh_from, populate_caches};
use wgmesh::{
    AdapterPreference, Backend, DistanceOptions, DistanceResult, GpuContext, Mesh, MeshData,
    OpStats, RayTraceResult, RemeshGrid, RemeshOptions, SignedDistanceMode, SignedDistanceOptions,
    WgMeshError,
};

type RayPair<'a> = (&'a [[f32; 3]], &'a [[f32; 3]]);
type RayTraceFn = for<'a, 'b, 'c> fn(
    &'a mut Mesh,
    &'b [[f32; 3]],
    &'c [[f32; 3]],
) -> wgmesh::Result<RayTraceResult>;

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
    let adapter = match ctx.adapter_info() {
        Ok(info) => info.name.clone(),
        Err(err) => panic!("{label}: adapter info failed: {err}"),
    };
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
}

fn invalid_remesh_options() -> Vec<RemeshOptions> {
    let base = RemeshOptions::default().with_resolution(4);
    vec![
        base.with_resolution(1),
        base.with_resolution(4097),
        base.with_resolution(33),
        base.with_band(-1.0),
        base.with_band(f32::NAN),
        base.with_band(f32::INFINITY),
        base.with_project_back(-0.5),
        base.with_project_back(f32::NAN),
        base.with_project_back(f32::INFINITY),
        base.with_grid([0.0; 3], 0.0),
        base.with_grid([f32::NAN, 0.0, 0.0], 1.0),
        base.with_grid([0.0; 3], f32::NAN),
        base.with_grid([f32::MAX, 0.0, 0.0], f32::MAX),
    ]
}

#[test]
fn m3_core_types_are_reexported_with_expected_builders() {
    let defaults = RemeshOptions::default();
    assert_eq!(defaults.resolution(), 128);
    assert_eq!(defaults.band(), 1.0);
    assert_eq!(defaults.project_back(), 0.0);
    assert_eq!(defaults.grid(), None);
    defaults.validate().expect("defaults valid");

    let grid = RemeshGrid::new([1.0, 2.0, 3.0], 4.0);
    assert_eq!(grid.center(), [1.0, 2.0, 3.0]);
    assert_eq!(grid.scale(), 4.0);
    grid.validate().expect("grid valid");
    assert!(matches!(
        RemeshGrid::new([0.0; 3], 0.0).validate(),
        Err(WgMeshError::InvalidInput(_))
    ));

    let options = RemeshOptions::default()
        .with_resolution(16)
        .with_band(0.5)
        .with_project_back(0.9)
        .with_grid(grid.center(), grid.scale());
    assert_eq!(options.resolution(), 16);
    assert_eq!(options.band(), 0.5);
    assert_eq!(options.project_back(), 0.9);
    assert_eq!(options.grid(), Some(grid));
    options.validate().expect("configured options valid");

    let unsigned = DistanceOptions::default();
    assert!(!unsigned.return_uvw());
    assert!(unsigned.with_uvw(true).return_uvw());

    let signed = SignedDistanceOptions::default();
    assert_eq!(signed.mode(), SignedDistanceMode::Watertight);
    assert!(!signed.return_uvw());
    let signed = signed.with_mode(SignedDistanceMode::RayStab).with_uvw(true);
    assert_eq!(signed.mode(), SignedDistanceMode::RayStab);
    assert!(signed.return_uvw());

    let stats = OpStats::new(Backend::Cpu, None, 1, 0, Duration::from_millis(3));
    let ray = RayTraceResult::new(
        vec![[1.0, 0.0, 0.0]],
        vec![Some(0)],
        vec![1.0],
        stats.clone(),
    )
    .expect("ray result");
    assert_eq!(ray.len(), 1);
    assert!(!ray.is_empty());
    assert_eq!(ray.positions(), &[[1.0, 0.0, 0.0]]);
    assert_eq!(ray.face_ids(), &[Some(0)]);
    assert_eq!(ray.depths(), &[1.0]);
    assert_eq!(ray.stats().backend(), Backend::Cpu);
    assert!(matches!(
        RayTraceResult::new(vec![[0.0; 3]], vec![], vec![1.0], stats.clone()),
        Err(WgMeshError::InvalidInput(_))
    ));

    let distance = DistanceResult::new(
        vec![0.5],
        vec![1],
        Some(vec![[0.25, 0.25, 0.5]]),
        stats.clone(),
    )
    .expect("distance result");
    assert_eq!(distance.len(), 1);
    assert!(!distance.is_empty());
    assert_eq!(distance.distances(), &[0.5]);
    assert_eq!(distance.face_ids(), &[1]);
    assert_eq!(distance.uvw(), Some([[0.25, 0.25, 0.5]].as_slice()));
    assert_eq!(distance.stats().stages(), 1);
    assert!(matches!(
        DistanceResult::new(vec![0.5], vec![], None, stats.clone()),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        DistanceResult::new(vec![0.5], vec![0], Some(vec![]), stats),
        Err(WgMeshError::InvalidInput(_))
    ));
}

#[test]
fn m3_mesh_method_signatures_match_required_api() {
    let _remesh: for<'a> fn(&'a mut Mesh, RemeshOptions) -> wgmesh::Result<OpStats> = Mesh::remesh;
    let _ray: RayTraceFn = Mesh::ray_trace;
    let _unsigned: for<'a, 'b> fn(
        &'a mut Mesh,
        &'b [[f32; 3]],
        DistanceOptions,
    ) -> wgmesh::Result<DistanceResult> = Mesh::unsigned_distance;
    let _signed: for<'a, 'b> fn(
        &'a mut Mesh,
        &'b [[f32; 3]],
        SignedDistanceOptions,
    ) -> wgmesh::Result<DistanceResult> = Mesh::signed_distance;
}

#[test]
fn mesh_remains_send_sync_and_debug_with_m3_methods() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_debug<T: std::fmt::Debug>() {}
    assert_send_sync::<Mesh>();
    assert_debug::<Mesh>();

    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let mesh = mesh_from(&ctx, &vertices, &faces);
    let debug = format!("{mesh:?}");
    assert!(debug.contains("Mesh"), "debug: {debug}");
    assert!(debug.contains("backend: Cpu"), "debug: {debug}");
    assert!(debug.contains("vertices: 8"), "debug: {debug}");
    assert!(debug.contains("faces: 12"), "debug: {debug}");
    assert!(debug.contains("geometry_cached: false"), "debug: {debug}");
    assert!(
        debug.contains("connectivity_cached: false"),
        "debug: {debug}"
    );
}

#[test]
fn cpu_context_m3_methods_stay_on_cpu() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    assert_eq!(mesh.requested_backend(), Backend::Cpu);
    assert_eq!(mesh.backend(), Backend::Cpu);

    let ray = mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("cpu ray trace");
    assert_eq!(ray.face_ids(), &[Some(3)]);
    assert_cpu_stats(ray.stats(), "cpu ray trace");

    let unsigned = mesh
        .unsigned_distance(&[[0.25, 0.6, 0.5]], DistanceOptions::default())
        .expect("cpu unsigned distance");
    assert_cpu_stats(unsigned.stats(), "cpu unsigned distance");

    let signed = mesh
        .signed_distance(&[[0.25, 0.6, 0.5]], SignedDistanceOptions::default())
        .expect("cpu signed distance");
    assert_cpu_stats(signed.stats(), "cpu signed distance");

    let options = RemeshOptions::default().with_resolution(4).with_band(1.0);
    let stats = mesh.remesh(options).expect("cpu remesh");
    assert_cpu_stats(&stats, "cpu remesh");
    assert_eq!(mesh.backend(), Backend::Cpu);
    assert_eq!(mesh.requested_backend(), Backend::Cpu);
    let after = mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("cpu ray after remesh");
    assert_cpu_stats(after.stats(), "cpu ray after remesh");
}

#[test]
fn auto_context_without_gpu_uses_cpu_for_m3_methods() {
    let ctx = match GpuContext::with_backends(Backend::Auto, wgpu::Backends::empty()) {
        Ok(ctx) => ctx,
        Err(err) => panic!("empty-backend auto context failed: {err}"),
    };
    assert_eq!(ctx.requested_backend(), Backend::Auto);
    assert_eq!(ctx.backend(), Backend::Cpu);

    let (vertices, faces) = cube();
    let mut mesh = match Mesh::from_cpu(&ctx, &vertices, &faces) {
        Ok(mesh) => mesh,
        Err(err) => panic!("auto-cpu mesh failed: {err}"),
    };
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    assert_eq!(mesh.backend(), Backend::Cpu);

    let ray = mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("auto-cpu ray trace");
    assert_cpu_stats(ray.stats(), "auto-cpu ray trace");
    assert_eq!(mesh.backend(), Backend::Cpu);

    let stats = mesh
        .remesh(RemeshOptions::default().with_resolution(4).with_band(1.0))
        .expect("auto-cpu remesh");
    assert_cpu_stats(&stats, "auto-cpu remesh");
    assert_eq!(mesh.backend(), Backend::Cpu);
    assert_eq!(mesh.requested_backend(), Backend::Auto);
}

#[test]
fn explicit_gpu_on_cpu_context_returns_no_adapter() {
    for preference in [
        AdapterPreference::Auto,
        AdapterPreference::HighPerformance,
        AdapterPreference::LowPower,
    ] {
        let result = GpuContext::with_backends(Backend::Gpu(preference), wgpu::Backends::empty());
        match result {
            Err(WgMeshError::NoAdapter(_)) => {}
            other => panic!("expected NoAdapter for {preference:?}, got {other:?}"),
        }
    }
}

#[test]
fn cpu_invalid_remesh_options_and_empty_mesh_preserve_state() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    populate_caches(&mut mesh);
    assert_caches(&mesh, true, true);
    let before = mesh.to_cpu().expect("to_cpu");
    let geometry_before = mesh.geometry().expect("geometry").clone();

    for options in invalid_remesh_options() {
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
        assert_eq!(mesh.geometry().expect("geometry"), &geometry_before);
    }

    let mut empty = match Mesh::from_mesh_data(&ctx, MeshData::default()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("empty mesh failed: {err}"),
    };
    for options in [
        RemeshOptions::default().with_resolution(4),
        RemeshOptions::default().with_resolution(4).with_band(0.0),
    ] {
        let result = empty.remesh(options);
        assert!(
            matches!(result, Err(WgMeshError::InvalidInput(_))),
            "expected InvalidInput for empty mesh, got {result:?}"
        );
        assert!(empty.is_empty());
        assert_eq!(empty.backend(), Backend::Cpu);
    }
}

#[test]
fn gpu_invalid_remesh_options_preserve_state_and_caches() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    assert!(
        matches!(mesh.backend(), Backend::Gpu(_)),
        "expected GPU storage"
    );
    populate_caches(&mut mesh);
    assert_caches(&mesh, true, true);
    let before = mesh.to_cpu().expect("to_cpu");

    for options in invalid_remesh_options() {
        let result = mesh.remesh(options);
        assert!(
            matches!(result, Err(WgMeshError::InvalidInput(_))),
            "expected InvalidInput, got {result:?}"
        );
        assert_eq!(mesh.backend(), ctx.backend());
        assert_caches(&mesh, true, true);
        assert_eq!(mesh.to_cpu().expect("to_cpu"), before);
    }

    let ray = mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("gpu ray after rejected remeshes");
    assert_gpu_stats(&ctx, ray.stats(), "gpu ray after rejected remeshes");
}

#[test]
fn extreme_ray_validation_leaves_mesh_and_caches_unchanged() {
    let rays: [RayPair; 5] = [
        (&[[f32::MAX, 0.0, 0.0]], &[[1.0, 0.0, 0.0]]),
        (&[[0.0, f32::MAX, 0.0]], &[[0.0, -1.0, 0.0]]),
        (&[[1e38, 0.0, 0.0]], &[[1e38, 0.0, 0.0]]),
        (&[[0.0, 0.0, 0.0]], &[[f32::INFINITY, 0.0, 0.0]]),
        (&[[0.0, 0.0, 0.0]], &[[0.0, f32::NAN, 0.0]]),
    ];

    let cpu = cpu_ctx();
    let (vertices, faces) = cube();
    let mut cpu_mesh = mesh_from(&cpu, &vertices, &faces);
    populate_caches(&mut cpu_mesh);
    let cpu_before = cpu_mesh.to_cpu().expect("to_cpu");
    for (origins, directions) in rays {
        let result = cpu_mesh.ray_trace(origins, directions);
        assert!(
            matches!(result, Err(WgMeshError::InvalidInput(_))),
            "cpu extreme ray expected InvalidInput, got {result:?}"
        );
        assert_caches(&cpu_mesh, true, true);
        assert_eq!(cpu_mesh.num_vertices(), cpu_before.num_vertices());
        assert_eq!(cpu_mesh.num_faces(), cpu_before.num_faces());
    }
    assert_eq!(cpu_mesh.to_cpu().expect("to_cpu"), cpu_before);

    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut gpu_mesh = mesh_from(&ctx, &vertices, &faces);
    assert!(
        matches!(gpu_mesh.backend(), Backend::Gpu(_)),
        "expected GPU storage"
    );
    populate_caches(&mut gpu_mesh);
    let gpu_before = gpu_mesh.to_cpu().expect("to_cpu");
    for (origins, directions) in rays {
        let result = gpu_mesh.ray_trace(origins, directions);
        assert!(
            matches!(result, Err(WgMeshError::InvalidInput(_))),
            "gpu extreme ray expected InvalidInput, got {result:?}"
        );
        assert_eq!(gpu_mesh.backend(), ctx.backend());
        assert_caches(&gpu_mesh, true, true);
        assert_eq!(gpu_mesh.num_vertices(), gpu_before.num_vertices());
        assert_eq!(gpu_mesh.num_faces(), gpu_before.num_faces());
    }
    assert_eq!(gpu_mesh.to_cpu().expect("to_cpu"), gpu_before);

    // No GPU BVH may have been built by the rejected queries: the first valid
    // query includes the lazy build stages and dispatches.
    let ray = gpu_mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("valid gpu ray");
    assert_eq!(ray.face_ids(), &[Some(3)]);
    assert_gpu_stats(&ctx, ray.stats(), "first gpu ray after rejected rays");
    assert!(
        ray.stats().stages() > 1 && ray.stats().dispatches() > 1,
        "expected merged lazy build stats, got {} stages / {} dispatches",
        ray.stats().stages(),
        ray.stats().dispatches()
    );
}

#[test]
fn cpu_empty_queries_return_empty_results_with_cpu_stats() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);

    let ray = mesh.ray_trace(&[], &[]).expect("empty ray query");
    assert!(ray.is_empty());
    assert_eq!(ray.len(), 0);
    assert_cpu_stats(ray.stats(), "empty ray query");

    let unsigned = mesh
        .unsigned_distance(&[], DistanceOptions::default())
        .expect("empty unsigned query");
    assert!(unsigned.is_empty());
    assert_eq!(unsigned.uvw(), None);
    assert_cpu_stats(unsigned.stats(), "empty unsigned query");

    let unsigned_uvw = mesh
        .unsigned_distance(&[], DistanceOptions::default().with_uvw(true))
        .expect("empty unsigned uvw query");
    assert_eq!(unsigned_uvw.uvw(), Some([].as_slice()));
    assert_cpu_stats(unsigned_uvw.stats(), "empty unsigned uvw query");

    let signed = mesh
        .signed_distance(&[], SignedDistanceOptions::default())
        .expect("empty signed query");
    assert!(signed.is_empty());
    assert_eq!(signed.uvw(), None);
    assert_cpu_stats(signed.stats(), "empty signed query");

    let signed_uvw = mesh
        .signed_distance(
            &[],
            SignedDistanceOptions::default()
                .with_mode(SignedDistanceMode::RayStab)
                .with_uvw(true),
        )
        .expect("empty signed uvw query");
    assert_eq!(signed_uvw.uvw(), Some([].as_slice()));
    assert_cpu_stats(signed_uvw.stats(), "empty signed uvw query");
}

#[test]
fn empty_and_vertex_only_meshes_reject_all_queries_and_remesh() {
    let cpu = cpu_ctx();
    let vertex_only = match MeshData::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![]) {
        Ok(data) => data,
        Err(err) => panic!("vertex-only data failed: {err}"),
    };
    for (label, data) in [
        ("empty", MeshData::default()),
        ("vertex-only", vertex_only.clone()),
    ] {
        let mut mesh = match Mesh::from_mesh_data(&cpu, data) {
            Ok(mesh) => mesh,
            Err(err) => panic!("{label}: mesh failed: {err}"),
        };
        assert!(matches!(
            mesh.ray_trace(&[[0.0, 0.0, 0.0]], &[[0.0, 0.0, 1.0]]),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            mesh.ray_trace(&[], &[]),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            mesh.unsigned_distance(&[[0.0, 0.0, 0.0]], DistanceOptions::default()),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            mesh.signed_distance(&[[0.0, 0.0, 0.0]], SignedDistanceOptions::default()),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            mesh.remesh(RemeshOptions::default().with_resolution(4)),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert_eq!(mesh.backend(), Backend::Cpu);
    }

    let Some(gpu) = gpu_context() else {
        return;
    };
    for (label, data) in [("empty", MeshData::default()), ("vertex-only", vertex_only)] {
        let mut mesh = match Mesh::from_mesh_data(&gpu, data) {
            Ok(mesh) => mesh,
            Err(err) => panic!("{label}: gpu mesh failed: {err}"),
        };
        assert!(matches!(
            mesh.ray_trace(&[[0.0, 0.0, 0.0]], &[[0.0, 0.0, 1.0]]),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            mesh.ray_trace(&[], &[]),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            mesh.unsigned_distance(&[[0.0, 0.0, 0.0]], DistanceOptions::default()),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            mesh.signed_distance(&[[0.0, 0.0, 0.0]], SignedDistanceOptions::default()),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert!(matches!(
            mesh.remesh(RemeshOptions::default().with_resolution(4)),
            Err(WgMeshError::InvalidInput(_))
        ));
        assert_eq!(mesh.backend(), gpu.backend());
    }
}

#[test]
fn failed_query_or_remesh_keeps_mesh_usable() {
    let cpu = cpu_ctx();
    let (vertices, faces) = cube();
    let mut cpu_mesh = mesh_from(&cpu, &vertices, &faces);
    assert!(matches!(
        cpu_mesh.remesh(RemeshOptions::default().with_resolution(1)),
        Err(WgMeshError::InvalidInput(_))
    ));
    let ray = cpu_mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("cpu ray after failed remesh");
    assert_eq!(ray.face_ids(), &[Some(3)]);
    assert!(matches!(
        cpu_mesh.ray_trace(&[[0.0; 3]], &[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        Err(WgMeshError::InvalidInput(_))
    ));
    cpu_mesh
        .unsigned_distance(&[[0.25, 0.6, 0.5]], DistanceOptions::default())
        .expect("cpu distance after failed query");

    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut gpu_mesh = mesh_from(&ctx, &vertices, &faces);
    assert!(matches!(
        gpu_mesh.ray_trace(&[[f32::MAX, 0.0, 0.0]], &[[1.0, 0.0, 0.0]]),
        Err(WgMeshError::InvalidInput(_))
    ));
    let stats = gpu_mesh
        .remesh(RemeshOptions::default().with_resolution(4).with_band(1.0))
        .expect("gpu remesh after failed query");
    assert_gpu_stats(&ctx, &stats, "gpu remesh after failed query");
    assert!(matches!(gpu_mesh.backend(), Backend::Gpu(_)));
    let ray = gpu_mesh
        .ray_trace(&[[0.25, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("gpu ray after remesh");
    assert_gpu_stats(&ctx, ray.stats(), "gpu ray after remesh");
    assert_eq!(ray.face_ids().len(), 1);
}
