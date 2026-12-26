#![forbid(unsafe_code)]

mod parity_common;

use std::sync::{Mutex, OnceLock};

use parity_common::{
    assert_caches, assert_cpu_stats, assert_gpu_stats, cpu_context, create_selected_gpu_context,
    cube, flag_enabled, gpu_context_with_max_workgroups, grid, populate_caches, require_flag,
    square, tetra,
};
use wgmesh::{
    AdapterPreference, Backend, ChartData, ChartOptions, ComputeChartsOptions, GpuContext, Mesh,
    MeshData, OpStats, PackOptions, UvUnwrapOptions, UvUnwrapResult, WgMeshError,
};
#[cfg(feature = "xatlas")]
use wgmesh::{
    RemoveDegenerateOptions, UvAtlas, area_weighted_vertex_normals, uv_unwrap_robust,
    uv_unwrap_with_charts, welded_vertex_normals,
};

static HEAVY_LOCK: Mutex<()> = Mutex::new(());
static GPU_INIT_LOCK: Mutex<()> = Mutex::new(());
static SHARED_AUTO_GPU_CONTEXT: OnceLock<Option<GpuContext>> = OnceLock::new();

fn shared_gpu_context() -> Option<GpuContext> {
    let _guard = GPU_INIT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    parity_common::gpu_context()
}

fn auto_gpu_context() -> Option<GpuContext> {
    let _guard = GPU_INIT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    SHARED_AUTO_GPU_CONTEXT
        .get_or_init(create_auto_gpu_context)
        .clone()
}

fn create_auto_gpu_context() -> Option<GpuContext> {
    match create_selected_gpu_context(Backend::Auto) {
        Ok(ctx) if ctx.supports_compute() => Some(ctx),
        Ok(_) if require_flag("WGMESH_REQUIRE_GPU") => {
            panic!("GPU required but no adapter is available (Auto fell back to CPU)");
        }
        Ok(_) => {
            eprintln!("skipping GPU test: no adapter (Auto fell back to CPU)");
            None
        }
        Err(err) if require_flag("WGMESH_REQUIRE_GPU") => {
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

fn mesh_from_flat(ctx: &GpuContext, vertices: &[f32], faces: &[u32]) -> Mesh {
    match Mesh::from_cpu(ctx, vertices, faces) {
        Ok(mesh) => mesh,
        Err(err) => panic!("fixture mesh failed: {err}"),
    }
}

fn assert_chart_invariants(charts: &ChartData, expected_faces: usize, label: &str) {
    let chart_count = charts.chart_count() as usize;
    assert_eq!(charts.chart_ids().len(), expected_faces, "{label}: faces");
    assert_eq!(charts.num_faces(), expected_faces, "{label}: num_faces");
    assert_eq!(
        charts.chart_vertex_offset().len(),
        chart_count + 1,
        "{label}: vertex offsets"
    );
    assert_eq!(
        charts.chart_face_offset().len(),
        chart_count + 1,
        "{label}: face offsets"
    );
    assert_eq!(
        charts.chart_faces().len(),
        expected_faces * 3,
        "{label}: chart faces"
    );
    assert_eq!(
        charts.chart_vertex_offset().first().copied(),
        Some(0),
        "{label}: vertex offset start"
    );
    assert_eq!(
        charts.chart_face_offset().first().copied(),
        Some(0),
        "{label}: face offset start"
    );
    assert_eq!(
        charts.chart_vertex_offset().last().copied(),
        Some(charts.vertex_map().len() as u32),
        "{label}: vertex offset end"
    );
    assert_eq!(
        charts.chart_face_offset().last().copied(),
        Some(expected_faces as u32),
        "{label}: face offset end"
    );
    assert!(
        charts
            .chart_vertex_offset()
            .windows(2)
            .all(|pair| pair[0] <= pair[1]),
        "{label}: vertex offsets monotonic"
    );
    assert!(
        charts
            .chart_face_offset()
            .windows(2)
            .all(|pair| pair[0] <= pair[1]),
        "{label}: face offsets monotonic"
    );
    for &chart in charts.chart_ids() {
        assert!(
            (chart as usize) < chart_count,
            "{label}: chart id {chart} out of {chart_count}"
        );
    }
    for chart in 0..chart_count {
        let vertex_start = charts.chart_vertex_offset()[chart] as usize;
        let vertex_end = charts.chart_vertex_offset()[chart + 1] as usize;
        let face_start = charts.chart_face_offset()[chart] as usize;
        let face_end = charts.chart_face_offset()[chart + 1] as usize;
        let expected = charts
            .chart_ids()
            .iter()
            .filter(|&&id| id as usize == chart)
            .count();
        assert_eq!(face_end - face_start, expected, "{label}: chart faces");
        for &rank in &charts.chart_faces()[face_start * 3..face_end * 3] {
            let rank = rank as usize;
            assert!(
                rank >= vertex_start && rank < vertex_end,
                "{label}: chart face rank {rank} outside [{vertex_start}, {vertex_end})"
            );
        }
    }
    if expected_faces == 0 {
        assert_eq!(charts.chart_count(), 0, "{label}: empty chart count");
        assert!(charts.is_empty(), "{label}: empty charts");
    } else {
        assert!(charts.chart_count() >= 1, "{label}: chart count");
    }
}

fn assert_geometry_parity(cpu: &wgmesh::Geometry, gpu: &wgmesh::Geometry, label: &str) {
    assert_eq!(
        cpu.face_areas().len(),
        gpu.face_areas().len(),
        "{label}: face area count"
    );
    assert_eq!(
        cpu.face_normals().len(),
        gpu.face_normals().len(),
        "{label}: face normal count"
    );
    assert_eq!(
        cpu.vertex_normals().len(),
        gpu.vertex_normals().len(),
        "{label}: vertex normal count"
    );
    let close = |actual: f32, expected: f32, what: &str| {
        let tolerance = 1e-4_f32 + expected.abs() * 1e-4;
        assert!(
            (actual - expected).abs() <= tolerance,
            "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
        );
    };
    for (index, (&actual, &expected)) in gpu.face_areas().iter().zip(cpu.face_areas()).enumerate() {
        close(actual, expected, &format!("{label}: face area {index}"));
    }
    for (index, (actual, expected)) in gpu
        .face_normals()
        .iter()
        .zip(cpu.face_normals())
        .enumerate()
    {
        for axis in 0..3 {
            close(
                actual[axis],
                expected[axis],
                &format!("{label}: face normal {index} axis {axis}"),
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
            close(
                actual[axis],
                expected[axis],
                &format!("{label}: vertex normal {index} axis {axis}"),
            );
        }
    }
}

#[cfg(feature = "xatlas")]
fn assert_uv_result_valid(result: &UvUnwrapResult, expect_vmaps: bool, label: &str) {
    let vertices = result.vertices();
    let faces = result.faces();
    let uvs = result.uvs();
    assert_eq!(vertices.len(), uvs.len(), "{label}: vertices/uvs length");
    for (index, vertex) in vertices.iter().enumerate() {
        assert!(
            vertex.iter().all(|value| value.is_finite()),
            "{label}: vertex {index} not finite: {vertex:?}"
        );
    }
    for (index, uv) in uvs.iter().enumerate() {
        for value in *uv {
            assert!(value.is_finite(), "{label}: uv {index} not finite: {uv:?}");
            assert!(
                (-1e-6..=1.0 + 1e-6).contains(&value),
                "{label}: uv {index} {value} not normalized"
            );
        }
    }
    for (index, face) in faces.iter().enumerate() {
        for &vertex in face {
            assert!(
                (vertex as usize) < vertices.len(),
                "{label}: face {index} index {vertex} out of {}",
                vertices.len()
            );
        }
    }
    match result.vmapping() {
        Some(mapping) => {
            assert!(expect_vmaps, "{label}: unexpected vmapping");
            assert_eq!(mapping.len(), vertices.len(), "{label}: vmapping length");
        }
        None => assert!(!expect_vmaps, "{label}: expected vmapping"),
    }
    if faces.is_empty() {
        assert_eq!(result.chart_count(), 0, "{label}: empty chart count");
        assert_eq!(result.atlas_width(), 0, "{label}: empty atlas width");
        assert_eq!(result.atlas_height(), 0, "{label}: empty atlas height");
        assert!(result.is_empty(), "{label}: empty result");
    } else {
        assert!(result.chart_count() >= 1, "{label}: chart count");
        assert!(
            result.atlas_width() > 0 && result.atlas_height() > 0,
            "{label}: atlas {}x{}",
            result.atlas_width(),
            result.atlas_height()
        );
        assert!(!result.is_empty(), "{label}: non-empty result");
    }
}

#[cfg(feature = "xatlas")]
fn assert_uv_parity(cpu: &UvUnwrapResult, gpu: &UvUnwrapResult, label: &str) {
    assert_eq!(cpu.faces(), gpu.faces(), "{label}: faces topology");
    assert_eq!(cpu.vertices(), gpu.vertices(), "{label}: vertex positions");
    assert_eq!(cpu.chart_count(), gpu.chart_count(), "{label}: chart count");
    assert_eq!(cpu.atlas_width(), gpu.atlas_width(), "{label}: atlas width");
    assert_eq!(
        cpu.atlas_height(),
        gpu.atlas_height(),
        "{label}: atlas height"
    );
    assert_eq!(cpu.uvs().len(), gpu.uvs().len(), "{label}: uv count");
    for (index, (a, b)) in cpu.uvs().iter().zip(gpu.uvs()).enumerate() {
        for axis in 0..2 {
            assert!(
                (a[axis] - b[axis]).abs() <= 1e-5,
                "{label}: uv {index} axis {axis} differs: {a:?} vs {b:?}"
            );
        }
    }
}

fn canonical_torus() -> (Vec<f32>, Vec<u32>) {
    use std::f32::consts::PI;

    let major = 4usize;
    let minor = 4usize;
    let mut vertices = Vec::new();
    for i in 0..major {
        let u = 2.0 * PI * i as f32 / major as f32;
        for j in 0..minor {
            let v = 2.0 * PI * j as f32 / minor as f32;
            let radius = 2.0 + v.cos();
            vertices.extend_from_slice(&[radius * u.cos(), radius * u.sin(), v.sin()]);
        }
    }
    let mut faces = Vec::new();
    for i in 0..major {
        let next_i = (i + 1) % major;
        for j in 0..minor {
            let next_j = (j + 1) % minor;
            let a = (i * minor + j) as u32;
            let b = (next_i * minor + j) as u32;
            let c = (i * minor + next_j) as u32;
            let d = (next_i * minor + next_j) as u32;
            faces.extend_from_slice(&[a, b, d]);
            faces.extend_from_slice(&[a, d, c]);
        }
    }
    (vertices, faces)
}

fn canonical_fixtures() -> Vec<(&'static str, Vec<f32>, Vec<u32>)> {
    let (square_v, square_f) = square();
    let (tetra_v, tetra_f) = tetra();
    let (cube_v, cube_f) = cube();
    let (grid_v, grid_f) = grid(3);
    let (torus_v, torus_f) = canonical_torus();
    vec![
        ("square", square_v, square_f),
        ("tetra", tetra_v, tetra_f),
        ("cube", cube_v, cube_f),
        ("grid3", grid_v, grid_f),
        ("torus", torus_v, torus_f),
    ]
}

fn cpu_charts_for(vertices: &[f32], faces: &[u32], options: ComputeChartsOptions) -> ChartData {
    let ctx = cpu_context();
    let mut mesh = mesh_from_flat(&ctx, vertices, faces);
    mesh.compute_charts(options)
        .expect("CPU compute_charts succeeds");
    match mesh.charts() {
        Ok(charts) => charts.clone(),
        Err(err) => panic!("charts cache missing: {err}"),
    }
}

fn invalid_compute_options() -> Vec<ComputeChartsOptions> {
    let base = ComputeChartsOptions::default();
    vec![
        base.with_threshold_cone_half_angle_rad(f32::NAN),
        base.with_threshold_cone_half_angle_rad(-0.1),
        base.with_threshold_cone_half_angle_rad(std::f32::consts::PI + 0.1),
        base.with_threshold_cone_half_angle_rad(f32::INFINITY),
        base.with_smooth_strength(-1.0),
        base.with_smooth_strength(f32::NAN),
        base.with_area_penalty_weight(-0.5),
        base.with_area_penalty_weight(f32::INFINITY),
        base.with_perimeter_area_ratio_weight(-0.5),
        base.with_perimeter_area_ratio_weight(f32::NAN),
    ]
}

#[cfg(feature = "xatlas")]
fn invalid_uv_options() -> Vec<UvUnwrapOptions> {
    let base = UvUnwrapOptions::default();
    vec![
        base.with_compute_charts(
            ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(f32::NAN),
        ),
        base.with_compute_charts(ComputeChartsOptions::default().with_smooth_strength(-1.0)),
        base.with_chart(ChartOptions::default().with_max_cost(-1.0)),
        base.with_chart(ChartOptions::default().with_normal_deviation_weight(f32::NAN)),
        base.with_pack(PackOptions::default().with_texels_per_unit(-1.0)),
        base.with_pack(PackOptions::default().with_texels_per_unit(f32::INFINITY)),
    ]
}

fn degenerate_mesh_data() -> MeshData {
    match MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [5.0, 5.0, 5.0],
        ],
        vec![[0, 1, 2], [0, 1, 3], [0, 0, 2]],
    ) {
        Ok(data) => data,
        Err(err) => panic!("degenerate fixture failed: {err}"),
    }
}

#[cfg(feature = "xatlas")]
fn huge_degenerate_faces_mesh(face_count: usize) -> MeshData {
    let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let faces = vec![[0, 0, 1]; face_count];
    match MeshData::new(positions, faces) {
        Ok(data) => data,
        Err(err) => panic!("huge degenerate mesh failed: {err}"),
    }
}

fn huge_vertex_triangle_mesh(vertex_count: usize) -> MeshData {
    assert!(vertex_count >= 3, "huge mesh needs at least three vertices");
    let mut positions = vec![[0.0f32; 3]; vertex_count];
    positions[0] = [0.0, 0.0, 0.0];
    positions[1] = [1.0, 0.0, 0.0];
    positions[2] = [0.0, 1.0, 0.0];
    match MeshData::new(positions, vec![[0, 1, 2]]) {
        Ok(data) => data,
        Err(err) => panic!("huge vertex mesh failed: {err}"),
    }
}

#[test]
fn charts_types_and_mesh_methods_match_public_surface() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_debug<T: std::fmt::Debug>() {}
    assert_send_sync::<ChartData>();
    assert_send_sync::<UvUnwrapResult>();
    #[cfg(feature = "xatlas")]
    assert_send_sync::<UvAtlas>();
    assert_send_sync::<ComputeChartsOptions>();
    assert_send_sync::<ChartOptions>();
    assert_send_sync::<PackOptions>();
    assert_send_sync::<UvUnwrapOptions>();
    assert_debug::<ChartData>();
    assert_debug::<UvUnwrapResult>();
    #[cfg(feature = "xatlas")]
    assert_debug::<UvAtlas>();
    assert_debug::<ComputeChartsOptions>();
    assert_debug::<UvUnwrapOptions>();

    let _compute: for<'a> fn(&'a mut Mesh, ComputeChartsOptions) -> wgmesh::Result<OpStats> =
        Mesh::compute_charts;
    let _charts: for<'a> fn(&'a Mesh) -> wgmesh::Result<&'a ChartData> = Mesh::charts;
    #[cfg(feature = "xatlas")]
    let _uv: for<'a> fn(&'a mut Mesh, UvUnwrapOptions) -> wgmesh::Result<UvUnwrapResult> =
        Mesh::uv_unwrap;
    #[cfg(feature = "xatlas")]
    type UvWithChartsFn = for<'a> fn(
        &'a [[f32; 3]],
        &'a [[u32; 3]],
        &'a ChartData,
        &'a UvUnwrapOptions,
    ) -> wgmesh::Result<wgmesh::UvUnwrapData>;
    #[cfg(feature = "xatlas")]
    let _with_charts: UvWithChartsFn = uv_unwrap_with_charts;

    let compute = ComputeChartsOptions::default();
    compute.validate().expect("default compute charts options");
    assert_eq!(
        compute.threshold_cone_half_angle_rad(),
        std::f32::consts::FRAC_PI_2
    );
    let uv = UvUnwrapOptions::default();
    uv.validate().expect("default uv options");
    assert!(!uv.return_vmaps());
}

#[test]
fn require_flag_parse_semantics_match_contract() {
    for value in [
        Some("1"),
        Some("true"),
        Some("TRUE"),
        Some("yes"),
        Some(""),
        None,
    ] {
        let expected = value.is_some();
        assert_eq!(flag_enabled(value), expected, "value {value:?}");
    }
    for value in [Some("0"), Some("false"), Some("False"), Some("FALSE")] {
        assert!(!flag_enabled(value), "value {value:?}");
    }
}

#[test]
fn charts_before_compute_returns_invalid_input() {
    let ctx = cpu_context();
    let (vertices, faces) = cube();
    let mesh = mesh_from_flat(&ctx, &vertices, &faces);
    match mesh.charts() {
        Err(WgMeshError::InvalidInput(message)) => assert!(
            message
                .message()
                .contains("compute_charts must be called before charts"),
            "unexpected message: {message}"
        ),
        other => panic!("expected InvalidInput, got {other:?}"),
    }
    let debug = format!("{mesh:?}");
    assert!(debug.contains("charts_cached: false"), "debug: {debug}");
}

#[test]
fn cpu_compute_charts_cube_stats_and_invariants() {
    let ctx = cpu_context();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let stats = mesh
        .compute_charts(ComputeChartsOptions::default())
        .expect("CPU cube charts");
    assert_cpu_stats(&stats, "CPU cube charts");
    assert_eq!(mesh.backend(), Backend::Cpu);
    assert_eq!(mesh.requested_backend(), Backend::Cpu);
    let charts = mesh.charts().expect("charts cached");
    assert_chart_invariants(charts, 12, "CPU cube");
    let debug = format!("{mesh:?}");
    assert!(debug.contains("charts_cached: true"), "debug: {debug}");
}

#[test]
fn cpu_compute_charts_triangle_exact_and_empty_mesh() {
    let ctx = cpu_context();
    let vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0, 1, 2];
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let stats = mesh
        .compute_charts(ComputeChartsOptions::default())
        .expect("CPU triangle charts");
    assert_cpu_stats(&stats, "CPU triangle charts");
    let charts = mesh.charts().expect("triangle charts cached");
    assert_chart_invariants(charts, 1, "CPU triangle");
    assert_eq!(charts.chart_ids(), &[0]);
    assert_eq!(charts.vertex_map(), &[0, 1, 2]);
    assert_eq!(charts.chart_faces(), &[0, 1, 2]);
    assert_eq!(charts.chart_vertex_offset(), &[0, 3]);
    assert_eq!(charts.chart_face_offset(), &[0, 1]);
    assert_eq!(charts.chart_count(), 1);

    let mut empty = match Mesh::from_mesh_data(&ctx, MeshData::default()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("empty mesh failed: {err}"),
    };
    let empty_stats = empty
        .compute_charts(ComputeChartsOptions::default())
        .expect("CPU empty charts");
    assert_cpu_stats(&empty_stats, "CPU empty charts");
    let empty_charts = empty.charts().expect("empty charts cached");
    assert_chart_invariants(empty_charts, 0, "CPU empty");
    assert_eq!(empty_charts.chart_count(), 0);
    assert!(empty_charts.is_empty());
    assert_eq!(empty.num_faces(), 0);
}

#[test]
fn cpu_compute_charts_nonmanifold_and_repeated_index_mesh() {
    let ctx = cpu_context();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    // Three faces share edge 0-1 (non-manifold) and one repeats an index.
    let nonmanifold_vertices = [
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
    ];
    let nonmanifold_faces = [0, 1, 2, 0, 1, 3, 1, 0, 4, 0, 0, 2];
    let mut nonmanifold = mesh_from_flat(&ctx, &nonmanifold_vertices, &nonmanifold_faces);
    let stats = nonmanifold
        .compute_charts(ComputeChartsOptions::default())
        .expect("CPU non-manifold charts");
    assert_cpu_stats(&stats, "CPU non-manifold charts");
    let charts = nonmanifold.charts().expect("non-manifold charts cached");
    assert_chart_invariants(charts, 4, "CPU non-manifold");
    assert!(charts.chart_count() >= 1);
    assert!(charts.chart_count() <= 4);

    // Cube cache still usable and independent.
    mesh.compute_charts(ComputeChartsOptions::default())
        .expect("CPU cube charts");
    assert_eq!(mesh.charts().expect("cube charts").num_faces(), 12);
}

#[test]
fn compute_charts_mutation_and_clear_cache_clear_charts() {
    let ctx = cpu_context();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    mesh.compute_charts(ComputeChartsOptions::default())
        .expect("charts");
    populate_caches(&mut mesh);
    assert_caches(&mesh, true, true);
    let _ = mesh
        .remove_unreferenced_vertices()
        .expect("remove unreferenced");
    assert!(matches!(mesh.charts(), Err(WgMeshError::InvalidInput(_))));
    let debug = format!("{mesh:?}");
    assert!(debug.contains("charts_cached: false"), "debug: {debug}");
    assert_caches(&mesh, false, false);

    mesh.compute_charts(ComputeChartsOptions::default())
        .expect("charts again");
    populate_caches(&mut mesh);
    mesh.clear_cache();
    assert!(matches!(mesh.charts(), Err(WgMeshError::InvalidInput(_))));
    assert_caches(&mesh, false, false);
    let debug = format!("{mesh:?}");
    assert!(debug.contains("charts_cached: false"), "debug: {debug}");
}

#[test]
fn compute_charts_success_preserves_geometry_and_connectivity_caches() {
    let ctx = cpu_context();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    populate_caches(&mut mesh);
    assert_caches(&mesh, true, true);
    let geometry_before = mesh.geometry().expect("geometry").clone();
    let connectivity_before = mesh.connectivity().expect("connectivity").clone();
    mesh.compute_charts(ComputeChartsOptions::default())
        .expect("charts");
    assert_caches(&mesh, true, true);
    assert_eq!(mesh.geometry().expect("geometry"), &geometry_before);
    assert_eq!(
        mesh.connectivity().expect("connectivity"),
        &connectivity_before
    );
    assert!(mesh.charts().is_ok());
}

#[test]
fn compute_charts_success_replaces_chart_cache() {
    let ctx = cpu_context();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    mesh.compute_charts(ComputeChartsOptions::default())
        .expect("first charts");
    let first = mesh.charts().expect("first cached").clone();
    let options = ComputeChartsOptions::default().with_global_iterations(0);
    mesh.compute_charts(options).expect("replacement charts");
    let replaced = mesh.charts().expect("replaced cached").clone();
    let expected = cpu_charts_for(&vertices, &faces, options);
    assert_eq!(replaced, expected);
    assert_ne!(replaced, first);
}

#[test]
fn invalid_chart_options_preserve_previous_charts_on_cpu() {
    let ctx = cpu_context();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    mesh.compute_charts(ComputeChartsOptions::default())
        .expect("charts");
    let before_charts = mesh.charts().expect("cached").clone();
    populate_caches(&mut mesh);
    let before_data = mesh.to_cpu().expect("to_cpu");
    for options in invalid_compute_options() {
        let result = mesh.compute_charts(options);
        assert!(
            matches!(result, Err(WgMeshError::InvalidInput(_))),
            "expected InvalidInput, got {result:?}"
        );
        assert_eq!(mesh.charts().expect("charts preserved"), &before_charts);
        assert_caches(&mesh, true, true);
        assert_eq!(mesh.backend(), Backend::Cpu);
        assert_eq!(mesh.to_cpu().expect("to_cpu"), before_data);
    }
}

#[test]
fn debug_reports_chart_cache_state() {
    let ctx = cpu_context();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let before = format!("{mesh:?}");
    assert!(before.contains("charts_cached: false"), "debug: {before}");
    mesh.compute_charts(ComputeChartsOptions::default())
        .expect("charts");
    let after = format!("{mesh:?}");
    assert!(after.contains("charts_cached: true"), "debug: {after}");
    assert!(after.contains("vertices: 8"), "debug: {after}");
    assert!(after.contains("faces: 12"), "debug: {after}");
    mesh.clear_cache();
    let cleared = format!("{mesh:?}");
    assert!(cleared.contains("charts_cached: false"), "debug: {cleared}");
}

#[test]
fn gpu_compute_charts_cube_matches_cpu_with_gpu_stats() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let mut gpu_mesh = mesh_from_flat(&ctx, &vertices, &faces);
    assert!(matches!(gpu_mesh.backend(), Backend::Gpu(_)));
    let stats = gpu_mesh
        .compute_charts(ComputeChartsOptions::default())
        .expect("GPU cube charts");
    assert_gpu_stats(&ctx, &stats, "GPU cube charts", true);
    assert_eq!(gpu_mesh.backend(), ctx.backend());
    let gpu_charts = gpu_mesh.charts().expect("GPU charts cached").clone();
    assert_chart_invariants(&gpu_charts, 12, "GPU cube");
    let cpu_charts = cpu_charts_for(&vertices, &faces, ComputeChartsOptions::default());
    assert_eq!(gpu_charts, cpu_charts, "cube CPU/GPU chart parity");
}

#[test]
fn cpu_canonical_fixtures_are_margin_stable() {
    let base = ComputeChartsOptions::default();
    let threshold = base.threshold_cone_half_angle_rad();
    let smooth = base.smooth_strength();
    let variants = [
        base.with_threshold_cone_half_angle_rad((threshold - 1e-4).max(0.0)),
        base.with_threshold_cone_half_angle_rad((threshold + 1e-4).min(std::f32::consts::PI)),
        base.with_smooth_strength(smooth - 1e-4),
        base.with_smooth_strength(smooth + 1e-4),
    ];
    for (label, vertices, faces) in canonical_fixtures() {
        let baseline = cpu_charts_for(&vertices, &faces, base);
        assert_chart_invariants(&baseline, faces.len() / 3, label);
        for (index, options) in variants.iter().enumerate() {
            let perturbed = cpu_charts_for(&vertices, &faces, *options);
            assert_eq!(
                perturbed, baseline,
                "{label}: margin variant {index} changed the chart partition"
            );
        }
    }
}

#[test]
fn gpu_compute_charts_canonical_fixtures_match_cpu() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let options = ComputeChartsOptions::default();
    for (label, vertices, faces) in canonical_fixtures() {
        let cpu_charts = cpu_charts_for(&vertices, &faces, options);
        let mut gpu_mesh = mesh_from_flat(&ctx, &vertices, &faces);
        let stats = gpu_mesh
            .compute_charts(options)
            .unwrap_or_else(|err| panic!("{label}: GPU charts failed: {err}"));
        assert_gpu_stats(&ctx, &stats, label, true);
        let gpu_charts = gpu_mesh
            .charts()
            .unwrap_or_else(|err| panic!("{label}: GPU charts cache missing: {err}"));
        assert_chart_invariants(gpu_charts, faces.len() / 3, label);
        assert_eq!(gpu_charts, &cpu_charts, "{label}: CPU/GPU chart parity");
    }
}

#[test]
fn gpu_compute_charts_option_variants_match_cpu() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let base = ComputeChartsOptions::default();
    let cases = [
        ("global0", base.with_global_iterations(0)),
        ("refine0", base.with_refine_iterations(0)),
        ("threshold0", base.with_threshold_cone_half_angle_rad(0.0)),
        (
            "threshold_pi",
            base.with_threshold_cone_half_angle_rad(std::f32::consts::PI),
        ),
        ("global2", base.with_global_iterations(2)),
    ];
    for (label, options) in cases {
        let cpu_charts = cpu_charts_for(&vertices, &faces, options);
        let mut gpu_mesh = mesh_from_flat(&ctx, &vertices, &faces);
        let stats = gpu_mesh
            .compute_charts(options)
            .unwrap_or_else(|err| panic!("{label}: GPU charts failed: {err}"));
        assert_gpu_stats(&ctx, &stats, label, true);
        assert_eq!(
            gpu_mesh.charts().expect("GPU charts cached"),
            &cpu_charts,
            "{label}: CPU/GPU chart parity"
        );
    }
}

#[test]
fn gpu_compute_charts_empty_mesh_returns_zero_passes() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let mut mesh = match Mesh::from_mesh_data(&ctx, MeshData::default()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("GPU empty mesh failed: {err}"),
    };
    assert!(matches!(mesh.backend(), Backend::Gpu(_)));
    let stats = mesh
        .compute_charts(ComputeChartsOptions::default())
        .expect("GPU empty charts");
    assert_gpu_stats(&ctx, &stats, "GPU empty charts", false);
    assert_eq!(stats.stages(), 0, "empty chart computation has zero stages");
    assert_eq!(
        stats.dispatches(),
        0,
        "empty chart computation has zero dispatches"
    );
    let charts = mesh.charts().expect("empty charts cached");
    assert_chart_invariants(charts, 0, "GPU empty");
    assert_eq!(charts.chart_count(), 0);
}

#[test]
fn gpu_compute_charts_cache_replacement_and_mutation_invalidation() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    mesh.compute_charts(ComputeChartsOptions::default())
        .expect("first GPU charts");
    let first = mesh.charts().expect("first chart cache").clone();
    let options = ComputeChartsOptions::default().with_global_iterations(0);
    mesh.compute_charts(options)
        .expect("replacement GPU charts");
    let replaced = mesh.charts().expect("replacement chart cache").clone();
    assert_eq!(replaced, cpu_charts_for(&vertices, &faces, options));
    assert_ne!(replaced, first);
    mesh.remove_unreferenced_vertices()
        .expect("GPU mutation after charts");
    assert!(matches!(mesh.charts(), Err(WgMeshError::InvalidInput(_))));
    let debug = format!("{mesh:?}");
    assert!(debug.contains("charts_cached: false"), "debug: {debug}");
}

#[test]
fn gpu_compute_charts_invalid_options_preserve_state_and_caches() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    mesh.compute_charts(ComputeChartsOptions::default())
        .expect("GPU charts");
    let charts_before = mesh.charts().expect("cached").clone();
    populate_caches(&mut mesh);
    let before = mesh.to_cpu().expect("to_cpu");
    for options in invalid_compute_options() {
        let result = mesh.compute_charts(options);
        assert!(
            matches!(result, Err(WgMeshError::InvalidInput(_))),
            "expected InvalidInput, got {result:?}"
        );
        assert_eq!(mesh.charts().expect("charts preserved"), &charts_before);
        assert_caches(&mesh, true, true);
        assert_eq!(mesh.backend(), ctx.backend());
        assert_eq!(mesh.to_cpu().expect("to_cpu"), before);
    }
}

#[test]
fn auto_gpu_context_compute_charts_and_cpu_auto_context() {
    let Some(auto) = auto_gpu_context() else {
        return;
    };
    assert!(
        matches!(auto.backend(), Backend::Gpu(_)),
        "auto context must resolve to GPU for this test"
    );
    let (vertices, faces) = cube();
    let mut gpu_mesh = mesh_from_flat(&auto, &vertices, &faces);
    let cap = auto
        .limits()
        .expect("GPU limits")
        .max_compute_workgroups_per_dimension;
    let stats = gpu_mesh
        .compute_charts(ComputeChartsOptions::default())
        .expect("auto GPU charts");
    assert_eq!(gpu_mesh.requested_backend(), Backend::Auto);
    if cap < 16 {
        // Radix sort needs 256 bins (16x16); Auto falls back to CPU below it.
        assert_cpu_stats(&stats, "auto GPU charts fallback");
        assert_eq!(gpu_mesh.backend(), Backend::Cpu);
    } else {
        assert_gpu_stats(&auto, &stats, "auto GPU charts", true);
        assert_eq!(gpu_mesh.backend(), auto.backend());
    }
    assert_eq!(
        gpu_mesh.charts().expect("auto GPU charts cached"),
        &cpu_charts_for(&vertices, &faces, ComputeChartsOptions::default())
    );

    let cpu_auto = match GpuContext::with_backends(Backend::Auto, wgpu::Backends::empty()) {
        Ok(ctx) => ctx,
        Err(err) => panic!("empty-backend auto context failed: {err}"),
    };
    assert_eq!(cpu_auto.backend(), Backend::Cpu);
    let mut mesh = mesh_from_flat(&cpu_auto, &vertices, &faces);
    let stats = mesh
        .compute_charts(ComputeChartsOptions::default())
        .expect("auto CPU charts");
    assert_cpu_stats(&stats, "auto CPU charts");
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    assert_eq!(mesh.backend(), Backend::Cpu);
    assert_chart_invariants(mesh.charts().expect("charts cached"), 12, "auto CPU");
}

#[cfg(feature = "xatlas")]
#[test]
fn cpu_uv_unwrap_triangle_stats_and_cached_charts() {
    let ctx = cpu_context();
    let vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0, 1, 2];
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU triangle uv_unwrap");
    assert_uv_result_valid(&result, false, "CPU triangle uv_unwrap");
    assert_eq!(result.faces().len(), 1);
    assert_eq!(result.chart_count(), 1);
    let stats = result.stats();
    assert_eq!(stats.backend(), Backend::Cpu);
    assert_eq!(stats.adapter_name(), None);
    assert_eq!(stats.stages(), 3);
    assert_eq!(stats.dispatches(), 0);
    let charts = mesh.charts().expect("charts cached after uv_unwrap");
    assert_chart_invariants(charts, 1, "CPU triangle uv charts");
    assert_eq!(charts.chart_count(), result.chart_count());
    assert_eq!(mesh.num_faces(), 1);
    assert_eq!(mesh.backend(), Backend::Cpu);
}

#[cfg(feature = "xatlas")]
#[test]
fn cpu_uv_unwrap_cube_structural_invariants_and_determinism() {
    let ctx = cpu_context();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU cube uv_unwrap");
    assert_uv_result_valid(&result, false, "CPU cube uv_unwrap");
    assert_eq!(result.faces().len(), 12);
    assert_eq!(mesh.num_faces(), 12);
    let charts = mesh.charts().expect("cube charts cached");
    assert_eq!(result.chart_count(), charts.chart_count());
    assert_chart_invariants(charts, 12, "CPU cube uv charts");
    let stats = result.stats();
    assert_eq!(stats.backend(), Backend::Cpu);
    assert_eq!(stats.adapter_name(), None);
    assert_eq!(stats.stages(), 3);
    assert_eq!(stats.dispatches(), 0);

    let mut other = mesh_from_flat(&ctx, &vertices, &faces);
    let repeated = other
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("repeated CPU cube uv_unwrap");
    assert_eq!(result.data(), repeated.data(), "deterministic uv output");
    assert_eq!(result.stats().stages(), repeated.stats().stages());
    assert_eq!(result.chart_count(), repeated.chart_count());
}

#[cfg(feature = "xatlas")]
#[test]
fn cpu_uv_unwrap_cleans_degenerate_faces_and_compacts_vertices() {
    let ctx = cpu_context();
    let mut mesh = match Mesh::from_mesh_data(&ctx, degenerate_mesh_data()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("degenerate mesh failed: {err}"),
    };
    assert_eq!(mesh.num_faces(), 3);
    assert_eq!(mesh.num_vertices(), 5);
    populate_caches(&mut mesh);
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU degenerate uv_unwrap");
    assert_uv_result_valid(&result, false, "CPU degenerate uv_unwrap");
    assert_eq!(mesh.num_faces(), 1, "degenerate cleanup drops two faces");
    assert_eq!(
        mesh.num_vertices(),
        3,
        "cleanup compacts unreferenced vertices"
    );
    let cleaned = mesh.to_cpu().expect("cleaned to_cpu");
    assert_eq!(cleaned.num_faces(), 1);
    assert_eq!(cleaned.num_vertices(), 3);
    assert_eq!(result.faces().len(), 1);
    let charts = mesh.charts().expect("cleaned charts cached");
    assert_chart_invariants(charts, 1, "CPU degenerate uv charts");
    assert_eq!(charts.chart_ids(), &[0]);
    let stats = result.stats();
    assert_eq!(stats.backend(), Backend::Cpu);
    assert_eq!(stats.adapter_name(), None);
    assert_eq!(stats.stages(), 3);
    assert_eq!(stats.dispatches(), 0);
    assert_caches(&mesh, false, false);
}

#[cfg(feature = "xatlas")]
#[test]
fn cpu_uv_unwrap_return_vmaps_maps_cleaned_positions() {
    let ctx = cpu_context();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    let result = mesh
        .uv_unwrap(options)
        .expect("CPU cube uv_unwrap with vmaps");
    assert_uv_result_valid(&result, true, "CPU cube uv_unwrap vmaps");
    let mapping = result.vmapping().expect("vmapping present");
    let cleaned = mesh.to_cpu().expect("cleaned mesh to_cpu");
    assert_eq!(mapping.len(), result.vertices().len());
    for (output_index, &source) in mapping.iter().enumerate() {
        let source = source as usize;
        assert!(
            source < cleaned.num_vertices(),
            "mapping {output_index} out of range"
        );
        assert_eq!(
            result.vertices()[output_index],
            cleaned.positions()[source],
            "output vertex {output_index} does not match cleaned position {source}"
        );
    }
    let charts = mesh.charts().expect("charts cached");
    assert_eq!(result.chart_count(), charts.chart_count());
}

#[cfg(feature = "xatlas")]
#[test]
fn cpu_uv_unwrap_empty_mesh_returns_empty_result() {
    let ctx = cpu_context();
    let mut mesh = match Mesh::from_mesh_data(&ctx, MeshData::default()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("empty mesh failed: {err}"),
    };
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU empty uv_unwrap");
    assert_uv_result_valid(&result, false, "CPU empty uv_unwrap");
    assert!(result.is_empty());
    assert_eq!(result.chart_count(), 0);
    assert_eq!(result.atlas_width(), 0);
    assert_eq!(result.atlas_height(), 0);
    let stats = result.stats();
    assert_eq!(stats.backend(), Backend::Cpu);
    assert_eq!(stats.adapter_name(), None);
    assert_eq!(stats.stages(), 3);
    assert_eq!(stats.dispatches(), 0);
    assert!(mesh.charts().is_ok());
    assert!(mesh.charts().expect("empty charts").is_empty());

    let mut with_vmaps = match Mesh::from_mesh_data(&ctx, MeshData::default()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("empty mesh failed: {err}"),
    };
    let result = with_vmaps
        .uv_unwrap(UvUnwrapOptions::default().with_return_vmaps(true))
        .expect("CPU empty uv_unwrap vmaps");
    assert_uv_result_valid(&result, true, "CPU empty uv_unwrap vmaps");
    assert_eq!(result.vmapping(), Some([].as_slice()));
    assert_eq!(result.stats().stages(), 3);
    assert_eq!(result.stats().dispatches(), 0);
}

#[cfg(feature = "xatlas")]
#[test]
fn cpu_uv_unwrap_invalid_options_leave_state_unchanged() {
    let ctx = cpu_context();
    let mut mesh = match Mesh::from_mesh_data(&ctx, degenerate_mesh_data()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("degenerate mesh failed: {err}"),
    };
    mesh.compute_charts(ComputeChartsOptions::default())
        .expect("charts before invalid uv_unwrap");
    let charts_before = mesh.charts().expect("cached").clone();
    populate_caches(&mut mesh);
    let before = mesh.to_cpu().expect("to_cpu");
    let debug_before = format!("{mesh:?}");
    for options in invalid_uv_options() {
        let result = mesh.uv_unwrap(options);
        assert!(
            matches!(result, Err(WgMeshError::InvalidInput(_))),
            "expected InvalidInput, got {result:?}"
        );
        assert_eq!(mesh.num_faces(), before.num_faces());
        assert_eq!(mesh.num_vertices(), before.num_vertices());
        assert_eq!(mesh.to_cpu().expect("to_cpu"), before);
        assert_eq!(mesh.backend(), Backend::Cpu);
        assert_eq!(mesh.charts().expect("charts preserved"), &charts_before);
        assert_caches(&mesh, true, true);
        assert_eq!(format!("{mesh:?}"), debug_before);
    }
}

#[cfg(feature = "xatlas")]
#[test]
fn uv_unwrap_charts_cache_survives_until_cleared_or_mutated() {
    let ctx = cpu_context();
    let (vertices, faces) = square();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU square uv_unwrap");
    assert_eq!(result.faces().len(), 2);
    assert!(mesh.charts().is_ok());
    mesh.clear_cache();
    assert!(matches!(mesh.charts(), Err(WgMeshError::InvalidInput(_))));
    mesh.compute_charts(ComputeChartsOptions::default())
        .expect("charts recomputed after clear");
    mesh.remove_faces(&[true, false])
        .expect("mutation clears charts");
    assert!(matches!(mesh.charts(), Err(WgMeshError::InvalidInput(_))));
}

#[cfg(feature = "xatlas")]
#[test]
fn gpu_uv_unwrap_cube_matches_cpu_and_stats() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let mut gpu_mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let result = gpu_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("GPU cube uv_unwrap");
    assert_uv_result_valid(&result, false, "GPU cube uv_unwrap");
    let stats = result.stats();
    assert_gpu_stats(&ctx, stats, "GPU cube uv_unwrap", true);
    assert!(stats.stages() >= 3, "GPU uv stages {}", stats.stages());
    let charts = gpu_mesh.charts().expect("GPU charts cached");
    assert_chart_invariants(charts, 12, "GPU cube uv charts");
    assert_eq!(result.chart_count(), charts.chart_count());

    // Stats dispatches match the independent cleanup + chart pass accounting.
    let mut probe = mesh_from_flat(&ctx, &vertices, &faces);
    let cleanup = probe
        .remove_degenerate_faces(RemoveDegenerateOptions::default())
        .expect("GPU cleanup probe");
    let charts_stats = probe
        .compute_charts(UvUnwrapOptions::default().compute_charts())
        .expect("GPU charts probe");
    assert_eq!(
        stats.stages(),
        cleanup.stages() + charts_stats.stages() + 1,
        "combined stage accounting"
    );
    assert_eq!(
        stats.dispatches(),
        cleanup.dispatches() + charts_stats.dispatches(),
        "combined dispatch accounting"
    );

    let cpu_ctx = cpu_context();
    let mut cpu_mesh = mesh_from_flat(&cpu_ctx, &vertices, &faces);
    let cpu_result = cpu_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU cube uv_unwrap");
    assert_uv_parity(&cpu_result, &result, "cube uv_unwrap");
}

#[cfg(feature = "xatlas")]
#[test]
fn gpu_uv_unwrap_return_vmaps_maps_cleaned_positions() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let (vertices, faces) = tetra();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default().with_return_vmaps(true))
        .expect("GPU tetra uv_unwrap with vmaps");
    assert_uv_result_valid(&result, true, "GPU tetra uv_unwrap vmaps");
    let mapping = result.vmapping().expect("vmapping present");
    let cleaned = mesh.to_cpu().expect("GPU cleaned to_cpu");
    assert_eq!(mapping.len(), result.vertices().len());
    for (output_index, &source) in mapping.iter().enumerate() {
        let source = source as usize;
        assert!(source < cleaned.num_vertices());
        assert_eq!(
            result.vertices()[output_index],
            cleaned.positions()[source],
            "GPU output vertex {output_index} mapping mismatch"
        );
    }
    let cpu_ctx = cpu_context();
    let mut cpu_mesh = mesh_from_flat(&cpu_ctx, &vertices, &faces);
    let cpu_result = cpu_mesh
        .uv_unwrap(UvUnwrapOptions::default().with_return_vmaps(true))
        .expect("CPU tetra uv_unwrap with vmaps");
    assert_uv_parity(&cpu_result, &result, "tetra uv_unwrap");
    assert_eq!(
        result.vmapping().expect("GPU vmap").len(),
        cpu_result.vmapping().expect("CPU vmap").len()
    );
}

#[cfg(feature = "xatlas")]
#[test]
fn gpu_uv_unwrap_empty_mesh_returns_empty_result() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let mut mesh = match Mesh::from_mesh_data(&ctx, MeshData::default()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("GPU empty mesh failed: {err}"),
    };
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("GPU empty uv_unwrap");
    assert_uv_result_valid(&result, false, "GPU empty uv_unwrap");
    assert!(result.is_empty());
    assert_eq!(result.chart_count(), 0);
    assert_eq!(result.atlas_width(), 0);
    assert_eq!(result.atlas_height(), 0);
    let stats = result.stats();
    assert_gpu_stats(&ctx, stats, "GPU empty uv_unwrap", false);
    assert_eq!(stats.stages(), 1, "empty GPU uv host stage only");
    assert_eq!(stats.dispatches(), 0, "empty GPU uv dispatches");
    assert!(mesh.charts().expect("empty GPU charts").is_empty());
}

#[cfg(feature = "xatlas")]
#[test]
fn gpu_uv_unwrap_invalid_options_preserve_state() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let mut mesh = match Mesh::from_mesh_data(&ctx, degenerate_mesh_data()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("GPU degenerate mesh failed: {err}"),
    };
    mesh.compute_charts(ComputeChartsOptions::default())
        .expect("GPU charts");
    let charts_before = mesh.charts().expect("cached").clone();
    populate_caches(&mut mesh);
    let before = mesh.to_cpu().expect("to_cpu");
    for options in invalid_uv_options() {
        let result = mesh.uv_unwrap(options);
        assert!(
            matches!(result, Err(WgMeshError::InvalidInput(_))),
            "expected InvalidInput, got {result:?}"
        );
        assert_eq!(mesh.num_faces(), before.num_faces());
        assert_eq!(mesh.num_vertices(), before.num_vertices());
        assert_eq!(mesh.to_cpu().expect("to_cpu"), before);
        assert_eq!(mesh.backend(), ctx.backend());
        assert_eq!(mesh.charts().expect("charts preserved"), &charts_before);
        assert_caches(&mesh, true, true);
    }
}

#[cfg(feature = "xatlas")]
#[test]
fn auto_gpu_uv_unwrap_falls_back_on_cleanup_limit() {
    let _guard = HEAVY_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(auto) = gpu_context_with_max_workgroups(Backend::Auto, 1) else {
        return;
    };
    assert!(
        matches!(auto.backend(), Backend::Gpu(_)),
        "auto context must resolve to GPU for fallback coverage"
    );
    let face_count = 65;
    let data = huge_degenerate_faces_mesh(face_count);
    let mut mesh = match Mesh::from_mesh_data(&auto, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("auto huge degenerate mesh failed: {err}"),
    };
    assert!(matches!(mesh.backend(), Backend::Gpu(_)));
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("auto limit fallback uv_unwrap must succeed on CPU");
    assert_uv_result_valid(&result, false, "auto fallback uv_unwrap");
    assert!(result.is_empty());
    assert_eq!(result.chart_count(), 0);
    assert_eq!(result.atlas_width(), 0);
    assert_eq!(result.atlas_height(), 0);
    let stats = result.stats();
    assert_eq!(stats.backend(), Backend::Cpu, "fallback stats backend");
    assert_eq!(stats.adapter_name(), None, "fallback adapter");
    assert_eq!(stats.stages(), 3, "fallback combined stages");
    assert_eq!(stats.dispatches(), 0, "fallback combined dispatches");
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    assert_eq!(mesh.backend(), Backend::Cpu, "sticky CPU fallback");
    assert_eq!(mesh.num_faces(), 0, "all degenerate faces removed");
    assert_eq!(mesh.num_vertices(), 0, "compact vertices removed");
    assert_caches(&mesh, false, false);
    let charts = mesh.charts().expect("CPU charts cached after fallback");
    assert!(charts.is_empty());
    let again = mesh
        .compute_charts(ComputeChartsOptions::default())
        .expect("sticky CPU charts after fallback");
    assert_cpu_stats(&again, "charts after fallback");
    drop(mesh);
    drop(auto);

    // Positive twin: 392 faces need 1,176 chart slots (19 blocks), exceeding
    // the cap of 16 but fitting the 16 x 16 grid and matching the CPU
    // reference.
    let Some(positive_ctx) = gpu_context_with_max_workgroups(Backend::Auto, 16) else {
        return;
    };
    let (vertices, faces) = grid(14);
    assert_eq!(faces.len() / 3, 392);
    assert_eq!((faces.len() as u32).div_ceil(64), 19);
    let mut positive_mesh = mesh_from_flat(&positive_ctx, &vertices, &faces);
    let positive = positive_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("uv_unwrap dispatch exceeding one dimension must fit the 2D grid");
    assert_uv_result_valid(&positive, false, "2D grid uv_unwrap");
    assert_gpu_stats(&positive_ctx, positive.stats(), "2D grid uv_unwrap", true);
    assert_eq!(positive_mesh.requested_backend(), Backend::Auto);
    assert_eq!(positive_mesh.backend(), positive_ctx.backend());
    assert_eq!(positive_mesh.num_faces(), 392);
    let mut cpu_mesh = mesh_from_flat(&cpu_context(), &vertices, &faces);
    let cpu_result = cpu_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU grid 14 uv_unwrap");
    assert_uv_parity(&cpu_result, &positive, "2D grid uv_unwrap");
}

#[cfg(feature = "xatlas")]
#[test]
fn gpu_uv_unwrap_explicit_limit_error_propagates() {
    let _guard = HEAVY_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(ctx) = gpu_context_with_max_workgroups(Backend::Gpu(AdapterPreference::Auto), 1)
    else {
        return;
    };
    let face_count = 65;
    let data = huge_degenerate_faces_mesh(face_count);
    let mut mesh = match Mesh::from_mesh_data(&ctx, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("explicit huge degenerate mesh failed: {err}"),
    };
    let result = mesh.uv_unwrap(UvUnwrapOptions::default());
    let err = match result {
        Err(err) => err,
        Ok(_) => panic!("expected explicit GPU LimitExceeded, got Ok"),
    };
    assert!(
        matches!(err, WgMeshError::LimitExceeded(_)),
        "expected explicit GPU LimitExceeded, got {err:?}"
    );
    assert!(
        err.to_string().contains("grid capacity"),
        "error must mention the grid capacity: {err}"
    );
    assert_eq!(mesh.backend(), ctx.backend());
    assert_eq!(mesh.requested_backend(), ctx.requested_backend());
    assert_eq!(mesh.num_faces(), face_count);
    assert!(matches!(mesh.charts(), Err(WgMeshError::InvalidInput(_))));
    drop(mesh);
    drop(ctx);

    // Positive twin: 392 faces need 1,176 chart slots (19 blocks), exceeding
    // the cap of 16 but fitting the 16 x 16 grid and matching the CPU
    // reference.
    let Some(positive_ctx) =
        gpu_context_with_max_workgroups(Backend::Gpu(AdapterPreference::Auto), 16)
    else {
        return;
    };
    let (vertices, faces) = grid(14);
    assert_eq!(faces.len() / 3, 392);
    assert_eq!((faces.len() as u32).div_ceil(64), 19);
    let mut positive_mesh = mesh_from_flat(&positive_ctx, &vertices, &faces);
    let positive = positive_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("explicit uv_unwrap dispatch exceeding one dimension must fit the 2D grid");
    assert_uv_result_valid(&positive, false, "explicit 2D grid uv_unwrap");
    assert_gpu_stats(
        &positive_ctx,
        positive.stats(),
        "explicit 2D grid uv_unwrap",
        true,
    );
    assert_eq!(
        positive_mesh.requested_backend(),
        positive_ctx.requested_backend()
    );
    assert_eq!(positive_mesh.backend(), positive_ctx.backend());
    assert_eq!(positive_mesh.num_faces(), 392);
    let mut cpu_mesh = mesh_from_flat(&cpu_context(), &vertices, &faces);
    let cpu_result = cpu_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU grid 14 uv_unwrap");
    assert_uv_parity(&cpu_result, &positive, "explicit 2D grid uv_unwrap");
}

#[test]
fn auto_gpu_connectivity_falls_back_on_limit() {
    let _guard = HEAVY_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(auto) = gpu_context_with_max_workgroups(Backend::Auto, 1) else {
        return;
    };
    assert!(
        matches!(auto.backend(), Backend::Gpu(_)),
        "auto context must resolve to GPU for fallback coverage"
    );
    let vertex_count = 65;
    let data = huge_vertex_triangle_mesh(vertex_count);
    let mut mesh = match Mesh::from_mesh_data(&auto, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("auto huge vertex mesh failed: {err}"),
    };
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    assert!(matches!(mesh.backend(), Backend::Gpu(_)));
    assert_caches(&mesh, false, false);

    let connectivity = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("auto connectivity fallback must succeed on CPU: {err}"),
    };
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    assert_eq!(mesh.backend(), Backend::Cpu, "sticky CPU fallback");
    assert_eq!(connectivity.edges(), &[[0, 1], [0, 2], [1, 2]]);
    assert_eq!(connectivity.boundaries(), &[0, 1, 2]);
    assert_eq!(connectivity.face2edge().len(), 1);
    assert_eq!(connectivity.num_edges(), 3);
    assert_eq!(connectivity.num_boundaries(), 3);
    assert_eq!(connectivity.num_face_components(), 1);
    assert_eq!(connectivity.num_boundary_components(), 1);
    assert_eq!(connectivity.vert_is_boundary().len(), vertex_count);
    assert!(
        connectivity.vert_is_boundary()[..3]
            .iter()
            .all(|&flag| flag)
    );
    assert!(
        connectivity.vert_is_boundary()[3..]
            .iter()
            .all(|&flag| !flag)
    );
    assert_caches(&mesh, false, true);

    let geometry = match mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("geometry after connectivity fallback failed: {err}"),
    };
    assert_eq!(geometry.face_areas(), &[0.5]);
    assert_eq!(geometry.face_normals(), &[[0.0, 0.0, 1.0]]);
    assert_eq!(geometry.vertex_normals().len(), vertex_count);
    for normal in &geometry.vertex_normals()[..3] {
        assert_eq!(*normal, [0.0, 0.0, 1.0]);
    }
    assert!(
        geometry.vertex_normals()[3..]
            .iter()
            .all(|normal| *normal == [0.0; 3])
    );
    assert_caches(&mesh, true, true);

    let empty = mesh
        .ray_trace(&[], &[])
        .expect("empty CPU query after fallback");
    assert_cpu_stats(empty.stats(), "empty query after connectivity fallback");
    assert_eq!(mesh.backend(), Backend::Cpu);
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    drop(mesh);
    drop(auto);

    // Positive twin: 3,200 faces need 6 * 3,200 = 19,200 connectivity
    // entries (300 blocks), exceeding the 256 cap but fitting the 2D grid.
    let Some(positive_ctx) = gpu_context_with_max_workgroups(Backend::Auto, 256) else {
        return;
    };
    let (vertices, faces) = grid(40);
    let mut positive_mesh = mesh_from_flat(&positive_ctx, &vertices, &faces);
    let positive = positive_mesh
        .connectivity()
        .expect("connectivity dispatch exceeding one dimension must fit the 2D grid")
        .clone();
    assert_eq!(positive_mesh.requested_backend(), Backend::Auto);
    assert_eq!(positive_mesh.backend(), positive_ctx.backend());
    let mut cpu_mesh = mesh_from_flat(&cpu_context(), &vertices, &faces);
    let cpu = cpu_mesh.connectivity().expect("CPU connectivity").clone();
    assert_eq!(positive, cpu, "2D grid connectivity mismatch");
}

#[test]
fn auto_gpu_geometry_falls_back_on_limit() {
    let _guard = HEAVY_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(auto) = gpu_context_with_max_workgroups(Backend::Auto, 1) else {
        return;
    };
    let vertex_count = 65;
    let data = huge_vertex_triangle_mesh(vertex_count);
    let mut mesh = match Mesh::from_mesh_data(&auto, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("auto huge vertex mesh failed: {err}"),
    };
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    assert!(matches!(mesh.backend(), Backend::Gpu(_)));
    assert_caches(&mesh, false, false);

    let geometry = match mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("auto geometry fallback must succeed on CPU: {err}"),
    };
    assert_eq!(geometry.face_areas(), &[0.5]);
    assert_eq!(geometry.face_normals(), &[[0.0, 0.0, 1.0]]);
    assert_eq!(geometry.vertex_normals().len(), vertex_count);
    assert_eq!(geometry.vertex_normals()[0], [0.0, 0.0, 1.0]);
    assert_eq!(geometry.vertex_normals()[1], [0.0, 0.0, 1.0]);
    assert_eq!(geometry.vertex_normals()[2], [0.0, 0.0, 1.0]);
    assert_eq!(mesh.num_faces(), 1);
    assert_eq!(mesh.num_vertices(), vertex_count);
    assert_eq!(mesh.requested_backend(), Backend::Auto);
    assert_eq!(mesh.backend(), Backend::Cpu, "sticky CPU fallback");
    assert_caches(&mesh, true, true);
    assert_eq!(
        mesh.connectivity()
            .expect("connectivity cached")
            .num_edges(),
        3
    );

    let empty = mesh
        .ray_trace(&[], &[])
        .expect("empty CPU query after geometry fallback");
    assert_cpu_stats(empty.stats(), "empty query after geometry fallback");
    drop(mesh);
    drop(auto);

    // Positive twin: 16,562 faces need 259 blocks, exceeding the 256 cap but
    // fitting the 2D grid.
    let Some(positive_ctx) = gpu_context_with_max_workgroups(Backend::Auto, 256) else {
        return;
    };
    let (vertices, faces) = grid(91);
    assert_eq!(faces.len() / 3, 16_562);
    let mut positive_mesh = mesh_from_flat(&positive_ctx, &vertices, &faces);
    let positive = positive_mesh
        .geometry()
        .expect("geometry dispatch exceeding one dimension must fit the 2D grid")
        .clone();
    assert_eq!(positive_mesh.requested_backend(), Backend::Auto);
    assert_eq!(positive_mesh.backend(), positive_ctx.backend());
    let mut cpu_mesh = mesh_from_flat(&cpu_context(), &vertices, &faces);
    let cpu = cpu_mesh.geometry().expect("CPU geometry").clone();
    assert_geometry_parity(&cpu, &positive, "2D grid geometry");
}

#[test]
fn gpu_geometry_and_connectivity_explicit_limit_errors_propagate() {
    let _guard = HEAVY_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(ctx) = gpu_context_with_max_workgroups(Backend::Gpu(AdapterPreference::Auto), 1)
    else {
        return;
    };
    let vertex_count = 65;
    let data = huge_vertex_triangle_mesh(vertex_count);
    let mut geometry_mesh = match Mesh::from_mesh_data(&ctx, data.clone()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("explicit huge vertex mesh failed: {err}"),
    };
    let result = geometry_mesh.geometry();
    let err = match result {
        Err(err) => err,
        Ok(_) => panic!("explicit geometry expected LimitExceeded, got Ok"),
    };
    assert!(
        matches!(err, WgMeshError::LimitExceeded(_)),
        "explicit geometry expected LimitExceeded, got {err:?}"
    );
    assert!(
        err.to_string().contains("grid capacity"),
        "geometry error must mention the grid capacity: {err}"
    );
    assert_eq!(geometry_mesh.backend(), ctx.backend());
    assert_eq!(geometry_mesh.requested_backend(), ctx.requested_backend());
    assert_eq!(geometry_mesh.num_vertices(), vertex_count);
    assert_caches(&geometry_mesh, false, false);

    let mut connectivity_mesh = match Mesh::from_mesh_data(&ctx, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("explicit huge vertex mesh failed: {err}"),
    };
    let result = connectivity_mesh.connectivity();
    let err = match result {
        Err(err) => err,
        Ok(_) => panic!("explicit connectivity expected LimitExceeded, got Ok"),
    };
    assert!(
        matches!(err, WgMeshError::LimitExceeded(_)),
        "explicit connectivity expected LimitExceeded, got {err:?}"
    );
    assert!(
        err.to_string().contains("grid capacity"),
        "connectivity error must mention the grid capacity: {err}"
    );
    assert_eq!(connectivity_mesh.backend(), ctx.backend());
    assert_eq!(
        connectivity_mesh.requested_backend(),
        ctx.requested_backend()
    );
    assert_eq!(connectivity_mesh.num_vertices(), vertex_count);
    assert_caches(&connectivity_mesh, false, false);
    drop(geometry_mesh);
    drop(connectivity_mesh);
    drop(ctx);

    // Positive twins on an explicit GPU context with a 256 cap.
    let Some(positive_ctx) =
        gpu_context_with_max_workgroups(Backend::Gpu(AdapterPreference::Auto), 256)
    else {
        return;
    };
    let (geometry_vertices, geometry_faces) = grid(91);
    let mut geometry_mesh = mesh_from_flat(&positive_ctx, &geometry_vertices, &geometry_faces);
    let positive_geometry = geometry_mesh
        .geometry()
        .expect("explicit geometry dispatch exceeding one dimension must fit the 2D grid")
        .clone();
    assert_eq!(
        geometry_mesh.requested_backend(),
        positive_ctx.requested_backend()
    );
    assert_eq!(geometry_mesh.backend(), positive_ctx.backend());
    let mut cpu_mesh = mesh_from_flat(&cpu_context(), &geometry_vertices, &geometry_faces);
    let cpu_geometry = cpu_mesh.geometry().expect("CPU geometry").clone();
    assert_geometry_parity(
        &cpu_geometry,
        &positive_geometry,
        "explicit 2D grid geometry",
    );

    let (connectivity_vertices, connectivity_faces) = grid(40);
    let mut connectivity_mesh =
        mesh_from_flat(&positive_ctx, &connectivity_vertices, &connectivity_faces);
    let positive_connectivity = connectivity_mesh
        .connectivity()
        .expect("explicit connectivity dispatch exceeding one dimension must fit the 2D grid")
        .clone();
    assert_eq!(
        connectivity_mesh.requested_backend(),
        positive_ctx.requested_backend()
    );
    assert_eq!(connectivity_mesh.backend(), positive_ctx.backend());
    let mut cpu_mesh = mesh_from_flat(&cpu_context(), &connectivity_vertices, &connectivity_faces);
    let cpu_connectivity = cpu_mesh.connectivity().expect("CPU connectivity").clone();
    assert_eq!(
        positive_connectivity, cpu_connectivity,
        "explicit 2D grid connectivity mismatch"
    );
}

#[cfg(feature = "xatlas")]
#[test]
fn robust_unwrap_extension_remains_reachable_and_valid() {
    let (flat_vertices, flat_faces) = cube();
    let vertices: Vec<[f32; 3]> = flat_vertices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|chunk| [chunk[0] - 0.5, chunk[1] - 0.5, chunk[2] - 0.5])
        .collect();
    let atlas = uv_unwrap_robust(&vertices, &flat_faces, 512).expect("robust UV unwrap");
    assert_eq!(atlas.indices.len(), flat_faces.len());
    assert_eq!(atlas.face_ids.len(), flat_faces.len() / 3);
    assert_eq!(atlas.uvs.len(), atlas.vertices.len());
    assert_eq!(atlas.vmapping.len(), atlas.vertices.len());
    assert!(atlas.chart_count >= 1, "chart count {}", atlas.chart_count);
    assert!(
        atlas.cluster_count >= 1,
        "cluster count {}",
        atlas.cluster_count
    );
    assert!(!atlas.clusters_fell_back);
    for uv in &atlas.uvs {
        for value in uv {
            assert!(value.is_finite());
            assert!((-1e-6..=1.0 + 1e-6).contains(value));
        }
    }
    for &index in &atlas.indices {
        assert!((index as usize) < atlas.vertices.len());
    }
    for &source in &atlas.vmapping {
        assert!((source as usize) < vertices.len());
    }
    let mut seen = vec![false; atlas.face_ids.len()];
    for &face_id in &atlas.face_ids {
        assert!((face_id as usize) < seen.len());
        seen[face_id as usize] = true;
    }
    assert!(seen.iter().all(|&present| present));

    let area_normals =
        area_weighted_vertex_normals(&vertices, &flat_faces).expect("area-weighted normals");
    assert_eq!(area_normals.len(), vertices.len());
    for normal in &area_normals {
        assert!(normal.iter().all(|value| value.is_finite()));
    }
    let welded_normals = welded_vertex_normals(&vertices, &flat_faces).expect("welded normals");
    assert_eq!(welded_normals.len(), vertices.len());
    for normal in &welded_normals {
        assert!(normal.iter().all(|value| value.is_finite()));
    }
}

#[test]
fn hostile_mesh_inputs_do_not_panic() {
    let ctx = cpu_context();
    let mut degenerate = match Mesh::from_mesh_data(&ctx, degenerate_mesh_data()) {
        Ok(mesh) => mesh,
        Err(err) => panic!("degenerate mesh failed: {err}"),
    };
    let charts_stats = degenerate
        .compute_charts(ComputeChartsOptions::default())
        .expect("charts on degenerate mesh");
    assert_cpu_stats(&charts_stats, "degenerate charts");
    let charts = degenerate.charts().expect("degenerate charts cached");
    assert_chart_invariants(charts, 3, "degenerate hostile");
    #[cfg(feature = "xatlas")]
    {
        let result = degenerate
            .uv_unwrap(UvUnwrapOptions::default())
            .expect("uv_unwrap on degenerate mesh");
        assert_uv_result_valid(&result, false, "degenerate uv_unwrap");
    }

    let far_vertices = [
        0.0, 0.0, 0.0, 1e12, 0.0, 0.0, 0.0, 1e12, 0.0, 1e12, 1e12, 0.0,
    ];
    let far_faces = [0, 1, 2, 1, 3, 2];
    let mut far = mesh_from_flat(&ctx, &far_vertices, &far_faces);
    match far.compute_charts(ComputeChartsOptions::default()) {
        Ok(stats) => {
            assert_cpu_stats(&stats, "far charts");
            assert_chart_invariants(far.charts().expect("far charts"), 2, "far hostile");
        }
        Err(WgMeshError::InvalidInput(message)) => {
            assert!(!message.message().is_empty());
            assert!(matches!(far.charts(), Err(WgMeshError::InvalidInput(_))));
        }
        Err(other) => panic!("unexpected far chart error: {other:?}"),
    }
    assert_eq!(far.backend(), Backend::Cpu);
}
