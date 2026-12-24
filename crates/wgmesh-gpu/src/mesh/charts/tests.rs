use std::f32::consts::PI;

use wgmesh_core::{ChartData, ComputeChartsOptions, MeshData, WgMeshError};

use super::preflight_chart_shape;
use crate::mesh::charts::GpuChartsResult;
use crate::mesh::{GpuExecutor, GpuMeshData, PassStats};
use crate::test_gpu::shared_gpu_context;
use crate::{BufferKind, BufferPool, GpuContext};

fn mesh(positions: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> MeshData {
    MeshData::new(positions, faces).expect("fixture mesh is valid")
}

fn single_triangle() -> MeshData {
    mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
}

fn coplanar_pair() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 3, 2]],
    )
}

fn folded_pair() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3]],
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
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
    )
}

fn tetra() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
}

fn grid() -> MeshData {
    let side = 3usize;
    let mut positions = Vec::new();
    for y in 0..side {
        for x in 0..side {
            positions.push([x as f32, y as f32, 0.0]);
        }
    }
    let mut faces = Vec::new();
    for y in 0..side - 1 {
        for x in 0..side - 1 {
            let v00 = (y * side + x) as u32;
            let v10 = v00 + 1;
            let v01 = v00 + side as u32;
            let v11 = v01 + 1;
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    mesh(positions, faces)
}

fn torus() -> MeshData {
    let major = 4usize;
    let minor = 4usize;
    let mut positions = Vec::new();
    for i in 0..major {
        let u = 2.0 * PI * i as f32 / major as f32;
        for j in 0..minor {
            let v = 2.0 * PI * j as f32 / minor as f32;
            let radius = 2.0 + v.cos();
            positions.push([radius * u.cos(), radius * u.sin(), v.sin()]);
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
            faces.push([a, b, d]);
            faces.push([a, d, c]);
        }
    }
    mesh(positions, faces)
}

fn disconnected_triangles() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
}

fn disconnected_pairs() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [4.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6]],
    )
}

fn non_manifold_edge() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
    )
}

fn degenerate_manifold_pair() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 3, 0]],
    )
}

fn two_zero_area_faces() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3]],
    )
}

fn coplanar_chain() -> MeshData {
    let sqrt3 = 3.0_f32.sqrt();
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [sqrt3, -1.0, 0.0],
            [sqrt3 / 2.0 - 0.25, -0.5 - sqrt3 / 4.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [3, 0, 4]],
    )
}

fn controlled_fold() -> MeshData {
    let sqrt3 = 3.0_f32.sqrt();
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            [0.0, -1.0, -sqrt3],
        ],
        vec![[0, 1, 2], [1, 0, 3], [3, 0, 4]],
    )
}

fn gpu_executor() -> Option<(GpuContext, GpuExecutor)> {
    let ctx = shared_gpu_context()?;
    let executor = GpuExecutor::new(&ctx).expect("executor");
    Some((ctx, executor))
}

fn run_gpu(
    executor: &mut GpuExecutor,
    data: &MeshData,
    options: &ComputeChartsOptions,
) -> GpuChartsResult {
    let gpu_mesh = executor.upload(data).expect("upload");
    executor
        .compute_charts(&gpu_mesh, options)
        .expect("gpu compute_charts")
}

fn cpu_charts(data: &MeshData, options: &ComputeChartsOptions) -> ChartData {
    wgmesh_cpu::charts::compute_charts(data, options).expect("cpu compute_charts")
}

fn assert_parity(
    executor: &mut GpuExecutor,
    name: &str,
    data: &MeshData,
    options: &ComputeChartsOptions,
) -> GpuChartsResult {
    let result = run_gpu(executor, data, options);
    let expected = cpu_charts(data, options);
    assert_eq!(result.charts(), &expected, "{name}: CPU/GPU chart mismatch");
    result
}

#[test]
fn single_triangle_parity_defaults() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let result = assert_parity(
        &mut executor,
        "single_triangle",
        &single_triangle(),
        &ComputeChartsOptions::default(),
    );
    assert_eq!(result.charts().chart_ids(), &[0]);
}

#[test]
fn coplanar_pair_parity_defaults() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let result = assert_parity(
        &mut executor,
        "coplanar_pair",
        &coplanar_pair(),
        &ComputeChartsOptions::default(),
    );
    assert_eq!(result.charts().chart_count(), 1);
}

#[test]
fn folded_pair_parity_defaults() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let _ = assert_parity(
        &mut executor,
        "folded_pair",
        &folded_pair(),
        &ComputeChartsOptions::default(),
    );
}

#[test]
fn cube_parity_defaults() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let _ = assert_parity(
        &mut executor,
        "cube",
        &cube(),
        &ComputeChartsOptions::default(),
    );
}

#[test]
fn tetra_parity_defaults() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let _ = assert_parity(
        &mut executor,
        "tetra",
        &tetra(),
        &ComputeChartsOptions::default(),
    );
}

#[test]
fn grid_parity_defaults() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let _ = assert_parity(
        &mut executor,
        "grid",
        &grid(),
        &ComputeChartsOptions::default(),
    );
}

#[test]
fn torus_parity_defaults() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let _ = assert_parity(
        &mut executor,
        "torus",
        &torus(),
        &ComputeChartsOptions::default(),
    );
}

#[test]
fn disconnected_pairs_parity_defaults() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let _ = assert_parity(
        &mut executor,
        "disconnected_pairs",
        &disconnected_pairs(),
        &ComputeChartsOptions::default(),
    );
}

#[test]
fn non_manifold_edge_parity_defaults() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let _ = assert_parity(
        &mut executor,
        "non_manifold_edge",
        &non_manifold_edge(),
        &ComputeChartsOptions::default(),
    );
}

#[test]
fn degenerate_pair_parity_defaults() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let _ = assert_parity(
        &mut executor,
        "degenerate_pair",
        &degenerate_manifold_pair(),
        &ComputeChartsOptions::default(),
    );
}

#[test]
fn two_zero_area_faces_parity_defaults_and_pi() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let data = two_zero_area_faces();
    let _ = assert_parity(
        &mut executor,
        "two_zero_area_faces/defaults",
        &data,
        &ComputeChartsOptions::default(),
    );
    let options = ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(PI);
    let result = assert_parity(&mut executor, "two_zero_area_faces/pi", &data, &options);
    assert_eq!(result.charts().chart_count(), 1);
}

#[test]
fn global_iterations_zero_matches_face_per_chart_exact() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let data = coplanar_pair();
    let options = ComputeChartsOptions::default().with_global_iterations(0);
    let result = assert_parity(&mut executor, "global_iterations_zero", &data, &options);
    let charts = result.charts();
    assert_eq!(charts.chart_ids(), &[0, 1]);
    assert_eq!(charts.vertex_map(), &[0, 1, 2, 1, 2, 3]);
    assert_eq!(charts.chart_faces(), &[0, 1, 2, 3, 5, 4]);
    assert_eq!(charts.chart_vertex_offset(), &[0, 3, 6]);
    assert_eq!(charts.chart_face_offset(), &[0, 1, 2]);
    assert_eq!(charts.chart_count(), 2);
}

#[test]
fn refine_iterations_zero_parity() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let data = controlled_fold();
    let options = ComputeChartsOptions::default()
        .with_threshold_cone_half_angle_rad(0.3)
        .with_global_iterations(1)
        .with_refine_iterations(0);
    let _ = assert_parity(&mut executor, "refine_iterations_zero", &data, &options);
}

#[test]
fn global_iterations_two_parity() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let data = cube();
    let options = ComputeChartsOptions::default().with_global_iterations(2);
    let first = assert_parity(&mut executor, "global_iterations_two", &data, &options);
    let second = assert_parity(
        &mut executor,
        "global_iterations_two_repeat",
        &data,
        &options,
    );
    assert_eq!(first.charts(), second.charts());
}

#[test]
fn threshold_zero_and_pi_parity() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let data = folded_pair();
    let zero = ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(0.0);
    let _ = assert_parity(&mut executor, "folded_pair/threshold_zero", &data, &zero);
    let pi = ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(PI);
    let _ = assert_parity(&mut executor, "folded_pair/threshold_pi", &data, &pi);
}

#[test]
fn weight_changes_parity_controlled_fixtures() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let fold = controlled_fold();
    let base_fold = ComputeChartsOptions::default()
        .with_threshold_cone_half_angle_rad(0.3)
        .with_global_iterations(1)
        .with_refine_iterations(1);
    for (name, options) in [
        ("smooth_zero", base_fold.with_smooth_strength(0.0)),
        ("smooth_mild", base_fold.with_smooth_strength(0.3)),
        ("smooth_strong", base_fold.with_smooth_strength(2.0)),
    ] {
        let _ = assert_parity(&mut executor, name, &fold, &options);
    }
    let pair = folded_pair();
    let base_pair = ComputeChartsOptions::default()
        .with_global_iterations(1)
        .with_refine_iterations(0);
    for (name, options) in [
        ("area_light", base_pair),
        ("area_heavy", base_pair.with_area_penalty_weight(1.0)),
    ] {
        let _ = assert_parity(&mut executor, name, &pair, &options);
    }
    let chain = coplanar_chain();
    for (name, options) in [
        (
            "ratio_zero",
            base_pair.with_perimeter_area_ratio_weight(0.0),
        ),
        (
            "ratio_heavy",
            base_pair.with_perimeter_area_ratio_weight(2.0),
        ),
    ] {
        let _ = assert_parity(&mut executor, name, &chain, &options);
    }
}

#[test]
fn manifold_zero_shortcut_exact_chart_mesh_ordering() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let disconnected = disconnected_triangles();
    let result = assert_parity(
        &mut executor,
        "disconnected_triangles",
        &disconnected,
        &ComputeChartsOptions::default(),
    );
    let charts = result.charts();
    assert_eq!(charts.chart_ids(), &[0, 1]);
    assert_eq!(charts.vertex_map(), &[0, 1, 2, 3, 4, 5]);
    assert_eq!(charts.chart_faces(), &[0, 1, 2, 3, 4, 5]);
    assert_eq!(charts.chart_vertex_offset(), &[0, 3, 6]);
    assert_eq!(charts.chart_face_offset(), &[0, 1, 2]);

    let fan = non_manifold_edge();
    let fan_result = assert_parity(
        &mut executor,
        "non_manifold_fan",
        &fan,
        &ComputeChartsOptions::default(),
    );
    let fan_charts = fan_result.charts();
    assert_eq!(fan_charts.chart_ids(), &[0, 1, 2]);
    assert_eq!(fan_charts.vertex_map(), &[0, 1, 2, 0, 1, 3, 0, 1, 4]);
    assert_eq!(fan_charts.chart_faces(), &[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(fan_charts.chart_vertex_offset(), &[0, 3, 6, 9]);
    assert_eq!(fan_charts.chart_face_offset(), &[0, 1, 2, 3]);
}

#[test]
fn empty_face_mesh_returns_empty_with_zero_passes() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let data = mesh(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], Vec::new());
    let result = run_gpu(&mut executor, &data, &ComputeChartsOptions::default());
    let charts = result.charts();
    assert!(charts.is_empty());
    assert_eq!(charts.num_faces(), 0);
    assert_eq!(charts.chart_count(), 0);
    assert_eq!(charts.chart_vertex_offset(), &[0]);
    assert_eq!(charts.chart_face_offset(), &[0]);
    assert!(charts.chart_ids().is_empty());
    assert!(charts.vertex_map().is_empty());
    assert!(charts.chart_faces().is_empty());
    assert_eq!(result.passes(), PassStats::default());
    assert_eq!(result.passes().stages(), 0);
    assert_eq!(result.passes().dispatches(), 0);
}

#[test]
fn repeat_calls_are_deterministic() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let data = torus();
    let options = ComputeChartsOptions::default();
    let gpu_mesh = executor.upload(&data).expect("upload");
    let first = executor
        .compute_charts(&gpu_mesh, &options)
        .expect("first charts");
    let second = executor
        .compute_charts(&gpu_mesh, &options)
        .expect("second charts");
    assert_eq!(first.charts(), second.charts());
}

#[test]
fn result_accessors_and_pass_counts() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let data = cube();
    let options = ComputeChartsOptions::default();
    let result = run_gpu(&mut executor, &data, &options);
    let expected = cpu_charts(&data, &options);
    assert_eq!(result.charts(), &expected);
    assert_eq!(result.charts().num_faces(), 12);
    let passes = result.passes();
    assert!(passes.stages() > 0, "non-empty mesh must record stages");
    assert!(
        passes.dispatches() >= passes.stages(),
        "each stage issues at least one dispatch: {passes:?}"
    );
    let (charts, split_passes) = result.into_parts();
    assert_eq!(&charts, &expected);
    assert_eq!(split_passes, passes);
}

#[test]
fn invalid_options_are_rejected() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let data = single_triangle();
    let gpu_mesh = executor.upload(&data).expect("upload");
    let cases = [
        ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(f32::NAN),
        ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(-0.1),
        ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(PI + 0.1),
        ComputeChartsOptions::default().with_smooth_strength(f32::NAN),
        ComputeChartsOptions::default().with_smooth_strength(-1.0),
        ComputeChartsOptions::default().with_area_penalty_weight(f32::INFINITY),
        ComputeChartsOptions::default().with_perimeter_area_ratio_weight(-0.001),
    ];
    for options in cases {
        let err = executor
            .compute_charts(&gpu_mesh, &options)
            .expect_err("invalid options must fail");
        assert!(
            matches!(err, WgMeshError::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }
}

#[test]
fn faces_without_vertices_are_rejected() {
    let Some((ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let positions = pool.upload(&[0u32]).expect("positions");
    let faces = pool.upload(&[[0u32, 1, 2, 0]]).expect("faces");
    let gpu_mesh =
        GpuMeshData::from_buffers(positions.clone(), faces.clone(), 0, 1).expect("from_buffers");
    let err = executor
        .compute_charts(&gpu_mesh, &ComputeChartsOptions::default())
        .expect_err("faces without vertices must fail");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    pool.release(BufferKind::Storage, positions);
    pool.release(BufferKind::Storage, faces);
}

#[test]
fn preflight_chart_shape_reports_limits_and_invalid_input() {
    let limits = wgpu::Limits {
        max_compute_workgroups_per_dimension: 1,
        ..wgpu::Limits::default()
    };
    let err = preflight_chart_shape(100, 10, &limits).expect_err("workgroup limit");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)), "{err}");
    let err = preflight_chart_shape(1, 0, &limits).expect_err("no vertices");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    let unlimited = wgpu::Limits::default();
    let err = preflight_chart_shape(u32::MAX, 10, &unlimited).expect_err("face overflow");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)), "{err}");
    let err =
        preflight_chart_shape(1, i32::MAX as u32 + 1, &unlimited).expect_err("vertex overflow");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)), "{err}");
}

#[test]
fn disconnected_pairs_matches_cpu() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let _ = assert_parity(
        &mut executor,
        "disconnected_pairs_again",
        &disconnected_pairs(),
        &ComputeChartsOptions::default(),
    );
}

#[test]
fn two_components_parity_refine_enabled() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let options = ComputeChartsOptions::default()
        .with_global_iterations(1)
        .with_refine_iterations(4);
    let _ = assert_parity(
        &mut executor,
        "disconnected_pairs_refine",
        &disconnected_pairs(),
        &options,
    );
}

#[test]
fn grid_refine_iterations_one_parity() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let options = ComputeChartsOptions::default().with_refine_iterations(1);
    let _ = assert_parity(&mut executor, "grid_refine_one", &grid(), &options);
}

#[test]
fn shader_source_parses_and_validates() {
    let source = super::chart_source();
    let module = match wgpu::naga::front::wgsl::parse_str(source) {
        Ok(module) => module,
        Err(err) => panic!("WGSL parse error: {}", err.emit_to_string(source)),
    };
    let mut validator = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    );
    if let Err(err) = validator.validate(&module) {
        panic!("WGSL validation error: {}", err.emit_to_string(source));
    }
}
