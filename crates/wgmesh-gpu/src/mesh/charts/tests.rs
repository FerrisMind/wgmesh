use std::f32::consts::PI;

use wgmesh_core::{ChartData, ComputeChartsOptions, MeshData, WgMeshError, cu_math::rsqrtf};

use super::preflight_chart_shape;
use crate::mesh::charts::GpuChartsResult;
use crate::mesh::{GpuExecutor, GpuMeshData, PassStats};
use crate::tests::gpu::shared_gpu_context;
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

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
fn default_chart_stage_count_is_bounded() {
    let Some((_ctx, mut executor)) = gpu_executor() else {
        return;
    };
    let data = cube();
    let options = ComputeChartsOptions::default();
    let result = run_gpu(&mut executor, &data, &options);
    let passes = result.passes();
    let outer = options.global_iterations() as usize;
    let refine_iterations = options.refine_iterations() as usize;
    let refine = refine_iterations * outer;
    let face_count = result.charts().num_faces();
    let stages = passes.stages() as usize;
    let dispatches = passes.dispatches() as usize;
    // Each submit records one stage. The cube's shared connectivity/geometry
    // builders record BUILD_STAGES; init iota, final mesh and final keys add
    // FIXED_STAGES outside the outer loop. Each of the `global_iterations`
    // outer loop bodies adds FIXED_STAGES_PER_OUTER (DSU parent init and
    // assign roots), one stage per `refine_iterations`, and both loops below.
    // A collapse iteration that continues submits header, body, tail and remap
    // (COLLAPSE_SUBMITS_PER_ITERATION); a collapse or DSU iteration that
    // continues strictly lowers the chart count, so each runs at most
    // `face_count` iterations within an outer body. Unbatched, a refine
    // iteration records 9 stages.
    const BUILD_STAGES: usize = 20;
    const FIXED_STAGES: usize = 3;
    const FIXED_STAGES_PER_OUTER: usize = 2;
    const COLLAPSE_SUBMITS_PER_ITERATION: usize = 4;
    const DSU_SUBMITS_PER_ITERATION: usize = 1;
    let collapse_iterations = face_count;
    let dsu_iterations = face_count;
    let bound = BUILD_STAGES
        + FIXED_STAGES
        + outer
            * (FIXED_STAGES_PER_OUTER
                + refine_iterations
                + collapse_iterations * COLLAPSE_SUBMITS_PER_ITERATION
                + dsu_iterations * DSU_SUBMITS_PER_ITERATION);
    assert!(
        stages <= bound,
        "chart stages {stages} exceed bound {bound}: {passes:?}"
    );
    assert!(stages > refine);
    assert!(dispatches >= stages);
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
        max_compute_workgroups_per_dimension: 2,
        ..wgpu::Limits::default()
    };
    assert_eq!(
        preflight_chart_shape(85, 10, &limits).expect("n * n block boundary"),
        255
    );
    let err = preflight_chart_shape(86, 10, &limits).expect_err("workgroup limit");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)), "{err}");
    assert!(
        err.to_string().contains("2x2"),
        "error must mention the grid capacity: {err}"
    );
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
    assert!(
        source.starts_with(crate::mesh::exact_math::exact_math_source()),
        "chart shader must prepend the shared exact math fragment"
    );
    assert!(
        source.contains("bitcast<u32>(params.f3)"),
        "chart shader must load its runtime zero word from the uniform"
    );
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

const PROBE_ARITHMETIC_WGSL: &str = r#"
@compute @workgroup_size(64)
fn chart_probe_arithmetic(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.n) {
        return;
    }
    let x0 = chart_areas[index * 4u];
    let x1 = chart_areas[index * 4u + 1u];
    let x2 = chart_areas[index * 4u + 2u];
    let x3 = chart_areas[index * 4u + 3u];
    let base = params.n * 4u + index * 15u;
    chart_areas[base] = chart_fma(x0, x1, x2);
    chart_areas[base + 1u] = chart_rsqrt_cu(x0);
    chart_areas[base + 2u] = chart_acos_cu(x0);
    let sc = chart_sincos_cu(x0);
    chart_areas[base + 3u] = sc.x;
    chart_areas[base + 4u] = sc.y;
    chart_areas[base + 5u] = chart_sqrt_corrected(x0);
    chart_areas[base + 6u] = chart_div(x0, x1);
    let v = vec3<f32>(x0, x1, x2);
    let w = vec3<f32>(x1, x2, x3);
    chart_areas[base + 7u] = chart_dot3(v, w);
    chart_areas[base + 8u] = chart_length3(v);
    let nr = chart_normalize_rsqrt(v);
    chart_areas[base + 9u] = nr.x;
    chart_areas[base + 10u] = nr.y;
    chart_areas[base + 11u] = nr.z;
    let nd = chart_normalize_div(v);
    chart_areas[base + 12u] = nd.x;
    chart_areas[base + 13u] = nd.y;
    chart_areas[base + 14u] = nd.z;
}
"#;

const PROBE_OUTPUTS: usize = 15;

fn assert_bits(label: &str, actual: f32, expected: f32) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{label}: actual {actual} bits 0x{:08x} != expected {expected} bits 0x{:08x}",
        actual.to_bits(),
        expected.to_bits()
    );
}

fn ref_fmin(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else {
        a.min(b)
    }
}

fn ref_fmax(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else {
        a.max(b)
    }
}

fn ref_acos_cu(value: f32) -> f32 {
    let x = ref_fmax(ref_fmin(value, 1.0), -1.0);
    let ax = x.abs();
    let t = (-ax).mul_add(0.5, 0.5);
    let r = rsqrtf(t);
    let y = t * r;
    let rh = r * 0.5;
    let mut s = (-y).mul_add(rh, 0.5);
    s = y.mul_add(s, y);
    let cutoff = f32::from_bits(0x3f0f_5c29);
    let mut u = if ax != 1.0 { s } else { 0.0 };
    if ax <= cutoff {
        u = ax;
    }
    u = f32::from_bits((u.to_bits() & 0x7fff_ffff) | (x.to_bits() & 0x8000_0000));
    let z = u * u;
    let mut p = f32::from_bits(0x3d10_ecef);
    p = z.mul_add(p, f32::from_bits(0x3c8b_1abb));
    p = z.mul_add(p, f32::from_bits(0x3cfc_028c));
    p = z.mul_add(p, f32::from_bits(0x3d37_2139));
    p = z.mul_add(p, f32::from_bits(0x3d99_93db));
    p = z.mul_add(p, f32::from_bits(0x3e2a_aac6));
    let phi = u.mul_add(z * p, u);
    let mut res = if ax > cutoff { phi } else { -phi };
    if x <= cutoff {
        res = f32::from_bits(0x3fd7_74eb).mul_add(f32::from_bits(0x3f6e_e581), res);
    }
    if ax > cutoff {
        res = res + res;
    }
    res
}

fn ref_round_ties_even_i32(x: f32) -> i32 {
    let rounded_down = x.floor();
    let frac = x - rounded_down;
    let mut result = rounded_down;
    if frac > 0.5 {
        result = rounded_down + 1.0;
    } else if frac == 0.5 {
        let integer = rounded_down as i32;
        if (integer & 1) != 0 {
            result = rounded_down + 1.0;
        }
    }
    result as i32
}

fn ref_sincos_poly(j: i32, r: f32, r2: f32) -> f32 {
    let odd = (j & 1) != 0;
    let neg = (j & 2) != 0;
    let out = if !odd {
        let mut p = f32::from_bits(0xb94d_4153);
        p = r2.mul_add(p, f32::from_bits(0x3c08_85e4));
        p = r2.mul_add(p, f32::from_bits(0xbe2a_aaa8));
        p.mul_add(r * r2, r)
    } else {
        let mut p = r2.mul_add(f32::from_bits(0x37cb_ac00), f32::from_bits(0xbab6_07ed));
        p = r2.mul_add(p, f32::from_bits(0x3d2a_aabb));
        p = r2.mul_add(p, f32::from_bits(0xbeff_ffff));
        p.mul_add(r2, 1.0)
    };
    if neg { -out } else { out }
}

fn ref_sincos_cu(x: f32) -> (f32, f32) {
    let scaled = x * f32::from_bits(0x3f22_f983);
    let j = ref_round_ties_even_i32(scaled);
    let jf = j as f32;
    let mut r = jf.mul_add(f32::from_bits(0xbfc9_0fda), x);
    r = jf.mul_add(f32::from_bits(0xb3a2_2168), r);
    r = jf.mul_add(f32::from_bits(0xa7c2_34c5), r);
    let r2 = r * r;
    (ref_sincos_poly(j, r, r2), ref_sincos_poly(j + 1, r, r2))
}

fn ref_norm2(v: [f32; 3]) -> f32 {
    let yy = v[1] * v[1];
    let t = v[0].mul_add(v[0], yy);
    v[2].mul_add(v[2], t)
}

fn ref_dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let yy = a[1] * b[1];
    let p = a[0].mul_add(b[0], yy);
    a[2].mul_add(b[2], p)
}

fn ref_length3(delta: [f32; 3]) -> f32 {
    ref_norm2(delta).sqrt()
}

fn ref_normalize_rsqrt(v: [f32; 3]) -> [f32; 3] {
    let n2 = ref_norm2(v);
    if n2.is_finite() && n2 > 0.0 {
        let inv = rsqrtf(n2);
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 0.0, 0.0]
    }
}

fn ref_normalize_div(v: [f32; 3]) -> [f32; 3] {
    let norm = ref_norm2(v).sqrt();
    if norm.is_finite() && norm > 0.0 {
        [v[0] / norm, v[1] / norm, v[2] / norm]
    } else {
        [0.0, 0.0, 0.0]
    }
}

struct ProbeRng(u64);

impl ProbeRng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 16) as u32
    }

    fn next_range(&mut self, lo: f32, hi: f32) -> f32 {
        let unit = (self.next_u32() as f64) / (u32::MAX as f64);
        lo + (hi - lo) * (unit as f32)
    }
}

fn run_arithmetic_probe_batch(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    pipeline: &wgpu::ComputePipeline,
    layout: &wgpu::BindGroupLayout,
    cases: &[[f32; 4]],
) -> Vec<[f32; PROBE_OUTPUTS]> {
    assert!(!cases.is_empty());
    let count = cases.len();
    let params = super::ChartsParams {
        n: count as u32,
        a: 0,
        b: 0,
        c: 0,
        f0: 0.0,
        f1: 0.0,
        f2: 0.0,
        f3: 0.0,
    };
    let mut data = Vec::with_capacity(count * 19);
    for case in cases {
        data.extend_from_slice(case);
    }
    data.resize(count * 19, 0.0);
    let device = ctx.device().expect("device");
    let queue = ctx.queue().expect("queue");
    let uniform = pool.upload_uniform(&params).expect("probe uniform");
    let storage = pool.upload::<f32>(&data).expect("probe storage");
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wgmesh-chart-arithmetic-probe"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 32,
                resource: storage.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wgmesh-chart-arithmetic-probe"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgmesh-chart-arithmetic-probe"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
    }
    let _ = queue.submit([encoder.finish()]);
    let output = pool
        .readback::<f32>(&storage, data.len())
        .expect("probe readback");
    pool.release(BufferKind::Uniform, uniform);
    pool.release(BufferKind::Storage, storage);
    let base = count * 4;
    (0..count)
        .map(|index| {
            let mut row = [0.0_f32; PROBE_OUTPUTS];
            row.copy_from_slice(
                &output[base + index * PROBE_OUTPUTS..base + (index + 1) * PROBE_OUTPUTS],
            );
            row
        })
        .collect()
}

#[test]
fn gpu_chart_arithmetic_matches_cuda_reference() {
    let Some(ctx) = shared_gpu_context() else {
        return;
    };
    let device = ctx.device().expect("device");
    let mut cache = PipelineCache::new(device);
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let source = format!("{}\n{}", super::chart_source(), PROBE_ARITHMETIC_WGSL);
    let specs = [BindingSpec::uniform(0), BindingSpec::storage(32)];
    let layout = cache.bind_group_layout(&specs).expect("probe layout");
    let pipeline = cache
        .compute_pipeline(&source, "chart_probe_arithmetic", &specs)
        .expect("probe pipeline");

    let mut rng = ProbeRng(0x9e37_79b9_7f4a_7c15);
    let mut cases = Vec::new();
    let fused_a = f32::from_bits(0x3f80_0800);
    cases.push([fused_a, fused_a, -1.0, 0.25]);
    for _ in 0..96 {
        let x0 = rng.next_range(0.25, 8.0);
        let x1 = rng.next_range(-8.0, 8.0);
        let x2 = -(x0 * x1);
        let x3 = rng.next_range(-8.0, 8.0);
        cases.push([x0, x1, x2, x3]);
    }
    for case in [
        [1.0_f32, 2.0, -3.0, 4.0],
        [0.25, 0.5, 1.5, -2.5],
        [3.0e30, 1.0, -3.0e30, 1.0],
    ] {
        cases.push([case[0].abs(), case[1].max(0.5), case[2], case[3]]);
    }
    let outputs = run_arithmetic_probe_batch(&ctx, &mut pool, &pipeline, &layout, &cases);
    for (index, (input, output)) in cases.iter().zip(&outputs).enumerate() {
        assert_bits(
            &format!("fma[{index}]"),
            output[0],
            input[0].mul_add(input[1], input[2]),
        );
        assert_bits(&format!("sqrt[{index}]"), output[5], input[0].sqrt());
        assert_bits(&format!("div[{index}]"), output[6], input[0] / input[1]);
        let v = [input[0], input[1], input[2]];
        let w = [input[1], input[2], input[3]];
        assert_bits(&format!("dot3[{index}]"), output[7], ref_dot3(v, w));
        assert_bits(&format!("length3[{index}]"), output[8], ref_length3(v));
        let nr = ref_normalize_rsqrt(v);
        let nd = ref_normalize_div(v);
        for (component, expected) in nr.iter().enumerate() {
            assert_bits(
                &format!("normalize_rsqrt[{index}][{component}]"),
                output[9 + component],
                *expected,
            );
        }
        for (component, expected) in nd.iter().enumerate() {
            assert_bits(
                &format!("normalize_div[{index}][{component}]"),
                output[12 + component],
                *expected,
            );
        }
    }

    let fma_edge_cases: [[u32; 3]; 10] = [
        [0xbf7f_ffff, 0x3f00_0000, 0x3f00_0000],
        [0xb935_04f2, 0x4535_04f2, 0x3f00_0000],
        [0x3935_04f2, 0x33d9_c59e, 0x3935_04f2],
        [0x32ff_ffff, 0x3d10_ecef, 0x3c8b_1abb],
        [0x32ff_ffff, 0x3c8b_1abc, 0x3cfc_028c],
        [0x32ff_ffff, 0x3cfc_028c, 0x3d37_2139],
        [0x32ff_ffff, 0x3d37_2139, 0x3d99_93db],
        [0x32ff_ffff, 0x3d99_93db, 0x3e2a_aac6],
        [0xb935_04f3, 0x31aa_aac5, 0xb935_04f3],
        [0x3fd7_74eb, 0x3f6e_e581, 0xb935_04f3],
    ];
    let fma_edge_inputs: Vec<[f32; 4]> = fma_edge_cases
        .iter()
        .map(|bits| {
            [
                f32::from_bits(bits[0]),
                f32::from_bits(bits[1]),
                f32::from_bits(bits[2]),
                0.0,
            ]
        })
        .collect();
    let outputs = run_arithmetic_probe_batch(&ctx, &mut pool, &pipeline, &layout, &fma_edge_inputs);
    for (index, (input, output)) in fma_edge_inputs.iter().zip(&outputs).enumerate() {
        assert_bits(
            &format!("fma_edge[{index}]"),
            output[0],
            input[0].mul_add(input[1], input[2]),
        );
    }

    let mut rsqrt_bits = vec![
        0x0000_0000u32,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0x7fff_ffff,
        0x7f7f_ffff,
        0x0080_0000,
        0x0000_0001,
        0x007f_ffff,
        0x3f80_0000,
        0x4000_0000,
        0x3f00_0000,
        0x3f7f_ffff,
        0x3f80_0001,
        0x3fff_ffff,
        0x0000_0002,
        0x3300_0000,
        0x0000_0003,
        0x0040_0000,
        0x7f00_0000,
        0x8000_0001,
        0x8040_0000,
    ];
    for exp in 1..=254u32 {
        for segment in 0..64u32 {
            let low = rng.next_u32() & 0x1ffff;
            rsqrt_bits.push((exp << 23) | (segment << 17) | low);
        }
    }
    let rsqrt_cases: Vec<[f32; 4]> = rsqrt_bits
        .iter()
        .map(|&bits| [f32::from_bits(bits), 1.0, 0.0, 0.0])
        .collect();
    let outputs = run_arithmetic_probe_batch(&ctx, &mut pool, &pipeline, &layout, &rsqrt_cases);
    for (index, (input, output)) in rsqrt_cases.iter().zip(&outputs).enumerate() {
        assert_bits(
            &format!("rsqrt[{index}] input=0x{:08x}", input[0].to_bits()),
            output[1],
            rsqrtf(input[0]),
        );
        let value = input[0];
        if value.is_finite() && value > 0.0 {
            assert_bits(
                &format!("sqrt[{index}] input=0x{:08x}", value.to_bits()),
                output[5],
                value.sqrt(),
            );
        }
    }

    let mut acos_cases = vec![
        [-2.0_f32, 1.0, 0.0, 0.0],
        [-1.0, 1.0, 0.0, 0.0],
        [-0.999_999_94, 1.0, 0.0, 0.0],
        [-f32::from_bits(0x3f0f_5c29), 1.0, 0.0, 0.0],
        [-f32::from_bits(0x3f0f_5c29), 1.0, 0.0, 0.0],
        [-0.5, 1.0, 0.0, 0.0],
        [-0.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0e-30, 1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0, 0.0],
        [f32::from_bits(0x3f0f_5c29), 1.0, 0.0, 0.0],
        [0.560_000_06, 1.0, 0.0, 0.0],
        [0.999_999_9, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0, 0.0],
        [f32::NAN, 1.0, 0.0, 0.0],
        [f32::INFINITY, 1.0, 0.0, 0.0],
        [f32::NEG_INFINITY, 1.0, 0.0, 0.0],
    ];
    for _ in 0..256 {
        let value = rng.next_range(-1.1, 1.1);
        acos_cases.push([value, 1.0, 0.0, 0.0]);
    }
    let outputs = run_arithmetic_probe_batch(&ctx, &mut pool, &pipeline, &layout, &acos_cases);
    for (index, (input, output)) in acos_cases.iter().zip(&outputs).enumerate() {
        assert_bits(
            &format!("acos[{index}] input=0x{:08x}", input[0].to_bits()),
            output[2],
            ref_acos_cu(input[0]),
        );
    }

    let mut sincos_cases = vec![
        [0.0_f32, 0.0, 0.0, 0.0],
        [-0.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0, 0.0],
        [-0.5, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [std::f32::consts::PI, 0.0, 0.0, 0.0],
        [-std::f32::consts::PI, 0.0, 0.0, 0.0],
        [std::f32::consts::FRAC_PI_2, 0.0, 0.0, 0.0],
        [-std::f32::consts::FRAC_PI_2, 0.0, 0.0, 0.0],
        [105_614.0, 0.0, 0.0, 0.0],
        [-105_614.0, 0.0, 0.0, 0.0],
    ];
    for _ in 0..512 {
        let value = rng.next_range(-1000.0, 1000.0);
        sincos_cases.push([value, 0.0, 0.0, 0.0]);
    }
    let outputs = run_arithmetic_probe_batch(&ctx, &mut pool, &pipeline, &layout, &sincos_cases);
    for (index, (input, output)) in sincos_cases.iter().zip(&outputs).enumerate() {
        let (sin_expected, cos_expected) = ref_sincos_cu(input[0]);
        assert_bits(
            &format!("sin[{index}] input=0x{:08x}", input[0].to_bits()),
            output[3],
            sin_expected,
        );
        assert_bits(
            &format!("cos[{index}] input=0x{:08x}", input[0].to_bits()),
            output[4],
            cos_expected,
        );
    }
}
