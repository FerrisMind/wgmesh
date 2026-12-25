use std::f32::consts::PI;

use wgmesh_core::{ChartData, ComputeChartsOptions, MeshData, WgMeshError};
use wgmesh_cpu::charts::compute_charts;

fn mesh(positions: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> MeshData {
    MeshData::new(positions, faces).expect("fixture mesh is valid")
}

fn compute(data: &MeshData, options: &ComputeChartsOptions) -> ChartData {
    let result = compute_charts(data, options).expect("compute_charts succeeds");
    assert_consistent(&result);
    result
}

fn assert_consistent(data: &ChartData) {
    let chart_count = data.chart_count() as usize;
    assert_eq!(data.chart_vertex_offset().len(), chart_count + 1);
    assert_eq!(data.chart_face_offset().len(), chart_count + 1);
    assert_eq!(data.chart_faces().len(), data.chart_ids().len() * 3);
    assert_eq!(
        *data.chart_vertex_offset().last().expect("offset") as usize,
        data.vertex_map().len()
    );
    assert_eq!(
        *data.chart_face_offset().last().expect("offset") as usize,
        data.chart_ids().len()
    );
    assert!(
        data.chart_vertex_offset()
            .windows(2)
            .all(|pair| pair[0] <= pair[1])
    );
    assert!(
        data.chart_face_offset()
            .windows(2)
            .all(|pair| pair[0] <= pair[1])
    );
    let mut seen = vec![false; chart_count];
    for &chart in data.chart_ids() {
        assert!(chart < data.chart_count());
        seen[chart as usize] = true;
    }
    assert!(
        seen.iter().all(|&present| present),
        "chart ids must be contiguous 0..chart_count"
    );
    for chart in 0..chart_count {
        let face_start = data.chart_face_offset()[chart] as usize;
        let face_end = data.chart_face_offset()[chart + 1] as usize;
        let vertex_start = data.chart_vertex_offset()[chart] as usize;
        let vertex_end = data.chart_vertex_offset()[chart + 1] as usize;
        let expected_faces = data
            .chart_ids()
            .iter()
            .filter(|&&id| id as usize == chart)
            .count();
        assert_eq!(face_end - face_start, expected_faces);
        let ranks = &data.chart_faces()[face_start * 3..face_end * 3];
        for &rank in ranks {
            assert!(rank as usize >= vertex_start && (rank as usize) < vertex_end);
        }
        let source_vertices = &data.vertex_map()[vertex_start..vertex_end];
        assert!(
            source_vertices.windows(2).all(|pair| pair[0] < pair[1]),
            "chart vertex map must be strictly ascending source vertex ids"
        );
    }
    let rebuilt = ChartData::new(
        data.chart_ids().to_vec(),
        data.vertex_map().to_vec(),
        data.chart_faces().to_vec(),
        data.chart_vertex_offset().to_vec(),
        data.chart_face_offset().to_vec(),
        data.chart_count(),
    )
    .expect("computed chart data validates");
    assert_eq!(&rebuilt, data);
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

fn grid_side(side: usize) -> MeshData {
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
            let radius = 2.0 + 1.0 * v.cos();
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

fn assert_expected(
    data: &ChartData,
    chart_ids: &[u32],
    vertex_map: &[u32],
    chart_faces: &[u32],
    vertex_offset: &[u32],
    face_offset: &[u32],
    chart_count: u32,
) {
    assert_eq!(data.chart_ids(), chart_ids);
    assert_eq!(data.vertex_map(), vertex_map);
    assert_eq!(data.chart_faces(), chart_faces);
    assert_eq!(data.chart_vertex_offset(), vertex_offset);
    assert_eq!(data.chart_face_offset(), face_offset);
    assert_eq!(data.chart_count(), chart_count);
    assert_eq!(data.num_faces(), chart_ids.len());
    assert_eq!(data.is_empty(), chart_ids.is_empty());
}

#[test]
fn empty_mesh_returns_empty_chart_data() {
    let data = mesh(Vec::new(), Vec::new());
    let charts = compute(&data, &ComputeChartsOptions::default());
    assert!(charts.is_empty());
    assert_eq!(charts.num_faces(), 0);
    assert_eq!(charts.chart_count(), 0);
    assert_eq!(charts.chart_vertex_offset(), &[0]);
    assert_eq!(charts.chart_face_offset(), &[0]);
    assert!(charts.chart_ids().is_empty());
    assert!(charts.vertex_map().is_empty());
    assert!(charts.chart_faces().is_empty());
}

#[test]
fn empty_faces_with_positions_returns_empty_chart_data() {
    let data = mesh(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], Vec::new());
    let charts = compute(&data, &ComputeChartsOptions::default());
    assert!(charts.is_empty());
    assert_eq!(charts.chart_count(), 0);
    assert_eq!(charts.chart_vertex_offset(), &[0]);
    assert_eq!(charts.chart_face_offset(), &[0]);
}

#[test]
fn single_triangle_chart_mesh_exact() {
    let data = single_triangle();
    let charts = compute(&data, &ComputeChartsOptions::default());
    assert_expected(&charts, &[0], &[0, 1, 2], &[0, 1, 2], &[0, 3], &[0, 1], 1);
}

#[test]
fn single_triangle_corner_order_preserved_in_chart_faces() {
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[2, 0, 1]],
    );
    let charts = compute(&data, &ComputeChartsOptions::default());
    assert_expected(&charts, &[0], &[0, 1, 2], &[2, 0, 1], &[0, 3], &[0, 1], 1);
}

#[test]
fn coplanar_pair_merges_to_one_chart_exact() {
    let data = coplanar_pair();
    let charts = compute(&data, &ComputeChartsOptions::default());
    assert_expected(
        &charts,
        &[0, 0],
        &[0, 1, 2, 3],
        &[0, 1, 2, 1, 3, 2],
        &[0, 4],
        &[0, 2],
        1,
    );
}

#[test]
fn folded_pair_keeps_two_charts_exact() {
    let data = folded_pair();
    let options = ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(0.5);
    let charts = compute(&data, &options);
    assert_expected(
        &charts,
        &[0, 1],
        &[0, 1, 2, 0, 1, 3],
        &[0, 1, 2, 4, 3, 5],
        &[0, 3, 6],
        &[0, 1, 2],
        2,
    );
}

#[test]
fn folded_pair_merges_at_threshold_pi_exact() {
    let data = folded_pair();
    let options = ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(PI);
    let charts = compute(&data, &options);
    assert_expected(
        &charts,
        &[0, 0],
        &[0, 1, 2, 3],
        &[0, 1, 2, 1, 0, 3],
        &[0, 4],
        &[0, 2],
        1,
    );
}

#[test]
fn folded_pair_threshold_zero_keeps_two_charts_exact() {
    let data = folded_pair();
    let options = ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(0.0);
    let charts = compute(&data, &options);
    assert_expected(
        &charts,
        &[0, 1],
        &[0, 1, 2, 0, 1, 3],
        &[0, 1, 2, 4, 3, 5],
        &[0, 3, 6],
        &[0, 1, 2],
        2,
    );
}

#[test]
fn coplanar_pair_threshold_just_below_cost_skips_collapse() {
    let data = coplanar_pair();
    let below_cost = f32::from_bits(0.1_f32.to_bits() - 1);
    let options = ComputeChartsOptions::default()
        .with_threshold_cone_half_angle_rad(below_cost)
        .with_refine_iterations(0);
    let charts = compute(&data, &options);
    assert_expected(
        &charts,
        &[0, 1],
        &[0, 1, 2, 1, 2, 3],
        &[0, 1, 2, 3, 5, 4],
        &[0, 3, 6],
        &[0, 1, 2],
        2,
    );
}

#[test]
fn coplanar_pair_threshold_equal_cost_collapses() {
    let data = coplanar_pair();
    let options = ComputeChartsOptions::default()
        .with_threshold_cone_half_angle_rad(0.1)
        .with_refine_iterations(0);
    let charts = compute(&data, &options);
    assert_expected(
        &charts,
        &[0, 0],
        &[0, 1, 2, 3],
        &[0, 1, 2, 1, 3, 2],
        &[0, 4],
        &[0, 2],
        1,
    );
}

#[test]
fn coplanar_pair_threshold_zero_keeps_two_charts_with_refine() {
    let data = coplanar_pair();
    let options = ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(0.0);
    let charts = compute(&data, &options);
    assert_expected(
        &charts,
        &[0, 1],
        &[0, 1, 2, 1, 2, 3],
        &[0, 1, 2, 3, 5, 4],
        &[0, 3, 6],
        &[0, 1, 2],
        2,
    );
}

#[test]
fn global_iterations_zero_builds_face_per_chart_chart_mesh() {
    let data = coplanar_pair();
    let options = ComputeChartsOptions::default().with_global_iterations(0);
    let charts = compute(&data, &options);
    assert_expected(
        &charts,
        &[0, 1],
        &[0, 1, 2, 1, 2, 3],
        &[0, 1, 2, 3, 5, 4],
        &[0, 3, 6],
        &[0, 1, 2],
        2,
    );
}

#[test]
fn global_iterations_two_is_deterministic_and_idempotent() {
    let pair = coplanar_pair();
    let default_options = ComputeChartsOptions::default();
    let global_one = compute(&pair, &default_options.with_global_iterations(1));
    let global_two = compute(&pair, &default_options.with_global_iterations(2));
    assert_eq!(global_one, global_two);
    assert_eq!(
        global_two,
        compute(&pair, &default_options.with_global_iterations(2))
    );

    let folded = folded_pair();
    let folded_options = ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(0.5);
    let folded_one = compute(&folded, &folded_options.with_global_iterations(1));
    let folded_three = compute(&folded, &folded_options.with_global_iterations(3));
    assert_eq!(folded_one, folded_three);

    let cube_data = cube();
    let cube_two_a = compute(&cube_data, &default_options.with_global_iterations(2));
    let cube_two_b = compute(&cube_data, &default_options.with_global_iterations(2));
    assert_eq!(cube_two_a, cube_two_b);
}

#[test]
fn refine_iterations_zero_still_builds_two_chart_mesh() {
    let data = folded_pair();
    let options = ComputeChartsOptions::default()
        .with_threshold_cone_half_angle_rad(0.5)
        .with_refine_iterations(0);
    let charts = compute(&data, &options);
    assert_expected(
        &charts,
        &[0, 1],
        &[0, 1, 2, 0, 1, 3],
        &[0, 1, 2, 4, 3, 5],
        &[0, 3, 6],
        &[0, 1, 2],
        2,
    );
}

#[test]
fn two_disconnected_triangles_take_m_zero_shortcut_exact() {
    let data = disconnected_triangles();
    let charts = compute(&data, &ComputeChartsOptions::default());
    assert_expected(
        &charts,
        &[0, 1],
        &[0, 1, 2, 3, 4, 5],
        &[0, 1, 2, 3, 4, 5],
        &[0, 3, 6],
        &[0, 1, 2],
        2,
    );
}

#[test]
fn two_disconnected_coplanar_pairs_yield_two_charts_exact() {
    let data = disconnected_pairs();
    let charts = compute(&data, &ComputeChartsOptions::default());
    assert_expected(
        &charts,
        &[0, 0, 1, 1],
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[0, 1, 2, 1, 3, 2, 4, 5, 6, 5, 7, 6],
        &[0, 4, 8],
        &[0, 2, 4],
        2,
    );
}

#[test]
fn non_manifold_edge_three_triangles_face_per_chart_exact() {
    let data = non_manifold_edge();
    let charts = compute(&data, &ComputeChartsOptions::default());
    assert_expected(
        &charts,
        &[0, 1, 2],
        &[0, 1, 2, 0, 1, 3, 0, 1, 4],
        &[0, 1, 2, 3, 4, 5, 6, 7, 8],
        &[0, 3, 6, 9],
        &[0, 1, 2, 3],
        3,
    );
}

#[test]
fn degenerate_zero_area_manifold_pair_is_safe() {
    let data = degenerate_manifold_pair();
    let charts = compute(&data, &ComputeChartsOptions::default());
    assert_expected(
        &charts,
        &[0, 1],
        &[0, 1, 2, 0, 1, 3],
        &[0, 1, 2, 4, 5, 3],
        &[0, 3, 6],
        &[0, 1, 2],
        2,
    );
}

#[test]
fn degenerate_pair_with_threshold_pi_collapses_without_nan() {
    let data = degenerate_manifold_pair();
    let options = ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(PI);
    let charts = compute(&data, &options);
    assert_expected(
        &charts,
        &[0, 0],
        &[0, 1, 2, 3],
        &[0, 1, 2, 1, 3, 0],
        &[0, 4],
        &[0, 2],
        1,
    );
}

#[test]
fn two_zero_area_faces_guard_ratio_and_collapse_at_pi() {
    let data = two_zero_area_faces();
    let default_charts = compute(&data, &ComputeChartsOptions::default());
    assert_expected(
        &default_charts,
        &[0, 1],
        &[0, 1, 2, 0, 1, 3],
        &[0, 1, 2, 4, 3, 5],
        &[0, 3, 6],
        &[0, 1, 2],
        2,
    );
    let options = ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(PI);
    let collapsed = compute(&data, &options);
    assert_expected(
        &collapsed,
        &[0, 0],
        &[0, 1, 2, 3],
        &[0, 1, 2, 1, 0, 3],
        &[0, 4],
        &[0, 2],
        1,
    );
}

#[test]
fn repeated_index_face_is_handled_safely() {
    let data = mesh(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![[0, 0, 1]]);
    let charts = compute(&data, &ComputeChartsOptions::default());
    assert_expected(&charts, &[0], &[0, 1], &[0, 0, 1], &[0, 2], &[0, 1], 1);
}

#[test]
fn isolated_vertex_is_ignored() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 5.0, 5.0],
        ],
        vec![[0, 1, 2]],
    );
    let charts = compute(&data, &ComputeChartsOptions::default());
    assert_expected(&charts, &[0], &[0, 1, 2], &[0, 1, 2], &[0, 3], &[0, 1], 1);
}

#[test]
fn invalid_options_report_invalid_input() {
    let data = single_triangle();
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
        let error = compute_charts(&data, &options).expect_err("invalid options must fail");
        assert!(
            matches!(error, WgMeshError::InvalidInput(_)),
            "expected InvalidInput, got {error:?}"
        );
    }
}

#[test]
fn area_penalty_weight_changes_collapse_outcome() {
    let data = folded_pair();
    let base = ComputeChartsOptions::default()
        .with_global_iterations(1)
        .with_refine_iterations(0);
    let light = compute(&data, &base);
    assert_eq!(light.chart_count(), 1);
    assert_expected(
        &light,
        &[0, 0],
        &[0, 1, 2, 3],
        &[0, 1, 2, 1, 0, 3],
        &[0, 4],
        &[0, 2],
        1,
    );
    let heavy = compute(&data, &base.with_area_penalty_weight(1.0));
    assert_eq!(heavy.chart_count(), 2);
    assert_expected(
        &heavy,
        &[0, 1],
        &[0, 1, 2, 0, 1, 3],
        &[0, 1, 2, 4, 3, 5],
        &[0, 3, 6],
        &[0, 1, 2],
        2,
    );
}

#[test]
fn perimeter_area_ratio_weight_changes_collapse_outcome() {
    let data = coplanar_chain();
    let base = ComputeChartsOptions::default()
        .with_global_iterations(1)
        .with_refine_iterations(0);
    let no_ratio = compute(&data, &base.with_perimeter_area_ratio_weight(0.0));
    assert_eq!(no_ratio.chart_count(), 1);
    assert_eq!(no_ratio.chart_ids(), &[0, 0, 0]);

    let heavy_ratio = compute(&data, &base.with_perimeter_area_ratio_weight(2.0));
    assert_eq!(heavy_ratio.chart_count(), 3);
    assert_eq!(heavy_ratio.chart_ids(), &[0, 1, 2]);
}

#[test]
fn smooth_strength_changes_refine_partition() {
    let data = controlled_fold();
    let base = ComputeChartsOptions::default()
        .with_threshold_cone_half_angle_rad(0.3)
        .with_global_iterations(1)
        .with_refine_iterations(1);
    let none = compute(&data, &base.with_smooth_strength(0.0));
    assert_eq!(none.chart_ids(), &[0, 0, 1]);
    assert_eq!(none.chart_count(), 2);
    let mild = compute(&data, &base.with_smooth_strength(0.3));
    assert_eq!(mild.chart_ids(), &[0, 0, 0]);
    assert_eq!(mild.chart_count(), 1);
    let strong = compute(&data, &base.with_smooth_strength(2.0));
    assert_eq!(strong.chart_ids(), &[0, 1, 2]);
    assert_eq!(strong.chart_count(), 3);
}

#[test]
fn cube_invariants_and_determinism() {
    let data = cube();
    let options = ComputeChartsOptions::default();
    let first = compute(&data, &options);
    let second = compute(&data, &options);
    assert_eq!(first, second);
    assert_eq!(first.num_faces(), 12);
    assert!(!first.is_empty());
    assert!(first.chart_count() >= 1 && first.chart_count() <= 12);
    assert_consistent(&first);
}

#[test]
fn tetra_invariants_and_determinism() {
    let data = tetra();
    let options = ComputeChartsOptions::default();
    let first = compute(&data, &options);
    let second = compute(&data, &options);
    assert_eq!(first, second);
    assert_eq!(first.num_faces(), 4);
    assert!(first.chart_count() >= 1 && first.chart_count() <= 4);
    assert_consistent(&first);
}

#[test]
fn grid_invariants_and_determinism() {
    let data = grid();
    let options = ComputeChartsOptions::default();
    let first = compute(&data, &options);
    let second = compute(&data, &options);
    assert_eq!(first, second);
    assert_eq!(first.num_faces(), 8);
    assert!(first.chart_count() >= 1 && first.chart_count() <= 8);
    assert_consistent(&first);
}

#[test]
fn parallel_charts_match_single_thread() {
    let data = grid_side(96);
    let options = ComputeChartsOptions::default();
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("single-thread pool");
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("four-thread pool");
    let serial = single
        .install(|| compute_charts(&data, &options))
        .expect("serial charts");
    let parallel = four
        .install(|| compute_charts(&data, &options))
        .expect("parallel charts");
    assert_eq!(serial, parallel);
    let repeat = four
        .install(|| compute_charts(&data, &options))
        .expect("repeat charts");
    assert_eq!(parallel, repeat);
}

#[test]
fn torus_invariants_and_determinism() {
    let data = torus();
    let options = ComputeChartsOptions::default();
    let first = compute(&data, &options);
    let second = compute(&data, &options);
    assert_eq!(first, second);
    assert_eq!(first.num_faces(), 32);
    assert!(first.chart_count() >= 1 && first.chart_count() <= 32);
    assert_consistent(&first);
}

#[test]
fn canonical_fixtures_are_margin_stable() {
    let fixtures: Vec<(&str, MeshData)> = vec![
        ("single_triangle", single_triangle()),
        ("coplanar_pair", coplanar_pair()),
        ("folded_pair", folded_pair()),
        ("cube", cube()),
        ("tetra", tetra()),
        ("grid", grid()),
        ("torus", torus()),
        ("disconnected_pairs", disconnected_pairs()),
        ("non_manifold_edge", non_manifold_edge()),
        ("degenerate_pair", degenerate_manifold_pair()),
    ];
    let options: Vec<(&str, ComputeChartsOptions)> = vec![
        ("defaults", ComputeChartsOptions::default()),
        (
            "global_iterations_zero",
            ComputeChartsOptions::default().with_global_iterations(0),
        ),
        (
            "refine_iterations_zero",
            ComputeChartsOptions::default().with_refine_iterations(0),
        ),
        (
            "global_iterations_two",
            ComputeChartsOptions::default().with_global_iterations(2),
        ),
        (
            "threshold_zero",
            ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(0.0),
        ),
        (
            "threshold_pi",
            ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(PI),
        ),
    ];

    let mut unstable = Vec::new();
    for (fixture_name, data) in &fixtures {
        for (option_name, base) in &options {
            let baseline = compute(data, base);
            let threshold = base.threshold_cone_half_angle_rad();
            let smooth = base.smooth_strength();
            let threshold_plus = (threshold + 1e-4).min(PI);
            let threshold_minus = (threshold - 1e-4).max(0.0);
            let perturbed = [
                compute(
                    data,
                    &base.with_threshold_cone_half_angle_rad(threshold_plus),
                ),
                compute(
                    data,
                    &base.with_threshold_cone_half_angle_rad(threshold_minus),
                ),
                compute(data, &base.with_smooth_strength(smooth + 1e-4)),
                compute(data, &base.with_smooth_strength(smooth - 1e-4)),
            ];
            for (variant, result) in perturbed.iter().enumerate() {
                if result != &baseline {
                    unstable.push(format!("{fixture_name}/{option_name}/variant{variant}"));
                }
            }
        }
    }

    let controlled = controlled_fold();
    let controlled_base = ComputeChartsOptions::default()
        .with_threshold_cone_half_angle_rad(0.3)
        .with_global_iterations(1)
        .with_refine_iterations(1);
    let weight_options: Vec<(&str, ComputeChartsOptions)> = vec![
        (
            "area_penalty_weight_changed",
            controlled_base.with_area_penalty_weight(1.0),
        ),
        (
            "perimeter_area_ratio_weight_changed",
            controlled_base.with_perimeter_area_ratio_weight(2.0),
        ),
        (
            "smooth_strength_changed_low",
            controlled_base.with_smooth_strength(0.3),
        ),
        (
            "smooth_strength_changed_high",
            controlled_base.with_smooth_strength(2.0),
        ),
    ];
    for (option_name, base) in &weight_options {
        let baseline = compute(&controlled, base);
        let threshold = base.threshold_cone_half_angle_rad();
        let smooth = base.smooth_strength();
        let perturbed = [
            compute(
                &controlled,
                &base.with_threshold_cone_half_angle_rad((threshold + 1e-4).min(PI)),
            ),
            compute(
                &controlled,
                &base.with_threshold_cone_half_angle_rad((threshold - 1e-4).max(0.0)),
            ),
            compute(&controlled, &base.with_smooth_strength(smooth + 1e-4)),
            compute(&controlled, &base.with_smooth_strength(smooth - 1e-4)),
        ];
        for (variant, result) in perturbed.iter().enumerate() {
            if result != &baseline {
                unstable.push(format!("controlled_fold/{option_name}/variant{variant}"));
            }
        }
    }

    assert!(
        unstable.is_empty(),
        "margin-tight canonical entries: {unstable:?}"
    );
}
