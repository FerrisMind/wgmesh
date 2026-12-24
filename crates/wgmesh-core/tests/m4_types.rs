use std::fmt::Debug;
use std::time::Duration;

use wgmesh_core::{
    Backend, ChartData, ChartOptions, ComputeChartsOptions, OpStats, PackOptions, UvUnwrapData,
    UvUnwrapOptions, UvUnwrapResult, WgMeshError,
};

fn assert_send_sync<T: Send + Sync>() {}

fn assert_value_traits<T: Debug + Clone + PartialEq + Send + Sync>() {}

fn assert_copy_option_traits<T: Debug + Clone + Copy + PartialEq + Default>() {}

fn expect_invalid<T: Debug>(result: std::result::Result<T, WgMeshError>, label: &str) {
    assert!(
        matches!(result.expect_err(label), WgMeshError::InvalidInput(_)),
        "case {label} must fail with InvalidInput"
    );
}

fn expect_invalid_containing<T: Debug>(
    result: std::result::Result<T, WgMeshError>,
    label: &str,
    expected: &str,
) {
    let err = result.expect_err(label);
    assert!(
        matches!(&err, WgMeshError::InvalidInput(_)),
        "case {label} must fail with InvalidInput"
    );
    assert!(
        err.to_string().contains(expected),
        "case {label} error {err} must contain {expected:?}"
    );
}

fn cpu_stats(stages: u32, dispatches: u32) -> OpStats {
    OpStats::new(
        Backend::Cpu,
        None,
        stages,
        dispatches,
        Duration::from_millis(1),
    )
}

fn valid_chart_data() -> ChartData {
    ChartData::new(
        vec![0, 1, 0],
        vec![10, 11, 12, 20, 21],
        vec![0, 1, 2, 0, 2, 1, 3, 4, 3],
        vec![0, 3, 5],
        vec![0, 2, 3],
        2,
    )
    .expect("sample chart data is valid")
}

fn valid_uv_data() -> UvUnwrapData {
    UvUnwrapData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
        vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        Some(vec![5, 6, 7]),
        1,
        512,
        256,
    )
    .expect("sample uv data is valid")
}

#[test]
fn compute_charts_options_defaults_and_builders() {
    let default = ComputeChartsOptions::default();
    assert_eq!(
        default.threshold_cone_half_angle_rad(),
        std::f32::consts::FRAC_PI_2
    );
    assert_eq!(default.refine_iterations(), 100);
    assert_eq!(default.global_iterations(), 3);
    assert_eq!(default.smooth_strength(), 1.0);
    assert_eq!(default.area_penalty_weight(), 0.1);
    assert_eq!(default.perimeter_area_ratio_weight(), 0.0001);
    default
        .validate()
        .expect("default compute-charts options are valid");

    let options = default
        .with_threshold_cone_half_angle_rad(0.75)
        .with_refine_iterations(12)
        .with_global_iterations(2)
        .with_smooth_strength(0.5)
        .with_area_penalty_weight(0.25)
        .with_perimeter_area_ratio_weight(0.002);
    assert_eq!(options.threshold_cone_half_angle_rad(), 0.75);
    assert_eq!(options.refine_iterations(), 12);
    assert_eq!(options.global_iterations(), 2);
    assert_eq!(options.smooth_strength(), 0.5);
    assert_eq!(options.area_penalty_weight(), 0.25);
    assert_eq!(options.perimeter_area_ratio_weight(), 0.002);
    options
        .validate()
        .expect("custom compute-charts options are valid");
}

#[test]
fn compute_charts_options_threshold_validation() {
    for valid in [0.0, std::f32::consts::FRAC_PI_2, std::f32::consts::PI] {
        ComputeChartsOptions::default()
            .with_threshold_cone_half_angle_rad(valid)
            .validate()
            .unwrap_or_else(|err| panic!("threshold {valid} must be valid: {err}"));
    }

    for invalid in [
        -0.001,
        std::f32::consts::PI + 0.001,
        f32::MAX,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let options = ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(invalid);
        expect_invalid(options.validate(), &format!("threshold {invalid}"));
    }
}

#[test]
fn compute_charts_options_weight_validation() {
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.001] {
        let cases = [
            (
                ComputeChartsOptions::default().with_smooth_strength(invalid),
                "smooth_strength",
            ),
            (
                ComputeChartsOptions::default().with_area_penalty_weight(invalid),
                "area_penalty_weight",
            ),
            (
                ComputeChartsOptions::default().with_perimeter_area_ratio_weight(invalid),
                "perimeter_area_ratio_weight",
            ),
        ];
        for (options, label) in cases {
            expect_invalid(options.validate(), label);
        }
    }

    ComputeChartsOptions::default()
        .with_smooth_strength(0.0)
        .with_area_penalty_weight(0.0)
        .with_perimeter_area_ratio_weight(0.0)
        .validate()
        .expect("zero weights are valid");
}

#[test]
fn compute_charts_options_allow_zero_iterations() {
    ComputeChartsOptions::default()
        .with_refine_iterations(0)
        .validate()
        .expect("zero refine iterations are valid");
    ComputeChartsOptions::default()
        .with_global_iterations(0)
        .validate()
        .expect("zero global iterations are valid");
    ComputeChartsOptions::default()
        .with_refine_iterations(0)
        .with_global_iterations(0)
        .validate()
        .expect("zero iteration counts are valid");
}

#[test]
fn chart_options_defaults_and_builders() {
    let default = ChartOptions::default();
    assert_eq!(default.max_chart_area(), 0.0);
    assert_eq!(default.max_boundary_length(), 0.0);
    assert_eq!(default.normal_deviation_weight(), 2.0);
    assert_eq!(default.roundness_weight(), 0.01);
    assert_eq!(default.straightness_weight(), 6.0);
    assert_eq!(default.normal_seam_weight(), 4.0);
    assert_eq!(default.texture_seam_weight(), 0.5);
    assert_eq!(default.max_cost(), 2.0);
    assert_eq!(default.max_iterations(), 1);
    assert!(!default.use_input_mesh_uvs());
    assert!(!default.fix_winding());
    default.validate().expect("default chart options are valid");

    let options = default
        .with_max_chart_area(1.5)
        .with_max_boundary_length(2.5)
        .with_normal_deviation_weight(3.0)
        .with_roundness_weight(0.25)
        .with_straightness_weight(0.5)
        .with_normal_seam_weight(1.5)
        .with_texture_seam_weight(0.75)
        .with_max_cost(4.0)
        .with_max_iterations(7)
        .with_use_input_mesh_uvs(true)
        .with_fix_winding(true);
    assert_eq!(options.max_chart_area(), 1.5);
    assert_eq!(options.max_boundary_length(), 2.5);
    assert_eq!(options.normal_deviation_weight(), 3.0);
    assert_eq!(options.roundness_weight(), 0.25);
    assert_eq!(options.straightness_weight(), 0.5);
    assert_eq!(options.normal_seam_weight(), 1.5);
    assert_eq!(options.texture_seam_weight(), 0.75);
    assert_eq!(options.max_cost(), 4.0);
    assert_eq!(options.max_iterations(), 7);
    assert!(options.use_input_mesh_uvs());
    assert!(options.fix_winding());
    options.validate().expect("custom chart options are valid");

    assert!(
        !options.with_use_input_mesh_uvs(false).use_input_mesh_uvs(),
        "builder toggles input-mesh UVs back off"
    );
    assert!(
        !options.with_fix_winding(false).fix_winding(),
        "builder toggles winding correction back off"
    );
}

#[test]
fn chart_options_validation() {
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5] {
        let cases = [
            (
                ChartOptions::default().with_max_chart_area(invalid),
                "max_chart_area",
            ),
            (
                ChartOptions::default().with_max_boundary_length(invalid),
                "max_boundary_length",
            ),
            (
                ChartOptions::default().with_normal_deviation_weight(invalid),
                "normal_deviation_weight",
            ),
            (
                ChartOptions::default().with_roundness_weight(invalid),
                "roundness_weight",
            ),
            (
                ChartOptions::default().with_straightness_weight(invalid),
                "straightness_weight",
            ),
            (
                ChartOptions::default().with_normal_seam_weight(invalid),
                "normal_seam_weight",
            ),
            (
                ChartOptions::default().with_texture_seam_weight(invalid),
                "texture_seam_weight",
            ),
            (ChartOptions::default().with_max_cost(invalid), "max_cost"),
        ];
        for (options, label) in cases {
            expect_invalid(options.validate(), label);
        }
    }

    ChartOptions::default()
        .with_max_chart_area(0.0)
        .with_max_boundary_length(0.0)
        .with_normal_deviation_weight(0.0)
        .with_roundness_weight(0.0)
        .with_straightness_weight(0.0)
        .with_normal_seam_weight(0.0)
        .with_texture_seam_weight(0.0)
        .with_max_cost(0.0)
        .with_max_iterations(0)
        .validate()
        .expect("zero chart weights and iterations are valid");
}

#[test]
fn pack_options_defaults_and_builders() {
    let default = PackOptions::default();
    assert_eq!(default.max_chart_size(), 0);
    assert_eq!(default.padding(), 0);
    assert_eq!(default.texels_per_unit(), 0.0);
    assert_eq!(default.resolution(), 0);
    assert!(default.bilinear());
    assert!(!default.block_align());
    assert!(!default.brute_force());
    assert!(default.rotate_charts());
    assert!(default.rotate_charts_to_axis());
    default.validate().expect("default pack options are valid");

    let options = default
        .with_max_chart_size(1024)
        .with_padding(4)
        .with_texels_per_unit(2.5)
        .with_resolution(2048)
        .with_bilinear(false)
        .with_block_align(true)
        .with_brute_force(true)
        .with_rotate_charts(false)
        .with_rotate_charts_to_axis(false);
    assert_eq!(options.max_chart_size(), 1024);
    assert_eq!(options.padding(), 4);
    assert_eq!(options.texels_per_unit(), 2.5);
    assert_eq!(options.resolution(), 2048);
    assert!(!options.bilinear());
    assert!(options.block_align());
    assert!(options.brute_force());
    assert!(!options.rotate_charts());
    assert!(!options.rotate_charts_to_axis());
    options.validate().expect("custom pack options are valid");

    let toggled = default
        .with_bilinear(true)
        .with_block_align(false)
        .with_brute_force(false)
        .with_rotate_charts(true)
        .with_rotate_charts_to_axis(true);
    assert_eq!(toggled, default);
}

#[test]
fn pack_options_texels_per_unit_validation() {
    for valid in [0.0, 0.5, 16.0] {
        PackOptions::default()
            .with_texels_per_unit(valid)
            .validate()
            .unwrap_or_else(|err| panic!("texels_per_unit {valid} must be valid: {err}"));
    }

    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.001] {
        let options = PackOptions::default().with_texels_per_unit(invalid);
        expect_invalid(options.validate(), &format!("texels_per_unit {invalid}"));
    }
}

#[test]
fn uv_unwrap_options_defaults_and_builders() {
    let default = UvUnwrapOptions::default();
    assert_eq!(default.compute_charts(), ComputeChartsOptions::default());
    assert_eq!(default.chart(), ChartOptions::default());
    assert_eq!(default.pack(), PackOptions::default());
    assert!(!default.return_vmaps());
    default
        .validate()
        .expect("default unwrap options are valid");

    let compute_charts = ComputeChartsOptions::default().with_global_iterations(5);
    let chart = ChartOptions::default().with_max_cost(3.5);
    let pack = PackOptions::default().with_padding(8);
    let options = default
        .with_compute_charts(compute_charts)
        .with_chart(chart)
        .with_pack(pack)
        .with_return_vmaps(true);
    assert_eq!(options.compute_charts(), compute_charts);
    assert_eq!(options.chart(), chart);
    assert_eq!(options.pack(), pack);
    assert!(options.return_vmaps());
    options.validate().expect("custom unwrap options are valid");
    assert!(!options.with_return_vmaps(false).return_vmaps());
}

#[test]
fn uv_unwrap_options_validate_aggregates() {
    let invalid_compute = UvUnwrapOptions::default().with_compute_charts(
        ComputeChartsOptions::default().with_threshold_cone_half_angle_rad(-1.0),
    );
    expect_invalid(invalid_compute.validate(), "invalid compute_charts");

    let invalid_chart =
        UvUnwrapOptions::default().with_chart(ChartOptions::default().with_max_cost(f32::NAN));
    expect_invalid(invalid_chart.validate(), "invalid chart");

    let invalid_pack =
        UvUnwrapOptions::default().with_pack(PackOptions::default().with_texels_per_unit(-1.0));
    expect_invalid(invalid_pack.validate(), "invalid pack");

    let all_invalid = UvUnwrapOptions::default()
        .with_compute_charts(ComputeChartsOptions::default().with_smooth_strength(f32::INFINITY))
        .with_chart(ChartOptions::default().with_roundness_weight(-1.0))
        .with_pack(PackOptions::default().with_texels_per_unit(f32::NAN));
    expect_invalid(all_invalid.validate(), "all invalid");
}

#[test]
fn chart_data_accepts_valid_representation() {
    let chart_ids = vec![0, 1, 0];
    let vertex_map = vec![10, 11, 12, 20, 21];
    let chart_faces = vec![0, 1, 2, 0, 2, 1, 3, 4, 3];
    let vertex_offset = vec![0, 3, 5];
    let face_offset = vec![0, 2, 3];
    let charts = ChartData::new(
        chart_ids.clone(),
        vertex_map.clone(),
        chart_faces.clone(),
        vertex_offset.clone(),
        face_offset.clone(),
        2,
    )
    .expect("multi-chart data is valid");
    assert_eq!(charts.chart_ids(), chart_ids.as_slice());
    assert_eq!(charts.vertex_map(), vertex_map.as_slice());
    assert_eq!(charts.chart_faces(), chart_faces.as_slice());
    assert_eq!(charts.chart_vertex_offset(), vertex_offset.as_slice());
    assert_eq!(charts.chart_face_offset(), face_offset.as_slice());
    assert_eq!(charts.chart_count(), 2);
    assert_eq!(charts.num_faces(), 3);
    assert!(!charts.is_empty());
    assert_eq!(charts, valid_chart_data());
}

#[test]
fn chart_data_accepts_empty_representation() {
    let charts = ChartData::new(vec![], vec![], vec![], vec![0], vec![0], 0)
        .expect("empty chart data is valid");
    assert!(charts.is_empty());
    assert_eq!(charts.num_faces(), 0);
    assert_eq!(charts.chart_count(), 0);
    assert!(charts.chart_ids().is_empty());
    assert!(charts.vertex_map().is_empty());
    assert!(charts.chart_faces().is_empty());
    assert_eq!(charts.chart_vertex_offset(), &[0]);
    assert_eq!(charts.chart_face_offset(), &[0]);
}

#[test]
fn chart_data_rejects_offset_shape() {
    // Empty offset arrays.
    expect_invalid(
        ChartData::new(vec![], vec![], vec![], vec![], vec![0], 0),
        "empty vertex offset",
    );
    expect_invalid(
        ChartData::new(vec![], vec![], vec![], vec![0], vec![], 0),
        "empty face offset",
    );

    // Offset lengths must be chart_count + 1.
    expect_invalid(
        ChartData::new(vec![0], vec![0], vec![0], vec![], vec![0, 1], 1),
        "short vertex offset",
    );
    expect_invalid(
        ChartData::new(vec![0], vec![0], vec![0], vec![0, 1], vec![0], 1),
        "short face offset",
    );
    expect_invalid(
        ChartData::new(vec![0], vec![0], vec![0], vec![0, 1, 1], vec![0, 1], 1),
        "long vertex offset",
    );
    expect_invalid(
        ChartData::new(vec![0], vec![0], vec![0], vec![0, 1], vec![0, 1, 1], 1),
        "long face offset",
    );
}

#[test]
fn chart_data_rejects_offset_start_order_and_endpoints() {
    // Offsets must start at zero.
    expect_invalid(
        ChartData::new(vec![0], vec![0], vec![0], vec![4, 1], vec![0, 1], 1),
        "nonzero vertex offset start",
    );
    expect_invalid(
        ChartData::new(vec![0], vec![0], vec![0], vec![0, 1], vec![4, 1], 1),
        "nonzero face offset start",
    );

    // Offsets must be non-decreasing.
    expect_invalid(
        ChartData::new(
            vec![0],
            vec![0, 1],
            vec![0, 1, 1],
            vec![0, 2, 1],
            vec![0, 0, 1],
            2,
        ),
        "decreasing vertex offset",
    );
    // Face offset decreases (2 > 1) with matching endpoints, so this must fail
    // in the face-offset monotonic check.
    expect_invalid_containing(
        ChartData::new(
            vec![0],
            vec![0, 1, 2],
            vec![0, 1, 2],
            vec![0, 3, 3],
            vec![0, 2, 1],
            2,
        ),
        "decreasing face offset",
        "chart data offsets must be non-decreasing",
    );

    // Offsets must end at the vector lengths.
    expect_invalid(
        ChartData::new(
            vec![0],
            vec![0, 1, 2],
            vec![0, 1, 2],
            vec![0, 2],
            vec![0, 1],
            1,
        ),
        "vertex offset ends early",
    );
    expect_invalid(
        ChartData::new(
            vec![0],
            vec![0, 1, 2],
            vec![0, 1, 2],
            vec![0, 3],
            vec![0, 0],
            1,
        ),
        "face offset ends early",
    );
}

#[test]
fn chart_data_rejects_chart_id_out_of_range() {
    expect_invalid(
        ChartData::new(
            vec![1],
            vec![0, 1, 2],
            vec![0, 1, 2],
            vec![0, 3],
            vec![0, 1],
            1,
        ),
        "chart id equal to chart_count",
    );
    expect_invalid(
        ChartData::new(
            vec![0, 5],
            vec![0, 1, 2],
            vec![0, 1, 2, 0, 1, 2],
            vec![0, 3],
            vec![0, 2],
            1,
        ),
        "chart id above chart_count",
    );
}

#[test]
fn chart_data_rejects_chart_faces_length_mismatch() {
    expect_invalid(
        ChartData::new(
            vec![0],
            vec![0, 1, 2],
            vec![0, 1],
            vec![0, 3],
            vec![0, 1],
            1,
        ),
        "too few chart faces",
    );
    expect_invalid(
        ChartData::new(
            vec![0],
            vec![0, 1, 2],
            vec![0, 1, 2, 0],
            vec![0, 3],
            vec![0, 1],
            1,
        ),
        "too many chart faces",
    );
    expect_invalid(
        ChartData::new(
            vec![0, 0],
            vec![0, 1, 2],
            vec![0, 1, 2],
            vec![0, 3],
            vec![0, 2],
            1,
        ),
        "non-three-multiple chart faces",
    );
}

#[test]
fn chart_data_rejects_chart_face_count_mismatch() {
    expect_invalid(
        ChartData::new(
            vec![0, 0],
            vec![0, 1, 2],
            vec![0, 1, 2, 0, 1, 2],
            vec![0, 3, 3],
            vec![0, 1, 2],
            2,
        ),
        "chart 0 face count mismatch",
    );
    // Chart 0 matches (one face); chart 1 has no faces in chart_ids but one
    // face in chart_face_offset.
    expect_invalid_containing(
        ChartData::new(
            vec![0, 2],
            vec![0, 1, 2],
            vec![0, 1, 2, 3, 3, 3],
            vec![0, 3, 3, 3],
            vec![0, 1, 2, 2],
            3,
        ),
        "chart 1 face count mismatch",
        "chart 1 has 0 faces in chart_ids but 1 in chart_face_offset",
    );
}

#[test]
fn chart_data_rejects_chart_face_rank_outside_chart_range() {
    // Chart 0 owns ranks [0, 3); rank 3 is above its range.
    expect_invalid(
        ChartData::new(
            vec![0, 1, 0],
            vec![10, 11, 12, 20, 21],
            vec![0, 1, 3, 0, 2, 1, 3, 4, 3],
            vec![0, 3, 5],
            vec![0, 2, 3],
            2,
        ),
        "rank above chart vertex range",
    );
    // Chart 1 owns ranks [3, 5); rank 0 is below its range.
    expect_invalid(
        ChartData::new(
            vec![0, 1, 0],
            vec![10, 11, 12, 20, 21],
            vec![0, 1, 2, 0, 2, 1, 0, 4, 3],
            vec![0, 3, 5],
            vec![0, 2, 3],
            2,
        ),
        "rank below chart vertex range",
    );
}

#[test]
fn uv_unwrap_data_accepts_valid_and_accessors() {
    let vertices = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let faces = vec![[0, 1, 2]];
    let uvs = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let vmapping = vec![5, 6, 7];
    let data = UvUnwrapData::new(
        vertices.clone(),
        faces.clone(),
        uvs.clone(),
        Some(vmapping.clone()),
        1,
        512,
        256,
    )
    .expect("valid uv data accepted");
    assert_eq!(data.vertices(), vertices.as_slice());
    assert_eq!(data.faces(), faces.as_slice());
    assert_eq!(data.uvs(), uvs.as_slice());
    assert_eq!(data.vmapping(), Some(vmapping.as_slice()));
    assert_eq!(data.chart_count(), 1);
    assert_eq!(data.atlas_width(), 512);
    assert_eq!(data.atlas_height(), 256);
    assert!(!data.is_empty());

    let without_vmapping =
        UvUnwrapData::new(vertices, faces, uvs, None, 1, 512, 256).expect("no vmapping accepted");
    assert_eq!(without_vmapping.vmapping(), None);
    assert_eq!(data.clone(), valid_uv_data());
}

#[test]
fn uv_unwrap_data_accepts_empty() {
    let with_vmap = UvUnwrapData::new(vec![], vec![], vec![], Some(vec![]), 0, 0, 0)
        .expect("empty data with vmapping accepted");
    assert!(with_vmap.is_empty());
    assert_eq!(with_vmap.vmapping(), Some([].as_slice()));
    assert_eq!(with_vmap.chart_count(), 0);
    assert_eq!(with_vmap.atlas_width(), 0);
    assert_eq!(with_vmap.atlas_height(), 0);
    assert!(with_vmap.vertices().is_empty());
    assert!(with_vmap.faces().is_empty());
    assert!(with_vmap.uvs().is_empty());

    let without_vmap = UvUnwrapData::new(vec![], vec![], vec![], None, 0, 0, 0)
        .expect("empty data without vmapping accepted");
    assert!(without_vmap.is_empty());
    assert_eq!(without_vmap.vmapping(), None);
}

#[test]
fn uv_unwrap_data_rejects_vertex_uv_length_mismatch() {
    expect_invalid(
        UvUnwrapData::new(
            vec![[0.0; 3], [1.0; 3]],
            vec![],
            vec![[0.0; 2]],
            None,
            0,
            0,
            0,
        ),
        "fewer uvs than vertices",
    );
    expect_invalid(
        UvUnwrapData::new(
            vec![[0.0; 3]],
            vec![],
            vec![[0.0; 2], [1.0; 2]],
            None,
            0,
            0,
            0,
        ),
        "more uvs than vertices",
    );
}

#[test]
fn uv_unwrap_data_rejects_vmapping_length_mismatch() {
    expect_invalid(
        UvUnwrapData::new(
            vec![[0.0; 3], [1.0; 3]],
            vec![],
            vec![[0.0; 2], [1.0; 2]],
            Some(vec![0]),
            0,
            0,
            0,
        ),
        "short vmapping",
    );
    expect_invalid(
        UvUnwrapData::new(
            vec![[0.0; 3]],
            vec![],
            vec![[0.0; 2]],
            Some(vec![0, 1]),
            0,
            0,
            0,
        ),
        "long vmapping",
    );
}

#[test]
fn uv_unwrap_data_rejects_face_index_out_of_range() {
    let vertices = vec![[0.0; 3], [1.0; 3], [2.0; 3]];
    let uvs = vec![[0.0; 2], [1.0; 2], [2.0; 2]];
    for face in [[3, 0, 1], [0, 3, 1], [0, 1, 3]] {
        expect_invalid(
            UvUnwrapData::new(vertices.clone(), vec![face], uvs.clone(), None, 1, 64, 64),
            &format!("face index out of range in {face:?}"),
        );
    }
    UvUnwrapData::new(vertices, vec![[0, 1, 2]], uvs, Some(vec![0; 3]), 1, 64, 64)
        .expect("control face with in-range indices is accepted");
}

#[test]
fn uv_unwrap_data_rejects_non_finite_coordinates() {
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for axis in 0..3 {
            let mut vertex = [0.0; 3];
            vertex[axis] = invalid;
            expect_invalid(
                UvUnwrapData::new(vec![vertex], vec![], vec![[0.0; 2]], None, 0, 0, 0),
                &format!("non-finite vertex axis {axis} value {invalid}"),
            );
        }
        for axis in 0..2 {
            let mut uv = [0.0; 2];
            uv[axis] = invalid;
            expect_invalid(
                UvUnwrapData::new(vec![[0.0; 3]], vec![], vec![uv], None, 0, 0, 0),
                &format!("non-finite uv axis {axis} value {invalid}"),
            );
        }
    }
}

#[test]
fn uv_unwrap_result_accessors_and_stats_forwarding() {
    let data = UvUnwrapData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
        vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        Some(vec![3, 4, 5]),
        2,
        256,
        128,
    )
    .expect("valid uv data");
    let stats = OpStats::new(
        Backend::Cpu,
        Some("test adapter".into()),
        4,
        9,
        Duration::from_millis(7),
    );
    let result = UvUnwrapResult::new(data.clone(), stats.clone());
    assert_eq!(result.data(), &data);
    assert_eq!(result.stats(), &stats);
    assert_eq!(result.vertices(), data.vertices());
    assert_eq!(result.faces(), data.faces());
    assert_eq!(result.uvs(), data.uvs());
    assert_eq!(result.vmapping(), data.vmapping());
    assert_eq!(result.chart_count(), 2);
    assert_eq!(result.atlas_width(), 256);
    assert_eq!(result.atlas_height(), 128);
    assert!(!result.is_empty());
    assert_eq!(result.clone(), result);
    let debug = format!("{result:?}");
    assert!(debug.contains("UvUnwrapResult"));
    assert!(debug.contains("UvUnwrapData"));
}

#[test]
fn uv_unwrap_result_empty() {
    let data = UvUnwrapData::new(vec![], vec![], vec![], None, 0, 0, 0).expect("empty uv data");
    let stats = cpu_stats(0, 0);
    let result = UvUnwrapResult::new(data, stats.clone());
    assert!(result.is_empty());
    assert!(result.vertices().is_empty());
    assert!(result.faces().is_empty());
    assert!(result.uvs().is_empty());
    assert_eq!(result.vmapping(), None);
    assert_eq!(result.chart_count(), 0);
    assert_eq!(result.atlas_width(), 0);
    assert_eq!(result.atlas_height(), 0);
    assert_eq!(result.stats(), &stats);
}

#[test]
fn m4_types_traits_send_sync_and_derives() {
    assert_send_sync::<ComputeChartsOptions>();
    assert_send_sync::<ChartOptions>();
    assert_send_sync::<PackOptions>();
    assert_send_sync::<UvUnwrapOptions>();
    assert_send_sync::<ChartData>();
    assert_send_sync::<UvUnwrapData>();
    assert_send_sync::<UvUnwrapResult>();

    assert_copy_option_traits::<ComputeChartsOptions>();
    assert_copy_option_traits::<ChartOptions>();
    assert_copy_option_traits::<PackOptions>();
    assert_copy_option_traits::<UvUnwrapOptions>();

    assert_value_traits::<ChartData>();
    assert_value_traits::<UvUnwrapData>();
    assert_value_traits::<UvUnwrapResult>();

    assert_eq!(
        ComputeChartsOptions::default(),
        ComputeChartsOptions::default()
    );
    assert_eq!(ChartOptions::default(), ChartOptions::default());
    assert_eq!(PackOptions::default(), PackOptions::default());
    assert_eq!(UvUnwrapOptions::default(), UvUnwrapOptions::default());

    let charts = valid_chart_data();
    assert_eq!(charts.clone(), charts);
    let data = valid_uv_data();
    assert_eq!(data.clone(), data);
    let result = UvUnwrapResult::new(data, cpu_stats(1, 2));
    assert_eq!(result.clone(), result);
}
