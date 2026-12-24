use std::time::Duration;

use wgmesh_core::{
    Backend, BoundaryLoops, ChartData, ComponentIds, Connectivity, Csr, FillHolesOptions, GpuFace,
    GpuVertex, MeshData, OpStats, RemoveDegenerateOptions, RemoveSmallComponentsOptions,
    SignedDistanceMode, SimplifyOptions, WgMeshError,
};

fn assert_value_traits<T: std::fmt::Debug + Clone + PartialEq + Default + Send + Sync>() {}

fn assert_copy_option_traits<T: std::fmt::Debug + Clone + Copy + PartialEq + Default>() {}

#[test]
fn mesh_data_common_traits() {
    assert_value_traits::<MeshData>();
    let debug = format!("{:?}", MeshData::default());
    assert!(!debug.is_empty());
    assert!(debug.contains("MeshData"));
}

#[test]
fn options_common_traits() {
    assert_copy_option_traits::<SimplifyOptions>();
    assert_copy_option_traits::<RemoveDegenerateOptions>();
    assert_copy_option_traits::<FillHolesOptions>();
    assert_copy_option_traits::<RemoveSmallComponentsOptions>();
    assert_copy_option_traits::<SignedDistanceMode>();
}

#[test]
fn connectivity_and_stats_common_traits() {
    fn assert_eq_hash_value<T>()
    where
        T: std::fmt::Debug + Clone + PartialEq + Eq + std::hash::Hash + Default + Send + Sync,
    {
    }
    fn assert_eq_hash<T>()
    where
        T: std::fmt::Debug + Clone + PartialEq + Eq + std::hash::Hash + Send + Sync,
    {
    }

    assert_eq_hash_value::<Csr>();
    assert_eq_hash_value::<ComponentIds>();
    assert_eq_hash_value::<BoundaryLoops>();
    assert_eq_hash_value::<Connectivity>();
    assert_eq_hash::<ChartData>();
    assert_eq_hash::<OpStats>();
}

#[test]
fn mesh_data_default_is_empty() {
    let mesh = MeshData::default();
    assert!(mesh.is_empty());
    assert_eq!(mesh.num_vertices(), 0);
    assert_eq!(mesh.num_faces(), 0);
    assert!(mesh.positions().is_empty());
    assert!(mesh.faces().is_empty());
    assert!(mesh.as_flat_vertices().is_empty());
    assert!(mesh.as_flat_faces().is_empty());
    mesh.validate().expect("empty mesh is valid");
}

#[test]
fn mesh_data_new_preserves_input() {
    let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let faces = vec![[0, 1, 2]];
    let mesh = MeshData::new(positions.clone(), faces.clone()).expect("valid mesh");
    assert_eq!(mesh.positions(), positions.as_slice());
    assert_eq!(mesh.faces(), faces.as_slice());
    assert_eq!(mesh.num_vertices(), 3);
    assert_eq!(mesh.num_faces(), 1);
    assert!(!mesh.is_empty());
    let (got_positions, got_faces) = mesh.clone().into_parts();
    assert_eq!(got_positions, positions);
    assert_eq!(got_faces, faces);
}

#[test]
fn mesh_data_from_flat_roundtrip() {
    let vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0, 1, 2];
    let mesh = MeshData::from_flat(&vertices, &faces).expect("valid flat mesh");
    assert_eq!(
        mesh.positions(),
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(mesh.faces(), &[[0, 1, 2]]);
    assert_eq!(mesh.as_flat_vertices(), &vertices);
    assert_eq!(mesh.as_flat_faces(), &faces);
    let rebuilt = MeshData::from_flat(mesh.as_flat_vertices(), mesh.as_flat_faces())
        .expect("roundtrip valid");
    assert_eq!(rebuilt, mesh);
}

#[test]
fn mesh_data_from_flat_rejects_partial_vertices() {
    let err = MeshData::from_flat(&[0.0, 0.0], &[]).expect_err("partial vertex rejected");
    assert!(matches!(err, WgMeshError::InvalidInput(_)));
}

#[test]
fn mesh_data_from_flat_rejects_partial_faces() {
    let vertices = [0.0, 0.0, 0.0];
    let err = MeshData::from_flat(&vertices, &[0, 1]).expect_err("partial face rejected");
    assert!(matches!(err, WgMeshError::InvalidInput(_)));
}

#[test]
fn mesh_data_from_flat_rejects_nonfinite_position() {
    let faces = [0, 0, 0];
    let nan = [f32::NAN, 0.0, 0.0];
    assert!(matches!(
        MeshData::from_flat(&nan, &faces).expect_err("NaN rejected"),
        WgMeshError::InvalidInput(_)
    ));
    let inf = [0.0, f32::INFINITY, 0.0];
    assert!(matches!(
        MeshData::from_flat(&inf, &faces).expect_err("infinity rejected"),
        WgMeshError::InvalidInput(_)
    ));
    let neg_inf = [0.0, 0.0, f32::NEG_INFINITY];
    assert!(matches!(
        MeshData::from_flat(&neg_inf, &faces).expect_err("negative infinity rejected"),
        WgMeshError::InvalidInput(_)
    ));
}

#[test]
fn mesh_data_validate_rejects_out_of_range_index() {
    let err = MeshData::new(vec![[0.0; 3], [1.0; 3], [2.0; 3]], vec![[0, 1, 3]])
        .expect_err("index 3 is out of bounds");
    let WgMeshError::IndexOutOfBounds { index, len } = err else {
        panic!("expected IndexOutOfBounds, got {err:?}");
    };
    assert_eq!(index, 3u64);
    assert_eq!(len, 3u64);
}

#[test]
fn mesh_data_validate_allows_degenerate_and_isolated() {
    let mesh = MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
        ],
        vec![[0, 1, 2], [0, 0, 1], [0, 1, 2], [0, 2, 2]],
    )
    .expect("degenerate and isolated mesh is accepted");
    mesh.validate().expect("validate accepts degenerate mesh");
    assert_eq!(mesh.num_vertices(), 4);
    assert_eq!(mesh.num_faces(), 4);
}

#[test]
fn gpu_layout_sizes_and_alignments() {
    assert_eq!(std::mem::size_of::<GpuVertex>(), 16);
    assert_eq!(std::mem::align_of::<GpuVertex>(), 4);
    assert_eq!(std::mem::size_of::<GpuFace>(), 16);
    assert_eq!(std::mem::align_of::<GpuFace>(), 4);
}

#[test]
fn gpu_layout_roundtrip_zero_pads() {
    let mesh = MeshData::new(
        vec![[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
        vec![[0, 1, 2]],
    )
    .expect("valid mesh");
    let (vertices, faces) = mesh.to_gpu_layout();
    assert_eq!(
        vertices,
        vec![
            [0.0, 1.0, 2.0, 0.0],
            [3.0, 4.0, 5.0, 0.0],
            [6.0, 7.0, 8.0, 0.0]
        ]
    );
    assert_eq!(faces, vec![[0, 1, 2, 0]]);
    assert!(vertices.iter().all(|vertex| vertex[3] == 0.0));
    assert!(faces.iter().all(|face| face[3] == 0));
    let roundtripped = MeshData::from_gpu_layout(&vertices, &faces).expect("gpu roundtrip");
    assert_eq!(roundtripped, mesh);

    let padded_vertices = vec![
        [0.0, 1.0, 2.0, 9.0],
        [3.0, 4.0, 5.0, -1.0],
        [6.0, 7.0, 8.0, 7.0],
    ];
    let padded_faces = vec![[0, 1, 2, 42]];
    let from_padded =
        MeshData::from_gpu_layout(&padded_vertices, &padded_faces).expect("padding ignored");
    assert_eq!(from_padded, mesh);
}

#[test]
fn simplify_options_default_and_builders() {
    let default = SimplifyOptions::default();
    assert_eq!(default.target_faces(), usize::MAX);
    assert_eq!(default.thresh(), 1e-8);
    assert_eq!(default.lambda_edge_length(), 1e-2);
    assert_eq!(default.lambda_skinny(), 1e-3);
    default.validate().expect("defaults are valid");

    let options = default
        .with_target_faces(42)
        .with_thresh(1e-6)
        .with_lambda_edge_length(0.05)
        .with_lambda_skinny(0.2);
    assert_eq!(options.target_faces(), 42);
    assert_eq!(options.thresh(), 1e-6);
    assert_eq!(options.lambda_edge_length(), 0.05);
    assert_eq!(options.lambda_skinny(), 0.2);
    options.validate().expect("custom options are valid");

    let zero_target = default.with_target_faces(0);
    assert!(matches!(
        zero_target.validate().expect_err("zero target rejected"),
        WgMeshError::InvalidInput(_)
    ));
    for invalid in [f32::NAN, f32::INFINITY, -1.0] {
        assert!(matches!(
            default
                .with_thresh(invalid)
                .validate()
                .expect_err("bad thresh rejected"),
            WgMeshError::InvalidInput(_)
        ));
        assert!(matches!(
            default
                .with_lambda_edge_length(invalid)
                .validate()
                .expect_err("bad lambda rejected"),
            WgMeshError::InvalidInput(_)
        ));
        assert!(matches!(
            default
                .with_lambda_skinny(invalid)
                .validate()
                .expect_err("bad lambda rejected"),
            WgMeshError::InvalidInput(_)
        ));
    }
}

#[test]
fn cleanup_options_defaults_and_builders() {
    let degenerate = RemoveDegenerateOptions::default();
    assert_eq!(degenerate.abs_thresh(), 1e-24);
    assert_eq!(degenerate.rel_thresh(), 1e-12);
    degenerate.validate().expect("defaults are valid");
    let degenerate = degenerate.with_abs_thresh(1e-20).with_rel_thresh(1e-10);
    assert_eq!(degenerate.abs_thresh(), 1e-20);
    assert_eq!(degenerate.rel_thresh(), 1e-10);
    degenerate
        .validate()
        .expect("custom degenerate options valid");
    assert!(matches!(
        RemoveDegenerateOptions::default()
            .with_abs_thresh(f32::NAN)
            .validate()
            .expect_err("NaN rejected"),
        WgMeshError::InvalidInput(_)
    ));
    assert!(matches!(
        RemoveDegenerateOptions::default()
            .with_rel_thresh(-1.0)
            .validate()
            .expect_err("negative rejected"),
        WgMeshError::InvalidInput(_)
    ));

    let fill = FillHolesOptions::default();
    assert_eq!(fill.max_hole_perimeter(), 3e-2);
    fill.validate().expect("default fill options valid");
    let fill = fill.with_max_hole_perimeter(0.25);
    assert_eq!(fill.max_hole_perimeter(), 0.25);
    fill.validate().expect("custom fill options valid");
    assert!(matches!(
        FillHolesOptions::default()
            .with_max_hole_perimeter(f32::INFINITY)
            .validate()
            .expect_err("infinity rejected"),
        WgMeshError::InvalidInput(_)
    ));

    let small = RemoveSmallComponentsOptions::default();
    assert_eq!(small.min_area(), 0.0);
    small
        .validate()
        .expect("default small-component options valid");
    let small = small.with_min_area(0.5);
    assert_eq!(small.min_area(), 0.5);
    small
        .validate()
        .expect("custom small-component options valid");
    assert!(matches!(
        RemoveSmallComponentsOptions::default()
            .with_min_area(-0.5)
            .validate()
            .expect_err("negative rejected"),
        WgMeshError::InvalidInput(_)
    ));
}

#[test]
fn signed_distance_mode_default() {
    assert_eq!(
        SignedDistanceMode::default(),
        SignedDistanceMode::Watertight
    );
    assert_ne!(SignedDistanceMode::Watertight, SignedDistanceMode::RayStab);
}

#[test]
fn op_stats_accessors() {
    let elapsed = Duration::from_micros(125);
    let stats = OpStats::new(Backend::Cpu, None, 1, 0, elapsed);
    assert_eq!(stats.backend(), Backend::Cpu);
    assert_eq!(stats.adapter_name(), None);
    assert_eq!(stats.stages(), 1);
    assert_eq!(stats.dispatches(), 0);
    assert_eq!(stats.elapsed(), elapsed);

    let named = OpStats::new(Backend::Auto, Some("Adapter".to_owned()), 3, 7, elapsed);
    assert_eq!(named.backend(), Backend::Auto);
    assert_eq!(named.adapter_name(), Some("Adapter"));
    assert_eq!(named.stages(), 3);
    assert_eq!(named.dispatches(), 7);
    assert_eq!(named.elapsed(), elapsed);
}

#[cfg(feature = "serde")]
#[test]
fn serde_mesh_data_roundtrip() {
    let mesh = MeshData::new(
        vec![[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
        vec![[0, 1, 2]],
    )
    .expect("valid mesh");
    let json = serde_json::to_string(&mesh).expect("serialize mesh");
    let decoded: MeshData = serde_json::from_str(&json).expect("deserialize mesh");
    assert_eq!(decoded, mesh);
}

#[cfg(feature = "serde")]
#[test]
fn serde_mesh_data_rejects_invalid_indices() {
    let json = r#"{"positions":[[0.0,0.0,0.0],[1.0,0.0,0.0],[0.0,1.0,0.0]],"faces":[[0,1,3]]}"#;
    let error = serde_json::from_str::<MeshData>(json)
        .expect_err("deserialization must reject an out-of-range face index");
    assert!(
        error.to_string().contains("out of bounds"),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("index 3"));

    // Rejection also covers an isolated index check on an empty vertex list.
    let empty_positions = r#"{"positions":[],"faces":[[0,0,0]]}"#;
    assert!(serde_json::from_str::<MeshData>(empty_positions).is_err());
}
