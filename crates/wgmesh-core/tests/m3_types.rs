use std::fmt::Debug;
use std::time::Duration;

use wgmesh_core::{
    Backend, DistanceOptions, DistanceResult, OpStats, RayTraceResult, RemeshGrid, RemeshOptions,
    SignedDistanceMode, SignedDistanceOptions, WgMeshError,
};

fn assert_send_sync<T: Send + Sync>() {}

fn assert_value_traits<T: Debug + Clone + PartialEq + Send + Sync>() {}

fn assert_copy_option_traits<T: Debug + Clone + Copy + PartialEq + Default>() {}

fn assert_copy_traits<T: Debug + Clone + Copy + PartialEq>() {}

fn cpu_stats(stages: u32, dispatches: u32) -> OpStats {
    OpStats::new(
        Backend::Cpu,
        None,
        stages,
        dispatches,
        Duration::from_millis(1),
    )
}

#[test]
fn remesh_options_defaults_and_builders() {
    let default = RemeshOptions::default();
    assert_eq!(default.resolution(), 128);
    assert_eq!(default.band(), 1.0);
    assert_eq!(default.project_back(), 0.0);
    assert_eq!(default.grid(), None);
    default
        .validate()
        .expect("default remesh options are valid");

    let grid = RemeshGrid::new([1.0, 2.0, 3.0], 4.0);
    let options = default
        .with_resolution(64)
        .with_band(0.5)
        .with_project_back(0.9)
        .with_grid([1.0, 2.0, 3.0], 4.0);
    assert_eq!(options.resolution(), 64);
    assert_eq!(options.band(), 0.5);
    assert_eq!(options.project_back(), 0.9);
    assert_eq!(options.grid(), Some(grid));
    assert_eq!(options.grid().map(|g| g.center()), Some([1.0, 2.0, 3.0]));
    assert_eq!(options.grid().map(|g| g.scale()), Some(4.0));
    options.validate().expect("custom remesh options are valid");
}

#[test]
fn remesh_resolution_validation_and_base_resolution() {
    // (resolution, expected base) pairs from the reference halving loop.
    for (resolution, expected_base) in [(2, 2), (25, 25), (32, 32), (100, 25), (4096, 32)] {
        let options = RemeshOptions::default().with_resolution(resolution);
        options
            .validate()
            .unwrap_or_else(|err| panic!("resolution {resolution} must be valid: {err}"));
        assert_eq!(
            options
                .base_resolution()
                .expect("valid resolution has a base"),
            expected_base,
            "base resolution for {resolution}"
        );
    }

    for resolution in [33, 4095] {
        let options = RemeshOptions::default().with_resolution(resolution);
        assert!(
            matches!(
                options.validate().expect_err("odd halving rejected"),
                WgMeshError::InvalidInput(_)
            ),
            "resolution {resolution} must fail validation"
        );
        assert!(matches!(
            options.base_resolution().expect_err("odd halving rejected"),
            WgMeshError::InvalidInput(_)
        ));
    }

    for resolution in [0, 1, 4097, u32::MAX] {
        let options = RemeshOptions::default().with_resolution(resolution);
        assert!(
            matches!(
                options
                    .validate()
                    .expect_err("out-of-range resolution rejected"),
                WgMeshError::InvalidInput(_)
            ),
            "resolution {resolution} must be rejected"
        );
    }
}

#[test]
fn remesh_band_and_project_back_validation() {
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1] {
        assert!(matches!(
            RemeshOptions::default()
                .with_band(invalid)
                .validate()
                .expect_err("invalid band rejected"),
            WgMeshError::InvalidInput(_)
        ));
        assert!(matches!(
            RemeshOptions::default()
                .with_project_back(invalid)
                .validate()
                .expect_err("invalid project_back rejected"),
            WgMeshError::InvalidInput(_)
        ));
    }

    RemeshOptions::default()
        .with_band(0.0)
        .with_project_back(0.0)
        .validate()
        .expect("zero band and project_back are valid");
    RemeshOptions::default()
        .with_band(2.5)
        .with_project_back(1.5)
        .validate()
        .expect("positive band and project_back are valid");
}

#[test]
fn remesh_grid_validation() {
    let valid = RemeshGrid::new([0.0, 0.0, 0.0], 1.0);
    assert_eq!(valid.center(), [0.0, 0.0, 0.0]);
    assert_eq!(valid.scale(), 1.0);
    valid.validate().expect("unit grid is valid");

    for center in [
        [f32::NAN, 0.0, 0.0],
        [0.0, f32::INFINITY, 0.0],
        [0.0, 0.0, f32::NEG_INFINITY],
    ] {
        assert!(matches!(
            RemeshGrid::new(center, 1.0)
                .validate()
                .expect_err("non-finite center rejected"),
            WgMeshError::InvalidInput(_)
        ));
    }

    for scale in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            RemeshGrid::new([0.0; 3], scale)
                .validate()
                .expect_err("invalid scale rejected"),
            WgMeshError::InvalidInput(_)
        ));
    }

    // The cube `center ± scale / 2` must stay within the finite f32 range.
    assert!(matches!(
        RemeshGrid::new([f32::MAX, 0.0, 0.0], f32::MAX)
            .validate()
            .expect_err("out-of-range cube rejected"),
        WgMeshError::InvalidInput(_)
    ));
    assert!(matches!(
        RemeshGrid::new([0.0, 0.0, -f32::MAX], f32::MAX)
            .validate()
            .expect_err("out-of-range cube rejected"),
        WgMeshError::InvalidInput(_)
    ));
    RemeshGrid::new([0.0, 0.0, 0.0], f32::MAX)
        .validate()
        .expect("max-scale cube around the origin is finite");

    // Invalid explicit grids are rejected by RemeshOptions::validate.
    assert!(matches!(
        RemeshOptions::default()
            .with_grid([0.0; 3], 0.0)
            .validate()
            .expect_err("invalid explicit grid rejected"),
        WgMeshError::InvalidInput(_)
    ));
}

#[test]
fn remesh_grid_try_new_matches_validate() {
    let grid = RemeshGrid::try_new([1.0, -2.0, 3.0], 4.0).expect("valid grid accepted");
    assert_eq!(grid.center(), [1.0, -2.0, 3.0]);
    assert_eq!(grid.scale(), 4.0);
    grid.validate().expect("try_new result validates");

    for center in [[f32::NAN, 0.0, 0.0], [0.0, f32::INFINITY, 0.0]] {
        assert!(matches!(
            RemeshGrid::try_new(center, 1.0).expect_err("non-finite center rejected"),
            WgMeshError::InvalidInput(_)
        ));
    }
    for scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            RemeshGrid::try_new([0.0; 3], scale).expect_err("invalid scale rejected"),
            WgMeshError::InvalidInput(_)
        ));
    }
    assert!(matches!(
        RemeshGrid::try_new([f32::MAX, 0.0, 0.0], f32::MAX)
            .expect_err("out-of-range cube rejected"),
        WgMeshError::InvalidInput(_)
    ));

    let options = RemeshOptions::default()
        .try_with_grid([1.0, 2.0, 3.0], 4.0)
        .expect("checked builder accepts valid grid");
    assert_eq!(options.grid(), Some(RemeshGrid::new([1.0, 2.0, 3.0], 4.0)));
    assert!(matches!(
        RemeshOptions::default()
            .try_with_grid([0.0; 3], 0.0)
            .expect_err("checked builder rejects invalid grid"),
        WgMeshError::InvalidInput(_)
    ));
}

#[test]
fn resolve_grid_returns_explicit_grid() {
    let options = RemeshOptions::default().with_grid([10.0, -2.0, 3.5], 8.0);
    let grid = options
        .resolve_grid([[0.0; 3], [1.0; 3]])
        .expect("explicit grid resolves");
    assert_eq!(grid, RemeshGrid::new([10.0, -2.0, 3.5], 8.0));

    // The AABB is ignored when an explicit grid is present.
    let grid = options
        .resolve_grid([[f32::NAN; 3], [f32::NAN; 3]])
        .expect("explicit grid ignores AABB");
    assert_eq!(grid, RemeshGrid::new([10.0, -2.0, 3.5], 8.0));

    // Invalid options are still rejected before returning the explicit grid.
    let invalid = RemeshOptions::default()
        .with_band(-1.0)
        .with_grid([0.0; 3], 1.0);
    assert!(matches!(
        invalid
            .resolve_grid([[0.0; 3], [1.0; 3]])
            .expect_err("invalid options rejected"),
        WgMeshError::InvalidInput(_)
    ));
}

#[test]
fn resolve_grid_matches_cpu_formula() {
    // Mirrors crates/wgmesh-cpu `narrow_band_grid_scale(extent, resolution, band)`.
    let options = RemeshOptions::default().with_resolution(32).with_band(1.0);
    let grid = options
        .resolve_grid([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        .expect("unit AABB resolves");
    assert_eq!(grid.center(), [0.5, 0.5, 0.5]);
    assert_eq!(grid.scale(), 1.09375);
    grid.validate().expect("resolved grid is valid");

    // Non-cubic AABB: center is the midpoint and extent is the max extent.
    let aabb = [[-2.0, 1.0, 4.0], [4.0, 5.0, 6.0]];
    let expected_extent = (6.0f32).max(4.0).max(2.0);
    let expected_scale = ((64.0f32 + 3.0 * 0.5) / 64.0) * expected_extent;
    let grid = RemeshOptions::default()
        .with_resolution(64)
        .with_band(0.5)
        .resolve_grid(aabb)
        .expect("non-cubic AABB resolves");
    assert_eq!(grid.center(), [1.0, 3.0, 5.0]);
    assert_eq!(grid.scale(), expected_scale);
    assert_eq!(grid.scale(), 6.140625);
}

#[test]
fn resolve_grid_rejects_invalid_aabb() {
    let options = RemeshOptions::default();

    let bad_aabbs: [([[f32; 3]; 2], &str); 6] = [
        ([[f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]], "NaN minimum"),
        ([[0.0; 3], [f32::INFINITY, 1.0, 1.0]], "infinite maximum"),
        ([[2.0, 0.0, 0.0], [1.0, 1.0, 1.0]], "min > max"),
        ([[0.0, 1.0, 0.0], [1.0, 0.5, 1.0]], "min > max on y"),
        ([[0.0; 3], [0.0; 3]], "degenerate AABB"),
        ([[0.0; 3], [f32::MAX; 3]], "resolved grid out of f32 range"),
    ];
    for (aabb, label) in bad_aabbs {
        assert!(
            matches!(
                options
                    .resolve_grid(aabb)
                    .expect_err("invalid AABB must be rejected"),
                WgMeshError::InvalidInput(_)
            ),
            "case {label} must fail with InvalidInput"
        );
    }

    // Options are validated before AABB resolution.
    let invalid = RemeshOptions::default().with_resolution(33);
    assert!(matches!(
        invalid
            .resolve_grid([[0.0; 3], [1.0; 3]])
            .expect_err("invalid options rejected"),
        WgMeshError::InvalidInput(_)
    ));
}

#[test]
fn distance_options_defaults_and_builders() {
    let distance = DistanceOptions::default();
    assert!(!distance.return_uvw());
    assert!(!distance.with_uvw(false).return_uvw());
    assert!(distance.with_uvw(true).return_uvw());

    let signed = SignedDistanceOptions::default();
    assert_eq!(signed.mode(), SignedDistanceMode::Watertight);
    assert!(!signed.return_uvw());

    let custom = signed.with_mode(SignedDistanceMode::RayStab).with_uvw(true);
    assert_eq!(custom.mode(), SignedDistanceMode::RayStab);
    assert!(custom.return_uvw());
    assert!(
        !custom.with_uvw(false).return_uvw(),
        "builder toggles UVW back off"
    );
    assert_eq!(
        custom.with_mode(SignedDistanceMode::Watertight).mode(),
        SignedDistanceMode::Watertight
    );

    assert_eq!(
        SignedDistanceMode::default(),
        SignedDistanceMode::Watertight
    );
    assert_ne!(SignedDistanceMode::Watertight, SignedDistanceMode::RayStab);
}

#[test]
fn ray_trace_result_accessors_and_validation() {
    let stats = cpu_stats(2, 5);
    let positions = vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let face_ids = vec![Some(7), None];
    let depths = vec![1.5, 1000.0];
    let result = RayTraceResult::new(
        positions.clone(),
        face_ids.clone(),
        depths.clone(),
        stats.clone(),
    )
    .expect("equal lengths accepted");
    assert_eq!(result.positions(), positions.as_slice());
    assert_eq!(result.face_ids(), face_ids.as_slice());
    assert_eq!(result.depths(), depths.as_slice());
    assert_eq!(result.stats(), &stats);
    assert_eq!(result.stats().stages(), 2);
    assert_eq!(result.len(), 2);
    assert!(!result.is_empty());

    // Mismatched positions vs face_ids.
    assert!(matches!(
        RayTraceResult::new(
            vec![[0.0; 3]],
            vec![Some(0), None],
            vec![1.0],
            cpu_stats(0, 0)
        )
        .expect_err("mismatched positions/face_ids rejected"),
        WgMeshError::InvalidInput(_)
    ));

    // Mismatched positions vs depths.
    assert!(matches!(
        RayTraceResult::new(
            vec![[0.0; 3]],
            vec![Some(0)],
            vec![1.0, 2.0],
            cpu_stats(0, 0)
        )
        .expect_err("mismatched positions/depths rejected"),
        WgMeshError::InvalidInput(_)
    ));
}

#[test]
fn ray_trace_result_empty() {
    let stats = cpu_stats(0, 0);
    let result = RayTraceResult::new(Vec::new(), Vec::new(), Vec::new(), stats.clone())
        .expect("empty result is valid");
    assert!(result.is_empty());
    assert_eq!(result.len(), 0);
    assert!(result.positions().is_empty());
    assert!(result.face_ids().is_empty());
    assert!(result.depths().is_empty());
    assert_eq!(result.stats(), &stats);
}

#[test]
fn distance_result_accessors_and_validation() {
    let stats = cpu_stats(1, 3);
    let distances = vec![0.25, 1.5];
    let face_ids = vec![3, 9];
    let uvw = vec![[0.2, 0.3, 0.5], [1.0, 0.0, 0.0]];
    let result = DistanceResult::new(
        distances.clone(),
        face_ids.clone(),
        Some(uvw.clone()),
        stats.clone(),
    )
    .expect("equal lengths accepted");
    assert_eq!(result.distances(), distances.as_slice());
    assert_eq!(result.face_ids(), face_ids.as_slice());
    assert_eq!(result.uvw(), Some(uvw.as_slice()));
    assert_eq!(result.stats(), &stats);
    assert_eq!(result.stats().dispatches(), 3);
    assert_eq!(result.len(), 2);
    assert!(!result.is_empty());

    let no_uvw = DistanceResult::new(distances.clone(), face_ids.clone(), None, stats.clone())
        .expect("uvw None accepted");
    assert_eq!(no_uvw.uvw(), None);
    assert_eq!(no_uvw.len(), 2);

    // Mismatched distances vs face_ids.
    assert!(matches!(
        DistanceResult::new(vec![0.5], vec![0, 1], None, cpu_stats(0, 0))
            .expect_err("mismatched distances/face_ids rejected"),
        WgMeshError::InvalidInput(_)
    ));

    // Mismatched uvw length.
    assert!(matches!(
        DistanceResult::new(
            vec![0.5, 1.0],
            vec![0, 1],
            Some(vec![[0.0, 0.0, 1.0]]),
            cpu_stats(0, 0)
        )
        .expect_err("mismatched uvw rejected"),
        WgMeshError::InvalidInput(_)
    ));
}

#[test]
fn distance_result_empty() {
    let stats = cpu_stats(0, 0);
    let result = DistanceResult::new(Vec::new(), Vec::new(), Some(Vec::new()), stats.clone())
        .expect("empty result accepted");
    assert!(result.is_empty());
    assert_eq!(result.len(), 0);
    assert!(result.distances().is_empty());
    assert!(result.face_ids().is_empty());
    assert_eq!(result.uvw(), Some([].as_slice()));
    assert_eq!(result.stats(), &stats);

    let without_uvw = DistanceResult::new(Vec::new(), Vec::new(), None, stats)
        .expect("empty result without uvw accepted");
    assert_eq!(without_uvw.uvw(), None);
}

#[test]
fn m3_types_traits_send_sync() {
    assert_send_sync::<RemeshGrid>();
    assert_send_sync::<RemeshOptions>();
    assert_send_sync::<DistanceOptions>();
    assert_send_sync::<SignedDistanceOptions>();
    assert_send_sync::<SignedDistanceMode>();
    assert_send_sync::<RayTraceResult>();
    assert_send_sync::<DistanceResult>();

    assert_copy_traits::<RemeshGrid>();
    assert_copy_option_traits::<RemeshOptions>();
    assert_copy_option_traits::<DistanceOptions>();
    assert_copy_option_traits::<SignedDistanceOptions>();

    assert_value_traits::<RayTraceResult>();
    assert_value_traits::<DistanceResult>();

    // Result types are intentionally not required to be Copy; Debug/Clone work.
    let result = RayTraceResult::new(vec![[0.0; 3]], vec![None], vec![1000.0], cpu_stats(0, 0))
        .expect("valid result");
    let cloned = result.clone();
    assert_eq!(cloned, result);
    assert!(format!("{result:?}").contains("RayTraceResult"));

    let distance = DistanceResult::new(vec![2.0], vec![1], None, cpu_stats(0, 0))
        .expect("valid distance result");
    let cloned = distance.clone();
    assert_eq!(cloned, distance);
    assert!(format!("{distance:?}").contains("DistanceResult"));
    assert_eq!(
        RemeshGrid::new([0.0; 3], 1.0),
        RemeshGrid::new([0.0; 3], 1.0)
    );
    assert_ne!(
        RemeshGrid::new([0.0; 3], 1.0),
        RemeshGrid::new([0.0; 3], 2.0)
    );
    assert_eq!(DistanceOptions::default(), DistanceOptions::default());
    assert_eq!(
        SignedDistanceOptions::default(),
        SignedDistanceOptions::default()
    );
    assert_eq!(RemeshOptions::default(), RemeshOptions::default());
}
