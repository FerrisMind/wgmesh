use super::*;
use crate::mesh::dispatch::checked_blocks;

#[test]
fn ray_face_id_sentinel_conversion() {
    assert_eq!(ray_face_id_from_gpu(u32::MAX), None);
    assert_eq!(ray_face_id_from_gpu(0), Some(0));
    assert_eq!(ray_face_id_from_gpu(7), Some(7));
    assert_eq!(ray_face_id_from_gpu(u32::MAX - 1), Some(u32::MAX - 1));
}

#[test]
fn signed_entry_names_cover_both_modes() {
    assert_eq!(
        signed_entry_name(SignedDistanceMode::Watertight),
        "signed_watertight"
    );
    assert_eq!(
        signed_entry_name(SignedDistanceMode::RayStab),
        "signed_raystab"
    );
}

#[test]
fn ray_validation_accepts_empty_and_ordinary_rays() {
    validate_ray_inputs(&[], &[]).expect("empty rays are valid");
    validate_ray_inputs(
        &[[0.0, 0.0, 0.0], [-1.0, 0.5, 0.5]],
        &[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
    )
    .expect("valid rays");
}

#[test]
fn ray_validation_accepts_near_boundary_finite_outputs() {
    // Origin at the largest finite value with no x-direction stays finite.
    validate_ray_inputs(&[[f32::MAX, 0.0, 0.0]], &[[0.0, 1.0, 0.0]])
        .expect("max origin with zero x direction is representable");
    validate_ray_inputs(&[[-f32::MAX, 0.0, 0.0]], &[[0.0, 0.0, -1.0]])
        .expect("negative max origin with zero x direction is representable");
    validate_ray_inputs(&[[0.0, 0.0, 0.0]], &[[1.0e30, 0.0, 0.0]])
        .expect("large but finite 1000-unit output is accepted");
    validate_ray_inputs(&[[1.0, 2.0, 3.0]], &[[0.0, 1.0e35, 0.0]])
        .expect("finite output just inside range is accepted");
    validate_ray_inputs(&[[1.0e38, 0.0, 0.0]], &[[1.0, 0.0, 0.0]])
        .expect("1e38 origin with unit direction stays finite");
}

#[test]
fn ray_validation_rejects_mismatched_lengths_and_bad_directions() {
    let mismatch =
        validate_ray_inputs(&[[0.0, 0.0, 0.0]], &[]).expect_err("mismatched lengths must fail");
    assert!(
        matches!(mismatch, WgMeshError::InvalidInput(_)),
        "{mismatch}"
    );
    let mismatch =
        validate_ray_inputs(&[], &[[1.0, 0.0, 0.0]]).expect_err("mismatched lengths must fail");
    assert!(
        matches!(mismatch, WgMeshError::InvalidInput(_)),
        "{mismatch}"
    );

    for direction in [
        [0.0, 0.0, 0.0],
        [f32::NAN, 0.0, 1.0],
        [0.0, f32::INFINITY, 0.0],
        [0.0, 0.0, f32::NEG_INFINITY],
    ] {
        let err = validate_ray_inputs(&[[0.0, 0.0, 0.0]], &[direction])
            .expect_err("bad direction must fail");
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    }
    for origin in [
        [f32::NAN, 0.0, 0.0],
        [0.0, f32::INFINITY, 0.0],
        [0.0, 0.0, f32::NEG_INFINITY],
    ] {
        let err =
            validate_ray_inputs(&[origin], &[[1.0, 0.0, 0.0]]).expect_err("bad origin must fail");
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    }
}

#[test]
fn ray_validation_rejects_finite_output_overflow() {
    let cases = [
        ([f32::MAX, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [1.0e38, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [f32::MAX, 0.0, 0.0]),
        ([1.0e38, 1.0e38, 1.0e38], [1.0e38, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [1.0, 1.0e38, 1.0e38]),
        ([2.0e38, 0.0, 0.0], [4.0e35, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [0.0, -1.0e38, 0.0]),
    ];
    for (origin, direction) in cases {
        let err = validate_ray_inputs(&[origin], &[direction])
            .expect_err("overflowing finite output must fail");
        assert!(
            matches!(err, WgMeshError::InvalidInput(_)),
            "{origin:?} {direction:?}: {err}"
        );
    }
}

#[test]
fn preflight_query_count_boundaries_for_ray_and_signed_paths() {
    let limits = wgpu::Limits {
        max_compute_workgroups_per_dimension: 5,
        ..Default::default()
    };
    assert_eq!(preflight_query_count(0, &limits).expect("zero"), 0);
    assert_eq!(preflight_query_count(320, &limits).expect("max"), 5);
    assert_eq!(preflight_query_count(321, &limits).expect("2D grid"), 6);
    assert_eq!(
        preflight_query_count(1600, &limits).expect("n * n block boundary"),
        25
    );
    let over = preflight_query_count(1601, &limits).expect_err("n * n + 1 blocks");
    assert!(matches!(over, WgMeshError::LimitExceeded(_)), "{over}");
    assert!(
        over.to_string().contains("5x5"),
        "error must mention the grid capacity: {over}"
    );

    let defaults = wgpu::Limits::default();
    let max_blocks = defaults.max_compute_workgroups_per_dimension;
    let max_count = u64::from(max_blocks) * 64;
    if let Ok(count) = u32::try_from(max_count) {
        let blocks = preflight_query_count(count, &defaults).expect("max work");
        assert_eq!(blocks, max_blocks);
        assert_eq!(
            blocks,
            checked_blocks(count, &defaults).expect("seam match")
        );
        if let Some(over_count) = count.checked_add(1) {
            let blocks = preflight_query_count(over_count, &defaults).expect("2D row");
            assert_eq!(blocks, max_blocks + 1);
            assert_eq!(
                blocks,
                checked_blocks(over_count, &defaults).expect("seam match")
            );
        }
    }
}
