use super::*;

#[test]
fn aligned_size_rounds_up_with_minimum() {
    assert_eq!(aligned_size(0).expect("zero aligns to minimum"), 4);
    assert_eq!(aligned_size(1).expect("1 aligns up"), 4);
    assert_eq!(aligned_size(4).expect("4 stays aligned"), 4);
    assert_eq!(aligned_size(5).expect("5 aligns up"), 8);
}

#[test]
fn aligned_size_overflow_returns_limit_exceeded() {
    assert!(matches!(
        aligned_size(u64::MAX),
        Err(WgMeshError::LimitExceeded(_))
    ));
}

#[test]
fn size_limit_checks_use_kind_limits() {
    let limits = wgpu::Limits::defaults();

    let storage_too_big = limits.max_storage_buffer_binding_size + ALIGNMENT;
    assert!(matches!(
        check_size(BufferKind::Storage, storage_too_big, &limits),
        Err(WgMeshError::LimitExceeded(_))
    ));

    let uniform_too_big = limits.max_uniform_buffer_binding_size + ALIGNMENT;
    assert!(matches!(
        check_size(BufferKind::Uniform, uniform_too_big, &limits),
        Err(WgMeshError::LimitExceeded(_))
    ));

    let buffer_too_big = limits.max_buffer_size + ALIGNMENT;
    assert!(matches!(
        check_size(BufferKind::StagingRead, buffer_too_big, &limits),
        Err(WgMeshError::LimitExceeded(_))
    ));

    for kind in [
        BufferKind::Storage,
        BufferKind::Uniform,
        BufferKind::StagingRead,
    ] {
        assert!(check_size(kind, 256, &limits).is_ok());
    }
}

#[test]
fn mapped_range_validation_enforces_map_and_copy_alignment() {
    assert_eq!(ALIGNMENT, 4);
    assert_eq!(MAP_ALIGNMENT, 8);

    assert!(validate_mapped_range(0, 4, 4).is_ok());
    assert!(validate_mapped_range(8, 8, 16).is_ok());

    for (offset, len, size, label) in [
        (4, 4, 8, "map start offset"),
        (0, 2, 4, "mapped length"),
        (0, 12, 8, "range end"),
        (u64::MAX - 7, 8, u64::MAX, "overflow"),
    ] {
        let error = validate_mapped_range(offset, len, size)
            .expect_err("invalid mapped range must be rejected");
        assert!(
            matches!(error, WgMeshError::InvalidInput(_)),
            "{label}: {error:?}"
        );
    }
}
