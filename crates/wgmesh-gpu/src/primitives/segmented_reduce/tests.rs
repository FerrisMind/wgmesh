use super::*;

#[test]
fn offset_validation_accepts_and_rejects() {
    assert_eq!(validate_offsets(&[0, 3, 3, 5], 5).unwrap(), (3, 5));
    for offsets in [&[][..], &[1, 2][..], &[0, 2, 1][..], &[0, 2][..]] {
        let err = validate_offsets(offsets, 3).unwrap_err();
        assert!(
            matches!(err, WgMeshError::InvalidInput(_)),
            "offsets {offsets:?} gave {err:?}"
        );
    }
}
