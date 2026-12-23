use super::*;

#[test]
fn union_find_validation_rejects_out_of_range_edges() {
    assert!(matches!(
        validate_edges(3, &[[0, 3]]),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        validate_edges(0, &[[0, 0]]),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert_eq!(validate_edges(3, &[[0, 2]]).expect("valid edge"), 1);
}
