use super::*;

#[test]
fn hash_mix_matches_reference() {
    let cases = [
        (0u32, 0u32),
        (1, 0x514e_28b7),
        (u32::MAX, 0x81f1_6f39),
        (0x1234_5678, 0xe37c_d1bc),
    ];
    for (input, expected) in cases {
        assert_eq!(
            hash_u32(input),
            expected,
            "hash_u32({input:#010x}) diverges from the WGSL reference"
        );
    }
}

#[test]
fn capacity_validation_rejects_invalid() {
    assert!(matches!(
        validate_capacity(0, 8),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        validate_capacity(3, 8),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        validate_capacity(8, 8),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(validate_capacity(8, 7).is_ok());
}
