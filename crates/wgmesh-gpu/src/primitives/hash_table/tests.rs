use super::*;

/// Mix a `u32` key with the Murmur3 finalizer; must match `hash_u32` in `hash_table.wgsl`.
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    x = x.wrapping_mul(0xc2b2_ae35);
    x ^= x >> 16;
    x
}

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
