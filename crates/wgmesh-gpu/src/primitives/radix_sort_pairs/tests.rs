use super::*;

#[test]
fn radix_pass_and_bin_constants() {
    assert_eq!(RADIX_PASSES, 4);
    assert_eq!(RADIX_BINS, 256);
    assert_eq!(std::mem::size_of::<RadixParams>(), 16);
    for pass in 0..RADIX_PASSES {
        assert_eq!(shift_for_pass(pass), pass * 8);
    }
}

#[test]
fn bin_major_constant_layout() {
    assert_eq!(RADIX_BINS, 256);
    assert_eq!(RADIX_BINS % crate::primitives::WORKGROUP_SIZE, 0);
    // One workgroup per bin, so the bin-major buffers keep `blocks * RADIX_BINS * 4` bytes.
    for n in [0u32, 1, 63, 64, 65, 4096, 4097, 65_536] {
        let blocks = workgroup_count(n);
        assert_eq!(
            hist_bytes_for(n),
            u64::from(blocks) * u64::from(RADIX_BINS) * 4,
            "n {n}"
        );
        assert_eq!(
            hist_bytes_for(n) / u64::from(RADIX_BINS),
            u64::from(blocks) * 4,
            "n {n} bin row bytes"
        );
    }
}
