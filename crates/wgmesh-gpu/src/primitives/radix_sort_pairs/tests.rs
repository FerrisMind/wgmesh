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
