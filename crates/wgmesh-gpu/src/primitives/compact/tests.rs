use super::*;

#[test]
fn compact_preserves_mask_truthiness() {
    let mask = [0u32, 1, 2, u32::MAX];
    assert_eq!(flags(&mask), [0, 1, 1, 1]);
    assert_eq!(flags(&[]), Vec::<u32>::new());
    assert_eq!(flags(&[0, 0]), [0, 0]);
}
