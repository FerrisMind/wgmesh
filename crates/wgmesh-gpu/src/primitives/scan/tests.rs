use super::*;

#[test]
fn dispatch_counts_round_up() {
    assert_eq!(workgroup_count(0), 0);
    assert_eq!(workgroup_count(63), 1);
    assert_eq!(workgroup_count(64), 1);
    assert_eq!(workgroup_count(65), 2);
    assert_eq!(workgroup_count(4097), 65);
}

#[test]
fn scan_params_layout_is_sixteen_bytes() {
    assert_eq!(std::mem::size_of::<ScanParams>(), 16);
    assert_eq!(std::mem::align_of::<ScanParams>(), 4);
}

#[test]
fn scan_params_new_sets_blocks_and_inclusive() {
    let zero = ScanParams::new(0, false);
    assert_eq!(zero.n, 0);
    assert_eq!(zero.blocks, 0);
    assert_eq!(zero.inclusive, 0);
    assert_eq!(zero._pad, 0);

    let exclusive = ScanParams::new(65, false);
    assert_eq!(exclusive.n, 65);
    assert_eq!(exclusive.blocks, 2);
    assert_eq!(exclusive.inclusive, 0);

    let inclusive = ScanParams::new(4097, true);
    assert_eq!(inclusive.n, 4097);
    assert_eq!(inclusive.blocks, 65);
    assert_eq!(inclusive.inclusive, 1);
    assert_eq!(inclusive._pad, 0);
}
