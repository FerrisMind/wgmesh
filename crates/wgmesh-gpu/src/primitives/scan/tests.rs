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
