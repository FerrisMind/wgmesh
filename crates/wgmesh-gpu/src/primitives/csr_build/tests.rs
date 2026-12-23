use super::*;

#[test]
fn csr_validation_rejects_bad_rows() {
    assert_eq!(validate_inputs(0, &[], &[]).expect("empty CSR is valid"), 0);
    assert_eq!(
        validate_inputs(3, &[0, 2, 1], &[4, 5, 6]).expect("valid rows"),
        3
    );

    let empty_rows = validate_inputs(0, &[0], &[1]).expect_err("n_rows 0 with rows must fail");
    assert!(
        matches!(empty_rows, WgMeshError::InvalidInput(_)),
        "got {empty_rows:?}"
    );

    let out_of_range = validate_inputs(3, &[3], &[1]).expect_err("row 3 must fail for n_rows 3");
    assert!(
        matches!(out_of_range, WgMeshError::InvalidInput(_)),
        "got {out_of_range:?}"
    );

    let mismatched = validate_inputs(3, &[0, 1], &[1]).expect_err("length mismatch must fail");
    assert!(
        matches!(mismatched, WgMeshError::InvalidInput(_)),
        "got {mismatched:?}"
    );

    let max_rows = validate_inputs(u32::MAX, &[0], &[1]).expect_err("n_rows u32::MAX must fail");
    assert!(
        matches!(max_rows, WgMeshError::InvalidInput(_)),
        "got {max_rows:?}"
    );
}
