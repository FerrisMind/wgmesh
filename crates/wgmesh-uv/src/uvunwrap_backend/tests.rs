use super::*;

#[test]
fn page_contract_accepts_single_page_and_empty_output() {
    validate_page_contract(false, 3, 1).expect("single-page non-empty output");
    validate_page_contract(true, 0, 0).expect("empty output with zero pages");
}

#[test]
fn page_contract_rejects_nonempty_zero_pages() {
    for chart_count in [0_u32, 1, 4] {
        let error = validate_page_contract(false, chart_count, 0)
            .expect_err("non-empty output with zero pages must be rejected");
        assert!(
            matches!(error, WgMeshError::InternalError(_)),
            "expected InternalError, got {error:?}"
        );
        assert!(error.to_string().contains("0 atlas pages"), "{error}");
    }
}

#[test]
fn page_contract_rejects_multi_page_output() {
    for page_count in [2_u32, 5] {
        let error = validate_page_contract(false, 3, page_count)
            .expect_err("multi-page output must be rejected");
        assert!(
            matches!(error, WgMeshError::InvalidInput(_)),
            "expected InvalidInput, got {error:?}"
        );
        assert!(error.to_string().contains("single-page"), "{error}");
    }
}

#[test]
fn page_contract_rejects_inconsistent_empty_output() {
    for (chart_count, page_count) in [(1, 0), (0, 1), (2, 3)] {
        let error = validate_page_contract(true, chart_count, page_count)
            .expect_err("empty input with charts/pages must be rejected");
        assert!(
            matches!(error, WgMeshError::InternalError(_)),
            "expected InternalError, got {error:?}"
        );
        assert!(error.to_string().contains("empty input"), "{error}");
    }
}
