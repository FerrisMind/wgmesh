use super::*;

#[test]
fn uvunwrap_error_mapping_preserves_category_message_and_source() {
    let invalid_input = [
        uvunwrap::Error::InvalidIndexCount { mesh: 0, count: 2 },
        uvunwrap::Error::IndexOutOfRange {
            mesh: 0,
            index: 9,
            vertex_count: 3,
        },
        uvunwrap::Error::NonFinitePosition { mesh: 0, vertex: 1 },
        uvunwrap::Error::NonFiniteUv { mesh: 0, vertex: 1 },
        uvunwrap::Error::FaceDataLength {
            mesh: 0,
            field: "seams",
            len: 0,
            face_count: 1,
        },
        uvunwrap::Error::MixedPolygon {
            mesh: 0,
            polygon: 2,
            field: "face_materials",
        },
        uvunwrap::Error::UvCount {
            mesh: 0,
            len: 1,
            vertex_count: 3,
        },
        uvunwrap::Error::InvalidScale {
            mesh: 0,
            instance: None,
        },
        uvunwrap::Error::InvalidOption {
            option: "padding",
            requirement: "positive",
        },
    ];
    for upstream in invalid_input {
        assert_mapped_error(
            upstream,
            MappedCategory::InvalidInput,
            "invalid input: uvunwrap rejected input: ",
        );
    }

    let limits = [
        uvunwrap::Error::AtlasTooLarge { texels: 1 << 40 },
        uvunwrap::Error::ChartTooLarge {
            width: 2048,
            height: 2048,
            page_size: 1024,
        },
    ];
    for upstream in limits {
        assert_mapped_error(
            upstream,
            MappedCategory::LimitExceeded,
            "GPU limit exceeded: uvunwrap limit exceeded: ",
        );
    }

    assert_mapped_error(
        uvunwrap::Error::Cancelled,
        MappedCategory::InternalError,
        "internal error: uvunwrap cancelled: ",
    );
}

fn assert_mapped_error(upstream: uvunwrap::Error, category: MappedCategory, display_prefix: &str) {
    let expected_body = upstream.to_string();
    let error = map_error(upstream.clone());
    match category {
        MappedCategory::InvalidInput => {
            assert!(matches!(error, WgMeshError::InvalidInput(_)), "{error:?}");
        }
        MappedCategory::LimitExceeded => {
            assert!(matches!(error, WgMeshError::LimitExceeded(_)), "{error:?}");
        }
        MappedCategory::InternalError => {
            assert!(matches!(error, WgMeshError::InternalError(_)), "{error:?}");
        }
    }
    let display = error.to_string();
    assert_eq!(display, format!("{display_prefix}{expected_body}"));
    let source = std::error::Error::source(&error).expect("uvunwrap source is preserved");
    assert_eq!(source.downcast_ref::<uvunwrap::Error>(), Some(&upstream));
    assert!(
        source.source().is_none(),
        "uvunwrap error is the chain root"
    );
}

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
