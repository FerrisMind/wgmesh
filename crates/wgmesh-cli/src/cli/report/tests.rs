use std::error::Error as _;

use serde::ser::{Error as _, Serialize, Serializer};

use super::*;

struct FailingReport;

impl Serialize for FailingReport {
    fn serialize<S>(&self, _serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        Err(S::Error::custom("report cannot be encoded"))
    }
}

#[test]
fn io_error_preserves_named_wrapper_and_original_io_source() {
    let error = io_error(
        "query.txt",
        io::Error::new(io::ErrorKind::NotFound, "missing query"),
    );
    assert!(matches!(error, WgMeshError::IoError(_)), "{error:?}");
    assert!(
        error.to_string().contains("query.txt"),
        "display must include the sanitized name: {error}"
    );

    let outer = error.source().expect("outer io::Error is preserved");
    let outer_io = outer
        .downcast_ref::<io::Error>()
        .expect("source is the outer io::Error");
    assert_eq!(outer_io.kind(), io::ErrorKind::NotFound);
    assert!(outer_io.to_string().contains("query.txt"), "{outer_io}");

    let original = outer
        .source()
        .expect("original io::Error is preserved below the named wrapper");
    let original_io = original
        .downcast_ref::<io::Error>()
        .expect("original source is io::Error");
    assert_eq!(original_io.kind(), io::ErrorKind::NotFound);
    assert_eq!(original_io.to_string(), "missing query");
}

#[test]
fn print_json_preserves_serialization_source() {
    let error = print_json(&FailingReport).expect_err("serialization must fail");
    assert!(matches!(error, WgMeshError::InternalError(_)), "{error:?}");
    assert!(
        error.to_string().contains("failed to encode JSON"),
        "{error}"
    );
    let source = error.source().expect("serde_json error is preserved");
    assert!(
        source.downcast_ref::<serde_json::Error>().is_some(),
        "source must downcast to serde_json::Error"
    );
}
