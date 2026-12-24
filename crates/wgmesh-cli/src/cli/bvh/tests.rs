use std::error::Error as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_path(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "wgmesh-bvh-source-{tag}-{}-{id}.txt",
        std::process::id()
    ))
}

#[test]
fn query_utf8_error_preserves_source_and_line() {
    let path = temp_path("utf8");
    std::fs::write(&path, [b'0', b' ', b'0', b' ', b'0', b'\n', 0xff])
        .expect("invalid query writes");
    let error = match parse_query_file(&path, "query.txt", BvhModeArg::Unsigned) {
        Ok(_) => panic!("invalid UTF-8 query must fail"),
        Err(error) => error,
    };
    std::fs::remove_file(&path).expect("query cleanup");

    assert!(matches!(error, WgMeshError::InvalidInput(_)), "{error:?}");
    let message = error.to_string();
    assert!(message.contains("query.txt line 2"), "{message}");
    let source = error.source().expect("FromUtf8Error source is preserved");
    assert!(
        source
            .downcast_ref::<std::string::FromUtf8Error>()
            .is_some()
    );
}

#[test]
fn query_parse_error_preserves_source_and_line() {
    let path = temp_path("float");
    std::fs::write(&path, b"0 nope 0\n").expect("invalid query writes");
    let error = match parse_query_file(&path, "query.txt", BvhModeArg::Unsigned) {
        Ok(_) => panic!("invalid float query must fail"),
        Err(error) => error,
    };
    std::fs::remove_file(&path).expect("query cleanup");

    assert!(matches!(error, WgMeshError::InvalidInput(_)), "{error:?}");
    let message = error.to_string();
    assert!(message.contains("query.txt line 1"), "{message}");
    let source = error.source().expect("ParseFloatError source is preserved");
    assert!(source.downcast_ref::<std::num::ParseFloatError>().is_some());
}
