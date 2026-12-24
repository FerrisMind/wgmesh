use super::*;

fn assert_error_traits<T: std::error::Error + Send + Sync + 'static>() {}

#[test]
fn error_implements_std_error_send_sync() {
    assert_error_traits::<WgMeshError>();
}

#[test]
fn backend_default_is_auto() {
    assert_eq!(Backend::default(), Backend::Auto);
    assert_eq!(AdapterPreference::default(), AdapterPreference::Auto);
}

#[test]
fn invalid_input_display_is_non_empty() {
    let err = WgMeshError::invalid_input("bad index");
    assert!(err.to_string().contains("bad index"));
}

#[derive(Debug)]
struct RootCause;

impl std::fmt::Display for RootCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("root cause")
    }
}

impl std::error::Error for RootCause {}

#[derive(Debug)]
struct DependencyError {
    source: RootCause,
}

impl std::fmt::Display for DependencyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("dependency failed")
    }
}

impl std::error::Error for DependencyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

#[test]
fn external_error_preserves_context_and_source_chain() {
    let err = WgMeshError::external("loading mesh", DependencyError { source: RootCause });
    assert_eq!(err.to_string(), "loading mesh: dependency failed");

    let source = std::error::Error::source(&err).expect("external source is preserved");
    assert!(source.downcast_ref::<DependencyError>().is_some());
    assert!(
        source
            .source()
            .and_then(|root| root.downcast_ref::<RootCause>())
            .is_some(),
        "nested source chain is preserved"
    );
}

#[test]
fn io_error_preserves_source() {
    let io = std::io::Error::new(std::io::ErrorKind::NotFound, "missing input");
    let err = WgMeshError::from(io);
    let source = std::error::Error::source(&err).expect("io source is preserved");
    let io = source
        .downcast_ref::<std::io::Error>()
        .expect("source is the original io error");
    assert_eq!(io.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn detail_payload_preserves_prefixed_context_and_source_chain() {
    let detail = ErrorDetail::with_source("bad index", DependencyError { source: RootCause });
    assert!(detail.has_source());
    assert_eq!(detail.message(), "bad index");
    let detail = detail.with_prefix("mesh.obj");
    assert_eq!(detail.message(), "mesh.obj: bad index");
    assert!(detail.has_source(), "with_prefix must retain the source");

    let err = WgMeshError::InvalidInput(detail);
    assert_eq!(err.to_string(), "invalid input: mesh.obj: bad index");
    let source = std::error::Error::source(&err).expect("detail source is direct");
    assert!(source.downcast_ref::<DependencyError>().is_some());
    assert!(
        source
            .source()
            .and_then(|root| root.downcast_ref::<RootCause>())
            .is_some(),
        "nested source chain is preserved"
    );
}
