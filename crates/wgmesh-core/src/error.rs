//! Error type, diagnostic payloads and result alias.

use std::fmt;

/// Diagnostic payload stored by [`WgMeshError`] variants.
///
/// Each payload carries a human-readable message and, when the failure
/// originated in an external error implementing [`std::error::Error`], the
/// original error as a preserved [`std::error::Error::source`]. Callers can
/// use [`ErrorDetail::message`] or `Display` for the message and
/// [`std::error::Error::source`] to reach and downcast the dependency error.
#[derive(Debug)]
pub struct ErrorDetail {
    message: String,
    source: Option<Box<dyn std::error::Error + Send + Sync + 'static>>,
}

impl ErrorDetail {
    /// Creates a detail with a diagnostic message and no source.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            source: None,
        }
    }

    /// Creates a detail that keeps `source` reachable through `source()`.
    pub fn with_source(
        message: impl Into<String>,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self {
            message: message.into(),
            source: Some(Box::new(source)),
        }
    }

    /// Returns the diagnostic message.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Returns whether this detail preserves an external error source.
    pub fn has_source(&self) -> bool {
        self.source.is_some()
    }

    /// Returns a copy of this detail with `prefix` prepended to its message.
    ///
    /// The preserved source, if any, is carried over unchanged.
    pub fn with_prefix(mut self, prefix: &str) -> Self {
        self.message = format!("{prefix}: {}", self.message);
        self
    }
}

impl fmt::Display for ErrorDetail {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ErrorDetail {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source
            .as_deref()
            .map(|source| source as &(dyn std::error::Error + 'static))
    }
}

impl AsRef<str> for ErrorDetail {
    fn as_ref(&self) -> &str {
        &self.message
    }
}

impl From<String> for ErrorDetail {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

impl From<&str> for ErrorDetail {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

/// Error type for all WgMesh operations.
///
/// Variant payloads preserve the original external error, when one exists, so
/// [`std::error::Error::source`] and downcasting reach the underlying wgpu,
/// uvunwrap, I/O, UTF-8, serialization or numeric error. Failures that have no
/// external error carry a diagnostic message only.
#[derive(Debug)]
#[non_exhaustive]
pub enum WgMeshError {
    /// No GPU adapter matched the request.
    NoAdapter(ErrorDetail),
    /// The requested backend or feature is unsupported.
    BackendUnsupported(ErrorDetail),
    /// The GPU device was lost or could not be created.
    DeviceLost(ErrorDetail),
    /// Input data was malformed or violated a contract.
    InvalidInput(ErrorDetail),
    /// A face or index referenced a missing element.
    IndexOutOfBounds {
        /// Referenced index that is out of range.
        index: u64,
        /// Length of the collection the index was checked against.
        len: u64,
    },
    /// The mesh was degenerate for the requested operation.
    DegenerateMesh(ErrorDetail),
    /// Mapping or polling a GPU buffer failed.
    BufferMapFailed(ErrorDetail),
    /// A GPU or format limit was exceeded.
    LimitExceeded(ErrorDetail),
    /// xatlas rejected or failed to process a mesh.
    XatlasError(ErrorDetail),
    /// File system I/O failed.
    IoError(std::io::Error),
    /// An internal invariant or backend operation failed.
    InternalError(ErrorDetail),
    /// An operation failed while mapping an external error, with both the
    /// operation context and the original error source preserved.
    External {
        /// Description of the operation that failed.
        context: String,
        /// Preserved external error.
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },
}

impl WgMeshError {
    /// Convenience constructor for invalid inputs from string slices.
    pub fn invalid_input(message: impl Into<String>) -> Self {
        Self::InvalidInput(ErrorDetail::new(message))
    }

    /// Wraps an external error while preserving its source chain.
    ///
    /// Use this instead of formatting an error into a string when converting
    /// failures from dependencies or platform APIs so callers can still inspect
    /// [`std::error::Error::source`] and downcast the original error.
    pub fn external(
        context: impl Into<String>,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::External {
            context: context.into(),
            source: Box::new(source),
        }
    }
}

impl fmt::Display for WgMeshError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter(detail) => write!(formatter, "no suitable GPU adapter: {detail}"),
            Self::BackendUnsupported(detail) => write!(formatter, "backend unsupported: {detail}"),
            Self::DeviceLost(detail) => {
                write!(formatter, "GPU device lost or creation failed: {detail}")
            }
            Self::InvalidInput(detail) => write!(formatter, "invalid input: {detail}"),
            Self::IndexOutOfBounds { index, len } => {
                write!(formatter, "index {index} out of bounds for length {len}")
            }
            Self::DegenerateMesh(detail) => write!(formatter, "degenerate mesh: {detail}"),
            Self::BufferMapFailed(detail) => write!(formatter, "GPU buffer map failed: {detail}"),
            Self::LimitExceeded(detail) => write!(formatter, "GPU limit exceeded: {detail}"),
            Self::XatlasError(detail) => write!(formatter, "xatlas error: {detail}"),
            Self::IoError(source) => write!(formatter, "I/O error: {source}"),
            Self::InternalError(detail) => write!(formatter, "internal error: {detail}"),
            Self::External { context, source } => write!(formatter, "{context}: {source}"),
        }
    }
}

impl std::error::Error for WgMeshError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NoAdapter(detail)
            | Self::BackendUnsupported(detail)
            | Self::DeviceLost(detail)
            | Self::InvalidInput(detail)
            | Self::DegenerateMesh(detail)
            | Self::BufferMapFailed(detail)
            | Self::LimitExceeded(detail)
            | Self::XatlasError(detail)
            | Self::InternalError(detail) => detail.source(),
            Self::IoError(source) => Some(source),
            Self::External { source, .. } => Some(&**source),
            Self::IndexOutOfBounds { .. } => None,
        }
    }
}

impl From<std::io::Error> for WgMeshError {
    fn from(source: std::io::Error) -> Self {
        Self::IoError(source)
    }
}

/// Result alias used across all WgMesh crates.
pub type Result<T> = core::result::Result<T, WgMeshError>;
