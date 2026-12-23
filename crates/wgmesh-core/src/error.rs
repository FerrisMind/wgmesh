/// Error type for all WgMesh operations.
#[derive(Debug, thiserror::Error)]
pub enum WgMeshError {
    #[error("no suitable GPU adapter: {0}")]
    NoAdapter(String),
    #[error("backend unsupported: {0}")]
    BackendUnsupported(String),
    #[error("GPU device lost or creation failed: {0}")]
    DeviceLost(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("index {index} out of bounds for length {len}")]
    IndexOutOfBounds { index: u64, len: u64 },
    #[error("degenerate mesh: {0}")]
    DegenerateMesh(String),
    #[error("GPU buffer map failed: {0}")]
    BufferMapFailed(String),
    #[error("GPU limit exceeded: {0}")]
    LimitExceeded(String),
    #[error("xatlas error: {0}")]
    XatlasError(String),
    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),
    #[error("internal error: {0}")]
    InternalError(String),
}

impl WgMeshError {
    /// Convenience constructor for invalid inputs from string slices.
    pub fn invalid_input(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }
}

/// Result alias used across all WgMesh crates.
pub type Result<T> = core::result::Result<T, WgMeshError>;
