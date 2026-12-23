//! Core types, errors and contracts for WgMesh.

#![forbid(unsafe_code)]

pub mod backend;
pub mod error;

pub use backend::{AdapterPreference, Backend};
pub use error::{Result, WgMeshError};

#[cfg(test)]
mod tests {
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
}
