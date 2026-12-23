//! Core types, errors and contracts for WgMesh.

#![forbid(unsafe_code)]

pub mod backend;
pub mod error;

pub use backend::{AdapterPreference, Backend};
pub use error::{Result, WgMeshError};

#[cfg(test)]
mod tests;
