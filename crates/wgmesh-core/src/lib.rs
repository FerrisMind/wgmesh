//! Core types, errors and contracts for WgMesh.

#![forbid(unsafe_code)]

pub mod backend;
pub mod error;
pub mod layout;
pub mod mesh_data;
pub mod options;
pub mod stats;

pub use backend::{AdapterPreference, Backend};
pub use error::{Result, WgMeshError};
pub use layout::{GpuFace, GpuVertex};
pub use mesh_data::MeshData;
pub use options::{
    FillHolesOptions, RemoveDegenerateOptions, RemoveSmallComponentsOptions, SignedDistanceMode,
    SimplifyOptions,
};
pub use stats::OpStats;

#[cfg(test)]
mod tests;
