//! Core types, errors and contracts for WgMesh.
//!
//! This crate is an internal implementation detail. Use the `wgmesh` facade
//! for the supported public API.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod backend;
pub mod connectivity;
pub mod cu_math;
pub mod error;
pub mod geometry;
pub mod layout;
pub mod mesh_data;
pub mod options;
pub mod query;
pub mod stats;
pub mod uv;

pub use backend::{AdapterPreference, Backend};
pub use connectivity::{BoundaryLoops, ComponentIds, Connectivity, Csr};
pub use error::{ErrorDetail, Result, WgMeshError};
pub use geometry::Geometry;
pub use layout::{GpuFace, GpuVertex};
pub use mesh_data::MeshData;
pub use options::{
    DistanceOptions, FillHolesOptions, RemeshGrid, RemeshOptions, RemoveDegenerateOptions,
    RemoveSmallComponentsOptions, SignedDistanceMode, SignedDistanceOptions, SimplifyOptions,
};
pub use query::{DistanceResult, RayTraceResult};
pub use stats::OpStats;
pub use uv::{
    ChartData, ChartOptions, ComputeChartsOptions, PackOptions, UvUnwrapData, UvUnwrapOptions,
    UvUnwrapResult,
};

#[cfg(test)]
mod tests;
