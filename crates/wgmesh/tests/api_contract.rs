//! Compile-time public facade trait contract assertions.
//!
//! These tests do not execute behavior; they fail to compile if a public
//! facade type loses a documented auto or derive trait. Optional backend types
//! are gated behind their Cargo features so the file compiles under default,
//! `--no-default-features`, and `--all-features`.

use std::fmt::Debug;

use wgmesh::{
    AdapterPreference, Backend, BoundaryLoops, ChartData, ChartOptions, ComponentIds,
    ComputeChartsOptions, Connectivity, Csr, DistanceOptions, DistanceResult, ErrorDetail,
    FillHolesOptions, Geometry, GpuContext, Mesh, MeshData, OpStats, PackOptions, RayTraceResult,
    RemeshGrid, RemeshOptions, RemoveDegenerateOptions, RemoveSmallComponentsOptions,
    SignedDistanceMode, SignedDistanceOptions, SimplifyOptions, UvUnwrapData, UvUnwrapOptions,
    UvUnwrapResult, WgMeshError,
};

fn assert_value_traits<T: Debug + Clone + PartialEq + Send + Sync + 'static>() {}

fn assert_handle_traits<T: Debug + Send + Sync + 'static>() {}

fn assert_clone_send_sync<T: Debug + Clone + Send + Sync + 'static>() {}

fn assert_error_traits<E: Debug + std::error::Error + Send + Sync + 'static>() {}

#[test]
fn backend_and_error_types_have_contract_traits() {
    assert_value_traits::<Backend>();
    assert_value_traits::<AdapterPreference>();
    assert_error_traits::<WgMeshError>();
    assert_error_traits::<ErrorDetail>();
}

#[test]
fn mesh_and_analysis_value_types_have_contract_traits() {
    assert_value_traits::<MeshData>();
    assert_value_traits::<Geometry>();
    assert_value_traits::<Connectivity>();
    assert_value_traits::<Csr>();
    assert_value_traits::<ComponentIds>();
    assert_value_traits::<BoundaryLoops>();
    assert_value_traits::<OpStats>();
    assert_value_traits::<DistanceResult>();
    assert_value_traits::<RayTraceResult>();
}

#[test]
fn option_types_have_contract_traits() {
    assert_value_traits::<SimplifyOptions>();
    assert_value_traits::<RemoveDegenerateOptions>();
    assert_value_traits::<FillHolesOptions>();
    assert_value_traits::<RemoveSmallComponentsOptions>();
    assert_value_traits::<RemeshGrid>();
    assert_value_traits::<RemeshOptions>();
    assert_value_traits::<SignedDistanceMode>();
    assert_value_traits::<DistanceOptions>();
    assert_value_traits::<SignedDistanceOptions>();
}

#[test]
fn uv_value_and_option_types_have_contract_traits() {
    assert_value_traits::<ChartData>();
    assert_value_traits::<ChartOptions>();
    assert_value_traits::<ComputeChartsOptions>();
    assert_value_traits::<PackOptions>();
    assert_value_traits::<UvUnwrapOptions>();
    assert_value_traits::<UvUnwrapData>();
    assert_value_traits::<UvUnwrapResult>();
}

#[test]
fn facade_handles_are_debug_send_sync() {
    assert_handle_traits::<Mesh>();
    assert_clone_send_sync::<GpuContext>();
}

#[cfg(feature = "xatlas")]
#[test]
fn xatlas_uv_types_have_contract_traits() {
    assert_value_traits::<wgmesh::UvAtlas>();
    let _ = wgmesh::uv_unwrap_robust;
    let _ = wgmesh::uv_unwrap_with_charts;
    let _ = wgmesh::area_weighted_vertex_normals;
    let _ = wgmesh::welded_vertex_normals;
}

#[cfg(feature = "uvunwrap")]
#[test]
fn uvunwrap_types_have_contract_traits() {
    assert_value_traits::<wgmesh::Density>();
    assert_value_traits::<wgmesh::Packing>();
    assert_value_traits::<wgmesh::UvunwrapOptions>();
    let _ = wgmesh::uv_unwrap_uvunwrap;
}
