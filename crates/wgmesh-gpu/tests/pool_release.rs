mod common;

use common::gpu_context;
use wgmesh_core::{
    ComputeChartsOptions, FillHolesOptions, MeshData, RemeshOptions, RemoveDegenerateOptions,
    SimplifyOptions,
};
use wgmesh_gpu::mesh::GpuExecutor;

fn mesh(positions: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> MeshData {
    MeshData::new(positions, faces).expect("test mesh must be valid")
}

fn cube() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
    )
}

fn grid(rows: u32, cols: u32) -> MeshData {
    let mut positions = Vec::new();
    for y in 0..=rows {
        for x in 0..=cols {
            positions.push([
                x as f32 / cols.max(1) as f32,
                y as f32 / rows.max(1) as f32,
                ((x * 3 + y * 5) % 7) as f32 * 0.05,
            ]);
        }
    }
    let mut faces = Vec::new();
    for y in 0..rows {
        for x in 0..cols {
            let a = y * (cols + 1) + x;
            let b = a + 1;
            let d = a + (cols + 1);
            let c = d + 1;
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
    }
    mesh(positions, faces)
}

fn assert_executor_pool_empty(executor: &GpuExecutor, operation: &str) {
    assert_eq!(
        executor.buffer_pool().free_buffer_count(),
        0,
        "{operation} must not park buffers in the executor pool"
    );
    assert_eq!(
        executor.buffer_pool().free_buffer_bytes(),
        0,
        "{operation} must not park buffer bytes in the executor pool"
    );
}

#[test]
fn connectivity_leaves_executor_pool_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&cube()).expect("upload");
    let connectivity = executor
        .connectivity(&gpu_mesh)
        .expect("connectivity must succeed");
    assert!(
        connectivity.num_edges() > 0,
        "connectivity must produce edges"
    );
    assert_executor_pool_empty(&executor, "connectivity");
}

#[test]
fn geometry_leaves_executor_pool_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&cube()).expect("upload");
    let geometry = executor.geometry(&gpu_mesh).expect("geometry must succeed");
    assert_eq!(
        geometry.face_areas().len(),
        12,
        "geometry must produce one area per cube face"
    );
    assert_executor_pool_empty(&executor, "geometry");
}

#[test]
fn compute_charts_leaves_executor_pool_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&grid(3, 3)).expect("upload");
    let options = ComputeChartsOptions::default();
    let charts = executor
        .compute_charts(&gpu_mesh, &options)
        .expect("compute_charts must succeed");
    assert!(
        charts.charts().chart_count() > 0,
        "compute_charts must produce at least one chart"
    );
    assert_executor_pool_empty(&executor, "compute_charts");
}

#[test]
fn simplify_leaves_executor_pool_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&grid(3, 3)).expect("upload");
    let options = SimplifyOptions::default().with_target_faces(4);
    let result = executor
        .simplify(&gpu_mesh, &options)
        .expect("simplify must succeed");
    assert!(
        result.mesh().face_count() <= 4,
        "simplify must reach the requested target"
    );
    assert_executor_pool_empty(&executor, "simplify");
}

#[test]
fn remesh_leaves_executor_pool_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&cube()).expect("upload");
    let options = RemeshOptions::default().with_resolution(8).with_band(1.0);
    let result = executor
        .remesh(&gpu_mesh, &options)
        .expect("remesh must succeed");
    assert!(result.mesh().face_count() > 0, "remesh must produce faces");
    assert_executor_pool_empty(&executor, "remesh");
}

#[test]
fn remove_degenerate_faces_leaves_executor_pool_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&cube()).expect("upload");
    let options = RemoveDegenerateOptions::default();
    let result = executor
        .remove_degenerate_faces(&gpu_mesh, &options)
        .expect("remove_degenerate_faces must succeed");
    assert_eq!(
        result.mesh().face_count(),
        12,
        "cube has no degenerate faces to remove"
    );
    assert_executor_pool_empty(&executor, "remove_degenerate_faces");
}

#[test]
fn fill_holes_leaves_executor_pool_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&grid(3, 3)).expect("upload");
    let options = FillHolesOptions::default().with_max_hole_perimeter(5.0);
    let result = executor
        .fill_holes(&gpu_mesh, &options)
        .expect("fill_holes must succeed");
    assert!(
        result.mesh().face_count() > 0,
        "fill_holes must return a mesh"
    );
    assert_executor_pool_empty(&executor, "fill_holes");
}

#[test]
fn repair_non_manifold_edges_leaves_executor_pool_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&cube()).expect("upload");
    let result = executor
        .repair_non_manifold_edges(&gpu_mesh)
        .expect("repair_non_manifold_edges must succeed");
    assert!(
        result.mesh().face_count() > 0,
        "repair_non_manifold_edges must return a mesh"
    );
    assert_executor_pool_empty(&executor, "repair_non_manifold_edges");
}

#[test]
fn unify_face_orientations_leaves_executor_pool_empty() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&cube()).expect("upload");
    let result = executor
        .unify_face_orientations(&gpu_mesh)
        .expect("unify_face_orientations must succeed");
    assert!(
        result.mesh().face_count() > 0,
        "unify_face_orientations must return a mesh"
    );
    assert_executor_pool_empty(&executor, "unify_face_orientations");
}

#[test]
fn compute_charts_repeats_match_after_release() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&grid(3, 3)).expect("upload");
    let options = ComputeChartsOptions::default();
    let first = executor
        .compute_charts(&gpu_mesh, &options)
        .expect("first compute_charts must succeed");
    assert_executor_pool_empty(&executor, "first compute_charts");
    let second = executor
        .compute_charts(&gpu_mesh, &options)
        .expect("second compute_charts must succeed");
    assert_executor_pool_empty(&executor, "second compute_charts");
    assert_eq!(
        first.charts(),
        second.charts(),
        "repeated compute_charts must return identical CPU chart data"
    );
}

#[test]
fn remove_degenerate_faces_repeats_match_after_release() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&cube()).expect("upload");
    let options = RemoveDegenerateOptions::default();
    let first = executor
        .remove_degenerate_faces(&gpu_mesh, &options)
        .expect("first remove_degenerate_faces must succeed");
    assert_executor_pool_empty(&executor, "first remove_degenerate_faces");
    let first_data = first
        .mesh()
        .to_mesh_data(&ctx)
        .expect("first readback must succeed");
    let second = executor
        .remove_degenerate_faces(&gpu_mesh, &options)
        .expect("second remove_degenerate_faces must succeed");
    assert_executor_pool_empty(&executor, "second remove_degenerate_faces");
    let second_data = second
        .mesh()
        .to_mesh_data(&ctx)
        .expect("second readback must succeed");
    assert_eq!(
        first_data, second_data,
        "repeated remove_degenerate_faces must return identical CPU mesh data"
    );
}
