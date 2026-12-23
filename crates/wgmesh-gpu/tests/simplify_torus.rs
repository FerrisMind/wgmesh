//! GPU semantic parity check for closed torus simplification.
//!
//! CPU regression coverage lives in `wgmesh-cpu/tests/qem_torus.rs`; this test
//! exercises the same generated torus on the GPU path and asserts the shared
//! contract: a positive target reduces to a valid non-empty mesh within the
//! target bound, deterministically. Skips explicitly when no GPU adapter is
//! available unless `WGMESH_REQUIRE_GPU` is set.

mod common;

use common::gpu_context;
use wgmesh_core::{MeshData, SimplifyOptions};
use wgmesh_gpu::mesh::GpuExecutor;

fn obj_coordinate(value: f64) -> f32 {
    format!("{value:.6}")
        .parse::<f32>()
        .expect("formatted coordinate parses as f32")
}

/// Closed triangulated torus matching the parity fixture: major radius 2.0,
/// tube radius 0.5, 12 major segments and 8 tube segments.
fn torus() -> MeshData {
    let major = 2.0f64;
    let minor = 0.5f64;
    let major_segments = 12usize;
    let tube_segments = 8usize;
    let mut positions = Vec::with_capacity(major_segments * tube_segments);
    for j in 0..tube_segments {
        let v = j as f64 * std::f64::consts::TAU / tube_segments as f64;
        let ring = major + minor * v.cos();
        for i in 0..major_segments {
            let u = i as f64 * std::f64::consts::TAU / major_segments as f64;
            positions.push([
                obj_coordinate(ring * u.cos()),
                obj_coordinate(ring * u.sin()),
                obj_coordinate(minor * v.sin()),
            ]);
        }
    }
    let mut faces = Vec::with_capacity(major_segments * tube_segments * 2);
    for j in 0..tube_segments {
        let next_j = (j + 1) % tube_segments;
        for i in 0..major_segments {
            let next_i = (i + 1) % major_segments;
            let a = (j * major_segments + i) as u32;
            let b = (j * major_segments + next_i) as u32;
            let c = (next_j * major_segments + next_i) as u32;
            let d = (next_j * major_segments + i) as u32;
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
    }
    assert_eq!(positions.len(), 96);
    assert_eq!(faces.len(), 192);
    MeshData::new(positions, faces).expect("torus mesh is valid")
}

fn simplify(executor: &mut GpuExecutor, data: &MeshData, target: usize) -> MeshData {
    let options = SimplifyOptions::default().with_target_faces(target);
    let gpu_mesh = executor.upload(data).expect("upload");
    let result = executor
        .simplify(&gpu_mesh, &options)
        .expect("simplify must succeed");
    result
        .mesh()
        .to_mesh_data(executor.context())
        .expect("readback must succeed")
}

fn assert_valid_simplified(data: &MeshData, target: usize, label: &str) {
    let face_count = data.num_faces();
    assert!(
        (1..=target).contains(&face_count),
        "{label}: face count {face_count} outside 1..={target}"
    );
    assert!(
        face_count < 192,
        "{label}: simplification did not reduce the mesh"
    );
    for position in data.positions() {
        assert!(
            position.iter().all(|value| value.is_finite()),
            "{label}: non-finite position {position:?}"
        );
    }
    for face in data.faces() {
        for &index in face {
            assert!(
                (index as usize) < data.num_vertices(),
                "{label}: index {index} out of range for {} vertices",
                data.num_vertices()
            );
        }
        assert!(
            face[0] != face[1] && face[1] != face[2] && face[0] != face[2],
            "{label}: repeated face index {face:?}"
        );
    }
}

#[test]
fn gpu_simplify_closed_torus_stays_within_target_and_deterministic() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let data = torus();
    for target in [6usize, 12] {
        let label = format!("gpu torus target {target}");
        let first = simplify(&mut executor, &data, target);
        assert_valid_simplified(&first, target, &label);
        let second = simplify(&mut executor, &data, target);
        assert_eq!(second.positions(), first.positions(), "{label}: positions");
        assert_eq!(second.faces(), first.faces(), "{label}: faces");
    }
}
