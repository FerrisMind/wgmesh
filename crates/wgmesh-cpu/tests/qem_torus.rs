//! Regression tests for QEM simplification of closed torus meshes.
//!
//! The torus fixture used by the parity suite is a closed genus-1 torus with
//! 12 major segments and 8 tube segments (96 vertices, 192 faces). On heavily
//! reduced targets the collapse sequence can reach a duplicated-face state in
//! which one collapse pass would delete every remaining face; a positive target
//! must still yield a non-empty, valid mesh within the target bound.

use wgmesh_cpu::mesh_ops::{MeshEditResult, simplify_mesh};

/// Round to the six decimal places used by the committed OBJ fixtures so the
/// generated coordinates match fixture parsing bit for bit.
fn obj_coordinate(value: f64) -> f32 {
    format!("{value:.6}")
        .parse::<f32>()
        .expect("formatted coordinate parses as f32")
}

/// Closed triangulated torus matching the parity fixture: major radius 2.0,
/// tube radius 0.5, 12 segments around the major circle and 8 around the tube.
fn torus() -> (Vec<f32>, Vec<u32>) {
    let major = 2.0f64;
    let minor = 0.5f64;
    let major_segments = 12usize;
    let tube_segments = 8usize;
    let mut vertices = Vec::with_capacity(major_segments * tube_segments * 3);
    for j in 0..tube_segments {
        let v = j as f64 * std::f64::consts::TAU / tube_segments as f64;
        let ring = major + minor * v.cos();
        for i in 0..major_segments {
            let u = i as f64 * std::f64::consts::TAU / major_segments as f64;
            vertices.push(obj_coordinate(ring * u.cos()));
            vertices.push(obj_coordinate(ring * u.sin()));
            vertices.push(obj_coordinate(minor * v.sin()));
        }
    }
    let mut faces = Vec::with_capacity(major_segments * tube_segments * 6);
    for j in 0..tube_segments {
        let next_j = (j + 1) % tube_segments;
        for i in 0..major_segments {
            let next_i = (i + 1) % major_segments;
            let a = (j * major_segments + i) as u32;
            let b = (j * major_segments + next_i) as u32;
            let c = (next_j * major_segments + next_i) as u32;
            let d = (next_j * major_segments + i) as u32;
            faces.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    assert_eq!(vertices.len() / 3, 96);
    assert_eq!(faces.len() / 3, 192);
    (vertices, faces)
}

fn assert_valid_simplified(result: &MeshEditResult, target: usize, label: &str) {
    let vertex_count = result.vertices.len() / 3;
    assert!(
        result.vertices.len().is_multiple_of(3),
        "{label}: vertex buffer shape"
    );
    assert_eq!(
        result.vertex_remap.len(),
        vertex_count,
        "{label}: remap length"
    );
    assert!(
        result.faces.len().is_multiple_of(3),
        "{label}: face buffer shape"
    );
    let face_count = result.faces.len() / 3;
    assert!(
        (1..=target).contains(&face_count),
        "{label}: face count {face_count} outside 1..={target}"
    );
    assert!(
        result.vertices.iter().all(|value| value.is_finite()),
        "{label}: non-finite position"
    );
    for face in result.faces.as_chunks::<3>().0 {
        for &index in face {
            assert!(
                (index as usize) < vertex_count,
                "{label}: index {index} out of range for {vertex_count} vertices"
            );
        }
        assert!(
            face[0] != face[1] && face[1] != face[2] && face[0] != face[2],
            "{label}: repeated face index {face:?}"
        );
    }
    for &origin in &result.vertex_remap {
        assert!((origin as usize) < 96, "{label}: remap origin {origin}");
    }
}

#[test]
fn closed_torus_simplifies_to_nonzero_mesh_within_target() {
    let (vertices, faces) = torus();
    let target = 6;
    let result = simplify_mesh(&vertices, &faces, target);
    assert_valid_simplified(&result, target, "torus target 6");
    assert!(
        result.faces.len() / 3 < faces.len() / 3,
        "simplification must reduce the face count"
    );

    let again = simplify_mesh(&vertices, &faces, target);
    assert_eq!(again.vertices, result.vertices);
    assert_eq!(again.faces, result.faces);
    assert_eq!(again.vertex_remap, result.vertex_remap);
}

#[test]
fn closed_torus_stays_bounded_for_nearby_targets() {
    let (vertices, faces) = torus();
    for target in [8usize, 12, 16, 24] {
        let result = simplify_mesh(&vertices, &faces, target);
        assert_valid_simplified(&result, target, &format!("torus target {target}"));
    }
}
