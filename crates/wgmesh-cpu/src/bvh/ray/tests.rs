use super::*;
use crate::bvh::{MeshBvh, vertex};

/// Append one triangle with its own three vertices; returns its face id.
fn push_triangle(vertices: &mut Vec<f32>, faces: &mut Vec<u32>, triangle: [[f32; 3]; 3]) -> u32 {
    let first_vertex = (vertices.len() / 3) as u32;
    for point in triangle {
        vertices.extend_from_slice(&point);
    }
    faces.extend_from_slice(&[first_vertex, first_vertex + 1, first_vertex + 2]);
    (faces.len() / 3 - 1) as u32
}

/// Two large overlapping triangles on `z = 1` that both contain
/// `(-0.5, -0.5, 1)`: face 11 has a negative-x centroid (left leaf, visited
/// first) and face 0 has a positive-x centroid (right leaf, visited second
/// with an equal slab entry and equal hit `t`). Ten small dummy triangles on
/// `z = 0` force the median split to separate them into two leaves.
fn cross_leaf_equal_t_mesh() -> (Vec<f32>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut faces = Vec::new();

    let right_low_id = [[4.0, 4.0, 1.0], [-6.0, 4.0, 1.0], [4.0, -6.0, 1.0]];
    assert_eq!(push_triangle(&mut vertices, &mut faces, right_low_id), 0);

    for index in 0..5 {
        let offset = index as f32 * 0.1;
        let dummy = [
            [-5.2 + offset, -0.2, 0.0],
            [-4.8 + offset, -0.2, 0.0],
            [-5.0 + offset, 0.2, 0.0],
        ];
        push_triangle(&mut vertices, &mut faces, dummy);
    }

    for index in 0..5 {
        let offset = index as f32 * 0.1;
        let dummy = [
            [4.8 + offset, -0.2, 0.0],
            [5.2 + offset, -0.2, 0.0],
            [5.0 + offset, 0.2, 0.0],
        ];
        push_triangle(&mut vertices, &mut faces, dummy);
    }

    let left_high_id = [[-4.0, -4.0, 1.0], [6.0, -4.0, 1.0], [-4.0, 6.0, 1.0]];
    assert_eq!(push_triangle(&mut vertices, &mut faces, left_high_id), 11);
    (vertices, faces)
}

#[test]
fn cross_leaf_equal_t_tie_visits_lower_face_id_second() {
    let (vertices, faces) = cross_leaf_equal_t_mesh();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build tie mesh");
    let low_position = bvh
        .tri_order
        .iter()
        .position(|&id| id == 0)
        .expect("face 0 in trip order");
    let high_position = bvh
        .tri_order
        .iter()
        .position(|&id| id == 11)
        .expect("face 11 in trip order");
    assert!(
        low_position > high_position,
        "face 0 must be visited after face 11: low={low_position} high={high_position}"
    );

    let hit = bvh
        .ray_trace(&[[-0.5, -0.5, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("trace ray")
        .remove(0);
    assert_eq!(hit.face_id, Some(0));
    assert!((hit.depth - 1.0).abs() <= 1e-6, "depth {}", hit.depth);
    for axis in 0..3 {
        let expected = [-0.5, -0.5, 1.0][axis];
        assert!((hit.position[axis] - expected).abs() <= 1e-6);
    }
}

#[test]
fn safe_divide_matches_cubvh_epsilon_branches() {
    let epsilon = 1e-6f32;
    assert_eq!(safe_divide(1.0, 0.0), -(1.0 / epsilon));
    assert_eq!(safe_divide(1.0, -0.0), -(1.0 / epsilon));
    assert_eq!(safe_divide(1.0, -1e-7), -(1.0 / epsilon));
    assert_eq!(safe_divide(1.0, 1e-7), 1.0 / epsilon);
    assert_eq!(safe_divide(2.0, -1e-7), -(2.0 / epsilon));
    assert_eq!(safe_divide(2.0, 1e-7), 2.0 / epsilon);
    // At the epsilon boundary the normal division branch is used.
    assert_eq!(safe_divide(1.0, 1e-6), 1.0 / 1e-6);
    assert_eq!(safe_divide(1.0, 2.0), 0.5);
}

#[test]
fn ray_triangle_t_boundaries_and_rejections() {
    let a = [0.0, 0.0, 0.0];
    let b = [1.0, 0.0, 0.0];
    let c = [0.0, 1.0, 0.0];
    let downward = [0.0, 0.0, -1.0];

    let interior = ray_triangle_t([0.25, 0.25, 1.0], downward, a, b, c);
    assert!((interior - 1.0).abs() <= 1e-6, "interior t {interior}");

    // Vertex and edge (barycentric boundary u=0, v=0, u+v=1) hits are valid.
    for origin in [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.5, 0.5, 1.0],
    ] {
        let t = ray_triangle_t(origin, downward, a, b, c);
        assert!((t - 1.0).abs() <= 1e-6, "boundary origin {origin:?} t {t}");
    }

    assert_eq!(
        ray_triangle_t([0.75, 0.75, 1.0], downward, a, b, c),
        REJECTED_RAY_T
    );
    assert_eq!(
        ray_triangle_t([0.25, 0.25, 1.0], [0.0, 0.0, 1.0], a, b, c),
        REJECTED_RAY_T
    );
    assert_eq!(
        ray_triangle_t([0.25, 0.25, 1.0], [1.0, 0.0, 0.0], a, b, c),
        REJECTED_RAY_T
    );
}

#[test]
fn ray_triangle_t_rejects_nan_and_overflowed_barycentrics() {
    let a = [0.0, 0.0, 0.0];
    let b = [1.0, 0.0, 0.0];
    let c = [0.0, 1.0, 0.0];
    let downward = [0.0, 0.0, -1.0];

    // NaN components must fail the positive acceptance predicate instead of
    // slipping through negated comparisons.
    assert_eq!(
        ray_triangle_t([f32::NAN, 0.25, 1.0], downward, a, b, c),
        REJECTED_RAY_T
    );
    assert_eq!(
        ray_triangle_t([0.25, 0.25, 1.0], [f32::NAN, 0.0, -1.0], a, b, c),
        REJECTED_RAY_T
    );

    // Huge finite triangle and ray: the f32 barycentric math overflows to
    // NaN, which must reject rather than record a bogus finite `t`.
    let huge_a = [0.0, 0.0, 0.0];
    let huge_b = [0.0, 1e19, 0.0];
    let huge_c = [0.0, 0.0, 1e19];
    let huge_t = ray_triangle_t([0.0, 1e19, 1e19], [1e35, 0.0, 0.0], huge_a, huge_b, huge_c);
    assert_eq!(huge_t, REJECTED_RAY_T);
}

#[test]
fn ray_aabb_entry_handles_extreme_finite_coordinates_without_nan() {
    let min = [0.0, 0.0, 0.0];
    let max = [1.0, 1.0, 1.0];

    // Subtraction overflows to infinity; the slab entry must remain a clean
    // miss rather than a NaN.
    let entry = ray_aabb_entry([-f32::MAX, 0.5, 0.5], [1e35, 0.0, 0.0], min, max);
    assert!(!entry.is_nan(), "extreme slab entry is NaN: {entry}");
    assert!(entry > MAX_RAY_DISTANCE, "extreme ray must miss: {entry}");

    // Zero-direction axis with finite extreme coordinates stays a clean miss.
    let entry = ray_aabb_entry([f32::MAX, 0.5, 0.5], [0.0, 1.0, 0.0], min, max);
    assert!(!entry.is_nan());
    assert!(
        entry > MAX_RAY_DISTANCE,
        "outside slab must reject: {entry}"
    );

    // Origin exactly on an extreme finite slab boundary is accepted.
    let extreme = [-f32::MAX, 0.0, 0.0];
    let entry = ray_aabb_entry(
        extreme,
        [0.0, 1.0, 0.0],
        [extreme[0], 0.0, 0.0],
        [extreme[0], 1.0, 1.0],
    );
    assert_eq!(entry, 0.0);
}

#[test]
fn ray_aabb_entry_uses_explicit_zero_slab_and_handles_equality() {
    let min = [0.0, 0.0, 0.0];
    let max = [1.0, 1.0, 1.0];

    let entry = ray_aabb_entry([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], min, max);
    assert_eq!(entry, 1.0);
    let entry = ray_aabb_entry([0.5, 0.5, -1.0], [0.0, 0.0, 1.0], min, max);
    assert_eq!(entry, 1.0);
    let entry = ray_aabb_entry([0.5, 0.5, 2.0], [0.0, 0.0, -1.0], min, max);
    assert_eq!(entry, 1.0);

    // Axis-parallel ray outside a slab on a zero-direction axis.
    let entry = ray_aabb_entry([2.0, 0.5, -1.0], [0.0, 0.0, 1.0], min, max);
    assert!(
        entry > MAX_RAY_DISTANCE,
        "outside slab must reject: {entry}"
    );
    // Origin exactly on a slab boundary is accepted (inclusive).
    let entry = ray_aabb_entry([0.0, 0.5, -1.0], [0.0, 0.0, 1.0], min, max);
    assert_eq!(entry, 1.0);
    // Box entirely behind the origin.
    let entry = ray_aabb_entry([0.5, 0.5, 2.0], [0.0, 0.0, 1.0], min, max);
    assert!(entry > MAX_RAY_DISTANCE, "behind box must reject: {entry}");
    // Origin inside: tmin is negative, never a NaN, and is <= any hit t.
    let entry = ray_aabb_entry([0.5, 0.5, 0.5], [1.0, 0.0, 0.0], min, max);
    assert_eq!(entry, -0.5);
    // Subnormal direction with origin on the slab boundary avoids 0*inf NaN.
    let entry = ray_aabb_entry([0.0, 0.5, -1.0], [0.0, 0.0, f32::from_bits(1)], min, max);
    assert!(!entry.is_nan());
}

#[test]
fn ray_trace_vertex_helper_stays_in_range() {
    // Guard the test helper itself against edits that break the tie setup.
    let (vertices, faces) = cross_leaf_equal_t_mesh();
    assert_eq!(faces.len() / 3, 12);
    let triangle = vertex(&vertices, faces[0] as usize);
    assert_eq!(triangle, [4.0, 4.0, 1.0]);
}
