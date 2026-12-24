use super::*;

fn simplify_pass(
    positions: &[[f32; 3]],
    origins: &[u32],
    faces: &[[u32; 3]],
    threshold: f32,
    lambda_edge_length: f32,
    lambda_skinny: f32,
) -> PassOutput {
    simplify_pass_with_target(
        positions,
        origins,
        faces,
        threshold,
        lambda_edge_length,
        lambda_skinny,
        None,
    )
}

#[test]
fn qem_evaluates_plane_distance_squared() {
    let mut q = Qem::default();
    q.add_plane([0.0, 0.0, 1.0, -0.25]);
    assert!((q.evaluate([0.0, 0.0, 0.75]) - 0.25).abs() < 1e-6);
    assert!((q.evaluate([0.0, 0.0, 0.25]) - 0.0).abs() < 1e-6);
}

#[test]
fn pack_orders_by_cost_then_edge_id() {
    let a = pack_edge(5, 1e-3);
    let b = pack_edge(1, 2e-3);
    assert!(a < b);
    let c = pack_edge(2, 1e-3);
    assert!(c < a);
    // The reference packs cost bits without sign normalization: a negative QEM
    // round-off value sets the sign bit and orders above non-negative
    // costs instead of becoming the cheapest edge.
    let d = pack_edge(0, -1e-8);
    let z = pack_edge(u32::MAX, 0.0);
    assert!(z < d);
}

#[test]
fn noop_target_leaves_mesh_untouched() {
    // Audit T14 / reference parity: when `num_faces <= target_num_faces` the
    // mesh must be returned unchanged, including unreferenced vertices and
    // the original face index order.
    let vertices = [
        0.0f32, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        9.0, 9.0, 9.0, // 3 unreferenced
    ];
    let faces = [2u32, 1, 0];
    for target in [10usize, 1usize] {
        let result = simplify_cumesh(&vertices, &faces, target);
        assert_eq!(result.vertices, vertices, "target={target}");
        assert_eq!(result.faces, faces, "target={target}");
        assert_eq!(result.vertex_remap, vec![0, 1, 2, 3], "target={target}");
    }
}

#[test]
fn degenerate_faces_stay_finite_and_deterministic() {
    let vertices = [
        0.0f32, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        2.0, 0.0, 0.0, // 2 collinear with 0/1
        0.0, 1.0, 0.0, // 3
    ];
    let faces = [0u32, 1, 2, 0, 1, 3];
    let first = simplify_cumesh(&vertices, &faces, 1);
    let second = simplify_cumesh(&vertices, &faces, 1);
    assert_eq!(first.vertices, second.vertices);
    assert_eq!(first.faces, second.faces);
    assert_eq!(first.vertex_remap, second.vertex_remap);
    assert!(first.vertices.iter().all(|v| v.is_finite()));
    let vc = first.vertices.len() / 3;
    assert!(first.faces.iter().all(|&i| (i as usize) < vc));
    assert_eq!(first.vertex_remap.len(), vc);
}

fn flat_grid() -> (Vec<[f32; 3]>, Vec<u32>, Vec<[u32; 3]>) {
    // 3x3 flat grid (x, y in 0..=2, z = 0), 8 triangles.
    let mut positions = Vec::new();
    for j in 0..=2u32 {
        for i in 0..=2u32 {
            positions.push([i as f32, j as f32, 0.0]);
        }
    }
    let mut flat_faces = Vec::new();
    for j in 0..2u32 {
        for i in 0..2u32 {
            let v00 = j * 3 + i;
            let v10 = v00 + 1;
            let v01 = v00 + 3;
            let v11 = v01 + 1;
            flat_faces.extend_from_slice(&[v00, v01, v11, v00, v11, v10]);
        }
    }
    let faces = flat_faces
        .as_chunks::<3>()
        .0
        .iter()
        .map(|f| [f[0], f[1], f[2]])
        .collect();
    (positions, flat_faces, faces)
}

#[test]
fn simplify_pass_respects_lambda_edge_length() {
    let (positions, _, faces) = flat_grid();
    let origins: Vec<u32> = (0..positions.len() as u32).collect();
    let threshold = 1e-8;

    let without_penalty = simplify_pass(&positions, &origins, &faces, threshold, 0.0, 0.0);
    assert!(
        without_penalty.collapsed > 0,
        "zero edge-length penalty collapses flat edges at threshold {threshold}"
    );
    assert!(without_penalty.faces.len() < faces.len());

    let default = simplify_pass(&positions, &origins, &faces, threshold, 1e-2, 0.0);
    assert_eq!(
        default.collapsed, 0,
        "default edge-length penalty exceeds threshold {threshold}"
    );
    assert_eq!(default.faces, faces);
}

#[test]
fn simplify_pass_respects_lambda_skinny() {
    // Non-planar two-triangle strip. Face [1,2,3] is nearly collinear (skinny
    // after the [0,1] collapse) and mildly bent out of plane, so the QEM cost
    // at the edge midpoint stays tiny while the skinny penalty dominates.
    let positions = vec![
        [0.0, 0.0, 0.0],    // 0
        [1.0, 0.0, 0.0],    // 1
        [2.0, 0.01, 0.001], // 2
        [3.0, 0.0, 0.002],  // 3
    ];
    let origins: Vec<u32> = (0..positions.len() as u32).collect();
    let faces = vec![[0u32, 1, 2], [1, 2, 3]];
    let threshold = 1e-4;

    let without_penalty = simplify_pass(&positions, &origins, &faces, threshold, 0.0, 0.0);
    assert_eq!(
        without_penalty.collapsed, 1,
        "zero skinny penalty collapses edge [0,1] at threshold {threshold}"
    );
    assert_eq!(without_penalty.faces.len(), 1);

    let default = simplify_pass(&positions, &origins, &faces, threshold, 0.0, 1e-3);
    assert_eq!(
        default.collapsed, 0,
        "default skinny penalty rejects edge [0,1] at threshold {threshold}"
    );
    assert_eq!(default.faces, faces);
}
