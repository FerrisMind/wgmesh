use super::*;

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
