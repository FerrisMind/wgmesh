use super::*;
use crate::MeshData;

fn mesh(positions: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> MeshData {
    MeshData::new(positions, faces).expect("test mesh should be valid")
}

fn square() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
}

fn cube() -> MeshData {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let faces = vec![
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
    ];
    mesh(positions, faces)
}

#[test]
fn empty_mesh_has_empty_connectivity() {
    let connectivity = compute(&MeshData::default()).expect("empty mesh is valid");

    assert!(connectivity.edges().is_empty());
    assert!(connectivity.boundaries().is_empty());
    assert!(connectivity.vert_is_boundary().is_empty());
    assert!(connectivity.vert_is_manifold().is_empty());
    assert!(connectivity.vert2face().is_empty());
    assert!(connectivity.vert2edge().is_empty());
    assert!(connectivity.edge2face().is_empty());
    assert!(connectivity.face2edge().is_empty());
    assert!(connectivity.vert2bound().is_empty());
    assert!(connectivity.manifold_face_adj().is_empty());
    assert!(connectivity.manifold_bound_adj().is_empty());
    assert!(connectivity.face_components().is_empty());
    assert!(connectivity.face_components().ids().is_empty());
    assert!(connectivity.boundary_components().is_empty());
    assert!(connectivity.boundary_components().ids().is_empty());
    assert!(connectivity.boundary_loops().is_empty());
    assert_eq!(connectivity.boundary_loops().offsets(), &[0]);
    assert_eq!(connectivity.num_edges(), 0);
    assert_eq!(connectivity.num_boundaries(), 0);
    assert_eq!(connectivity.num_face_components(), 0);
    assert_eq!(connectivity.num_boundary_components(), 0);
    assert_eq!(connectivity.num_boundary_loops(), 0);
}

#[test]
fn isolated_vertices_are_manifold_and_not_boundary() {
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        Vec::new(),
    );
    let connectivity = compute(&data).expect("isolated vertices are valid");

    assert_eq!(connectivity.vert_is_manifold(), &[true, true, true]);
    assert_eq!(connectivity.vert_is_boundary(), &[false, false, false]);
    assert_eq!(connectivity.vert2face().len(), 3);
    assert_eq!(connectivity.vert2edge().len(), 3);
    assert_eq!(connectivity.vert2bound().len(), 3);
    for row in connectivity.vert2face().rows() {
        assert!(row.is_empty());
    }
    for row in connectivity.vert2edge().rows() {
        assert!(row.is_empty());
    }
    for row in connectivity.vert2bound().rows() {
        assert!(row.is_empty());
    }
    assert!(connectivity.edges().is_empty());
    assert!(connectivity.boundaries().is_empty());
    assert!(connectivity.face_components().is_empty());
    assert!(connectivity.boundary_components().is_empty());
    assert!(connectivity.boundary_loops().is_empty());
}

#[test]
fn single_triangle_connectivity_is_cumesh_ordered() {
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    );
    let connectivity = compute(&data).expect("triangle is valid");

    assert_eq!(connectivity.edges(), &[[0, 1], [0, 2], [1, 2]]);
    assert_eq!(connectivity.boundaries(), &[0, 1, 2]);
    assert_eq!(connectivity.face2edge(), &[[0, 2, 1]]);
    assert_eq!(
        connectivity.edge2face().rows().collect::<Vec<_>>(),
        vec![&[0u32][..], &[0][..], &[0][..]]
    );
    assert_eq!(connectivity.vert2face().row(0), Some(&[0u32][..]));
    assert_eq!(connectivity.vert2face().row(1), Some(&[0][..]));
    assert_eq!(connectivity.vert2face().row(2), Some(&[0][..]));
    assert_eq!(connectivity.vert2edge().row(0), Some(&[0u32, 1][..]));
    assert_eq!(connectivity.vert2edge().row(1), Some(&[0u32, 2][..]));
    assert_eq!(connectivity.vert2edge().row(2), Some(&[1u32, 2][..]));
    assert_eq!(connectivity.vert_is_boundary(), &[true, true, true]);
    assert_eq!(connectivity.vert_is_manifold(), &[true, true, true]);
    assert_eq!(connectivity.vert2bound().row(0), Some(&[0u32, 1][..]));
    assert_eq!(connectivity.vert2bound().row(1), Some(&[0u32, 2][..]));
    assert_eq!(connectivity.vert2bound().row(2), Some(&[1u32, 2][..]));
    assert!(connectivity.manifold_face_adj().is_empty());
    assert_eq!(connectivity.manifold_bound_adj(), &[[0, 1], [0, 2], [1, 2]]);
    assert_eq!(connectivity.face_components().count(), 1);
    assert_eq!(connectivity.face_components().ids(), &[0]);
    assert_eq!(connectivity.boundary_components().count(), 1);
    assert_eq!(connectivity.boundary_components().ids(), &[0, 0, 0]);
    assert_eq!(connectivity.boundary_loops().len(), 1);
    assert_eq!(connectivity.boundary_loops().offsets(), &[0, 3]);
    assert_eq!(connectivity.boundary_loops().edge_ids(), &[0, 1, 2]);
    assert_eq!(
        connectivity.boundary_loops().iter().collect::<Vec<_>>(),
        vec![&[0u32, 1, 2][..]]
    );
}

#[test]
fn square_shared_edge_is_manifold() {
    let connectivity = compute(&square()).expect("square is valid");

    assert_eq!(connectivity.num_edges(), 5);
    assert_eq!(connectivity.num_boundaries(), 4);
    assert_eq!(connectivity.boundaries(), &[0, 2, 3, 4]);
    assert_eq!(connectivity.manifold_face_adj(), &[[0, 1]]);
    assert_eq!(connectivity.face_components().count(), 1);
    assert_eq!(connectivity.face_components().ids(), &[0, 0]);
    assert_eq!(connectivity.boundary_components().count(), 1);
    assert_eq!(connectivity.boundary_components().ids(), &[0, 0, 0, 0]);
    assert_eq!(connectivity.boundary_loops().len(), 1);
    assert_eq!(
        connectivity.boundary_loops().iter().collect::<Vec<_>>(),
        vec![&[0u32, 2, 3, 4][..]]
    );
    assert_eq!(connectivity.vert_is_manifold(), &[true, true, true, true]);
    assert_eq!(connectivity.vert_is_boundary(), &[true, true, true, true]);
}

#[test]
fn cube_counts_and_closed_boundary() {
    let data = cube();
    let connectivity = compute(&data).expect("cube is valid");

    assert_eq!(data.num_vertices(), 8);
    assert_eq!(data.num_faces(), 12);
    assert_eq!(connectivity.num_edges(), 18);
    assert_eq!(connectivity.num_boundaries(), 0);
    assert!(connectivity.boundaries().is_empty());
    assert_eq!(connectivity.face_components().count(), 1);
    assert_eq!(connectivity.face_components().ids(), &[0; 12]);
    assert_eq!(connectivity.boundary_components().count(), 0);
    assert!(connectivity.boundary_components().ids().is_empty());
    assert_eq!(connectivity.num_boundary_loops(), 0);
    assert!(connectivity.boundary_loops().is_empty());
    assert_eq!(connectivity.manifold_face_adj().len(), 18);
    assert!(connectivity.manifold_bound_adj().is_empty());
    assert_eq!(connectivity.vert_is_manifold(), &[true; 8]);
    assert_eq!(connectivity.vert_is_boundary(), &[false; 8]);
}

#[test]
fn nonmanifold_edge_breaks_face_components_and_loops() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
    );
    let connectivity = compute(&data).expect("non-manifold mesh is valid input");

    assert_eq!(connectivity.num_boundaries(), 6);
    assert_eq!(connectivity.face_components().count(), 3);
    assert_eq!(connectivity.face_components().ids(), &[0, 1, 2]);
    assert_eq!(connectivity.boundary_components().count(), 3);
    assert_eq!(connectivity.num_boundary_loops(), 0);
    assert!(connectivity.boundary_loops().is_empty());
    assert!(!connectivity.vert_is_manifold()[0]);
    assert!(!connectivity.vert_is_manifold()[1]);
    assert!(connectivity.manifold_face_adj().is_empty());
}

#[test]
fn bowtie_vertex_splits_boundary_components() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    );
    let connectivity = compute(&data).expect("bowtie is valid input");

    assert_eq!(connectivity.boundary_components().count(), 2);
    assert_eq!(
        connectivity.boundary_components().ids(),
        &[0, 0, 1, 1, 0, 1]
    );
    assert_eq!(connectivity.boundary_loops().len(), 2);
    assert_eq!(connectivity.boundary_loops().offsets(), &[0, 3, 6]);
    assert_eq!(
        connectivity.boundary_loops().edge_ids(),
        &[0, 1, 4, 2, 3, 5]
    );
    assert_eq!(
        connectivity.boundary_loops().iter().collect::<Vec<_>>(),
        vec![&[0u32, 1, 4][..], &[2u32, 3, 5][..]]
    );
    assert!(!connectivity.vert_is_manifold()[0]);
    assert!(
        connectivity.vert_is_manifold()[1..]
            .iter()
            .all(|&flag| flag)
    );
}

#[test]
fn edges_sorted_unique_and_boundaries_ascending() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 2, 1], [1, 2, 3], [2, 2, 3]],
    );
    let connectivity = compute(&data).expect("mesh is valid");

    let edges = connectivity.edges();
    assert_eq!(edges, &[[0, 1], [0, 2], [1, 2], [1, 3], [2, 2], [2, 3]]);
    assert!(edges.windows(2).all(|pair| pair[0] < pair[1]));

    let boundaries = connectivity.boundaries();
    assert_eq!(boundaries, &[0, 1, 3, 4]);
    assert!(boundaries.windows(2).all(|pair| pair[0] < pair[1]));
    for &edge_id in boundaries {
        assert_eq!(
            connectivity
                .edge2face()
                .row(edge_id as usize)
                .map(<[u32]>::len),
            Some(1)
        );
    }
    assert_eq!(connectivity.edge2face().row(5).map(<[u32]>::len), Some(3));
    assert!(!boundaries.contains(&5));
}

#[test]
fn vert2face_and_vert2edge_csr_are_ordered() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [2, 3, 0], [0, 0, 1]],
    );
    let connectivity = compute(&data).expect("mesh is valid");

    assert_eq!(
        connectivity.edges(),
        &[[0, 0], [0, 1], [0, 2], [0, 3], [1, 2], [2, 3]]
    );

    let vert2face = connectivity.vert2face();
    assert_eq!(vert2face.len(), 4);
    assert_eq!(vert2face.offsets(), &[0, 4, 6, 8, 9]);
    assert_eq!(vert2face.row(0), Some(&[0u32, 1, 2, 2][..]));
    assert_eq!(vert2face.row(1), Some(&[0u32, 2][..]));
    assert_eq!(vert2face.row(2), Some(&[0u32, 1][..]));
    assert_eq!(vert2face.row(3), Some(&[1u32][..]));
    assert_eq!(vert2face.row(4), None);
    for row in vert2face.rows() {
        assert!(row.windows(2).all(|pair| pair[0] <= pair[1]));
    }

    let vert2edge = connectivity.vert2edge();
    assert_eq!(vert2edge.len(), 4);
    assert_eq!(vert2edge.row(0), Some(&[0u32, 0, 1, 2, 3][..]));
    assert_eq!(vert2edge.row(1), Some(&[1u32, 4][..]));
    assert_eq!(vert2edge.row(2), Some(&[2u32, 4, 5][..]));
    assert_eq!(vert2edge.row(3), Some(&[3u32, 5][..]));
    for row in vert2edge.rows() {
        assert!(row.windows(2).all(|pair| pair[0] <= pair[1]));
    }
}

#[test]
fn face2edge_matches_local_edges() {
    let connectivity = compute(&square()).expect("square is valid");

    assert_eq!(connectivity.face2edge(), &[[0, 3, 1], [1, 4, 2]]);
    assert_eq!(connectivity.face2edge().len(), 2);
}

#[test]
fn vert2bound_stores_boundary_ordinals() {
    let connectivity = compute(&square()).expect("square is valid");

    let boundaries = connectivity.boundaries();
    assert_eq!(boundaries, &[0, 2, 3, 4]);
    let vert2bound = connectivity.vert2bound();
    assert_eq!(vert2bound.row(0), Some(&[0u32, 1][..]));
    assert_eq!(vert2bound.row(1), Some(&[0u32, 2][..]));
    assert_eq!(vert2bound.row(2), Some(&[2u32, 3][..]));
    assert_eq!(vert2bound.row(3), Some(&[1u32, 3][..]));
    assert_eq!(boundaries[1], 2);
    assert_eq!(boundaries[3], 4);
}

#[test]
fn manifold_face_and_boundary_adjacency_are_paired() {
    let connectivity = compute(&square()).expect("square is valid");

    assert_eq!(connectivity.manifold_face_adj(), &[[0, 1]]);
    assert_eq!(
        connectivity.manifold_bound_adj(),
        &[[0, 1], [0, 2], [2, 3], [1, 3]]
    );
    assert_eq!(connectivity.manifold_face_adj().len(), 1);
    assert_eq!(connectivity.manifold_bound_adj().len(), 4);
}

#[test]
fn component_ids_are_compressed_by_ascending_root() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    );
    let connectivity = compute(&data).expect("mesh is valid");

    assert_eq!(connectivity.face_components().count(), 2);
    assert_eq!(connectivity.face_components().ids(), &[0, 1]);
    assert_eq!(connectivity.boundary_components().count(), 2);
    assert_eq!(
        connectivity.boundary_components().ids(),
        &[0, 0, 0, 1, 1, 1]
    );
    assert_eq!(connectivity.boundary_loops().len(), 2);
    assert_eq!(connectivity.boundary_loops().offsets(), &[0, 3, 6]);
    assert_eq!(
        connectivity.boundary_loops().edge_ids(),
        &[0, 1, 2, 3, 4, 5]
    );
}

#[test]
fn degenerate_face_edges_follow_cumesh_incidence() {
    let data = mesh(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![[0, 0, 1]]);
    let connectivity = compute(&data).expect("degenerate face is valid input");

    assert_eq!(connectivity.edges(), &[[0, 0], [0, 1]]);
    assert_eq!(connectivity.face2edge(), &[[0, 1, 1]]);
    assert_eq!(connectivity.edge2face().row(0), Some(&[0u32][..]));
    assert_eq!(connectivity.edge2face().row(1), Some(&[0u32, 0][..]));
    assert_eq!(connectivity.vert2face().row(0), Some(&[0u32, 0][..]));
    assert_eq!(connectivity.vert2face().row(1), Some(&[0u32][..]));
    assert_eq!(connectivity.vert2edge().row(0), Some(&[0u32, 0, 1][..]));
    assert_eq!(connectivity.vert2edge().row(1), Some(&[1u32][..]));
    assert_eq!(connectivity.boundaries(), &[0]);
    assert_eq!(connectivity.vert_is_boundary(), &[true, false]);
    assert_eq!(connectivity.vert_is_manifold(), &[true, true]);
    assert_eq!(connectivity.vert2bound().row(0), Some(&[0u32, 0][..]));
    assert!(
        connectivity
            .vert2bound()
            .row(1)
            .is_some_and(<[u32]>::is_empty)
    );
    assert_eq!(connectivity.manifold_face_adj(), &[[0, 0]]);
    assert_eq!(connectivity.manifold_bound_adj(), &[[0, 0]]);
    assert_eq!(connectivity.face_components().count(), 1);
    assert_eq!(connectivity.face_components().ids(), &[0]);
    assert_eq!(connectivity.boundary_components().count(), 1);
    assert_eq!(connectivity.boundary_components().ids(), &[0]);
    assert_eq!(connectivity.boundary_loops().len(), 0);
    assert_eq!(connectivity.boundary_loops().offsets(), &[0]);
    assert!(connectivity.boundary_loops().edge_ids().is_empty());
}

#[test]
fn connectivity_is_deterministic() {
    let data = cube();
    let first = compute(&data).expect("cube is valid");
    let second = compute(&data).expect("cube is valid");

    assert_eq!(first, second);
}
