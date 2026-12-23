use super::*;
use wgmesh_core::WgMeshError;

fn positions_of(data: &MeshData) -> Vec<[f32; 3]> {
    data.positions().to_vec()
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
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    MeshData::new(positions, faces).expect("cube is valid")
}

fn signed_volume(data: &MeshData) -> f32 {
    data.faces()
        .iter()
        .map(|f| {
            let a = data.positions()[f[0] as usize];
            let b = data.positions()[f[1] as usize];
            let c = data.positions()[f[2] as usize];
            let cross = [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ];
            (a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2]) / 6.0
        })
        .sum()
}

fn is_consistently_oriented(data: &MeshData) -> bool {
    let mut balance: rustc_hash::FxHashMap<[u32; 2], i32> = rustc_hash::FxHashMap::default();
    for face in data.faces() {
        for (u, v) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
            let (key, sign) = if u <= v { ([u, v], 1) } else { ([v, u], -1) };
            *balance.entry(key).or_insert(0) += sign;
        }
    }
    balance.values().all(|&value| value == 0)
}

fn grid_mesh(n: usize) -> MeshData {
    let mut vertices = Vec::with_capacity((n + 1) * (n + 1) * 3);
    for j in 0..=n {
        for i in 0..=n {
            let (fi, fj) = (i as f32, j as f32);
            vertices.push(fi / n as f32);
            vertices.push(0.05 * (fi * 0.9).sin() * (fj * 1.1).cos());
            vertices.push(fj / n as f32);
        }
    }
    let mut faces = Vec::with_capacity(2 * n * n * 3);
    for j in 0..n {
        for i in 0..n {
            let v00 = (j * (n + 1) + i) as u32;
            let v10 = v00 + 1;
            let v01 = v00 + n as u32 + 1;
            let v11 = v01 + 1;
            faces.extend_from_slice(&[v00, v01, v11]);
            faces.extend_from_slice(&[v00, v11, v10]);
        }
    }
    MeshData::from_flat(&vertices, &faces).expect("grid is valid")
}

#[test]
fn remove_faces_compacts_vertices_and_preserves_face_order() {
    let data = MeshData::new(
        (0..5)
            .map(|i| [i as f32, i as f32 * 10.0, i as f32 * 100.0])
            .collect(),
        vec![[2, 4, 1], [0, 1, 2], [3, 2, 1]],
    )
    .expect("valid mesh");
    let out = remove_faces(&data, &[false, true, false]).expect("valid mask");
    // Referenced old indices are 1, 2, 3, 4 (ascending); vertex 0 is dropped.
    assert_eq!(out.num_vertices(), 4);
    assert_eq!(
        positions_of(&out),
        vec![
            [1.0, 10.0, 100.0],
            [2.0, 20.0, 200.0],
            [3.0, 30.0, 300.0],
            [4.0, 40.0, 400.0],
        ]
    );
    // Faces keep input order with remapped indices: [2,4,1] -> [1,3,0],
    // [3,2,1] -> [2,1,0].
    assert_eq!(out.faces(), &[[1, 3, 0], [2, 1, 0]]);
    // Input is untouched.
    assert_eq!(data.num_vertices(), 5);
    assert_eq!(data.num_faces(), 3);
}

#[test]
fn remove_unreferenced_vertices_uses_ascending_old_indices() {
    let data = MeshData::new(
        vec![
            [9.0, 9.0, 9.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [8.0, 8.0, 8.0],
            [4.0, 0.0, 0.0],
        ],
        vec![[4, 2, 1]],
    )
    .expect("valid mesh");
    let out = remove_unreferenced_vertices(&data).expect("valid");
    assert_eq!(
        positions_of(&out),
        vec![[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    );
    assert_eq!(out.faces(), &[[2, 1, 0]]);
}

#[test]
fn remove_duplicate_faces_compacts_and_keeps_first_winding() {
    let data = MeshData::new(
        (0..6).map(|i| [i as f32, 0.0, 0.0]).collect(),
        vec![[0, 5, 3], [3, 5, 0], [3, 4, 5]],
    )
    .expect("valid mesh");
    let out = remove_duplicate_faces(&data).expect("valid");
    // Vertices 0, 3, 4, 5 are referenced -> compacted to 0, 1, 2, 3.
    assert_eq!(
        positions_of(&out),
        vec![
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [5.0, 0.0, 0.0]
        ]
    );
    // First occurrence [0,5,3] (winding) becomes [0,3,1]; duplicate dropped;
    // [3,4,5] becomes [1,2,3].
    assert_eq!(out.faces(), &[[0, 3, 1], [1, 2, 3]]);
}

#[test]
fn remove_degenerate_faces_uses_threshold_options() {
    let triangle = |height: f32| {
        MeshData::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, height, 0.0]],
            vec![[0, 1, 2]],
        )
        .expect("valid mesh")
    };

    // Default thresholds keep the tiny area (5e-23 > 1e-24) but drop a
    // repeated-index face regardless of coordinates.
    let tiny = triangle(1e-22);
    let kept = remove_degenerate_faces(&tiny, &RemoveDegenerateOptions::default()).expect("valid");
    assert_eq!(kept.num_faces(), 1);
    assert_eq!(kept.faces(), tiny.faces());

    let repeated =
        MeshData::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![[0, 0, 1]]).expect("valid mesh");
    let dropped =
        remove_degenerate_faces(&repeated, &RemoveDegenerateOptions::default()).expect("valid");
    assert!(dropped.is_empty());

    // Custom relative threshold 0.1 * max_edge_len^2(1.0) = 0.1. Area 0.1
    // (height 0.2) equals the threshold and is kept.
    let equality = remove_degenerate_faces(
        &triangle(0.2),
        &RemoveDegenerateOptions::default()
            .with_rel_thresh(0.1)
            .with_abs_thresh(1.0),
    )
    .expect("valid");
    assert_eq!(equality.num_faces(), 1);

    // Area 0.05 < 0.1 is dropped by the same custom threshold.
    let below = remove_degenerate_faces(
        &triangle(0.1),
        &RemoveDegenerateOptions::default()
            .with_rel_thresh(0.1)
            .with_abs_thresh(1.0),
    )
    .expect("valid");
    assert!(below.is_empty());

    // A tighter absolute cap drops the tiny triangle: area 5e-17 < 1e-12.
    let capped = remove_degenerate_faces(
        &triangle(1e-16),
        &RemoveDegenerateOptions::default().with_abs_thresh(1.0),
    )
    .expect("valid");
    assert!(capped.is_empty());
}

#[test]
fn fill_holes_appends_centroid_and_honors_perimeter() {
    let data = MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .expect("valid mesh");

    let filled = fill_holes(
        &data,
        &FillHolesOptions::default().with_max_hole_perimeter(10.0),
    )
    .expect("valid");
    assert_eq!(filled.num_vertices(), 4);
    assert_eq!(filled.num_faces(), 4);
    // Centroid is appended (mean of the three boundary vertex positions) and
    // the original face stays first, followed by the sorted fan.
    assert_eq!(filled.positions()[3], [1.0 / 3.0, 1.0 / 3.0, 0.0]);
    assert_eq!(
        filled.faces(),
        &[[0, 1, 2], [1, 0, 3], [2, 0, 3], [2, 1, 3]]
    );

    // Default perimeter (3e-2) is below the triangle's perimeter (~3.414):
    // nothing is filled and no centroid is added.
    let unfilled = fill_holes(&data, &FillHolesOptions::default()).expect("valid");
    assert_eq!(unfilled.num_vertices(), 3);
    assert_eq!(unfilled.faces(), &[[0, 1, 2]]);
}

#[test]
fn repair_non_manifold_edges_splits_and_keeps_faces() {
    let positions: Vec<[f32; 3]> = (0..5).map(|i| [i as f32, 0.0, 0.0]).collect();
    let data = MeshData::new(positions, vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]]).expect("valid mesh");
    let out = repair_non_manifold_edges(&data).expect("valid");
    // Every corner becomes its own output vertex; all three faces survive.
    assert_eq!(out.num_faces(), 3);
    assert_eq!(out.num_vertices(), 9);
    for (out_face, in_face) in out.faces().iter().zip(data.faces()) {
        for corner in 0..3 {
            assert_eq!(
                out.positions()[out_face[corner] as usize],
                data.positions()[in_face[corner] as usize]
            );
        }
    }
}

#[test]
fn remove_non_manifold_faces_keeps_first_two_per_edge() {
    let positions: Vec<[f32; 3]> = (0..5).map(|i| [i as f32, 0.0, 0.0]).collect();
    let data = MeshData::new(positions, vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]]).expect("valid mesh");
    let out = remove_non_manifold_faces(&data).expect("valid");
    assert_eq!(out.faces(), &[[0, 1, 2], [0, 1, 3]]);
    // Vertices 0, 1, 2, 3 are referenced; vertex 4 is dropped.
    assert_eq!(out.num_vertices(), 4);
    assert_eq!(
        positions_of(&out),
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ]
    );
}

#[test]
fn remove_small_components_uses_manifold_adjacency() {
    // Two triangles meeting only at vertex 2; no shared edge, so they are
    // separate components. Their areas are 0.5 and 0.05.
    let vertices: Vec<f32> = vec![
        0.0, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        1.0, 1.0, 0.0, // 3
        1.0, 1.1, 0.0, // 4
    ];
    let data = MeshData::from_flat(&vertices, &[0, 1, 2, 2, 3, 4]).expect("valid mesh");

    let filtered = remove_small_connected_components(
        &data,
        &RemoveSmallComponentsOptions::default().with_min_area(0.25),
    )
    .expect("valid");
    assert_eq!(filtered.faces(), &[[0, 1, 2]]);
    // Vertices 0, 1, 2 survive and compact in ascending old-index order.
    assert_eq!(filtered.num_vertices(), 3);

    let kept = remove_small_connected_components(&data, &RemoveSmallComponentsOptions::default())
        .expect("valid");
    assert_eq!(kept.num_faces(), 2);
    assert_eq!(kept.num_vertices(), 5);
}

#[test]
fn unify_face_orientations_keeps_anchor_and_does_not_compact() {
    let data = cube();
    let (mut positions, mut faces) = data.into_parts();
    faces[0].swap(1, 2); // Invert the anchor face.
    let inverted_first = faces[0];
    positions.push([7.0, 7.0, 7.0]); // Unreferenced vertex.
    let data = MeshData::new(positions, faces).expect("valid mesh");

    let out = unify_face_orientations(&data).expect("valid");
    assert_eq!(out.num_vertices(), 9, "unreferenced vertex not compacted");
    assert_eq!(out.positions(), data.positions());
    assert_eq!(out.num_faces(), 12);
    // Face 0 is the component anchor and keeps its input winding.
    assert_eq!(out.faces()[0], inverted_first);
    assert!(is_consistently_oriented(&out));
    // Because the anchor is inverted, the whole consistent cube is inward.
    assert!((signed_volume(&out) + 1.0).abs() < 1e-5);
}

#[test]
fn simplify_forwards_target_and_options() {
    // Default options target usize::MAX: no-op preserving unreferenced
    // vertices and face order.
    let data = MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [9.0, 9.0, 9.0],
        ],
        vec![[2, 1, 0]],
    )
    .expect("valid mesh");
    let noop = simplify(&data, &SimplifyOptions::default()).expect("valid");
    assert_eq!(noop, data);

    let grid = grid_mesh(4);
    assert_eq!(grid.num_faces(), 32);
    let target = SimplifyOptions::default().with_target_faces(8);
    let reduced = simplify(&grid, &target).expect("valid");
    assert!(reduced.num_faces() > 0 && reduced.num_faces() <= 8);
    assert!(
        reduced
            .positions()
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );

    // Non-default weights are accepted and forwarded.
    let custom = SimplifyOptions::default()
        .with_target_faces(16)
        .with_thresh(1e-6)
        .with_lambda_edge_length(0.0)
        .with_lambda_skinny(0.0);
    let custom_out = simplify(&grid, &custom).expect("valid");
    assert!(custom_out.num_faces() > 0 && custom_out.num_faces() <= 16);
}

#[test]
fn simplify_rejects_zero_target_and_invalid_options() {
    let data = cube();
    assert!(matches!(
        simplify(&data, &SimplifyOptions::default().with_target_faces(0)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        simplify(
            &data,
            &SimplifyOptions::default().with_lambda_edge_length(-1.0)
        ),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        simplify(&data, &SimplifyOptions::default().with_thresh(f32::NAN)),
        Err(WgMeshError::InvalidInput(_))
    ));
}
