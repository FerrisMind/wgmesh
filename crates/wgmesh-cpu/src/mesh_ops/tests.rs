use super::*;

/// Unit cube: 8 vertices, 12 triangles, outward (positive-volume) winding.
fn cube() -> (Vec<f32>, Vec<u32>) {
    let vertices: Vec<f32> = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
    .iter()
    .flatten()
    .copied()
    .collect();
    let faces: Vec<u32> = [
        [0, 2, 1],
        [0, 3, 2], // bottom (-z)
        [4, 5, 6],
        [4, 6, 7], // top (+z)
        [0, 1, 5],
        [0, 5, 4], // front (-y)
        [2, 3, 7],
        [2, 7, 6], // back (+y)
        [0, 4, 7],
        [0, 7, 3], // left (-x)
        [1, 2, 6],
        [1, 6, 5], // right (+x)
    ]
    .iter()
    .flatten()
    .copied()
    .collect();
    (vertices, faces)
}

fn signed_volume(vertices: &[f32], faces: &[u32]) -> f32 {
    faces
        .as_chunks::<3>()
        .0
        .iter()
        .map(|f| {
            signed_volume_contribution(
                vertex(vertices, f[0]),
                vertex(vertices, f[1]),
                vertex(vertices, f[2]),
            )
        })
        .sum()
}

/// Map undirected edge -> number of incident faces.
fn edge_incidence(faces: &[u32]) -> FxHashMap<[u32; 2], usize> {
    let mut counts = FxHashMap::default();
    for face in faces.as_chunks::<3>().0 {
        for (u, v) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
            let key = if u <= v { [u, v] } else { [v, u] };
            *counts.entry(key).or_insert(0usize) += 1;
        }
    }
    counts
}

/// Every undirected edge is traversed once in each direction.
fn is_consistently_oriented(faces: &[u32]) -> bool {
    let mut dirs: FxHashMap<[u32; 2], i32> = FxHashMap::default();
    for face in faces.as_chunks::<3>().0 {
        for (u, v) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
            let key = if u <= v { [u, v] } else { [v, u] };
            let sign = if u <= v { 1 } else { -1 };
            *dirs.entry(key).or_insert(0) += sign;
        }
    }
    dirs.values().all(|&balance| balance == 0)
}

/// Rippled `n x n` grid plane (open mesh), 2*n*n triangles.
fn grid(n: usize) -> (Vec<f32>, Vec<u32>) {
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
    (vertices, faces)
}

#[test]
fn compact_mesh_keeps_ascending_old_index_order_and_remap() {
    let vertices: Vec<f32> = (0..5)
        .flat_map(|v| [v as f32, v as f32 * 10.0, v as f32 * 100.0])
        .collect();
    let faces = [3u32, 1, 2, 1, 4, 2];
    let result = compact_mesh(&vertices, &faces);
    // Ascending old-index order: 1, 2, 3, 4 (vertex 0 unreferenced).
    assert_eq!(result.vertex_remap, vec![1, 2, 3, 4]);
    assert_eq!(result.vertices.len(), 12);
    for (new, &old) in result.vertex_remap.iter().enumerate() {
        assert_eq!(
            &result.vertices[new * 3..new * 3 + 3],
            &vertices[old as usize * 3..old as usize * 3 + 3]
        );
    }
    assert_eq!(result.faces, vec![2, 0, 1, 0, 3, 1]);
}

#[test]
fn compact_mesh_drops_out_of_range_faces_and_handles_empty() {
    let (vertices, faces) = cube();
    let mut broken = faces.to_vec();
    broken.extend_from_slice(&[0, 1, 999]);
    let result = compact_mesh(&vertices, &broken);
    assert_eq!(result.faces.len(), 36);
    // All 8 vertices are referenced; compact keeps ascending old-index
    // order, so positions must be compared through the remap.
    let mut sorted_remap = result.vertex_remap.clone();
    sorted_remap.sort_unstable();
    assert_eq!(sorted_remap, (0..8).collect::<Vec<u32>>());
    for (new, &old) in result.vertex_remap.iter().enumerate() {
        assert_eq!(
            &result.vertices[new * 3..new * 3 + 3],
            &vertices[old as usize * 3..old as usize * 3 + 3]
        );
    }
    assert!((signed_volume(&result.vertices, &result.faces) - 1.0).abs() < 1e-6);

    let empty = compact_mesh(&[], &[]);
    assert!(empty.vertices.is_empty() && empty.faces.is_empty() && empty.vertex_remap.is_empty());
}

#[test]
fn remove_duplicate_faces_matches_cumesh_on_repeated_indices() {
    let (vertices, faces) = cube();
    let mut faces = faces.to_vec();
    faces.extend_from_slice(&[0, 2, 1]); // exact duplicate of face 0
    faces.extend_from_slice(&[1, 2, 0]); // same unordered triple, rotated
    faces.extend_from_slice(&[5, 5, 6]); // repeated index: the reference keeps first
    faces.extend_from_slice(&[0, 1, 77]); // out of range: skipped safely
    let out = remove_duplicate_faces(vertices.len() / 3, &faces);
    let mut expected = faces[..36].to_vec();
    expected.extend_from_slice(&[5, 5, 6]);
    assert_eq!(out, expected);
}

#[test]
fn fill_holes_restores_cube_with_one_face_removed() {
    let (vertices, faces) = cube();
    // Drop one triangle of the top face (flat indices 6..9) -> 11 faces;
    // the square's diagonal becomes boundary and the hole is a closed
    // triangular loop with perimeter 2 + sqrt(2).
    let holey: Vec<u32> = faces[..6]
        .iter()
        .chain(faces[9..].iter())
        .copied()
        .collect();
    assert_eq!(holey.len(), 33);

    // The reference always emits a centroid fan, even for a 3-edge loop.
    let filled = fill_holes(&vertices, &holey, 4.0);
    assert_eq!(filled.len() / 3, 14);
    let incidence = edge_incidence(&filled);
    assert!(incidence.values().all(|&count| count == 2));

    // Below the loop perimeter nothing is filled.
    let not_filled = fill_holes(&vertices, &holey, 3.4);
    assert_eq!(not_filled, holey);
}

#[test]
fn fill_holes_closes_quad_hole_with_centroid_fan() {
    let (vertices, faces) = cube();
    // Drop the whole top quad (flat indices 6..12) -> 10 faces, one
    // square hole with perimeter exactly 4.0: the reference threshold is
    // strict (`perimeter < max`), so 4.001 fills it and 4.0 does not.
    let holey: Vec<u32> = faces[..6]
        .iter()
        .chain(faces[12..].iter())
        .copied()
        .collect();
    assert_eq!(holey.len(), 30);

    let filled = fill_holes(&vertices, &holey, 4.001);
    assert_eq!(filled.len() / 3, 14);
    assert!(edge_incidence(&filled).values().all(|&count| count == 2));
    assert_eq!(
        &filled[30..],
        &[5, 4, 8, 7, 4, 8, 6, 5, 8, 7, 6, 8],
        "fan uses sorted packed edges and CuMesh {{max, min, centroid}} winding"
    );

    let not_filled = fill_holes(&vertices, &holey, 3.999);
    assert_eq!(not_filled, holey);

    // Centroid variant materializes exactly one new vertex at the loop
    // centroid (0.5, 0.5, 1).
    let (new_vertices, new_faces) = fill_holes_with_centroids(&vertices, &holey, 100.0);
    assert_eq!(new_vertices.len() / 3, 9);
    assert_eq!(&new_vertices[24..27], &[0.5, 0.5, 1.0]);
    assert_eq!(new_faces.len() / 3, 14);
    assert_eq!(&new_faces[30..], &filled[30..]);
}

#[test]
fn fill_holes_skips_open_chains_and_closed_meshes() {
    let (vertices, faces) = cube();

    // Closed mesh: no boundary, nothing to do.
    let (v2, f2) = fill_holes_with_centroids(&vertices, &faces, 100.0);
    assert_eq!(f2, faces);
    assert_eq!(v2, vertices);

    // Two front-face triangles wound inconsistently form a non-directed
    // 4-edge boundary loop; the reference fills every selected loop without
    // inspecting direction or normals.
    let open_chain: Vec<u32> = [0, 1, 5, 0, 4, 5].to_vec();
    let (v3, f3) = fill_holes_with_centroids(&vertices, &open_chain, 100.0);
    assert_eq!(v3.len() / 3, 9);
    assert_eq!(&v3[24..27], &[0.5, 0.0, 0.5]);
    assert_eq!(
        f3,
        [
            0, 1, 5, 0, 4, 5, // original faces
            1, 0, 8, 4, 0, 8, 5, 1, 8, 5, 4, 8, // reference {max, min, centroid} fan
        ]
        .to_vec()
    );
}

#[test]
fn fill_holes_ignores_malformed_faces() {
    let (vertices, faces) = cube();
    let mut broken = faces.clone();
    broken.extend_from_slice(&[0, 1, 999, 7, 7, 7, 4, 5, 6]);
    // The in-range top-face pair is duplicated, so dedup-wise the loop
    // walk simply sees a closed cube plus junk; nothing may panic and the
    // valid faces survive.
    let filled = fill_holes(&vertices, &broken, 100.0);
    assert!(
        filled
            .as_chunks::<3>()
            .0
            .iter()
            .all(|f| f.iter().all(|&i| i < 9))
    );
    assert!(filled.starts_with(&faces));
}

/// Count undirected boundary edges after welding positions to exact
/// float bits (what a renderer sees geometrically).
fn welded_boundary_edges(vertices: &[f32], faces: &[u32]) -> usize {
    let mut position_to_weld: FxHashMap<[u32; 3], u32> = FxHashMap::default();
    let mut weld = |index: u32| -> u32 {
        let b = index as usize * 3;
        let key = [
            vertices[b].to_bits(),
            vertices[b + 1].to_bits(),
            vertices[b + 2].to_bits(),
        ];
        let next = position_to_weld.len() as u32;
        *position_to_weld.entry(key).or_insert(next)
    };
    let mut counts: FxHashMap<[u32; 2], u32> = FxHashMap::default();
    for face in faces.as_chunks::<3>().0 {
        let welded = [weld(face[0]), weld(face[1]), weld(face[2])];
        for (u, v) in [
            (welded[0], welded[1]),
            (welded[1], welded[2]),
            (welded[2], welded[0]),
        ] {
            let edge = if u <= v { [u, v] } else { [v, u] };
            *counts.entry(edge).or_insert(0) += 1;
        }
    }
    counts.values().filter(|&&count| count == 1).count()
}

#[test]
fn fill_holes_closes_welded_cycle_across_split_vertex_copies() {
    // Open pyramid (square base hole). The rim vertex (0, 0, 0) is
    // SPLIT into two index copies at the same position (0 and 4), so the
    // directed boundary walk sees two open chains and cannot fill, while
    // the geometric (position-welded) boundary is one closed 4-cycle.
    let vertices: Vec<f32> = [
        0.0, 0.0, 0.0, // 0: rim copy A
        1.0, 0.0, 0.0, // 1
        0.5, 0.0, 1.0, // 2
        0.5, 1.0, 0.5, // 3: apex
        0.0, 0.0, 0.0, // 4: rim copy B (same position as 0)
    ]
    .to_vec();
    let faces: Vec<u32> = [
        0, 1, 3, // side A
        1, 2, 3, // side B
        2, 4, 3, // side C (uses copy B)
    ]
    .to_vec();
    assert_eq!(3, welded_boundary_edges(&vertices, &faces));

    let (filled_vertices, filled_faces) = fill_holes_with_centroids_robust(&vertices, &faces, 10.0);
    assert!(filled_faces.len() > faces.len(), "hole must be filled");
    assert_eq!(
        0,
        welded_boundary_edges(&filled_vertices, &filled_faces),
        "the welded rim must be closed after filling"
    );
}

#[test]
fn fill_holes_welded_cycle_respects_perimeter_limit() {
    // Cube with the bottom face removed: one square rim (perimeter 4).
    // Split one rim vertex into a duplicate index at the same position so
    // only the welded pass can close it.
    let (mut vertices, faces) = cube();
    let mut open: Vec<u32> = faces
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|face| !matches!((face[0], face[1]), (0, 2) | (0, 3)))
        .flatten()
        .copied()
        .collect();
    vertices.extend_from_slice(&[0.0, 0.0, 0.0]);
    let split = (vertices.len() / 3 - 1) as u32;
    // Two rim-adjacent faces use a COPY of vertex 0 at the same position:
    // the index-space rim is no longer a closed directed loop, while the
    // welded rim still is.
    for face in open.as_chunks_mut::<3>().0 {
        if *face == [0, 1, 5] || *face == [0, 5, 4] {
            face[0] = split;
        }
    }
    let (_, too_small) = fill_holes_with_centroids_robust(&vertices, &open, 1.0);
    assert_eq!(too_small, open, "perimeter above the limit stays open");
    let (filled_vertices, filled) = fill_holes_with_centroids_robust(&vertices, &open, 10.0);
    assert!(filled.len() > open.len(), "perimeter below the limit fills");
    assert_eq!(
        0,
        welded_boundary_edges(&filled_vertices, &filled),
        "the rim is closed after filling"
    );
}

#[test]
fn fill_holes_default_does_not_close_welded_split_cycle() {
    // Patch with a rim vertex (1, 0, 1) split into two index copies (2 and 5).
    // Index-space boundary components are open chains, so the reference default
    // fill_holes closes nothing; the welded-geometric extension reassembles
    // the rim into a simple 4-cycle and closes it.
    let vertices: Vec<f32> = [
        0.0, 0.0, 0.0, // 0: rim corner
        1.0, 0.0, 0.0, // 1: rim corner
        1.0, 0.0, 1.0, // 2: rim corner copy A
        0.0, 0.0, 1.0, // 3: rim corner
        0.5, 1.0, 0.5, // 4: apex
        1.0, 0.0, 1.0, // 5: rim corner copy B
    ]
    .to_vec();
    let faces: Vec<u32> = [3, 4, 2, 5, 3, 1, 1, 2, 4, 4, 3, 0].to_vec();
    assert_eq!(filled_default_len(&vertices, &faces), faces.len() / 3);
    assert_eq!(
        fill_holes_robust(&vertices, &faces, 10.0).len(),
        faces.len() + 12
    );
}

fn filled_default_len(vertices: &[f32], faces: &[u32]) -> usize {
    fill_holes(vertices, faces, 10.0).len() / 3
}

#[test]
fn remove_small_connected_components_drops_tiny_cube() {
    let (vertices, faces) = cube();
    // Tiny 0.05 cube far away, reusing fresh vertex slots 8..16.
    let mut tiny_vertices = vertices.clone();
    for v in 0..8 {
        let base = [10.0, 10.0, 10.0];
        for axis in 0..3 {
            tiny_vertices[v * 3 + axis] = base[axis] + vertices[v * 3 + axis] * 0.05;
        }
    }
    let tiny_faces: Vec<u32> = faces.iter().map(|&i| i + 8).collect();
    let all_faces: Vec<u32> = faces.iter().chain(tiny_faces.iter()).copied().collect();
    let all_vertices: Vec<f32> = vertices
        .iter()
        .chain(tiny_vertices.iter())
        .copied()
        .collect();

    // Tiny cube total area = 6 * 0.05^2 = 0.015.
    let dropped = remove_small_connected_components(&all_vertices, &all_faces, 1.0);
    assert_eq!(dropped, faces);
    let kept = remove_small_connected_components(&all_vertices, &all_faces, 0.01);
    assert_eq!(kept.len() / 3, 24);
    let dropped_again = remove_small_connected_components(&all_vertices, &all_faces, 0.02);
    assert_eq!(dropped_again, faces);
}

#[test]
fn remove_small_components_drops_malformed_faces() {
    let (vertices, faces) = cube();
    let mut broken = faces.clone();
    broken.extend_from_slice(&[0, 1, 999, 2, 2, 3]);
    let out = remove_small_connected_components(&vertices, &broken, 0.0);
    assert_eq!(out, faces);
}

#[test]
fn repair_non_manifold_edges_splits_sheets_and_keeps_faces() {
    // Three faces share edge (0, 1): the edge is non-manifold, so no
    // manifold union happens and every face corner becomes its own
    // output vertex. All three faces must survive.
    let vertices: Vec<f32> = (0..5).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let faces: Vec<u32> = [0, 1, 2, 0, 1, 3, 0, 1, 4].to_vec();
    let repaired = repair_non_manifold_edges(&vertices, &faces);
    assert_eq!(repaired.faces.len(), faces.len());
    assert_eq!(repaired.vertices.len() / 3, faces.len());
    // Face corner positions match the input face positions.
    for (out_face, in_face) in repaired
        .faces
        .as_chunks::<3>()
        .0
        .iter()
        .zip(faces.as_chunks::<3>().0)
    {
        for corner in 0..3 {
            assert_eq!(
                vertex(&repaired.vertices, out_face[corner]),
                vertex(&vertices, in_face[corner])
            );
        }
    }
    // No edge is shared by more than one face after the split.
    let mut edge_counts: FxHashMap<[u32; 2], usize> = FxHashMap::default();
    for face in repaired.faces.as_chunks::<3>().0 {
        for local in 0..3 {
            let u = face[local];
            let v = face[(local + 1) % 3];
            *edge_counts
                .entry(if u <= v { [u, v] } else { [v, u] })
                .or_default() += 1;
        }
    }
    assert!(edge_counts.values().all(|&count| count <= 2));
}

#[test]
fn repair_non_manifold_edges_splits_bowtie_vertex() {
    // Two triangles meeting at vertex 0 only: no manifold edge connects
    // the sheets, so vertex 0 is duplicated (one copy per sheet).
    let vertices: Vec<f32> = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, -1.0, 0.0],
    ]
    .iter()
    .flatten()
    .copied()
    .collect();
    let faces: Vec<u32> = [0, 1, 2, 0, 3, 4].to_vec();
    let repaired = repair_non_manifold_edges(&vertices, &faces);
    assert_eq!(repaired.faces.len(), faces.len());
    assert_eq!(repaired.vertices.len() / 3, 6);
    // The two copies of the origin are distinct output vertices.
    let origins: Vec<u32> = repaired
        .faces
        .as_chunks::<3>()
        .0
        .iter()
        .map(|face| face[0])
        .collect();
    assert_ne!(origins[0], origins[1]);
    for &origin in &origins {
        assert_eq!(vertex(&repaired.vertices, origin), [0.0, 0.0, 0.0]);
    }
}

#[test]
fn repair_non_manifold_edges_leaves_manifold_mesh_untouched() {
    // A closed manifold cube: every vertex corner is connected through
    // manifold edges, so the repair only renumbers (8 vertices, same
    // triangles up to the remapped indices).
    let (vertices, faces) = cube();
    let repaired = repair_non_manifold_edges(&vertices, &faces);
    assert_eq!(repaired.vertices.len(), vertices.len());
    assert_eq!(repaired.faces.len(), faces.len());
    for (out_face, in_face) in repaired
        .faces
        .as_chunks::<3>()
        .0
        .iter()
        .zip(faces.as_chunks::<3>().0)
    {
        for corner in 0..3 {
            assert_eq!(
                vertex(&repaired.vertices, out_face[corner]),
                vertex(&vertices, in_face[corner])
            );
        }
    }
    // Structurally degenerate faces are dropped, valid ones untouched.
    let with_junk: Vec<u32> = faces.iter().copied().chain([9, 9, 9]).collect();
    let repaired = repair_non_manifold_edges(&vertices, &with_junk);
    assert_eq!(repaired.faces.len(), faces.len());
}

#[test]
fn unify_orientations_keeps_inverted_cube_by_default_and_outward_flips() {
    let (vertices, faces) = cube();
    let inverted: Vec<u32> = faces
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|f| [f[0], f[2], f[1]])
        .collect();
    assert!(signed_volume(&vertices, &inverted) < 0.0);

    // The reference anchors the minimum-index face: already-consistent inward
    // winding is left unchanged.
    let unified = unify_face_orientations(&vertices, &inverted);
    assert_eq!(unified, inverted);
    assert_eq!(unify_face_orientations_outward(&vertices, &inverted), faces);
    assert!(
        (signed_volume(
            &vertices,
            &unify_face_orientations_outward(&vertices, &inverted)
        ) - 1.0)
            .abs()
            < 1e-6
    );
}

#[test]
fn unify_orientations_repairs_single_inverted_face() {
    let (vertices, mut faces) = cube();
    // Invert only the first triangle.
    faces.swap(1, 2);
    assert!(!is_consistently_oriented(&faces));

    let unified = unify_face_orientations(&vertices, &faces);
    assert_eq!(unified.len() / 3, 12);
    assert!(is_consistently_oriented(&unified));
    // Anchor is face 0 (the inverted one), so the component becomes
    // consistently inward without any volume normalization.
    assert!((signed_volume(&vertices, &unified) + 1.0).abs() < 1e-5);
    let outward = unify_face_orientations_outward(&vertices, &faces);
    assert!(is_consistently_oriented(&outward));
    assert!((signed_volume(&vertices, &outward) - 1.0).abs() < 1e-5);
}

#[test]
fn unify_orientations_keeps_consistent_cube_and_open_strip() {
    let (vertices, faces) = cube();
    assert_eq!(unify_face_orientations(&vertices, &faces), faces);

    // Open two-triangle strip, already consistent: zero volume keeps the
    // propagated orientation.
    let strip: Vec<u32> = [0, 1, 5, 0, 5, 4].to_vec();
    assert_eq!(unify_face_orientations(&vertices, &strip), strip);
}

#[test]
fn unify_orientations_drops_malformed_faces() {
    let (vertices, faces) = cube();
    let mut broken = faces.clone();
    broken.extend_from_slice(&[0, 1, 999, 3, 3, 3]);
    let out = unify_face_orientations(&vertices, &broken);
    assert_eq!(out, faces);
}

#[test]
fn simplify_reduces_subdivided_grid_and_stays_valid() {
    let (vertices, faces) = grid(16);
    assert_eq!(faces.len() / 3, 512);

    let result = simplify_mesh(&vertices, &faces, 100);
    let face_count = result.faces.len() / 3;
    assert!(face_count > 0 && face_count <= 100, "got {face_count}");
    assert_eq!(result.vertices.len() / 3, result.vertex_remap.len());
    let vertex_count = result.vertices.len() / 3;
    assert!(result.faces.iter().all(|&i| (i as usize) < vertex_count));
    assert!(result.vertices.iter().all(|v| v.is_finite()));
    // Remap is unique and points back into the original vertex buffer.
    let mut seen = result.vertex_remap.clone();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), vertex_count);
    assert!(result.vertex_remap.iter().all(|&o| (o as usize) < 289));

    // Deterministic.
    let again = simplify_mesh(&vertices, &faces, 100);
    assert_eq!(again, result);
}

#[test]
fn simplify_above_target_returns_input_unchanged() {
    let (vertices, faces) = cube();
    let result = simplify_mesh(&vertices, &faces, 600);
    assert_eq!(result.faces.len() / 3, 12);
    assert_eq!(result.vertex_remap.len(), 8);
    // Reference early return: the mesh is returned unchanged (original vertex
    // buffer, face order, identity remap), not compacted or reordered.
    assert_eq!(result.vertices, vertices);
    assert_eq!(result.faces, faces);
    assert_eq!(result.vertex_remap, (0..8).collect::<Vec<u32>>());
    assert!((signed_volume(&result.vertices, &result.faces) - 1.0).abs() < 1e-6);
}

#[test]
fn simplify_zero_target_and_malformed_faces() {
    let (vertices, faces) = cube();
    let result = simplify_mesh(&vertices, &faces, 0);
    assert!(result.faces.is_empty());
    assert!(result.vertices.is_empty() && result.vertex_remap.is_empty());

    let mut broken = faces.clone();
    broken.extend_from_slice(&[0, 1, 999, 4, 4, 4]);
    let result = simplify_mesh(&vertices, &broken, 600);
    assert_eq!(result.faces.len() / 3, 12);
    assert!((signed_volume(&result.vertices, &result.faces) - 1.0).abs() < 1e-6);

    let empty = simplify_mesh(&[], &[], 10);
    assert!(empty.faces.is_empty() && empty.vertices.is_empty());
}

#[test]
fn postprocess_restores_holey_cube_without_decimation() {
    let (vertices, faces) = cube();
    // One top triangle removed -> postprocess restores a closed cube with a
    // centroid fan (the reference adds a centroid vertex per filled loop).
    let holey: Vec<u32> = faces[..6]
        .iter()
        .chain(faces[9..].iter())
        .copied()
        .collect();
    let result = postprocess_mesh(&vertices, &holey, 10.0, 0, 0.0);
    // The triangular hole is capped with a reference centroid fan (3 faces,
    // one new vertex); unify_face_orientations makes the result consistent.
    assert_eq!(result.faces.len() / 3, 14);
    assert_eq!(result.vertices.len() / 3, 9);
    let incidence = edge_incidence(&result.faces);
    assert!(incidence.values().all(|&count| count == 2));
    assert!((signed_volume(&result.vertices, &result.faces) - 1.0).abs() < 1e-5);
    // Provenance is relative to the original 8 input vertices: the centroid
    // added for the hole inherits one boundary input vertex, so all entries
    // are valid input indices and the eight originals appear exactly once.
    assert_eq!(result.vertex_remap.len(), 9);
    assert!(
        result.vertex_remap.iter().all(|&old| (old as usize) < 8),
        "remap must point into the original vertex buffer, got {:?}",
        result.vertex_remap
    );
    let mut sorted_remap = result.vertex_remap.clone();
    sorted_remap.sort_unstable();
    sorted_remap.dedup();
    assert_eq!(sorted_remap, (0..8).collect::<Vec<u32>>());
}

#[test]
fn postprocess_decimates_grid_and_is_deterministic() {
    let (vertices, faces) = grid(16);
    let result = postprocess_mesh(&vertices, &faces, 0.0, 48, 0.0);
    let face_count = result.faces.len() / 3;
    assert!(face_count > 0 && face_count <= 48, "got {face_count}");
    let vertex_count = result.vertices.len() / 3;
    assert_eq!(result.vertex_remap.len(), vertex_count);
    assert!(result.faces.iter().all(|&i| (i as usize) < vertex_count));
    assert!(result.vertices.iter().all(|v| v.is_finite()));
    assert_eq!(result, postprocess_mesh(&vertices, &faces, 0.0, 48, 0.0));

    // Aggressive decimation of the holey cube still yields a sane,
    // positively-oriented mesh.
    let (cube_vertices, cube_faces) = cube();
    let holey: Vec<u32> = cube_faces[..6]
        .iter()
        .chain(cube_faces[12..].iter())
        .copied()
        .collect();
    let result = postprocess_mesh(&cube_vertices, &holey, 10.0, 4, 0.0);
    assert!(!result.faces.is_empty());
    let vertex_count = result.vertices.len() / 3;
    assert!(result.faces.iter().all(|&i| (i as usize) < vertex_count));
    // Aggressive decimation may open the surface (zero volume). The default
    // unify_face_orientations anchors face 0 (still outward from the cube),
    // so the surviving consistent surface stays nonnegative.
    assert!(signed_volume(&result.vertices, &result.faces) >= 0.0);
}

#[test]
fn postprocess_all_malformed_faces_yields_empty() {
    let out = postprocess_mesh(&[0.0; 6], &[0, 1, 42, 5, 5, 5], 10.0, 8, 0.0);
    assert!(out.faces.is_empty() && out.vertices.is_empty() && out.vertex_remap.is_empty());
}

/// Two shared triangles whose right-edge vertices are duplicated at a
/// tiny offset (the reference welding scenario): [0,1,2] + [3,4,5] with
/// 1 ~ 4 and 2 ~ 5 merged.
#[test]
fn merge_close_vertices_welds_duplicates_and_keeps_first_position() {
    let vertices: Vec<f32> = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], // triangle 0
        [0.0, 0.0, 0.0],
        [1.0 + 1e-6, 0.0, 0.0],
        [0.0, 1.0 + 1e-6, 0.0], // duplicate triangle (offset 1e-6)
    ]
    .iter()
    .flatten()
    .copied()
    .collect();
    let faces: Vec<u32> = [0, 1, 2, 3, 4, 5].to_vec();

    let result = merge_close_vertices(&vertices, &faces, 1e-4);
    // All six input vertices collapse onto three representatives.
    assert_eq!(result.vertices.len() / 3, 3);
    assert_eq!(result.faces, vec![0u32, 1, 2, 0, 1, 2]);
    // Representatives are the first (lowest-index) vertices of their
    // cluster; the merged duplicates point at them.
    assert_eq!(result.vertex_remap, vec![0, 1, 2]);
    // The kept positions are the FIRST cluster vertices (not averaged).
    assert_eq!(&result.vertices[..3], &[0.0, 0.0, 0.0]);
    assert_eq!(&result.vertices[3..6], &[1.0, 0.0, 0.0]);
    assert_eq!(&result.vertices[6..9], &[0.0, 1.0, 0.0]);
}

#[test]
fn merge_close_vertices_respects_epsilon_and_determinism() {
    let vertices: Vec<f32> = [
        [0.0, 0.0, 0.0],
        [0.009, 0.0, 0.0], // within 0.01 of vertex 0
        [0.02, 0.0, 0.0],  // 0.011 away from 0.009 -> separate cluster
    ]
    .iter()
    .flatten()
    .copied()
    .collect();
    let faces: Vec<u32> = [0, 1, 2].to_vec();

    let merged = merge_close_vertices(&vertices, &faces, 0.01);
    assert_eq!(merged.vertices.len() / 3, 2);
    assert_eq!(merged.vertex_remap, vec![0, 2]);
    // Face collapses to a line -> dropped.
    assert!(merged.faces.is_empty());

    // Same input -> same output (no FxHashMap-order leaks).
    let again = merge_close_vertices(&vertices, &faces, 0.01);
    assert_eq!(again, merged);

    // A smaller epsilon keeps all three vertices apart.
    let apart = merge_close_vertices(&vertices, &faces, 0.005);
    assert_eq!(apart.vertices.len() / 3, 3);
    assert_eq!(apart.faces, vec![0u32, 1, 2]);
}

#[test]
fn merge_close_vertices_degenerate_and_zero_epsilon_no_ops() {
    let (vertices, faces) = cube();

    // Zero / negative / non-finite epsilon: compacted input unchanged.
    for epsilon in [0.0_f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let result = merge_close_vertices(&vertices, &faces, epsilon);
        assert_eq!(result.faces.len() / 3, 12);
        let mut sorted_remap = result.vertex_remap.clone();
        sorted_remap.sort_unstable();
        assert_eq!(sorted_remap, (0..8).collect::<Vec<u32>>());
        assert!((signed_volume(&result.vertices, &result.faces) - 1.0).abs() < 1e-6);
    }

    // Out-of-range faces are dropped, empty meshes stay empty. The
    // cube's shortest edge is 1.0, so a 1e-6 epsilon welds nothing.
    let mut broken = faces.clone();
    broken.extend_from_slice(&[0, 1, 999]);
    let result = merge_close_vertices(&vertices, &broken, 1e-6);
    assert_eq!(result.faces.len() / 3, 12);

    let empty = merge_close_vertices(&[], &[], 1.0);
    assert!(empty.vertices.is_empty() && empty.faces.is_empty());

    // Pre-existing degenerate faces are dropped by the merge rewrite.
    let with_degenerate: Vec<u32> = faces.iter().copied().chain([2, 2, 3]).collect();
    let result = merge_close_vertices(&vertices, &with_degenerate, 1e-6);
    assert_eq!(result.faces.len() / 3, 12);
}

/// Merge must survive the 512-face grid: a huge epsilon collapses the
/// whole plane onto one vertex (every face degenerate), a moderate one
/// only welds the near-duplicates we inject.
#[test]
fn merge_close_vertices_on_grid_scale() {
    let (vertices, mut faces) = grid(16);
    // Duplicate vertex 0 (grid corner) as a fresh vertex slot and add a
    // triangle referencing the duplicates.
    let duplicate: Vec<f32> = [vertices[0] + 1e-7, vertices[1] + 1e-7, vertices[2] + 1e-7].to_vec();
    let mut welded_vertices = vertices.clone();
    welded_vertices.extend_from_slice(&duplicate);
    faces.extend_from_slice(&[0, 1, (vertices.len() / 3) as u32]);

    let merged = merge_close_vertices(&welded_vertices, &faces, 1e-4);
    // The duplicate joined vertex 0; the added triangle collapsed.
    assert_eq!(merged.vertices.len() / 3, vertices.len() / 3);
    assert_eq!(merged.faces.len() / 3, 512);
    assert_eq!(merged.vertex_remap[0], 0);
    assert_eq!(merged.vertex_remap[1], 1);

    // Fully degenerate case: epsilon = mesh diagonal merges everything.
    let everything = merge_close_vertices(&vertices, &faces, 10.0);
    assert_eq!(everything.vertices.len() / 3, 1);
    assert!(everything.faces.is_empty());
}

// ---------------------------------------------------------------------------
// Reference audit parity tests (T01-T13, T15-T17)
// ---------------------------------------------------------------------------

#[test]
fn t01_compact_mesh_preserves_old_index_vertex_order() {
    let vertices: Vec<f32> = [
        0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, //
        9.0, 9.0, 9.0,
    ]
    .to_vec();
    let faces = [2u32, 1, 0];
    let result = compact_mesh(&vertices, &faces);
    assert_eq!(result.vertex_remap, vec![0, 1, 2]);
    assert_eq!(
        result.vertices,
        vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    );
    assert_eq!(result.faces, faces.to_vec());
}

#[test]
fn t02_remove_duplicate_faces_preserves_order_and_first_occurrence() {
    let faces = [3u32, 4, 5, 0, 1, 2, 5, 4, 3];
    assert_eq!(remove_duplicate_faces(6, &faces), vec![3u32, 4, 5, 0, 1, 2]);
}

#[test]
fn t03_remove_duplicate_faces_does_not_drop_unique_repeated_index_face() {
    assert_eq!(remove_duplicate_faces(3, &[0, 0, 1]), vec![0u32, 0, 1]);
}

#[test]
fn t04_fill_holes_three_edge_loop_gets_centroid_fan() {
    let vertices: Vec<f32> = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0].to_vec();
    let faces = [0u32, 1, 2];
    let (new_vertices, new_faces) = fill_holes_with_centroids(&vertices, &faces, 10.0);
    assert_eq!(new_vertices.len() / 3, 4);
    assert_eq!(&new_vertices[9..12], &[1.0 / 3.0, 1.0 / 3.0, 0.0]);
    // Sorted packed edges [0,1], [0,2], [1,2], each emitting
    // {max, min, centroid} = {1,0,3}, {2,0,3}, {2,1,3}.
    assert_eq!(new_faces, vec![0u32, 1, 2, 1, 0, 3, 2, 0, 3, 2, 1, 3]);
}

#[test]
fn t05_square_hole_fan_order_and_winding() {
    let vertices: Vec<f32> = [
        0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, //
        1.0, 1.0, 0.0, //
        0.0, 1.0, 0.0,
    ]
    .to_vec();
    let faces = [0u32, 1, 2, 0, 2, 3];
    let (new_vertices, new_faces) = fill_holes_with_centroids(&vertices, &faces, 10.0);
    assert_eq!(new_vertices.len() / 3, 5);
    assert_eq!(&new_vertices[12..15], &[0.5, 0.5, 0.0]);
    // Sorted packed edges [0,1], [0,3], [1,2], [2,3], each emitting
    // {max, min, centroid} = {1,0,4}, {3,0,4}, {2,1,4}, {3,2,4}.
    assert_eq!(
        new_faces,
        vec![0u32, 1, 2, 0, 2, 3, 1, 0, 4, 3, 0, 4, 2, 1, 4, 3, 2, 4]
    );
}

#[test]
fn t06_non_directed_two_sided_loop_is_filled_by_cumesh() {
    let vertices: Vec<f32> = [
        0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, //
        0.5, 1.0, 0.0, //
        0.5, -1.0, 0.0,
    ]
    .to_vec();
    let faces = [0u32, 1, 2, 0, 1, 3];
    let (new_vertices, new_faces) = fill_holes_with_centroids(&vertices, &faces, 10.0);
    assert_eq!(new_vertices.len() / 3, 5);
    assert_eq!(&new_vertices[12..15], &[0.5, 0.0, 0.0]);
    // Non-directed loops are still filled; sorted packed edges [0,2], [0,3],
    // [1,2], [1,3] each emit {max, min, centroid} = {2,0,4}, {3,0,4},
    // {2,1,4}, {3,1,4}.
    assert_eq!(
        new_faces,
        vec![0u32, 1, 2, 0, 1, 3, 2, 0, 4, 3, 0, 4, 2, 1, 4, 3, 1, 4]
    );
}

#[test]
fn t07_fill_holes_threshold_is_strict_less_than() {
    let vertices: Vec<f32> = [
        0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, //
        1.0, 1.0, 0.0, //
        0.0, 1.0, 0.0,
    ]
    .to_vec();
    let faces = [0u32, 1, 2, 0, 2, 3];
    let (new_vertices, new_faces) = fill_holes_with_centroids(&vertices, &faces, 4.0);
    assert_eq!(new_vertices.len() / 3, 4);
    assert_eq!(new_faces, faces.to_vec());
}

#[test]
fn t08_welded_pass_adds_no_cumesh_fill() {
    let vertices: Vec<f32> = [
        0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, //
        1.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, //
        0.5, 1.0, 0.5, //
        1.0, 0.0, 1.0,
    ]
    .to_vec();
    let faces = [3u32, 4, 2, 5, 3, 1, 1, 2, 4, 4, 3, 0];
    assert_eq!(fill_holes(&vertices, &faces, 10.0), faces.to_vec());
    let robust = fill_holes_robust(&vertices, &faces, 10.0);
    assert_eq!(robust.len(), faces.len() + 12);
}

#[test]
fn t09_components_are_manifold_edge_connected_not_vertex_connected() {
    let vertices: Vec<f32> = [
        0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, //
        1.0, 1.0, 0.0, //
        1.0, 1.1, 0.0,
    ]
    .to_vec();
    let faces = [0u32, 1, 2, 2, 3, 4];
    assert_eq!(
        remove_small_connected_components(&vertices, &faces, 0.25),
        vec![0u32, 1, 2]
    );
}

#[test]
fn t10_remove_small_components_keep_condition_is_greater_equal() {
    let vertices: Vec<f32> = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0].to_vec();
    let faces = [0u32, 1, 2];
    assert_eq!(
        remove_small_connected_components(&vertices, &faces, 0.5),
        faces.to_vec()
    );
}

#[test]
fn t11_repair_union_only_across_two_face_edges_and_preserves_order() {
    let vertices: Vec<f32> = (0..6).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let faces = [0u32, 1, 2, 1, 0, 3, 2, 0, 4, 0, 2, 5];
    let repaired = repair_non_manifold_edges(&vertices, &faces);
    assert_eq!(repaired.vertices.len() / 3, 10);
    assert_eq!(repaired.vertex_remap, vec![0, 1, 2, 3, 2, 0, 4, 0, 2, 5]);
    assert_eq!(repaired.faces, vec![0u32, 1, 2, 1, 0, 3, 4, 5, 6, 7, 8, 9]);
}

#[test]
fn t12_isolated_triangle_is_not_volume_flipped() {
    let vertices: Vec<f32> = [0.0, 0.0, -1.0, 1.0, 0.0, -1.0, 0.0, 1.0, -1.0].to_vec();
    let faces = [0u32, 1, 2];
    assert_eq!(unify_face_orientations(&vertices, &faces), faces.to_vec());
}

#[test]
fn t13_consistently_inward_closed_component_is_unchanged() {
    let vertices: Vec<f32> = [
        0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 0.0, 1.0,
    ]
    .to_vec();
    let faces = [0u32, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2];
    assert_eq!(unify_face_orientations(&vertices, &faces), faces.to_vec());
}

#[test]
fn t15_remove_non_manifold_faces_keeps_first_two_faces_per_edge() {
    let vertices: Vec<f32> = (0..5).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let faces = [0u32, 1, 2, 0, 1, 3, 0, 1, 4];
    let result = remove_non_manifold_faces(&vertices, &faces);
    assert_eq!(result.vertices.len() / 3, 4);
    assert_eq!(result.vertex_remap, vec![0, 1, 2, 3]);
    assert_eq!(result.faces, vec![0u32, 1, 2, 0, 1, 3]);
}

#[test]
fn t16_remove_degenerate_faces() {
    // A: repeated-index face.
    let vertices: Vec<f32> = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0].to_vec();
    let result = remove_degenerate_faces_default(&vertices, &[0, 0, 1]);
    assert!(result.vertices.is_empty() && result.faces.is_empty());

    // B: collinear face.
    let collinear: Vec<f32> = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0].to_vec();
    let result = remove_degenerate_faces_default(&collinear, &[0, 1, 2]);
    assert!(result.vertices.is_empty() && result.faces.is_empty());

    // C: absolute threshold cap (min(rel * max_edge_len^2, abs)). With
    // max_edge_len^2 == 1, rel * max_edge^2 = 1e-12 > abs = 1e-24, so the
    // absolute threshold wins; a `max` implementation would drop the kept face.
    // Note: height 1e-23 underflows cross^2 in f32 (same as the reference
    // `sqrtf(x*x + y*y + z*z)`), so the just-above case uses 1e-22.
    let tiny: Vec<f32> = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 1e-25, 0.0].to_vec();
    assert!(
        remove_degenerate_faces_default(&tiny, &[0, 1, 2])
            .faces
            .is_empty()
    );
    let kept: Vec<f32> = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 1e-22, 0.0].to_vec();
    let result = remove_degenerate_faces_default(&kept, &[0, 1, 2]);
    assert_eq!(result.faces, vec![0u32, 1, 2]);
    assert_eq!(result.vertices.len() / 3, 3);
}

#[test]
fn t17_merge_close_vertices_picks_lowest_index_representative() {
    // v2 is within epsilon of both v0 (lower-index rep, cell +1) and v1
    // (higher-index rep, cell 0); the lowest-index kept representative v0 must
    // win. The face [2,3,1] survives only when v2 joins v0 (-> [0,2,1]); if v2
    // joined v1 the face would collapse and be dropped.
    let vertices: Vec<f32> = [
        1.1, 0.0, 0.0, // v0
        0.0, 0.0, 0.0, // v1
        0.5, 0.0, 0.0, // v2
        0.0, 5.0, 0.0, // v3
    ]
    .to_vec();
    let result = merge_close_vertices(&vertices, &[2, 3, 1], 1.0);
    assert_eq!(result.vertex_remap, vec![0, 1, 3]);
    assert_eq!(result.vertices.len() / 3, 3);
    assert_eq!(result.faces, vec![0u32, 2, 1]);
}

#[test]
fn remove_faces_removes_mask_and_compacts_vertices() {
    let vertices: Vec<f32> = (0..5)
        .flat_map(|v| [v as f32, v as f32 * 10.0, v as f32 * 100.0])
        .collect();
    // Face 1 is dropped; survivors keep order and vertices compact in
    // ascending old-index order (0 and 3 become unreferenced).
    let faces = [2u32, 4, 1, 0, 1, 2, 4, 3, 1];
    let mask = [false, true, false];
    let result = remove_faces(&vertices, &faces, &mask).expect("valid mask");
    assert_eq!(result.vertex_remap, vec![1, 2, 3, 4]);
    assert_eq!(result.vertices.len() / 3, 4);
    for (new, &old) in result.vertex_remap.iter().enumerate() {
        assert_eq!(
            &result.vertices[new * 3..new * 3 + 3],
            &vertices[old as usize * 3..old as usize * 3 + 3]
        );
    }
    // Kept faces: [2,4,1] -> [1,3,0], [4,3,1] -> [3,2,0].
    assert_eq!(result.faces, vec![1u32, 3, 0, 3, 2, 0]);
}

#[test]
fn remove_faces_rejects_mask_length_mismatch() {
    let vertices = [0.0f32; 9];
    let faces = [0u32, 1, 2, 0, 1, 2];
    assert!(matches!(
        remove_faces(&vertices, &faces, &[false]),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        remove_faces(&vertices, &[0, 1], &[false]),
        Err(WgMeshError::InvalidInput(_))
    ));
}

#[test]
fn merge_close_vertices_survives_huge_finite_coordinates() {
    // `hash_cell` saturates the float-to-int cast at i64::MAX/MIN; neighbour
    // keys must saturate too instead of overflowing in debug or wrapping in
    // release. Both vertices share the boundary cell and weld.
    let vertices: Vec<f32> = [
        [1.0e30_f32, 0.0, 0.0],
        [1.0e30_f32, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-f32::MAX, f32::MAX, -f32::MAX],
    ]
    .iter()
    .flatten()
    .copied()
    .collect();
    let faces = [0u32, 2, 3];
    let result = merge_close_vertices(&vertices, &faces, 1.0e-6);
    assert_eq!(result.vertices.len() / 3, 4, "duplicate huge pair welds");
    assert_eq!(result.vertex_remap, vec![0, 2, 3, 4]);
    assert_eq!(result.faces, vec![0u32, 1, 2]);
}

#[test]
fn merge_close_vertices_handles_extreme_and_small_epsilon_thresholds() {
    let far: Vec<f32> = [
        [-0.9e20_f32, -0.9e20, -0.9e20],
        [0.9e20_f32, 0.9e20, 0.9e20],
    ]
    .into_iter()
    .flatten()
    .collect();
    let result = merge_close_vertices(&far, &[], 1.0e20);
    assert_eq!(result.vertex_remap, vec![0, 1], "f32 square overflowed");

    let near: Vec<f32> = [[0.0_f32, 0.0, 0.0], [0.5e20, 0.5e20, 0.5e20]]
        .into_iter()
        .flatten()
        .collect();
    let result = merge_close_vertices(&near, &[], 1.0e20);
    assert_eq!(result.vertex_remap, vec![0], "point within epsilon");

    let tiny_far: Vec<f32> = [[0.0_f32, 0.0, 0.0], [1.0e-29, 0.0, 0.0]]
        .into_iter()
        .flatten()
        .collect();
    let result = merge_close_vertices(&tiny_far, &[], 1.0e-30);
    assert_eq!(result.vertex_remap, vec![0, 1], "f32 square underflowed");

    let tiny_near: Vec<f32> = [[0.0_f32, 0.0, 0.0], [5.0e-31, 0.0, 0.0]]
        .into_iter()
        .flatten()
        .collect();
    let result = merge_close_vertices(&tiny_near, &[], 1.0e-30);
    assert_eq!(result.vertex_remap, vec![0], "point within epsilon");
}

#[test]
fn fill_holes_nan_threshold_fills_nothing() {
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0u32, 1, 2];
    // the reference `LessThanOp`: `perimeter < NaN` is false, so no loop is filled.
    let (nan_vertices, nan_faces) = fill_holes_with_centroids(&vertices, &faces, f32::NAN);
    assert_eq!(nan_vertices, vertices);
    assert_eq!(nan_faces, faces);
    // The welded extension shares the same threshold predicate.
    let (nan_vertices, nan_faces) = fill_holes_with_centroids_robust(&vertices, &faces, f32::NAN);
    assert_eq!(nan_vertices, vertices);
    assert_eq!(nan_faces, faces);
    // A finite positive threshold still fills the 3-edge loop.
    let (filled_vertices, filled_faces) = fill_holes_with_centroids(&vertices, &faces, 4.0);
    assert_eq!(filled_vertices.len() / 3, 4);
    assert_eq!(filled_faces.len() / 3, 4);
}

#[test]
fn postprocess_remap_stays_in_original_input_range() {
    let (mut vertices, faces) = cube();
    // Append an unreferenced input vertex; it must not leak into provenance
    // even when a hole-fill centroid is appended at a later index.
    let unreferenced_index = (vertices.len() / 3) as u32;
    vertices.extend_from_slice(&[9.0, 9.0, 9.0]);
    let holey: Vec<u32> = faces[..6]
        .iter()
        .chain(faces[9..].iter())
        .copied()
        .collect();
    let input_vertex_count = vertices.len() / 3;
    let result = postprocess_mesh(&vertices, &holey, 10.0, 0, 0.0);
    assert_eq!(result.vertex_remap.len(), result.vertices.len() / 3);
    assert!(
        result
            .vertex_remap
            .iter()
            .all(|&old| (old as usize) < input_vertex_count),
        "postprocess remap escaped the original input vertex range: {:?}",
        result.vertex_remap
    );
    assert!(
        !result.vertex_remap.contains(&unreferenced_index),
        "dropped unreferenced input vertex must not appear in provenance"
    );
    // The eight cube vertices survive and map to themselves.
    let mut surviving = result.vertex_remap.clone();
    surviving.sort_unstable();
    surviving.dedup();
    assert_eq!(surviving, (0..8).collect::<Vec<u32>>());
}
