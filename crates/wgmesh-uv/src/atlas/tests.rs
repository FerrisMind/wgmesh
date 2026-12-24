use super::*;

#[test]
fn add_mesh_errors_map_to_explicit_messages_without_source() {
    let cases = [
        (
            xatlas_rs_v2::AddMeshError::IndexOutOfRange,
            "UV unwrap rejected a face index outside the vertex buffer (xatlas)",
        ),
        (
            xatlas_rs_v2::AddMeshError::InvalidIndexCount,
            "UV unwrap needs a triangle index count divisible by 3 (xatlas)",
        ),
        (
            xatlas_rs_v2::AddMeshError::InvalidFaceVertexCount,
            "UV unwrap rejected an invalid face vertex count (xatlas)",
        ),
        (
            xatlas_rs_v2::AddMeshError::Error,
            "xatlas failed to accept the mesh",
        ),
    ];
    for (upstream, message) in cases {
        let error = map_add_mesh_error(upstream);
        assert!(matches!(error, WgMeshError::XatlasError(_)), "{error:?}");
        assert_eq!(error.to_string(), format!("xatlas error: {message}"));
        assert!(
            std::error::Error::source(&error).is_none(),
            "AddMeshError is not a std::error::Error and must not fake a source"
        );
    }
}

/// Unit cube: 8 vertices, 12 triangles, outward winding.
fn cube() -> (Vec<[f32; 3]>, Vec<u32>) {
    let vertices: Vec<[f32; 3]> = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
    .into_iter()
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

#[test]
fn welded_vertex_normals_share_one_normal_per_position() {
    // Two sheets meeting at the same position (duplicate index copies):
    // one triangle in the XY plane (normal +Z), one in the XZ plane
    // (normal -Y). Every copy at the shared position must receive the
    // SAME welded (normalized sum) normal.
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        // copies of the shared origin and of (1, 0, 0), plus a new point
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let indices = vec![0, 1, 2, 3, 4, 5];
    let normals = welded_vertex_normals(&vertices, &indices).expect("welded normals");
    assert_eq!(normals.len(), vertices.len());
    let expected = {
        let sum = [0.0_f32, -1.0, 1.0];
        let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
        [sum[0] / len, sum[1] / len, sum[2] / len]
    };
    for &(a, b) in &[(0, 3), (1, 4)] {
        assert!((normals[a][0] - expected[0]).abs() < 1e-6);
        assert!((normals[a][1] - expected[1]).abs() < 1e-6);
        assert!((normals[a][2] - expected[2]).abs() < 1e-6);
        assert_eq!(normals[a], normals[b]);
    }
    for normal in &normals {
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        assert!((length - 1.0).abs() < 1e-6);
    }
}

#[test]
fn uv_unwrap_cube_produces_valid_atlas() {
    let (vertices, faces) = cube();
    let atlas = uv_unwrap_robust(&vertices, &faces, 2048).expect("cube unwrap");

    // Charts were produced; the stock single pack reports one atlas whose
    // size is the packer's density estimate (not `texture_size`).
    assert!(atlas.chart_count > 0, "cube must produce charts");
    assert_eq!(1, atlas.atlas_count);
    assert!(atlas.atlas_size > 0, "packed atlas must have an extent");

    // Atlas UVs are finite and inside [0, 1].
    assert!(!atlas.uvs.is_empty());
    for uv in &atlas.uvs {
        assert!(uv[0] >= 0.0 && uv[0] <= 1.0);
        assert!(uv[1] >= 0.0 && uv[1] <= 1.0);
    }
    // The UVs must SPREAD over the atlas: a collapsed cluster would mean
    // xatlas' texel-unit UVs were not normalized by the atlas size.
    let mut min_uv = [f32::MAX; 2];
    let mut max_uv = [0.0_f32; 2];
    for uv in &atlas.uvs {
        min_uv[0] = min_uv[0].min(uv[0]);
        min_uv[1] = min_uv[1].min(uv[1]);
        max_uv[0] = max_uv[0].max(uv[0]);
        max_uv[1] = max_uv[1].max(uv[1]);
    }
    assert!(
        max_uv[0] - min_uv[0] > 0.25 && max_uv[1] - min_uv[1] > 0.25,
        "cube UVs must cover a meaningful atlas region, got {min_uv:?}..{max_uv:?}"
    );

    // Indices are in range and every input triangle is represented
    // exactly once (face provenance, Change A).
    let atlas_vertices = atlas.vmapping.len();
    assert_eq!(0, atlas.indices.len() % 3);
    assert_eq!(faces.len(), atlas.indices.len(), "atlas keeps all faces");
    assert_eq!(faces.len() / 3, atlas.face_ids.len());
    for &index in &atlas.indices {
        assert!((index as usize) < atlas_vertices);
    }

    // Every atlas vertex maps back into the input vertex buffer and
    // carries the original position.
    for (atlas_vertex, &original) in atlas.vertices.iter().zip(atlas.vmapping.iter()) {
        assert_eq!(&vertices[original as usize], atlas_vertex);
    }

    // The atlas mesh validates with the shared area-weighted normals.
    let normals =
        area_weighted_vertex_normals(&atlas.vertices, &atlas.indices).expect("atlas normals");
    assert_eq!(atlas.vmapping.len(), normals.len());
    for normal in &normals {
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        assert!(length <= 1.0 + 1e-5);
    }
}

#[test]
fn uv_unwrap_is_deterministic() {
    let (vertices, faces) = cube();
    let first = uv_unwrap_robust(&vertices, &faces, 2048).expect("first unwrap");
    let second = uv_unwrap_robust(&vertices, &faces, 2048).expect("second unwrap");
    assert_eq!(first, second);
}

#[test]
fn uv_unwrap_seam_duplicates_map_to_originals() {
    let (vertices, faces) = cube();
    let atlas = uv_unwrap_robust(&vertices, &faces, 512).expect("cube unwrap");
    // A cube needs seam duplication: the atlas vertex count exceeds the
    // 8 input vertices, and every original vertex is referenced.
    assert!(atlas.vmapping.len() > vertices.len());
    let mut referenced = vec![false; vertices.len()];
    for &original in &atlas.vmapping {
        referenced[original as usize] = true;
    }
    assert!(referenced.iter().all(|&seen| seen), "all corners used");
}

/// `repair_non_manifold_edges` emits duplicate indices at the SAME
/// position; charting must see the welded topology, but `vmapping` must
/// still reference the original (pre-weld) index space.
#[test]
fn uv_unwrap_welds_identical_positions_but_keeps_original_vmapping() {
    let vertices = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        // Half B duplicates the shared edge vertices at identical
        // positions with new indices.
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let faces = [0, 1, 2, 3, 4, 5];
    let atlas = uv_unwrap_robust(&vertices, &faces, 256).expect("welded unwrap");

    let mut originals: Vec<u32> = atlas.vmapping.clone();
    originals.sort_unstable();
    originals.dedup();
    assert_eq!(
        originals,
        vec![0, 1, 2, 5],
        "duplicate indices 3/4 must map back onto originals 1/2"
    );
    assert_eq!(6, atlas.indices.len(), "both triangles survive");
    for (atlas_vertex, &original) in atlas.vertices.iter().zip(atlas.vmapping.iter()) {
        assert_eq!(&vertices[original as usize], atlas_vertex);
    }
}

/// A triangle-soup mesh (every face has its own vertex copies at the SAME
/// grid positions) is welded back into one connected sheet, so the chart
/// count stays small instead of one-chart-per-triangle. This is the
/// failure mode of a mesh that went through non-manifold repair.
#[test]
fn uv_unwrap_welds_triangle_soup_into_one_sheet() {
    const SIDE: u32 = 10;
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    let position = |x: u32, y: u32| [x as f32, y as f32, 0.0];
    for y in 0..SIDE {
        for x in 0..SIDE {
            for corners in [
                [(x, y), (x + 1, y), (x + 1, y + 1)],
                [(x, y), (x + 1, y + 1), (x, y + 1)],
            ] {
                let base = vertices.len() as u32;
                for (cx, cy) in corners {
                    vertices.push(position(cx, cy));
                }
                faces.extend_from_slice(&[base, base + 1, base + 2]);
            }
        }
    }
    assert_eq!(SIDE as usize * SIDE as usize * 2, faces.len() / 3);
    assert_eq!(faces.len(), vertices.len());

    let atlas = uv_unwrap_robust(&vertices, &faces, 128).expect("soup unwrap");
    // The normal-cone pre-clustering deliberately splits the planar sheet
    // into area-capped clusters (reference `compute_charts`), so the old
    // "<= 4 charts" bound no longer applies. What must hold is that the
    // welded sheet is NOT one chart/triangle: 200 triangles must collapse
    // into a handful of clusters/charts, not fragment.
    assert!(
        atlas.cluster_count > 0 && atlas.cluster_count < 32,
        "welded sheet must merge into few normal-cone clusters, got {}",
        atlas.cluster_count
    );
    assert!(
        atlas.chart_count < 32,
        "welded sheet must not fragment into {} charts",
        atlas.chart_count
    );
    assert_eq!(SIDE as usize * SIDE as usize * 2, atlas.indices.len() / 3);
    assert_eq!(0, atlas.uncharted_face_count, "every sheet face is charted");
}

#[test]
fn uv_unwrap_rejects_empty_and_invalid_meshes() {
    let (vertices, faces) = cube();
    let error = uv_unwrap_robust(&vertices, &[], 2048).expect_err("empty mesh must fail");
    assert!(error.to_string().contains("at least one triangle"));

    let error = uv_unwrap_robust(&vertices, &[0, 1, 8], 2048).expect_err("out of range");
    assert!(error.to_string().contains("outside the vertex buffer"));

    let mut non_finite = vertices.clone();
    non_finite[0] = [f32::NAN; 3];
    let error = uv_unwrap_robust(&non_finite, &faces, 2048).expect_err("non-finite");
    assert!(error.to_string().contains("non-finite"));

    let error = uv_unwrap_robust(&vertices, &faces, 0).expect_err("zero texture size");
    assert!(error.to_string().contains("texture_size"));
}

#[test]
fn vertex_normals_match_upstream_area_weighting() {
    // Two triangles forming a quad in the XY plane facing +Z: both face
    // normals are +Z, so the shared-edge vertices get +Z normals too.
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let indices = [0, 1, 2, 0, 2, 3];
    let normals = area_weighted_vertex_normals(&vertices, &indices).expect("quad normals");
    assert_eq!(4, normals.len());
    for normal in &normals {
        assert!(
            (normal[2] - 1.0).abs() < 1e-6,
            "all normals +Z, got {normal:?}"
        );
        assert!(normal[0].abs() < 1e-6 && normal[1].abs() < 1e-6);
    }

    // Degenerate faces contribute nothing and a lone vertex stays zero.
    let vertices = vec![[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let normals = area_weighted_vertex_normals(&vertices, &[0, 1, 2]).expect("degenerate normals");
    assert_eq!([[0.0; 3]; 3], normals[..]);
}

/// Change A: one stock pack pass -> exactly one atlas, no multi-atlas
/// vertical merge, independent of `texture_size`. The cluster stat now
/// reports the normal-cone partition (>= 1 for any non-degenerate mesh),
/// not the old single global cluster.
#[test]
fn test_single_atlas_count_is_one() {
    let (vertices, faces) = cube();
    let atlas = uv_unwrap_robust(&vertices, &faces, 2048).expect("cube unwrap");
    assert_eq!(1, atlas.atlas_count, "stock pack must yield one atlas");
    assert!(!atlas.clusters_fell_back, "single atlas must not fall back");
    assert!(
        atlas.cluster_count >= 1,
        "non-degenerate mesh must produce at least one cluster"
    );
    // `cluster_count` includes clusters that are deliberately not sent to
    // xatlas (no AddMesh-acceptable face), so chart_count must be compared
    // against the CHARTABLE cluster count, not the partition count. The
    // cube has no such cluster, so the two counts coincide here.
    let (welded_vertices, welded_faces, _) = weld_uv_input(&vertices, &faces);
    let partition = normal_cone_clusters(
        &welded_vertices,
        &welded_faces,
        &NormalConeOptions::default(),
    )
    .expect("cube partition");
    let chartable_clusters = partition
        .clusters
        .iter()
        .filter(|cluster| {
            cluster
                .iter()
                .any(|&face| xatlas_accepts_face(&welded_vertices, &welded_faces, face))
        })
        .count();
    assert_eq!(
        chartable_clusters, atlas.cluster_count as usize,
        "cube has no cluster outside the xatlas-acceptable set"
    );
    assert!(
        atlas.chart_count as usize >= chartable_clusters,
        "every chartable cluster must yield at least one chart ({} charts, {} chartable clusters)",
        atlas.chart_count,
        chartable_clusters
    );

    // `texture_size` no longer limits the pack: both requests produce the
    // same atlas at the packer's own density estimate.
    let small = uv_unwrap_robust(&vertices, &faces, 256).expect("cube unwrap 256");
    assert_eq!(1, small.atlas_count);
    assert_eq!(atlas.atlas_size, small.atlas_size);
    assert_eq!(atlas.cluster_count, small.cluster_count);
    assert_eq!(atlas.uvs, small.uvs);
}

/// Every output triangle must carry EXACTLY its own input face's three
/// positions: this catches a dropped valid triangle, a wrong per-mesh
/// `xref` remap (cluster-local index used as a welded/original index), and
/// moved geometry. `face_ids` must be the identity permutation, i.e.
/// output slot `f` is input face `f`.
fn assert_face_geometry_preserved(atlas: &UvAtlas, vertices: &[[f32; 3]], faces: &[u32]) {
    let face_count = faces.len() / 3;
    assert_eq!(face_count * 3, atlas.indices.len(), "every face kept");
    assert_eq!(face_count, atlas.face_ids.len());
    assert_eq!(
        (0..face_count as u32).collect::<Vec<_>>(),
        atlas.face_ids,
        "provenance is the identity permutation (input face order)"
    );
    for face in 0..face_count {
        let mut expected: Vec<[f32; 3]> = (0..3)
            .map(|corner| vertices[faces[face * 3 + corner] as usize])
            .collect();
        let mut actual: Vec<[f32; 3]> = (0..3)
            .map(|corner| atlas.vertices[atlas.indices[face * 3 + corner] as usize])
            .collect();
        let sort = |corners: &mut Vec<[f32; 3]>| {
            corners.sort_by(|a, b| {
                a[0].partial_cmp(&b[0])
                    .unwrap()
                    .then(a[1].partial_cmp(&b[1]).unwrap())
                    .then(a[2].partial_cmp(&b[2]).unwrap())
            });
        };
        sort(&mut expected);
        sort(&mut actual);
        assert_eq!(
            expected, actual,
            "face {face} geometry moved or was swapped"
        );
    }
    for (atlas_vertex, &original) in atlas.vertices.iter().zip(&atlas.vmapping) {
        assert_eq!(
            &vertices[original as usize], atlas_vertex,
            "atlas vertices keep their original positions"
        );
    }
}

/// Two disjoint quads (separate vertex sets, far apart) must become two
/// normal-cone clusters / two xatlas meshes in ONE stock-packed atlas. The
/// second mesh's cluster-local `xref` values are 0..3 too, so this fails
/// if the remap does not go through `local -> welded -> original`.
#[test]
fn uv_unwrap_multi_cluster_uses_per_cluster_meshes() {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        // Far-away, disjoint quad: same local indices, different world
        // positions.
        [10.0, 0.0, 5.0],
        [11.0, 0.0, 5.0],
        [11.0, 1.0, 5.0],
        [10.0, 1.0, 5.0],
    ];
    let faces = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let atlas = uv_unwrap_robust(&vertices, &faces, 256).expect("two-quad unwrap");

    assert_eq!(2, atlas.cluster_count, "disjoint quads never merge");
    assert!(
        atlas.chart_count >= 2,
        "each chartable cluster must add at least one xatlas chart, got {}",
        atlas.chart_count
    );
    assert_eq!(1, atlas.atlas_count, "one stock pack over both meshes");
    assert_eq!(0, atlas.uncharted_face_count);
    assert!(atlas.atlas_size > 0);
    assert_face_geometry_preserved(&atlas, &vertices, &faces);

    // The second cluster's UVs must not be duplicated onto the first
    // cluster's: the stock pack lays both charts out in the atlas.
    let face3_uvs: Vec<[f32; 2]> = atlas.indices[9..12]
        .iter()
        .map(|&index| atlas.uvs[index as usize])
        .collect();
    let face0_uvs: Vec<[f32; 2]> = atlas.indices[0..3]
        .iter()
        .map(|&index| atlas.uvs[index as usize])
        .collect();
    assert_ne!(face0_uvs, face3_uvs, "each cluster gets its own chart");

    let again = uv_unwrap_robust(&vertices, &faces, 256).expect("second unwrap");
    assert_eq!(atlas, again, "multi-mesh output is deterministic");
}

/// Mixed degeneracy: a valid quad plus a zero-area collinear triangle. The
/// degenerate triangle is a singleton normal-cone cluster and must NOT be
/// added to xatlas (per-mesh `chartCount == 0` would make the wrapper's
/// `meshes()` form a slice from a null chart array), yet it must survive
/// in the output, point-collapsed.
#[test]
fn uv_unwrap_mixed_degeneracy_keeps_valid_triangles() {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        // Collinear, far from the quad (no twin UV at these positions).
        [5.0, 0.0, 5.0],
        [6.0, 0.0, 5.0],
        [7.0, 0.0, 5.0],
    ];
    let faces = vec![0, 1, 2, 0, 2, 3, 4, 5, 6];
    let atlas = uv_unwrap_robust(&vertices, &faces, 128).expect("mixed unwrap");

    assert_eq!(2, atlas.cluster_count, "quad + degenerate singleton");
    assert!(atlas.chart_count >= 1, "the quad still charts");
    assert_eq!(1, atlas.uncharted_face_count, "degenerate face collapsed");
    assert_eq!(3, atlas.indices.len() / 3);
    assert_face_geometry_preserved(&atlas, &vertices, &faces);

    let degenerate_uvs: Vec<[f32; 2]> = atlas.indices[6..9]
        .iter()
        .map(|&index| atlas.uvs[index as usize])
        .collect();
    assert_eq!(degenerate_uvs[0], degenerate_uvs[1]);
    assert_eq!(degenerate_uvs[1], degenerate_uvs[2]);
    assert_eq!(
        [0.0, 0.0],
        degenerate_uvs[0],
        "no charted twin at this position -> texture corner"
    );
}

/// P1 regression: a POSITIVE-area triangle inside xatlas' epsilon band
/// (`0.5*|cross| <= FLT_EPSILON`) is rejected by `AddMesh`. If such a
/// face were its own xatlas mesh, the mesh would have `chartCount == 0`
/// and `meshes()` would build a slice from a null chart array (UB). It
/// must stay out of the FFI, keep its positions, and get a collapsed UV;
/// the separate healthy quad must still chart in the same atlas.
#[test]
fn uv_unwrap_positive_sub_epsilon_triangle_stays_out_of_xatlas() {
    // Equilateral triangle with side 5e-4: area ~1.083e-7, positive and
    // just below `f32::EPSILON` (1.1920929e-7), the exact xatlas cutoff.
    let side = 5.0e-4_f32;
    let height = 0.866_025_4_f32 * side;
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        // Far away, so it is its own normal-cone cluster and has no
        // charted twin to borrow a UV from.
        [5.0, 0.0, 5.0],
        [5.0 + side, 0.0, 5.0],
        [5.0 + side * 0.5, height, 5.0],
    ];
    let faces = vec![0, 1, 2, 0, 2, 3, 4, 5, 6];
    let tiny_area = 0.5 * side * height;
    assert!(tiny_area > 0.0 && tiny_area <= f32::EPSILON);
    assert!(
        !xatlas_accepts_face(&vertices, &faces, 2),
        "positive sub-epsilon face must be rejected exactly like xatlas"
    );
    assert!(xatlas_accepts_face(&vertices, &faces, 0));

    let atlas = uv_unwrap_robust(&vertices, &faces, 256).expect("sub-epsilon unwrap");
    assert_eq!(2, atlas.cluster_count, "quad + tiny singleton");
    assert!(atlas.chart_count >= 1, "the healthy quad still charts");
    assert_eq!(
        1, atlas.uncharted_face_count,
        "tiny face kept, UV-collapsed"
    );
    assert_eq!(faces.len(), atlas.indices.len());
    assert_face_geometry_preserved(&atlas, &vertices, &faces);

    let tiny_uvs: Vec<[f32; 2]> = atlas.indices[6..9]
        .iter()
        .map(|&index| atlas.uvs[index as usize])
        .collect();
    assert_eq!([0.0, 0.0], tiny_uvs[0], "no charted twin at this position");
    assert_eq!(tiny_uvs[0], tiny_uvs[1]);
    assert_eq!(tiny_uvs[1], tiny_uvs[2]);

    let again = uv_unwrap_robust(&vertices, &faces, 256).expect("second unwrap");
    assert_eq!(atlas, again, "safe exclusion is deterministic");
}

/// P1 regression: ALL faces of a multi-face cluster are in the sub-epsilon
/// band. No part of the cluster may reach `AddMesh`; the early
/// no-chartable-cluster path must keep every face with its positions.
#[test]
fn uv_unwrap_all_tiny_cluster_never_reaches_xatlas() {
    let side = 5.0e-4_f32;
    let height = 0.866_025_4_f32 * side;
    // Two tiny equilateral triangles sharing the base edge. Both have the
    // same +Z normal and the normal-cone merge cost is ~0.002, so they
    // form ONE cluster with two faces, each area ~1.083e-7.
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [side, 0.0, 0.0],
        [side * 0.5, height, 0.0],
        [side * 0.5, -height, 0.0],
    ];
    let faces = vec![0, 1, 2, 1, 0, 3];
    assert!(0.5 * side * height > 0.0 && 0.5 * side * height <= f32::EPSILON);
    assert!(!xatlas_accepts_face(&vertices, &faces, 0));
    assert!(!xatlas_accepts_face(&vertices, &faces, 1));

    let atlas = uv_unwrap_robust(&vertices, &faces, 512).expect("all-tiny unwrap");
    assert_eq!(1, atlas.cluster_count, "the two tiny faces merge");
    assert_eq!(0, atlas.chart_count, "no all-tiny cluster may be AddMesh");
    assert_eq!(2, atlas.uncharted_face_count);
    assert_eq!(512, atlas.atlas_size, "no pack: texture_size is reported");
    assert_eq!(6, atlas.indices.len());
    assert_face_geometry_preserved(&atlas, &vertices, &faces);
    for uv in &atlas.uvs {
        assert_eq!([0.0, 0.0], *uv, "all faces UV-collapsed to the corner");
    }
}

/// Direct check of the xatlas C++ contract (`=0.1.4`): an
/// all-sub-epsilon face yields ZERO charts. The check reads only the
/// aggregate `chart_count()` after packing and never calls `meshes()`, so
/// the wrapper cannot form a slice from the mesh's null chart array. A
/// healthy triangle is the control proving the check is not trivially 0.
#[test]
fn xatlas_all_sub_epsilon_face_reports_zero_charts() {
    fn chart_count_for_triangle(vertices: [[f32; 3]; 3]) -> u32 {
        let positions: Vec<f32> = vertices.iter().flatten().copied().collect();
        let indices = [0_u32, 1, 2];
        let decl = MeshDecl {
            vertex_position_data: MeshData::Contiguous(&positions),
            index_data: Some(IndexData::U32(&indices)),
            face_count: 1,
            ..MeshDecl::default()
        };
        // Declaration must outlive the atlas; no `meshes()` call.
        let mut atlas = Xatlas::new();
        atlas.add_mesh(&decl).expect("single triangle");
        atlas.add_mesh_join();
        atlas.compute_charts(&ChartOptions {
            max_iterations: 1,
            ..ChartOptions::default()
        });
        atlas.pack_charts(&PackOptions {
            resolution: 0,
            texels_per_unit: 0.0,
            padding: 0,
            bilinear: true,
            block_align: false,
            ..PackOptions::default()
        });
        atlas.chart_count()
    }

    let side = 5.0e-4_f32;
    let height = 0.866_025_4_f32 * side;
    let tiny = [[0.0, 0.0, 0.0], [side, 0.0, 0.0], [side * 0.5, height, 0.0]];
    assert!(0.5 * side * height > 0.0 && 0.5 * side * height <= f32::EPSILON);
    assert_eq!(
        0,
        chart_count_for_triangle(tiny),
        "xatlas must report zero charts for an all-sub-epsilon mesh"
    );
    assert!(
        chart_count_for_triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) >= 1,
        "healthy control must produce at least one chart"
    );
}

/// P1 regression: a cluster mixing a healthy quad face with a positive
/// sub-epsilon face. The cluster IS safe to AddMesh because one acceptable
/// face guarantees a chart; xatlas discards the tiny face internally but
/// keeps its slot, so the output must still preserve its positions.
#[test]
fn uv_unwrap_mixed_healthy_and_sub_epsilon_faces_in_one_cluster() {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        // Tiny third corner attached to the quad's boundary edge (1, 2):
        // positive area 5.96e-8 <= FLT_EPSILON, same +Z normal.
        [0.999_999_9, 0.5, 0.0],
    ];
    let faces = vec![0, 1, 2, 0, 2, 3, 1, 2, 4];
    assert!(
        !xatlas_accepts_face(&vertices, &faces, 2),
        "tiny face is inside the xatlas epsilon band"
    );
    let atlas = uv_unwrap_robust(&vertices, &faces, 512).expect("mixed-cluster unwrap");

    assert_eq!(
        1, atlas.cluster_count,
        "tiny face merges into the quad's normal-cone cluster"
    );
    assert!(
        atlas.chart_count >= 1,
        "one acceptable face keeps the mixed mesh chartable"
    );
    assert_eq!(1, atlas.uncharted_face_count);
    assert_eq!(faces.len(), atlas.indices.len());
    assert_face_geometry_preserved(&atlas, &vertices, &faces);

    // The tiny face borrows a charted twin UV at its shared quad corners;
    // it must not be dropped or left with arbitrary geometry.
    let tiny_uvs: Vec<[f32; 2]> = atlas.indices[6..9]
        .iter()
        .map(|&index| atlas.uvs[index as usize])
        .collect();
    assert_eq!(tiny_uvs[0], tiny_uvs[1]);
    assert_eq!(tiny_uvs[1], tiny_uvs[2]);
    assert_ne!(
        [0.0, 0.0],
        tiny_uvs[0],
        "tiny face must borrow a charted twin UV from the quad"
    );

    let again = uv_unwrap_robust(&vertices, &faces, 512).expect("second unwrap");
    assert_eq!(atlas, again, "mixed-cluster path is deterministic");
}

/// Multi-mesh AND mixed degeneracy together: two chartable clusters plus
/// one degenerate singleton. Exercises the multi-`AddMesh` path, the
/// cross-cluster twin lookup, and the degenerate-cluster exclusion at the
/// same time.
#[test]
fn uv_unwrap_multi_mesh_with_mixed_degeneracy() {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [10.0, 0.0, 5.0],
        [11.0, 0.0, 5.0],
        [11.0, 1.0, 5.0],
        [10.0, 1.0, 5.0],
        // Degenerate triangle sharing the SECOND quad's positions: its
        // collapsed UV must come from that cluster's chart (global twin),
        // not (0, 0).
        [10.0, 0.0, 5.0],
        [10.5, 0.0, 5.0],
        [11.0, 0.0, 5.0],
    ];
    let faces = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10];
    let atlas = uv_unwrap_robust(&vertices, &faces, 512).expect("multi + mixed unwrap");

    assert_eq!(
        3, atlas.cluster_count,
        "two chartable clusters + one degenerate"
    );
    assert!(atlas.chart_count >= 2);
    assert_eq!(1, atlas.uncharted_face_count);
    assert_eq!(faces.len(), atlas.indices.len());
    assert_face_geometry_preserved(&atlas, &vertices, &faces);

    // The degenerate face shares welded positions with the second quad,
    // so it collapses onto a charted UV of that cluster (global twin
    // lookup), not the texture corner.
    let degenerate_uvs: Vec<[f32; 2]> = atlas.indices[12..15]
        .iter()
        .map(|&index| atlas.uvs[index as usize])
        .collect();
    assert_eq!(degenerate_uvs[0], degenerate_uvs[1]);
    assert_eq!(degenerate_uvs[1], degenerate_uvs[2]);
    let charted_corner_uvs: Vec<[f32; 2]> = (0..atlas.uvs.len())
        .filter(|&index| !(12..15).contains(&index))
        .filter(|&index| matches!(atlas.vmapping[index], 4 | 5))
        .map(|index| atlas.uvs[index])
        .collect();
    assert!(
        charted_corner_uvs.contains(&degenerate_uvs[0]),
        "collapsed UV {:?} must be a charted twin from the other cluster, got {:?}",
        degenerate_uvs[0],
        charted_corner_uvs
    );

    let again = uv_unwrap_robust(&vertices, &faces, 512).expect("second unwrap");
    assert_eq!(atlas, again);
}

/// The degenerate singleton cluster may sort BEFORE the chartable cluster
/// (clusters are ordered by minimum input face id). The xatlas mesh order
/// only covers chartable clusters, so the `meshes[i] <- cluster_meshes[i]`
/// zip must not accidentally index the partition: if it did, this fixture
/// would pair the mesh with the degenerate cluster and fail the slot-count
/// check.
#[test]
fn uv_unwrap_degenerate_cluster_first_keeps_mesh_alignment() {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [5.0, 0.0, 5.0],
        [6.0, 0.0, 5.0],
        [7.0, 0.0, 5.0],
    ];
    // Input face 0 is the degenerate collinear triangle; the valid quad
    // follows it.
    let faces = vec![4, 5, 6, 0, 1, 2, 0, 2, 3];
    let atlas = uv_unwrap_robust(&vertices, &faces, 128).expect("degenerate-first unwrap");

    assert_eq!(2, atlas.cluster_count, "degenerate cluster sorts first");
    assert!(atlas.chart_count >= 1, "the quad still charts");
    assert_eq!(1, atlas.uncharted_face_count);
    assert_eq!(9, atlas.indices.len());
    assert_face_geometry_preserved(&atlas, &vertices, &faces);

    let degenerate_uvs: Vec<[f32; 2]> = atlas.indices[0..3]
        .iter()
        .map(|&index| atlas.uvs[index as usize])
        .collect();
    assert_eq!(degenerate_uvs[0], degenerate_uvs[1]);
    assert_eq!(degenerate_uvs[1], degenerate_uvs[2]);
}

/// Face provenance is a permutation of the input faces: every face kept
/// exactly once, in input order (identity permutation) on every path.
#[test]
fn test_face_ids_permutation() {
    let (vertices, faces) = cube();
    let face_count = faces.len() / 3;
    let atlas = uv_unwrap_robust(&vertices, &faces, 2048).expect("cube unwrap");
    assert_eq!(face_count, atlas.face_ids.len());
    let mut sorted = atlas.face_ids.clone();
    sorted.sort_unstable();
    assert_eq!((0..face_count as u32).collect::<Vec<_>>(), sorted);
    assert_eq!(Some(&0), atlas.face_ids.first());
    assert_eq!(Some(&(face_count as u32 - 1)), atlas.face_ids.last());
    assert_eq!(face_count * 3, atlas.indices.len());
    assert_eq!(0, atlas.uncharted_face_count, "cube has no degenerate face");
}

/// No dead band: the stock pack + texel->[0,1] normalization makes the
/// charts span both axes (the old multi-atlas vertical merge left unused
/// v strips).
#[test]
fn test_no_dead_v_band() {
    let (vertices, faces) = cube();
    let atlas = uv_unwrap_robust(&vertices, &faces, 2048).expect("cube unwrap");
    let (mut max_u, mut max_v) = (0.0_f32, 0.0_f32);
    for uv in &atlas.uvs {
        max_u = max_u.max(uv[0]);
        max_v = max_v.max(uv[1]);
    }
    assert!(max_u > 0.9, "U must reach the atlas edge, max_u={max_u}");
    assert!(max_v > 0.9, "V must reach the atlas edge, max_v={max_v}");
}

/// A fully degenerate (zero-area) input is still a valid atlas product:
/// the face is kept, point-collapsed to (0, 0) instead of being dropped.
#[test]
fn test_degenerate_face_kept_point_collapsed() {
    // Collinear triangle: zero 3D area, xatlas cannot chart it.
    let vertices = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let faces = vec![0, 1, 2];
    let atlas = uv_unwrap_robust(&vertices, &faces, 512).expect("degenerate unwrap");
    assert_eq!(0, atlas.chart_count);
    assert_eq!(1, atlas.atlas_count);
    assert_eq!(512, atlas.atlas_size, "no pack: texture_size is reported");
    assert_eq!(1, atlas.uncharted_face_count);
    assert_eq!(vec![0], atlas.face_ids);
    assert_eq!(3, atlas.indices.len(), "the face is kept, not dropped");
    for uv in &atlas.uvs {
        assert_eq!([0.0, 0.0], *uv, "collapsed onto the texture corner");
    }
    for (position, &original) in atlas.vertices.iter().zip(&atlas.vmapping) {
        assert_eq!(&vertices[original as usize], position);
    }
}

/// An uncharted face that shares welded positions with a charted face is
/// point-collapsed onto that face's UV (twin), not the texture corner.
#[test]
fn test_degenerate_face_collapses_onto_twin_uv() {
    // Unit square (two charted triangles) plus a zero-area triangle made
    // of two of the square's own vertices.
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let faces = vec![0, 1, 2, 0, 2, 3, 0, 1, 0];
    let atlas = uv_unwrap_robust(&vertices, &faces, 256).expect("square unwrap");
    assert_eq!(3, atlas.face_ids.len());
    assert_eq!(9, atlas.indices.len());
    assert_eq!(1, atlas.uncharted_face_count);
    // The degenerate face is output triangle 2; its three vertices must
    // share ONE UV, and that UV must be an already-charted corner UV.
    let collapsed = &atlas.indices[6..9];
    let uvs: Vec<[f32; 2]> = collapsed.iter().map(|&i| atlas.uvs[i as usize]).collect();
    assert_eq!(uvs[0], uvs[1]);
    assert_eq!(uvs[1], uvs[2]);
    let mut charted_corner_uvs = Vec::new();
    for (&original, &uv) in atlas.vmapping.iter().zip(&atlas.uvs) {
        if original == 0 || original == 1 {
            charted_corner_uvs.push(uv);
        }
    }
    assert!(
        charted_corner_uvs.contains(&uvs[0]),
        "collapsed UV {:?} must be a charted twin, got {charted_corner_uvs:?}",
        uvs[0]
    );
}

/// Change A determinism: two identical unwraps produce identical atlases,
/// including the new provenance/stat fields.
#[test]
fn test_determinism() {
    let (vertices, faces) = cube();
    let first = uv_unwrap_robust(&vertices, &faces, 512).expect("first unwrap");
    let second = uv_unwrap_robust(&vertices, &faces, 512).expect("second unwrap");
    assert_eq!(first, second);
    assert_eq!(first.face_ids, second.face_ids);
    assert_eq!(first.uncharted_face_count, second.uncharted_face_count);
    assert_eq!(first.clusters_fell_back, second.clusters_fell_back);
}

/// The charting weld must keep the documented `merge_close_vertices`
/// vertex clustering while keeping every face in the buffer.
#[test]
fn weld_matches_merge_close_vertices_vertex_partition() {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        // Exact duplicates of 1 and 2 (repair_non_manifold_edges shape).
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        // Near-duplicate of vertex 1, inside the relative weld epsilon.
        [1.0 + 5.0e-7, 0.0, 0.0],
    ];
    // The last face collapses onto two welded indices: it is dropped by
    // `merge_close_vertices` but must stay in the welding output here.
    let faces = vec![0, 1, 2, 3, 4, 5, 6, 5, 2, 0, 1, 3];
    let (welded, welded_faces, weld_origin) = weld_uv_input(&vertices, &faces);
    assert_eq!(faces.len(), welded_faces.len(), "every face stays");

    let flat: Vec<f32> = vertices.iter().flatten().copied().collect();
    let merged = wgmesh_cpu::mesh_ops::merge_close_vertices(&flat, &faces, weld_epsilon(&vertices));
    let merged_positions: Vec<[f32; 3]> = merged
        .vertices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|chunk| [chunk[0], chunk[1], chunk[2]])
        .collect();
    assert_eq!(merged_positions, welded, "same representatives");
    assert_eq!(
        merged.vertex_remap, weld_origin,
        "same representative origins"
    );
    // Filtering the degenerate welded faces must reproduce the merge
    // utility's face output exactly.
    let kept: Vec<u32> = welded_faces
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|face| face[0] != face[1] && face[1] != face[2] && face[0] != face[2])
        .flatten()
        .copied()
        .collect();
    assert_eq!(merged.faces, kept, "same face partition");
}

/// Huge finite coordinates must keep a scale-proportional weld epsilon and
/// bounded spatial-hash cells (previously the f32 diagonal overflowed to
/// infinity, epsilon collapsed to 1e-9, and every cell key saturated i64).
#[test]
fn weld_handles_huge_finite_coordinates_with_bounded_cells() {
    let far = 1.0e30_f32;
    let near_far = far + 1.0e24_f32;
    assert!(near_far.is_finite() && near_far > far);
    let vertices = vec![[0.0, 0.0, 0.0], [far, 0.0, 0.0], [near_far, 0.0, 0.0]];
    let epsilon = weld_epsilon(&vertices);
    assert!(epsilon.is_finite());
    assert!(
        epsilon > 1.0e18,
        "huge-scale epsilon must stay proportional to the diagonal, got {epsilon}"
    );
    let grid = WeldGrid::new(&vertices, epsilon);
    for &point in &vertices {
        let cell = grid.cell(point);
        for coordinate in cell {
            assert!(coordinate.abs() <= 4.0e18 as i64, "cell bounded: {cell:?}");
        }
    }
    let (welded, welded_faces, origins) = weld_uv_input(&vertices, &[0, 1, 2]);
    assert_eq!(2, welded.len(), "near duplicate at huge scale welds");
    assert_eq!(vec![0, 1], origins);
    assert_eq!(vec![0, 1, 1], welded_faces);
}

#[test]
fn weld_handles_extreme_f32_coordinates_f64_fallback() {
    let maximum = f32::MAX;
    let previous = f32::from_bits(maximum.to_bits() - 1);
    assert!(previous < maximum);
    let vertices = vec![[0.0, 0.0, 0.0], [maximum, 0.0, 0.0], [previous, 0.0, 0.0]];
    let epsilon = weld_epsilon(&vertices);
    assert!(epsilon.is_finite());
    let grid = WeldGrid::new(&vertices, epsilon);
    assert!(!grid.legacy_f32, "squared epsilon overflows f32");
    for &point in &vertices {
        let cell = grid.cell(point);
        for coordinate in cell {
            assert!(coordinate.abs() <= 4.0e18 as i64, "cell bounded: {cell:?}");
        }
    }
    let (welded, _, origins) = weld_uv_input(&vertices, &[0, 1, 2]);
    assert_eq!(2, welded.len(), "near duplicates near f32::MAX weld");
    assert_eq!(vec![0, 1], origins);
}

#[test]
fn robust_uv_normalization_clamps_and_stacks_multi_atlas() {
    let clamped = normalize_robust_uv([-2.0, 12.0], 0, 10.0, 10.0, 1.0, false);
    assert_eq!([0.0, 1.0], clamped);
    let framed = normalize_robust_uv([5.0, 5.0], 0, 10.0, 10.0, 1.0, false);
    assert_eq!([0.5, 0.5], framed);
    // V is clamped to [0, 1] before the per-atlas frame is stacked.
    let stacked = normalize_robust_uv([5.0, 15.0], 2, 10.0, 10.0, 4.0, true);
    assert_eq!([0.5, (1.0 + 2.0) / 4.0], stacked);
    let over = normalize_robust_uv([5.0, 100.0], 3, 10.0, 10.0, 4.0, true);
    assert_eq!([0.5, 1.0], over);
}

#[test]
fn vertex_normals_validate_malformed_input() {
    let vertices = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

    for result in [
        area_weighted_vertex_normals(&vertices, &[0, 1]),
        welded_vertex_normals(&vertices, &[0, 1]),
    ] {
        let error = result.expect_err("index count not divisible by 3");
        assert!(error.to_string().contains("divisible by 3"), "{error}");
    }

    for result in [
        area_weighted_vertex_normals(&vertices, &[0, 1, 3]),
        welded_vertex_normals(&vertices, &[0, 1, 3]),
    ] {
        let error = result.expect_err("out-of-range index");
        assert!(error.to_string().contains("outside"), "{error}");
    }

    let non_finite = vec![[0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for result in [
        area_weighted_vertex_normals(&non_finite, &[0, 1, 2]),
        welded_vertex_normals(&non_finite, &[0, 1, 2]),
    ] {
        let error = result.expect_err("non-finite vertex");
        assert!(error.to_string().contains("non-finite"), "{error}");
    }

    // Empty inputs are valid and produce one zero normal per vertex.
    assert_eq!(
        Vec::<[f32; 3]>::new(),
        area_weighted_vertex_normals(&[], &[]).expect("empty mesh")
    );
    assert_eq!(
        vec![[0.0; 3]; 3],
        area_weighted_vertex_normals(&vertices, &[]).expect("empty indices")
    );
    assert_eq!(
        vec![[0.0; 3]; 3],
        welded_vertex_normals(&vertices, &[]).expect("empty welded indices")
    );
}
