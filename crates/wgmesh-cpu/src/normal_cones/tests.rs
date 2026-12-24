use super::*;

fn default_partition(vertices: &[[f32; 3]], faces: &[u32]) -> NormalConePartition {
    normal_cone_clusters(vertices, faces, &NormalConeOptions::default())
        .expect("valid mesh must partition")
}

/// Two triangles per quad, each quad on its own four vertices.
fn quad_faces(base: u32) -> [u32; 6] {
    [base, base + 1, base + 2, base, base + 2, base + 3]
}

fn assert_partition_consistent(partition: &NormalConePartition, face_count: usize) {
    assert_eq!(partition.face_cluster.len(), face_count);
    assert_eq!(
        partition.clusters.iter().map(Vec::len).sum::<usize>(),
        face_count
    );
    for (cluster_index, cluster) in partition.clusters.iter().enumerate() {
        assert!(!cluster.is_empty(), "clusters must not be empty");
        assert!(
            cluster.windows(2).all(|pair| pair[0] < pair[1]),
            "cluster faces must be strictly ascending"
        );
        assert_eq!(cluster[0], *cluster.iter().min().unwrap());
        for &face in cluster {
            assert_eq!(partition.face_cluster[face as usize], cluster_index as u32);
        }
    }
    assert!(
        partition
            .clusters
            .windows(2)
            .all(|pair| pair[0][0] < pair[1][0]),
        "clusters must be ordered by minimum face id"
    );
    // Every face covered exactly once.
    let mut seen = vec![false; face_count];
    for cluster in &partition.clusters {
        for &face in cluster {
            assert!(!seen[face as usize], "face {face} appears twice");
            seen[face as usize] = true;
        }
    }
    assert!(seen.iter().all(|&hit| hit), "some face is unclustered");
}

/// Test 1: a cube whose six quads carry their own (welded-within-face)
/// vertices. The quads share no indices, so each face is an isolated
/// component of two triangles and collapses to exactly one cluster.
#[test]
fn welded_cube_six_faces_yields_six_clusters() {
    let mut vertices: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<u32> = Vec::new();
    let quads: [[[f32; 3]; 4]; 6] = [
        // +z
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        // -z
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        // +y
        [
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
        ],
        // -y
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        // +x
        [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
        ],
        // -x
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
    ];
    for quad in quads {
        let base = vertices.len() as u32;
        vertices.extend_from_slice(&quad);
        faces.extend_from_slice(&quad_faces(base));
    }
    assert_eq!(vertices.len(), 24);
    assert_eq!(faces.len() / 3, 12);

    let partition = default_partition(&vertices, &faces);
    assert_eq!(partition.clusters.len(), 6);
    assert_eq!(partition.rounds, 2);
    assert!(partition.degenerate_faces.is_empty());
    for (cluster_index, cluster) in partition.clusters.iter().enumerate() {
        assert_eq!(
            cluster,
            &vec![2 * cluster_index as u32, 2 * cluster_index as u32 + 1]
        );
    }
    assert_partition_consistent(&partition, 12);
}

/// Test 2: two 8-unit triangles sharing one edge folded by 90 degrees.
/// The merged cone half angle is pi/4 and the area term adds 1.6, so the
/// pair cost (about 2.39) exceeds the pi/2 threshold and the fold is kept.
#[test]
fn folded_pair_keeps_two_clusters() {
    let vertices = [
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [0.0, 4.0, 0.0],
        [0.0, 0.0, -4.0],
    ];
    let faces = [0, 1, 2, 0, 1, 3];
    let partition = default_partition(&vertices, &faces);
    assert_eq!(partition.clusters, vec![vec![0], vec![1]]);
    assert_eq!(partition.rounds, 1);
    assert!(
        partition.clusters.iter().all(|cluster| cluster.len() == 1),
        "90-degree fold must not merge"
    );
    assert_partition_consistent(&partition, 2);
}

/// Test 3: two quads with disjoint vertex sets share no manifold edge, so
/// the only merge is the diagonal inside each quad.
#[test]
fn disjoint_quads_never_merge() {
    let vertices = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [4.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
        [5.0, 1.0, 0.0],
        [4.0, 1.0, 0.0],
    ];
    let faces = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let partition = default_partition(&vertices, &faces);
    assert_eq!(partition.clusters, vec![vec![0, 1], vec![2, 3]]);
    assert_eq!(partition.rounds, 2);
    assert_partition_consistent(&partition, 4);
}

/// Welded 4x4 planar grid: shared vertices, so quads merge along shared
/// edges but the area term stops the merge well short of one cluster.
fn welded_grid(n: u32) -> (Vec<[f32; 3]>, Vec<u32>) {
    let side = n + 1;
    let mut vertices = Vec::with_capacity((side * side) as usize);
    for y in 0..side {
        for x in 0..side {
            vertices.push([x as f32, y as f32, 0.0]);
        }
    }
    let mut faces = Vec::with_capacity((n * n * 6) as usize);
    for y in 0..n {
        for x in 0..n {
            let v00 = y * side + x;
            let v10 = v00 + 1;
            let v01 = v00 + side;
            let v11 = v01 + 1;
            faces.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
        }
    }
    (vertices, faces)
}

/// Test 4: welded grid merges into a handful of charts.
#[test]
fn welded_grid_merges_within_four_clusters() {
    let (vertices, faces) = welded_grid(4);
    assert_eq!(faces.len() / 3, 32);
    let partition = default_partition(&vertices, &faces);
    assert!(
        partition.clusters.len() <= 4,
        "expected at most 4 clusters, got {}",
        partition.clusters.len()
    );
    assert!(
        partition.clusters.len() > 1,
        "area weight must keep the whole grid from collapsing into one chart"
    );
    assert!(partition.degenerate_faces.is_empty());
    assert_partition_consistent(&partition, 32);
}

/// Test 5: identical input yields an identical partition, including the
/// round count.
#[test]
fn partition_is_deterministic() {
    let (vertices, faces) = welded_grid(4);
    let first = default_partition(&vertices, &faces);
    let second = default_partition(&vertices, &faces);
    assert_eq!(first, second);
}

/// Test 6: three triangles on one edge form a non-manifold edge, which is
/// dropped instead of producing adjacency, so nothing merges.
#[test]
fn non_manifold_edge_is_ignored() {
    let vertices = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let faces = [0, 1, 2, 0, 1, 3, 0, 1, 4];
    let partition = default_partition(&vertices, &faces);
    assert_eq!(partition.clusters, vec![vec![0], vec![1], vec![2]]);
    assert_eq!(partition.rounds, 1);
    assert!(partition.degenerate_faces.is_empty());
    assert_partition_consistent(&partition, 3);
}

/// Test 7: a collinear triangle is a zero-area face: it becomes its own
/// singleton cluster and is reported as degenerate, while the valid quad
/// next to it still merges.
#[test]
fn zero_area_face_is_singleton() {
    let vertices = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
    ];
    let faces = [0, 1, 2, 0, 2, 3, 4, 5, 6];
    let partition = default_partition(&vertices, &faces);
    assert_eq!(partition.degenerate_faces, vec![2]);
    assert_eq!(partition.clusters, vec![vec![0, 1], vec![2]]);
    assert_eq!(partition.face_cluster, vec![0, 0, 1]);
    assert_eq!(partition.rounds, 1);
    assert_partition_consistent(&partition, 3);
}

/// Test 8: `face_cluster` and `clusters` agree on a mesh that exercises
/// several merges plus a degenerate face.
#[test]
fn face_cluster_matches_clusters() {
    let (mut vertices, mut faces) = welded_grid(3);
    let base = vertices.len() as u32;
    let degenerate_face = (faces.len() / 3) as u32;
    vertices.extend_from_slice(&[[-2.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
    faces.extend_from_slice(&[base, base + 1, base + 2]);
    let partition = default_partition(&vertices, &faces);
    assert_eq!(
        partition.degenerate_faces,
        vec![degenerate_face],
        "collinear face must be reported degenerate"
    );
    assert_partition_consistent(&partition, 19);

    let mut recovered = vec![vec![0u32; 0]; partition.clusters.len()];
    for (face, &cluster_index) in partition.face_cluster.iter().enumerate() {
        recovered[cluster_index as usize].push(face as u32);
    }
    // `face_cluster` iterates faces in ascending order already.
    assert_eq!(recovered, partition.clusters);
}

#[test]
fn rejects_bad_index_count() {
    let vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let error =
        normal_cone_clusters(&vertices, &[0, 1], &NormalConeOptions::default()).unwrap_err();
    assert!(matches!(error, WgMeshError::InvalidInput(_)));
}

#[test]
fn rejects_out_of_range_index() {
    let vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let error =
        normal_cone_clusters(&vertices, &[0, 1, 3], &NormalConeOptions::default()).unwrap_err();
    assert!(matches!(error, WgMeshError::InvalidInput(_)));
}

#[test]
fn rejects_non_finite_vertex() {
    let vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, f32::NAN, 0.0]];
    let error =
        normal_cone_clusters(&vertices, &[0, 1, 2], &NormalConeOptions::default()).unwrap_err();
    assert!(matches!(error, WgMeshError::InvalidInput(_)));
}

#[test]
fn empty_mesh_is_empty_partition() {
    let partition = default_partition(&[], &[]);
    assert_eq!(partition, NormalConePartition::default());
}

#[test]
fn zero_rounds_cap_keeps_faces_separate() {
    let vertices = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let faces = [0, 1, 2, 0, 2, 3];
    let options = NormalConeOptions {
        max_rounds: 0,
        ..NormalConeOptions::default()
    };
    let partition = normal_cone_clusters(&vertices, &faces, &options).expect("valid mesh");
    assert_eq!(partition.rounds, 0);
    assert_eq!(partition.clusters, vec![vec![0], vec![1]]);
    assert_partition_consistent(&partition, 2);
}

/// The default merge-round cap must stay identical to the reference loop
/// bound.
#[test]
fn default_merge_round_cap_matches_reference() {
    assert_eq!(256, NORMAL_CONE_MAX_ROUNDS);
    assert_eq!(256, NormalConeOptions::default().max_rounds);
}

/// Open meshes only count chart-adjacency edges towards the perimeter, matching
/// the reference behavior. Two coplanar triangles on an open unit square share one
/// diagonal of length sqrt(2); with the default face-edge perimeter the cost
/// term would be 16 and block the merge, while the chart-boundary perimeter
/// cancels to zero and the coplanar pair merges.
#[test]
fn open_mesh_perimeter_uses_chart_adjacency_only() {
    let vertices = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let faces = [0, 1, 2, 0, 2, 3];
    let options = NormalConeOptions {
        cone_half_angle_rad: 0.0,
        area_weight: 0.0,
        perimeter_area_weight: 1.0,
        max_rounds: 1,
    };
    let partition = normal_cone_clusters(&vertices, &faces, &options).expect("valid mesh");
    assert_eq!(partition.clusters, vec![vec![0, 1]]);
    assert_eq!(partition.rounds, 1);
    assert_partition_consistent(&partition, 2);
}
