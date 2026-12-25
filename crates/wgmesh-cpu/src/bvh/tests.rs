use super::*;

/// Deterministic LCG for fuzz points (no external RNG dependency).
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn next_f32(&mut self) -> f32 {
        self.next_u32() as f32 / (u32::MAX as f32 + 1.0)
    }

    fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next_f32()
    }

    fn point(&mut self, low: f32, high: f32) -> [f32; 3] {
        [
            self.range(low, high),
            self.range(low, high),
            self.range(low, high),
        ]
    }
}

/// Unit cube `[0, 1]^3` with the `geometry::mesh_ops` layout.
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
    ]
    .iter()
    .flatten()
    .copied()
    .collect();
    (vertices, faces)
}

/// UV sphere of `radius`; pole rings contain degenerate triangles by
/// construction (good extra coverage for the edge fallback).
fn sphere(rings: usize, segments: usize, radius: f32) -> (Vec<f32>, Vec<u32>) {
    let mut vertices = Vec::with_capacity((rings + 1) * segments * 3);
    for ring in 0..=rings {
        let theta = std::f32::consts::PI * ring as f32 / rings as f32;
        let (sin_theta, cos_theta) = theta.sin_cos();
        for segment in 0..segments {
            let phi = 2.0 * std::f32::consts::PI * segment as f32 / segments as f32;
            let (sin_phi, cos_phi) = phi.sin_cos();
            vertices.push(radius * sin_theta * cos_phi);
            vertices.push(radius * cos_theta);
            vertices.push(radius * sin_theta * sin_phi);
        }
    }
    let mut faces = Vec::with_capacity(rings * segments * 6);
    for ring in 0..rings {
        for segment in 0..segments {
            let next = (segment + 1) % segments;
            let a = (ring * segments + segment) as u32;
            let b = (ring * segments + next) as u32;
            let c = ((ring + 1) * segments + segment) as u32;
            let d = ((ring + 1) * segments + next) as u32;
            faces.extend_from_slice(&[a, c, b]);
            faces.extend_from_slice(&[b, c, d]);
        }
    }
    (vertices, faces)
}

fn torus(
    major_radius: f32,
    minor_radius: f32,
    major_segments: usize,
    minor_segments: usize,
) -> (Vec<f32>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(major_segments * minor_segments * 3);
    for major in 0..major_segments {
        let u = 2.0 * std::f32::consts::PI * major as f32 / major_segments as f32;
        let (sin_u, cos_u) = u.sin_cos();
        for minor in 0..minor_segments {
            let v = 2.0 * std::f32::consts::PI * minor as f32 / minor_segments as f32;
            let (sin_v, cos_v) = v.sin_cos();
            let ring = major_radius + minor_radius * cos_v;
            vertices.push(ring * cos_u);
            vertices.push(minor_radius * sin_v);
            vertices.push(ring * sin_u);
        }
    }
    let mut faces = Vec::with_capacity(major_segments * minor_segments * 6);
    for major in 0..major_segments {
        let next_major = (major + 1) % major_segments;
        for minor in 0..minor_segments {
            let next_minor = (minor + 1) % minor_segments;
            let a = (major * minor_segments + minor) as u32;
            let b = (next_major * minor_segments + minor) as u32;
            let c = (major * minor_segments + next_minor) as u32;
            let d = (next_major * minor_segments + next_minor) as u32;
            faces.extend_from_slice(&[a, b, c]);
            faces.extend_from_slice(&[b, d, c]);
        }
    }
    (vertices, faces)
}

/// Exhaustive reference query reusing the same per-triangle routine (so
/// only the tree traversal is under test).
fn brute_force(vertices: &[f32], faces: &[u32], point: [f32; 3]) -> ClosestPoint {
    let mut best_distance_sq = f32::INFINITY;
    let mut best_tri_id = u32::MAX;
    let mut best_position = [0.0; 3];
    let mut best_uvw = [0.0; 3];
    for (tri_id, triangle) in faces.as_chunks::<3>().0.iter().enumerate() {
        let a = vertex(vertices, triangle[0] as usize);
        let b = vertex(vertices, triangle[1] as usize);
        let c = vertex(vertices, triangle[2] as usize);
        let (position, uvw) = closest_point_on_triangle(point, a, b, c);
        let candidate_distance_sq = dist_sq(point, position);
        let tri_id = tri_id as u32;
        if candidate_distance_sq < best_distance_sq
            || (candidate_distance_sq == best_distance_sq && tri_id < best_tri_id)
        {
            best_distance_sq = candidate_distance_sq;
            best_tri_id = tri_id;
            best_position = position;
            best_uvw = uvw;
        }
    }
    ClosestPoint {
        tri_id: best_tri_id,
        uvw: best_uvw,
        position: best_position,
        unsigned_distance: best_distance_sq.sqrt(),
    }
}

fn assert_matches_brute_force(
    bvh: &MeshBvh<'_>,
    vertices: &[f32],
    faces: &[u32],
    point: [f32; 3],
    context: &str,
) {
    let hit = bvh.closest_point(point);
    let reference = brute_force(vertices, faces, point);
    assert_eq!(
        hit.tri_id, reference.tri_id,
        "{context}: triangle id for point {point:?}"
    );
    let tolerance = 1e-5 * (1.0 + point.iter().fold(0.0f32, |acc, v| acc.max(v.abs())));
    assert!(
        (hit.unsigned_distance - reference.unsigned_distance).abs() <= tolerance,
        "{context}: distance {} vs brute force {} for point {point:?}",
        hit.unsigned_distance,
        reference.unsigned_distance
    );
    for axis in 0..3 {
        assert!(
            (hit.position[axis] - reference.position[axis]).abs() <= tolerance,
            "{context}: position axis {axis} {} vs brute force {}",
            hit.position[axis],
            reference.position[axis]
        );
        assert!(
            (hit.uvw[axis] - reference.uvw[axis]).abs() <= tolerance,
            "{context}: uvw axis {axis} {} vs brute force {}",
            hit.uvw[axis],
            reference.uvw[axis]
        );
    }

    // uvw must be barycentric for the hit triangle and reconstruct the
    // reported position (reference reconstruction).
    assert!(
        (hit.uvw.iter().sum::<f32>() - 1.0).abs() <= 1e-4,
        "{context}: uvw does not sum to 1: {:?}",
        hit.uvw
    );
    let base = hit.tri_id as usize * 3;
    for axis in 0..3 {
        let reconstructed = hit.uvw[0] * vertices[faces[base] as usize * 3 + axis]
            + hit.uvw[1] * vertices[faces[base + 1] as usize * 3 + axis]
            + hit.uvw[2] * vertices[faces[base + 2] as usize * 3 + axis];
        assert!(
            (reconstructed - hit.position[axis]).abs() <= 1e-4,
            "{context}: uvw reconstruction axis {axis} {reconstructed} vs {}",
            hit.position[axis]
        );
    }
}

#[test]
fn cube_closest_points_match_expected_geometry() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube bvh");

    let center = bvh.closest_point([0.5, 0.5, 0.5]);
    assert!((center.unsigned_distance - 0.5).abs() <= 1e-6);

    let on_face = bvh.closest_point([0.5, 0.5, 0.0]);
    assert!(on_face.unsigned_distance <= 1e-6);

    let above_face = bvh.closest_point([0.5, 0.5, 2.0]);
    assert!((above_face.unsigned_distance - 1.0).abs() <= 1e-6);
    assert!((above_face.position[2] - 1.0).abs() <= 1e-6);

    let corner_outside = bvh.closest_point([2.0, 2.0, 2.0]);
    assert!((corner_outside.unsigned_distance - 3.0f32.sqrt()).abs() <= 1e-6);
    for &coordinate in &corner_outside.position {
        assert!((coordinate - 1.0).abs() <= 1e-6);
    }
}

#[test]
fn cube_queries_match_brute_force() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube bvh");
    let mut rng = Lcg::new(0x5eed);
    for _ in 0..500 {
        let point = rng.point(-1.5, 2.5);
        assert_matches_brute_force(&bvh, &vertices, &faces, point, "cube");
    }
}

#[test]
fn sphere_queries_match_brute_force() {
    let (vertices, faces) = sphere(16, 24, 1.0);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build sphere bvh");
    let mut rng = Lcg::new(0x5c4e3e);
    for _ in 0..400 {
        let point = rng.point(-1.6, 1.6);
        assert_matches_brute_force(&bvh, &vertices, &faces, point, "sphere");
    }
}

#[test]
fn torus_queries_match_brute_force() {
    let (vertices, faces) = torus(1.0, 0.35, 20, 14);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build torus bvh");
    let mut rng = Lcg::new(0x70e05);
    for _ in 0..400 {
        let point = rng.point(-1.8, 1.8);
        assert_matches_brute_force(&bvh, &vertices, &faces, point, "torus");
    }
}

#[test]
fn uvw_is_barycentric_for_the_hit_triangle() {
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0u32, 1, 2];
    let bvh = MeshBvh::build(&vertices, &faces).expect("build single triangle");

    let hit = bvh.closest_point([0.25, 0.25, 2.0]);
    assert_eq!(hit.tri_id, 0);
    assert!((hit.position[0] - 0.25).abs() <= 1e-6);
    assert!((hit.position[1] - 0.25).abs() <= 1e-6);
    assert!(hit.position[2].abs() <= 1e-6);
    assert!((hit.uvw[0] - 0.5).abs() <= 1e-6);
    assert!((hit.uvw[1] - 0.25).abs() <= 1e-6);
    assert!((hit.uvw[2] - 0.25).abs() <= 1e-6);
    assert!((hit.unsigned_distance - 2.0).abs() <= 1e-6);

    // Vertex region: the query projects past vertex `b`.
    let vertex_hit = bvh.closest_point([3.0, -1.0, 0.0]);
    assert_eq!(vertex_hit.uvw, [0.0, 1.0, 0.0]);
    assert!((vertex_hit.unsigned_distance - 5.0f32.sqrt()).abs() <= 1e-6);
}

#[test]
fn batched_queries_match_scalar_queries() {
    let (vertices, faces) = torus(1.0, 0.35, 20, 14);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build torus bvh");
    let mut rng = Lcg::new(0xba7c4);
    let points: Vec<[f32; 3]> = (0..128).map(|_| rng.point(-1.8, 1.8)).collect();
    let batched = bvh.closest_points(&points);
    assert_eq!(batched.len(), points.len());
    for (point, batched_hit) in points.iter().zip(batched.iter()) {
        let scalar_hit = bvh.closest_point(*point);
        assert_eq!(*batched_hit, scalar_hit, "batched query for {point:?}");
    }
}

#[test]
fn build_and_queries_are_deterministic() {
    let (vertices, faces) = sphere(16, 24, 1.0);
    let first = MeshBvh::build(&vertices, &faces).expect("build first bvh");
    let second = MeshBvh::build(&vertices, &faces).expect("build second bvh");
    let mut rng = Lcg::new(0xd37e4);
    for _ in 0..100 {
        let point = rng.point(-1.6, 1.6);
        let a = first.closest_point(point);
        let b = first.closest_point(point);
        let c = second.closest_point(point);
        assert_eq!(a, b, "repeated query for {point:?}");
        assert_eq!(a, c, "rebuild query for {point:?}");
    }
}

#[test]
fn build_rejects_malformed_meshes() {
    assert!(MeshBvh::build(&[], &[]).is_err());
    assert!(MeshBvh::build(&[0.0, 0.0], &[]).is_err());

    let triangle = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    // Two indices are not a triangle.
    assert!(MeshBvh::build(&triangle, &[0, 1]).is_err());
    // Index outside the vertex buffer.
    assert!(MeshBvh::build(&triangle, &[0, 1, 3]).is_err());
    // Non-finite vertex coordinate.
    let non_finite = [0.0f32, 0.0, 0.0, 1.0, f32::NAN, 0.0, 0.0, 1.0, 0.0];
    assert!(MeshBvh::build(&non_finite, &[0, 1, 2]).is_err());
    // The well-formed case builds.
    assert!(MeshBvh::build(&triangle, &[0, 1, 2]).is_ok());
}

#[test]
fn degenerate_triangles_have_defined_closest_points() {
    // Colinear (zero-area) triangle along the x axis.
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    let faces = [0u32, 1, 2];
    let bvh = MeshBvh::build(&vertices, &faces).expect("build degenerate bvh");

    let hit = bvh.closest_point([0.5, 1.0, 0.0]);
    assert!((hit.position[0] - 0.5).abs() <= 1e-6);
    assert!(hit.position[1].abs() <= 1e-6);
    assert!((hit.unsigned_distance - 1.0).abs() <= 1e-6);
    assert!((hit.uvw.iter().sum::<f32>() - 1.0).abs() <= 1e-6);
}

/// The finite-input contract is enforced in every build profile: a
/// non-finite query panics instead of returning the internal sentinel
/// triangle id.
#[test]
#[should_panic(expected = "requires a finite query point")]
fn non_finite_queries_are_rejected() {
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let bvh = MeshBvh::build(&vertices, &[0, 1, 2]).expect("build bvh");
    let _ = bvh.closest_point([f32::NAN, 0.0, 0.0]);
}

#[test]
fn parallel_queries_match_single_thread_pool() {
    let (vertices, faces) = torus(1.0, 0.35, 20, 14);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build torus bvh");
    let mut rng = Lcg::new(0x9a7a_11e1);
    let points: Vec<[f32; 3]> = (0..300).map(|_| rng.point(-1.8, 1.8)).collect();
    let origins: Vec<[f32; 3]> = (0..300).map(|_| rng.point(-2.0, 2.0)).collect();
    let directions: Vec<[f32; 3]> = (0..300)
        .map(|_| {
            loop {
                let direction = rng.point(-1.0, 1.0);
                if direction.iter().any(|&value| value != 0.0) {
                    break direction;
                }
            }
        })
        .collect();
    let cutoff = 0.35f32;

    let run = |pool: &rayon::ThreadPool| {
        pool.install(|| {
            (
                bvh.closest_points(&points),
                bvh.closest_points_within(&points, cutoff),
                bvh.ray_trace(&origins, &directions).expect("valid rays"),
                bvh.unsigned_distance(&points).expect("finite distances"),
                bvh.signed_distance(&points, SignedDistanceMode::Watertight)
                    .expect("finite distances"),
                bvh.signed_distance(&points, SignedDistanceMode::RayStab)
                    .expect("finite distances"),
            )
        })
    };
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("one-thread pool");
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("four-thread pool");
    let single = run(&one);
    let parallel = run(&four);
    assert_eq!(single.0, parallel.0);
    assert_eq!(single.1, parallel.1);
    assert_eq!(single.2, parallel.2);
    assert_eq!(single.3, parallel.3);
    assert_eq!(single.4, parallel.4);
    assert_eq!(single.5, parallel.5);
}
