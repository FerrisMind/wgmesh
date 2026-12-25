//! Public API tests for CPU BVH ray, unsigned-distance, and signed-distance
//! queries.

use wgmesh_core::WgMeshError;
use wgmesh_cpu::bvh::{DistanceHit, MeshBvh, MeshBvhTopology, RayHit, SignedDistanceMode};

/// Deterministic LCG for fuzz points and rays (no external RNG dependency).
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

    fn direction(&mut self) -> [f32; 3] {
        loop {
            let direction = self.point(-1.0, 1.0);
            if direction[0] != 0.0 || direction[1] != 0.0 || direction[2] != 0.0 {
                return direction;
            }
        }
    }
}

fn vertex(vertices: &[f32], index: usize) -> [f32; 3] {
    let base = index * 3;
    [vertices[base], vertices[base + 1], vertices[base + 2]]
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(vector: [f32; 3], factor: f32) -> [f32; 3] {
    [vector[0] * factor, vector[1] * factor, vector[2] * factor]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let difference = sub(a, b);
    dot(difference, difference)
}

fn assert_close(actual: f32, expected: f32, tolerance: f32, context: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{context}: {actual} vs {expected} (tolerance {tolerance})"
    );
}

fn assert_point_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32, context: &str) {
    for axis in 0..3 {
        assert_close(
            actual[axis],
            expected[axis],
            tolerance,
            &format!("{context} axis {axis}"),
        );
    }
}

/// Unit cube `[0, 1]^3` with outward winding (same layout as the existing
/// closest-point tests).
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

/// Tetrahedron with outward winding.
fn tetra() -> (Vec<f32>, Vec<u32>) {
    let vertices: Vec<f32> = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    .iter()
    .flatten()
    .copied()
    .collect();
    let faces = vec![0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
    (vertices, faces)
}

/// Outward-wound UV sphere (degenerate pole triangles are harmless).
fn sphere_outward(rings: usize, segments: usize, radius: f32) -> (Vec<f32>, Vec<u32>) {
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
            faces.extend_from_slice(&[a, b, c]);
            faces.extend_from_slice(&[b, d, c]);
        }
    }
    (vertices, faces)
}

/// Outward-wound torus around the y axis.
fn torus_outward(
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
            faces.extend_from_slice(&[a, c, b]);
            faces.extend_from_slice(&[b, c, d]);
        }
    }
    (vertices, faces)
}

fn square_plane() -> (Vec<f32>, Vec<u32>) {
    let vertices = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
    let faces = vec![0, 1, 2, 0, 2, 3];
    (vertices, faces)
}

/// Open square ring (a plane with a square hole) in `z = 0`, outer half-size
/// 1 and inner hole half-size 0.25.
fn square_with_hole() -> (Vec<f32>, Vec<u32>) {
    let outer = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let inner = [
        [-0.25, -0.25, 0.0],
        [0.25, -0.25, 0.0],
        [0.25, 0.25, 0.0],
        [-0.25, 0.25, 0.0],
    ];
    let mut vertices = Vec::new();
    for point in outer.iter().chain(inner.iter()) {
        vertices.extend_from_slice(point);
    }
    // Four trapezoids, each split into two triangles with +z winding.
    let faces = vec![
        0, 1, 5, 0, 5, 4, // bottom strip
        1, 2, 6, 1, 6, 5, // right strip
        2, 3, 7, 2, 7, 6, // top strip
        3, 0, 4, 3, 4, 7, // left strip
    ];
    (vertices, faces)
}

/// Two triangles meeting at `(0, 0, 0)` with unequal areas and unit normals
/// `(+1, 0, 0)` (face 0) and `(-0.5, -sqrt(3)/2, 0)` (face 1). Face 1 is
/// scaled by `0.2` and shifted by `offset` along its own normal, so its
/// closest squared distance from the shared vertex is `offset^2`.
fn sharp_edge_mesh(offset: f32) -> (Vec<f32>, Vec<u32>) {
    let root3_over_2 = 3.0f32.sqrt() / 2.0;
    let normal_b = [-0.5, -root3_over_2, 0.0];
    let shift = scale(normal_b, offset);
    let mut vertices = Vec::new();
    for point in [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]] {
        vertices.extend_from_slice(&point);
    }
    for point in [
        shift,
        [0.2 * root3_over_2 + shift[0], -0.1 + shift[1], shift[2]],
        [shift[0], shift[1], 0.2 + shift[2]],
    ] {
        vertices.extend_from_slice(&point);
    }
    (vertices, vec![0, 1, 2, 3, 4, 5])
}

fn reference_safe_divide(numerator: f32, denominator: f32) -> f32 {
    const EPSILON: f32 = 1e-6;
    if denominator.abs() < EPSILON {
        if denominator <= 0.0 {
            -(numerator / EPSILON)
        } else {
            numerator / EPSILON
        }
    } else {
        numerator / denominator
    }
}

fn reference_ray_triangle(
    origin: [f32; 3],
    direction: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> f32 {
    let v1v0 = sub(b, a);
    let v2v0 = sub(c, a);
    let rov0 = sub(origin, a);
    let n = cross(v1v0, v2v0);
    let q = cross(rov0, direction);
    let d = reference_safe_divide(1.0, dot(direction, n));
    let u = d * -dot(q, v2v0);
    let v = d * dot(q, v1v0);
    let t = d * -dot(n, rov0);
    if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) && (u + v) <= 1.0 && t >= 0.0 {
        t
    } else {
        1e6
    }
}

/// Independent exhaustive ray query (same Möller formula, lower face id tie).
fn brute_force_ray(
    vertices: &[f32],
    faces: &[u32],
    origin: [f32; 3],
    direction: [f32; 3],
) -> Option<(f32, u32)> {
    let mut best_t = 1000.0f32;
    let mut best_face = u32::MAX;
    for (face_id, triangle) in faces.as_chunks::<3>().0.iter().enumerate() {
        let a = vertex(vertices, triangle[0] as usize);
        let b = vertex(vertices, triangle[1] as usize);
        let c = vertex(vertices, triangle[2] as usize);
        let t = reference_ray_triangle(origin, direction, a, b, c);
        let face_id = face_id as u32;
        if t < 1000.0 && (t < best_t || (t == best_t && face_id < best_face)) {
            best_t = t;
            best_face = face_id;
        }
    }
    if best_face == u32::MAX {
        None
    } else {
        Some((best_t, best_face))
    }
}

fn reference_edge_candidate(
    point: [f32; 3],
    start: [f32; 3],
    end: [f32; 3],
    start_uvw: [f32; 3],
    end_uvw: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let direction = sub(end, start);
    let length_sq = dot(direction, direction);
    let t = if length_sq > 0.0 {
        (dot(sub(point, start), direction) / length_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let position = add(start, scale(direction, t));
    let uvw = [
        start_uvw[0] + (end_uvw[0] - start_uvw[0]) * t,
        start_uvw[1] + (end_uvw[1] - start_uvw[1]) * t,
        start_uvw[2] + (end_uvw[2] - start_uvw[2]) * t,
    ];
    (position, uvw)
}

fn reference_triangle_uvw(point: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(point, a);

    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }

    let bp = sub(point, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denominator = d1 - d3;
        let v = if denominator != 0.0 {
            d1 / denominator
        } else {
            0.0
        };
        return [1.0 - v, v, 0.0];
    }

    let cp = sub(point, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denominator = d2 - d6;
        let w = if denominator != 0.0 {
            d2 / denominator
        } else {
            0.0
        };
        return [1.0 - w, 0.0, w];
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denominator = (d4 - d3) + (d5 - d6);
        let w = if denominator != 0.0 {
            (d4 - d3) / denominator
        } else {
            0.0
        };
        return [0.0, 1.0 - w, w];
    }

    let denominator = va + vb + vc;
    if denominator > 0.0 && denominator.is_finite() {
        let inverse = 1.0 / denominator;
        let v = vb * inverse;
        let w = vc * inverse;
        return [1.0 - v - w, v, w];
    }

    let candidates = [
        reference_edge_candidate(point, a, b, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        reference_edge_candidate(point, b, c, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        reference_edge_candidate(point, c, a, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ];
    let mut best = candidates[0];
    let mut best_distance_sq = dist_sq(point, best.0);
    for &candidate in &candidates[1..] {
        let candidate_distance_sq = dist_sq(point, candidate.0);
        if candidate_distance_sq < best_distance_sq {
            best = candidate;
            best_distance_sq = candidate_distance_sq;
        }
    }
    best.1
}

struct ReferenceClosest {
    distance: f32,
    face_id: u32,
    uvw: [f32; 3],
}

fn brute_force_closest(vertices: &[f32], faces: &[u32], point: [f32; 3]) -> ReferenceClosest {
    let mut best_distance_sq = f32::INFINITY;
    let mut best_face = u32::MAX;
    let mut best_uvw = [0.0; 3];
    for (face_id, triangle) in faces.as_chunks::<3>().0.iter().enumerate() {
        let a = vertex(vertices, triangle[0] as usize);
        let b = vertex(vertices, triangle[1] as usize);
        let c = vertex(vertices, triangle[2] as usize);
        let uvw = reference_triangle_uvw(point, a, b, c);
        let position = [
            uvw[0] * a[0] + uvw[1] * b[0] + uvw[2] * c[0],
            uvw[0] * a[1] + uvw[1] * b[1] + uvw[2] * c[1],
            uvw[0] * a[2] + uvw[1] * b[2] + uvw[2] * c[2],
        ];
        let candidate_distance_sq = dist_sq(point, position);
        let face_id = face_id as u32;
        if candidate_distance_sq < best_distance_sq
            || (candidate_distance_sq == best_distance_sq && face_id < best_face)
        {
            best_distance_sq = candidate_distance_sq;
            best_face = face_id;
            best_uvw = uvw;
        }
    }
    ReferenceClosest {
        distance: best_distance_sq.sqrt(),
        face_id: best_face,
        uvw: best_uvw,
    }
}

fn assert_uvw_consistent(
    hit: &DistanceHit,
    vertices: &[f32],
    faces: &[u32],
    point: [f32; 3],
    context: &str,
) {
    for component in hit.uvw {
        assert!(
            component.is_finite(),
            "{context}: non-finite uvw component {component}"
        );
    }
    let sum: f32 = hit.uvw.iter().sum();
    assert!(
        (sum - 1.0).abs() <= 1e-4,
        "{context}: uvw sum {sum} for {:?}",
        hit.uvw
    );
    let base = hit.face_id as usize * 3;
    let a = vertex(vertices, faces[base] as usize);
    let b = vertex(vertices, faces[base + 1] as usize);
    let c = vertex(vertices, faces[base + 2] as usize);
    let position = [
        hit.uvw[0] * a[0] + hit.uvw[1] * b[0] + hit.uvw[2] * c[0],
        hit.uvw[0] * a[1] + hit.uvw[1] * b[1] + hit.uvw[2] * c[1],
        hit.uvw[0] * a[2] + hit.uvw[1] * b[2] + hit.uvw[2] * c[2],
    ];
    let distance = dist_sq(point, position).sqrt();
    let magnitude = hit.distance.abs();
    assert!(
        (distance - magnitude).abs() <= 1e-4 * (1.0 + magnitude),
        "{context}: reconstructed distance {distance} vs magnitude {magnitude}"
    );
}

fn ray_batch(
    rng: &mut Lcg,
    center: [f32; 3],
    aimed: usize,
    random: usize,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let mut origins = Vec::with_capacity(aimed + random);
    let mut directions = Vec::with_capacity(aimed + random);
    for _ in 0..aimed {
        let origin = rng.point(-2.5, 2.5);
        let mut direction = sub(center, origin);
        if direction[0] == 0.0 && direction[1] == 0.0 && direction[2] == 0.0 {
            direction = [1.0, 0.0, 0.0];
        }
        origins.push(origin);
        directions.push(direction);
    }
    for _ in 0..random {
        origins.push(rng.point(-2.5, 2.5));
        directions.push(rng.direction());
    }
    (origins, directions)
}

// ---------------------------------------------------------------------------
// Ray queries
// ---------------------------------------------------------------------------

#[test]
fn ray_hits_cube_face() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube");
    let hits = bvh
        .ray_trace(&[[0.75, 0.25, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("trace");
    assert_eq!(hits.len(), 1);
    assert_eq!(
        hits[0],
        RayHit {
            position: [0.75, 0.25, 1.0],
            face_id: Some(2),
            depth: 1.0,
        }
    );
}

#[test]
fn ray_hits_tetra_and_torus_faces() {
    let (tetra_vertices, tetra_faces) = tetra();
    let tetra_bvh = MeshBvh::build(&tetra_vertices, &tetra_faces).expect("build tetra");
    let tetra_hit = tetra_bvh
        .ray_trace(&[[0.25, 0.25, 1.0]], &[[0.0, 0.0, -1.0]])
        .expect("trace tetra")
        .remove(0);
    assert_eq!(tetra_hit.face_id, Some(3));
    assert_close(tetra_hit.depth, 0.5, 1e-6, "tetra depth");
    assert_point_close(
        tetra_hit.position,
        [0.25, 0.25, 0.5],
        1e-6,
        "tetra position",
    );

    let (torus_vertices, torus_faces) = torus_outward(1.0, 0.35, 24, 16);
    let torus_bvh = MeshBvh::build(&torus_vertices, &torus_faces).expect("build torus");
    let torus_hit = torus_bvh
        .ray_trace(&[[2.0, 0.0, 0.0]], &[[-1.0, 0.0, 0.0]])
        .expect("trace torus")
        .remove(0);
    assert!(torus_hit.face_id.is_some());
    assert_close(torus_hit.depth, 0.65, 1e-4, "torus depth");
    assert_point_close(torus_hit.position, [1.35, 0.0, 0.0], 1e-4, "torus position");
}

#[test]
fn ray_is_two_sided_for_both_windings() {
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    for faces in [[0u32, 1, 2], [0, 2, 1]] {
        let bvh = MeshBvh::build(&vertices, &faces).expect("build triangle");
        for (origin, direction, expected_depth) in [
            ([0.25, 0.25, 1.0], [0.0, 0.0, -1.0], 1.0),
            ([0.25, 0.25, -1.0], [0.0, 0.0, 1.0], 1.0),
            ([0.25, 0.25, 1.0], [0.0, 0.0, -2.0], 0.5),
        ] {
            let hit = bvh
                .ray_trace(&[origin], &[direction])
                .expect("trace")
                .remove(0);
            assert_eq!(hit.face_id, Some(0), "winding {faces:?}");
            assert_close(hit.depth, expected_depth, 1e-6, "two-sided depth");
            assert_point_close(hit.position, [0.25, 0.25, 0.0], 1e-6, "two-sided position");
        }
    }
}

#[test]
fn ray_miss_returns_cu_bvh_sentinel() {
    let (vertices, faces) = square_plane();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build plane");
    let hit = bvh
        .ray_trace(&[[0.25, 0.25, 1.0]], &[[0.0, 0.0, 1.0]])
        .expect("trace")
        .remove(0);
    assert_eq!(hit.face_id, None);
    assert_eq!(hit.depth, 1000.0);
    assert_eq!(hit.position, [0.25, 0.25, 1001.0]);
}

#[test]
fn ray_strict_max_distance_cap() {
    let triangle_at = |z: f32| {
        (
            vec![0.0f32, 0.0, z, 1.0, 0.0, z, 0.0, 1.0, z],
            vec![0u32, 1, 2],
        )
    };

    // t == 1000 is not a hit (strict `< 1000`).
    let (vertices, faces) = triangle_at(1000.0);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build at 1000");
    let miss = bvh
        .ray_trace(&[[0.25, 0.25, 0.0]], &[[0.0, 0.0, 1.0]])
        .expect("trace")
        .remove(0);
    assert_eq!(miss.face_id, None);
    assert_eq!(miss.depth, 1000.0);
    assert_eq!(miss.position, [0.25, 0.25, 1000.0]);

    // t == 999 is a hit.
    let (vertices, faces) = triangle_at(999.0);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build at 999");
    let hit = bvh
        .ray_trace(&[[0.25, 0.25, 0.0]], &[[0.0, 0.0, 1.0]])
        .expect("trace")
        .remove(0);
    assert_eq!(hit.face_id, Some(0));
    assert_eq!(hit.depth, 999.0);
    assert_eq!(hit.position, [0.25, 0.25, 999.0]);

    // t > 1000 misses.
    let (vertices, faces) = triangle_at(1000.5);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build at 1000.5");
    let miss = bvh
        .ray_trace(&[[0.25, 0.25, 0.0]], &[[0.0, 0.0, 1.0]])
        .expect("trace")
        .remove(0);
    assert_eq!(miss.face_id, None);
    assert_eq!(miss.depth, 1000.0);
}

#[test]
fn ray_barycentric_boundaries_and_t0_hits() {
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0u32, 1, 2];
    let bvh = MeshBvh::build(&vertices, &faces).expect("build triangle");

    // Vertex and edge hits (u=0, v=0, u+v=1 boundaries) are accepted.
    for origin in [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.5, 0.5, 1.0],
    ] {
        let hit = bvh
            .ray_trace(&[origin], &[[0.0, 0.0, -1.0]])
            .expect("trace")
            .remove(0);
        assert_eq!(hit.face_id, Some(0), "boundary origin {origin:?}");
        assert_close(hit.depth, 1.0, 1e-6, "boundary depth");
        assert_point_close(
            hit.position,
            [origin[0], origin[1], 0.0],
            1e-6,
            "boundary position",
        );
    }

    // Origin on the triangle gives t == 0 (signed zero in f32).
    for direction in [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]] {
        let hit = bvh
            .ray_trace(&[[0.25, 0.25, 0.0]], &[direction])
            .expect("trace")
            .remove(0);
        assert_eq!(hit.face_id, Some(0));
        assert_eq!(hit.depth, 0.0);
        assert_point_close(hit.position, [0.25, 0.25, 0.0], 1e-6, "t0 position");
    }

    // Outside the triangle and behind the ray miss.
    let outside = bvh
        .ray_trace(&[[0.75, 0.75, 1.0]], &[[0.0, 0.0, -1.0]])
        .expect("trace")
        .remove(0);
    assert_eq!(outside.face_id, None);
    let behind = bvh
        .ray_trace(&[[0.25, 0.25, 1.0]], &[[0.0, 0.0, 1.0]])
        .expect("trace")
        .remove(0);
    assert_eq!(behind.face_id, None);
}

#[test]
fn ray_parallel_and_grazing_safe_divide_behavior() {
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0u32, 1, 2];
    let bvh = MeshBvh::build(&vertices, &faces).expect("build triangle");

    let rays = [
        // Parallel above the plane: denominator == 0 (negative branch).
        ([0.25, 0.25, 1.0], [1.0, 0.0, 0.0]),
        // Parallel below the plane.
        ([0.25, 0.25, -1.0], [-1.0, 0.0, 0.0]),
        // Tiny positive denominator branch (abs(den) < 1e-6).
        ([0.25, 0.25, 1.0], [0.0, 0.0, 1e-8]),
        // Tiny negative denominator branch.
        ([0.25, 0.25, 1.0], [0.0, 0.0, -1e-8]),
    ];
    let origins: Vec<[f32; 3]> = rays.iter().map(|ray| ray.0).collect();
    let directions: Vec<[f32; 3]> = rays.iter().map(|ray| ray.1).collect();
    let hits = bvh.ray_trace(&origins, &directions).expect("trace");
    for hit in &hits {
        assert_eq!(hit.face_id, None);
        assert_eq!(hit.depth, 1000.0);
        assert!(hit.position.iter().all(|value| value.is_finite()));
    }

    // Nearly parallel grazing hit still succeeds.
    let grazing = bvh
        .ray_trace(&[[0.25, 0.25, 1.0]], &[[0.0001, 0.0, -1.0]])
        .expect("trace")
        .remove(0);
    assert_eq!(grazing.face_id, Some(0));
    assert_close(grazing.depth, 1.0, 1e-3, "grazing depth");
    assert_point_close(
        grazing.position,
        [0.2501, 0.25, 0.0],
        1e-3,
        "grazing position",
    );
}

#[test]
fn ray_axis_parallel_components_and_slabs() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube");

    // x-directed ray into the x = 0 face.
    let hit = bvh
        .ray_trace(&[[-1.0, 0.25, 0.75]], &[[1.0, 0.0, 0.0]])
        .expect("trace")
        .remove(0);
    assert_eq!(hit.face_id, Some(8));
    assert_eq!(hit.depth, 1.0);
    assert_eq!(hit.position, [0.0, 0.25, 0.75]);

    // y-directed ray into the y = 0 face.
    let hit = bvh
        .ray_trace(&[[0.75, -1.0, 0.25]], &[[0.0, 1.0, 0.0]])
        .expect("trace")
        .remove(0);
    assert_eq!(hit.face_id, Some(4));
    assert_eq!(hit.depth, 1.0);
    assert_eq!(hit.position, [0.75, 0.0, 0.25]);

    // z-directed ray into the z = 1 face.
    let hit = bvh
        .ray_trace(&[[0.75, 0.25, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("trace")
        .remove(0);
    assert_eq!(hit.face_id, Some(2));
    assert_eq!(hit.depth, 1.0);
    assert_eq!(hit.position, [0.75, 0.25, 1.0]);

    // Zero-direction axis outside its slab rejects.
    let miss = bvh
        .ray_trace(&[[2.5, 0.5, -1.0]], &[[0.0, 0.0, 1.0]])
        .expect("trace")
        .remove(0);
    assert_eq!(miss.face_id, None);
    assert_eq!(miss.position, [2.5, 0.5, 999.0]);

    // Another axis-parallel ray inside all zero-direction slabs hits the
    // bottom face.
    let bottom = bvh
        .ray_trace(&[[0.75, 0.25, -1.0]], &[[0.0, 0.0, 1.0]])
        .expect("trace")
        .remove(0);
    assert_eq!(bottom.face_id, Some(0));
    assert_eq!(bottom.depth, 1.0);
    assert_eq!(bottom.position, [0.75, 0.25, 0.0]);
}

#[test]
fn ray_equal_t_tie_prefers_lower_face_id() {
    // Two overlapping triangles on z = 1 hit at the same t; face 0 must win
    // even though face 1 may be encountered first.
    let vertices = [
        1.0f32, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, // face 0
        2.0, 2.0, 1.0, -2.0, 2.0, 1.0, 2.0, -2.0, 1.0, // face 1
    ];
    let faces = [0u32, 1, 2, 3, 4, 5];
    let bvh = MeshBvh::build(&vertices, &faces).expect("build overlapping");
    let hits = bvh
        .ray_trace(&[[0.25, 0.25, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("trace");
    assert_eq!(hits[0].face_id, Some(0));
    assert_eq!(hits[0].depth, 1.0);
}

#[test]
fn ray_extreme_finite_inputs_are_validated() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube");

    let rejected = [
        ([f32::MAX, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([f32::MAX, 0.0, 0.0], [0.5, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [1e38, 0.0, 0.0]),
        ([1e37, 0.0, 0.0], [1e38, 0.0, 0.0]),
        ([-3.0e38, 1.0, 0.0], [1.0e36, 1.0, 0.0]),
        ([0.5, 0.5, 0.5], [0.0, f32::MAX, 0.0]),
    ];
    for (origin, direction) in rejected {
        let error = bvh
            .ray_trace(&[origin], &[direction])
            .expect_err("extreme ray must be rejected");
        assert!(
            matches!(error, WgMeshError::InvalidInput(_)),
            "origin {origin:?} direction {direction:?} gave {error:?}"
        );
    }

    // A large origin whose 1000-unit ray endpoint stays finite is accepted.
    let hit = bvh
        .ray_trace(&[[1e38, 0.5, 0.5]], &[[0.0, 1.0, 0.0]])
        .expect("finite endpoint is valid")
        .remove(0);
    assert_eq!(hit.face_id, None);
    assert_eq!(hit.position, [1e38, 1000.5, 0.5]);

    // Validation runs before any ray is traced (no partial output).
    let origins = [[0.5, 0.5, 2.0], [f32::NAN, 0.0, 0.0]];
    let directions = [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]];
    let error = bvh
        .ray_trace(&origins, &directions)
        .expect_err("batch validation must reject");
    assert!(matches!(error, WgMeshError::InvalidInput(_)));
}

#[test]
fn ray_huge_triangle_overflow_is_a_miss_not_a_bogus_hit() {
    // With the old negated predicate, NaN barycentrics slipped through and
    // this out-of-triangle ray recorded face 0 with depth -0.0.
    let vertices = [0.0f32, 0.0, 0.0, 0.0, 1.0e19, 0.0, 0.0, 0.0, 1.0e19];
    let bvh = MeshBvh::build(&vertices, &[0u32, 1, 2]).expect("build huge triangle");
    let hit = bvh
        .ray_trace(&[[0.0, 1.0e19, 1.0e19]], &[[1.0e35, 0.0, 0.0]])
        .expect("finite ray endpoint")
        .remove(0);
    assert_eq!(hit.face_id, None, "overflowed barycentrics must reject");
    assert_eq!(hit.depth, 1000.0);
    assert!(hit.position.iter().all(|value| value.is_finite()));
    assert!(hit.position[0] > 1.0e37);
    assert_eq!(hit.position[1], 1.0e19);
    assert_eq!(hit.position[2], 1.0e19);
}

#[test]
fn ray_hostile_inputs_and_empty_queries() {
    let (vertices, faces) = square_plane();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build plane");

    assert_eq!(bvh.ray_trace(&[], &[]).expect("empty ray query").len(), 0);

    let rejected_rays = [
        ([f32::NAN, 0.0, 1.0], [0.0, 0.0, -1.0]),
        ([f32::INFINITY, 0.0, 1.0], [0.0, 0.0, -1.0]),
        ([0.25, 0.25, 1.0], [0.0, f32::NAN, -1.0]),
        ([0.25, 0.25, 1.0], [0.0, 0.0, f32::NEG_INFINITY]),
        ([0.25, 0.25, 1.0], [0.0, 0.0, 0.0]),
        ([0.25, 0.25, 1.0], [-0.0, 0.0, -0.0]),
    ];
    for (origin, direction) in rejected_rays {
        let error = bvh
            .ray_trace(&[origin], &[direction])
            .expect_err("hostile ray must be rejected");
        assert!(
            matches!(error, WgMeshError::InvalidInput(_)),
            "origin {origin:?} direction {direction:?} gave {error:?}"
        );
    }

    let error = bvh
        .ray_trace(&[[0.25, 0.25, 1.0]], &[])
        .expect_err("mismatched lengths must be rejected");
    assert!(matches!(error, WgMeshError::InvalidInput(_)));
}

#[test]
fn ray_matches_brute_force_on_synthetic_meshes() {
    let meshes = [
        ("cube", cube(), [0.5, 0.5, 0.5]),
        ("tetra", tetra(), [0.25, 0.25, 0.25]),
        ("sphere", sphere_outward(10, 16, 1.0), [0.0, 0.0, 0.0]),
        ("torus", torus_outward(1.0, 0.35, 18, 12), [0.0, 0.0, 0.0]),
    ];
    for (name, (vertices, faces), center) in meshes {
        let bvh = MeshBvh::build(&vertices, &faces).expect("build mesh");
        let mut rng = Lcg::new(0x5eed_1234);
        let (origins, directions) = ray_batch(&mut rng, center, 60, 40);
        let hits = bvh.ray_trace(&origins, &directions).expect("trace batch");
        assert_eq!(hits.len(), origins.len());
        let mut hit_count = 0;
        for ((&origin, &direction), hit) in origins.iter().zip(directions.iter()).zip(hits.iter()) {
            let reference = brute_force_ray(&vertices, &faces, origin, direction);
            match reference {
                Some((depth, face_id)) => {
                    hit_count += 1;
                    assert_eq!(hit.face_id, Some(face_id), "{name} face");
                    assert_close(hit.depth, depth, 1e-4, &format!("{name} depth"));
                    assert_point_close(
                        hit.position,
                        add(origin, scale(direction, depth)),
                        1e-3,
                        &format!("{name} position"),
                    );
                }
                None => {
                    assert_eq!(hit.face_id, None, "{name} miss face");
                    assert_eq!(hit.depth, 1000.0, "{name} miss depth");
                    assert_point_close(
                        hit.position,
                        add(origin, scale(direction, 1000.0)),
                        1e-2,
                        &format!("{name} miss position"),
                    );
                }
            }
        }
        assert!(hit_count > 0, "{name}: aimed batch must hit");
    }
}

// ---------------------------------------------------------------------------
// Unsigned distance queries
// ---------------------------------------------------------------------------

#[test]
fn unsigned_distance_cube_center_face_edge_vertex() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube");

    let center = bvh
        .unsigned_distance(&[[0.5, 0.5, 0.5]])
        .expect("center query")
        .remove(0);
    assert_eq!(center.face_id, 0, "all faces tie at the center");
    assert_close(center.distance, 0.5, 1e-6, "center distance");
    assert_uvw_consistent(&center, &vertices, &faces, [0.5, 0.5, 0.5], "center");

    let face_point = bvh
        .unsigned_distance(&[[0.75, 0.25, 0.0]])
        .expect("face query")
        .remove(0);
    assert_eq!(face_point.face_id, 0);
    assert_eq!(face_point.distance, 0.0);
    assert_uvw_consistent(
        &face_point,
        &vertices,
        &faces,
        [0.75, 0.25, 0.0],
        "face point",
    );

    let edge_point = bvh
        .unsigned_distance(&[[0.5, 0.0, 0.5]])
        .expect("edge query")
        .remove(0);
    assert_eq!(edge_point.face_id, 4, "edge tie selects lower face id");
    assert_eq!(edge_point.distance, 0.0);
    assert_uvw_consistent(
        &edge_point,
        &vertices,
        &faces,
        [0.5, 0.0, 0.5],
        "edge point",
    );

    let vertex_point = bvh
        .unsigned_distance(&[[0.0, 0.0, 0.0]])
        .expect("vertex query")
        .remove(0);
    assert_eq!(vertex_point.face_id, 0);
    assert_eq!(vertex_point.distance, 0.0);
    assert_uvw_consistent(
        &vertex_point,
        &vertices,
        &faces,
        [0.0, 0.0, 0.0],
        "vertex point",
    );
}

#[test]
fn unsigned_distance_cube_outside_corner_and_face() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube");

    let above = bvh
        .unsigned_distance(&[[0.75, 0.25, 2.0]])
        .expect("above query")
        .remove(0);
    assert_eq!(above.face_id, 2);
    assert_close(above.distance, 1.0, 1e-6, "above distance");
    assert_uvw_consistent(&above, &vertices, &faces, [0.75, 0.25, 2.0], "above point");

    let corner = bvh
        .unsigned_distance(&[[2.0, 2.0, 2.0]])
        .expect("corner query")
        .remove(0);
    assert_eq!(corner.face_id, 2);
    assert_close(corner.distance, 3.0f32.sqrt(), 1e-6, "corner distance");
    let base = corner.face_id as usize * 3;
    let a = vertex(&vertices, faces[base] as usize);
    let b = vertex(&vertices, faces[base + 1] as usize);
    let c = vertex(&vertices, faces[base + 2] as usize);
    let position = [
        corner.uvw[0] * a[0] + corner.uvw[1] * b[0] + corner.uvw[2] * c[0],
        corner.uvw[0] * a[1] + corner.uvw[1] * b[1] + corner.uvw[2] * c[1],
        corner.uvw[0] * a[2] + corner.uvw[1] * b[2] + corner.uvw[2] * c[2],
    ];
    assert_point_close(position, [1.0, 1.0, 1.0], 1e-6, "corner closest point");
    assert_uvw_consistent(&corner, &vertices, &faces, [2.0, 2.0, 2.0], "corner point");
}

#[test]
fn unsigned_distance_uvw_matches_closest_point_and_brute_force() {
    let meshes = [
        ("sphere", sphere_outward(12, 18, 1.0), 1.6),
        ("torus", torus_outward(1.0, 0.35, 20, 14), 1.8),
    ];
    for (name, (vertices, faces), extent) in meshes {
        let bvh = MeshBvh::build(&vertices, &faces).expect("build mesh");
        let mut rng = Lcg::new(0x0d15_7a11);
        let points: Vec<[f32; 3]> = (0..120).map(|_| rng.point(-extent, extent)).collect();
        let hits = bvh.unsigned_distance(&points).expect("distance batch");
        assert_eq!(hits.len(), points.len());
        for (&point, hit) in points.iter().zip(hits.iter()) {
            let close = bvh.closest_point(point);
            assert_eq!(hit.face_id, close.tri_id, "{name} closest tri id");
            assert_eq!(hit.distance, close.unsigned_distance, "{name} distance");
            assert_eq!(hit.uvw, close.uvw, "{name} uvw");
            assert_uvw_consistent(
                hit,
                &vertices,
                &faces,
                point,
                &format!("{name} point {point:?}"),
            );

            let reference = brute_force_closest(&vertices, &faces, point);
            assert_eq!(
                hit.face_id, reference.face_id,
                "{name} brute face for {point:?}"
            );
            let tolerance = 1e-4 * (1.0 + reference.distance);
            assert!(
                (hit.distance - reference.distance).abs() <= tolerance,
                "{name} brute distance {} vs {} for {point:?}",
                hit.distance,
                reference.distance
            );
            for axis in 0..3 {
                assert!(
                    (hit.uvw[axis] - reference.uvw[axis]).abs() <= 1e-4,
                    "{name} brute uvw axis {axis} for {point:?}"
                );
            }
        }
    }
}

#[test]
fn unsigned_distance_degenerate_triangles_are_finite() {
    // Collinear triangle along the x axis.
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    let faces = [0u32, 1, 2];
    let bvh = MeshBvh::build(&vertices, &faces).expect("build degenerate");
    let hit = bvh
        .unsigned_distance(&[[0.5, 1.0, 0.0]])
        .expect("degenerate query")
        .remove(0);
    assert_eq!(hit.face_id, 0);
    assert_close(hit.distance, 1.0, 1e-6, "degenerate collinear distance");
    assert!(hit.uvw.iter().all(|value| value.is_finite()));
    assert!((hit.uvw.iter().sum::<f32>() - 1.0).abs() <= 1e-6);
    assert_uvw_consistent(&hit, &vertices, &faces, [0.5, 1.0, 0.0], "collinear");

    // All three vertices identical.
    let vertices = [0.5f32, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
    let bvh = MeshBvh::build(&vertices, &[0u32, 1, 2]).expect("build point triangle");
    let hit = bvh
        .unsigned_distance(&[[0.5, 0.5, 1.5]])
        .expect("point-triangle query")
        .remove(0);
    assert_eq!(hit.face_id, 0);
    assert_close(hit.distance, 1.0, 1e-6, "point-triangle distance");
    assert_eq!(hit.uvw, [1.0, 0.0, 0.0]);
}

#[test]
fn unsigned_distance_is_unbounded() {
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let bvh = MeshBvh::build(&vertices, &[0u32, 1, 2]).expect("build triangle");
    let hit = bvh
        .unsigned_distance(&[[2000.0, 0.0, 0.0]])
        .expect("far query")
        .remove(0);
    assert_eq!(hit.face_id, 0);
    assert_close(hit.distance, 1999.0, 1e-4, "unbounded distance");
    assert_eq!(hit.uvw, [0.0, 1.0, 0.0]);
}

#[test]
fn extreme_finite_coordinates_never_panic_or_overflow_distances() {
    // Regression: f32 edge/dot products overflowed to NaN, returning no hit
    // and panicking in unsigned_distance/signed_distance (1e20 and 1e38).
    let vertices = [0.0f32, 0.0, 0.0, 1.0e20, 0.0, 0.0, 0.0, 1.0e20, 0.0];
    let faces = [0u32, 1, 2];
    let bvh = MeshBvh::build(&vertices, &faces).expect("build extreme triangle");
    let points = [
        [3.0e19, 3.0e19, 0.0],
        [1.0e20, 1.0e20, 0.0],
        [1.0e20, -1.0e20, 0.5],
    ];
    let unsigned = bvh
        .unsigned_distance(&points)
        .expect("extreme finite coordinates must produce a finite result");
    assert_eq!(unsigned.len(), points.len());
    for hit in &unsigned {
        assert!(
            hit.distance.is_finite() && hit.distance >= 0.0,
            "non-finite unsigned distance: {hit:?}"
        );
        assert!(hit.uvw.iter().all(|value| value.is_finite()));
    }
    assert_eq!(unsigned[0].face_id, 0);
    assert!(
        unsigned[0].distance <= 1.0e4,
        "interior distance {}",
        unsigned[0].distance
    );
    let diagonal = 1.0e20 / 2.0_f32.sqrt();
    assert!(
        (unsigned[1].distance - diagonal).abs() <= 0.01 * diagonal,
        "hypotenuse distance {} vs {diagonal}",
        unsigned[1].distance
    );
    let closest = bvh.closest_point(points[1]);
    assert_eq!(closest.tri_id, 0);
    assert!(closest.unsigned_distance.is_finite());
    let within = bvh.closest_points_within(&points, 2.0e20);
    assert!(within.iter().all(Option::is_some));
    assert_eq!(within[1].expect("inside cutoff").tri_id, 0);

    for mode in [SignedDistanceMode::Watertight, SignedDistanceMode::RayStab] {
        let signed = bvh
            .signed_distance(&points, mode)
            .expect("extreme finite signed query must succeed");
        for (hit, reference) in signed.iter().zip(unsigned.iter()) {
            assert!(
                hit.distance.is_finite(),
                "{mode:?} produced non-finite distance: {hit:?}"
            );
            assert_eq!(hit.face_id, reference.face_id);
            assert_eq!(hit.uvw, reference.uvw);
            assert_eq!(hit.distance.abs(), reference.distance);
        }
        // The last point lies on the +z side of the planar triangle; the
        // f32 side dot overflows, so the f64 fallback must preserve positive.
        assert!(signed[2].distance > 0.0, "{mode:?} sign must be positive");
    }

    // Far query against a unit triangle used to produce `inf` because the
    // squared distance overflowed f32.
    let unit_vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let unit_bvh = MeshBvh::build(&unit_vertices, &[0u32, 1, 2]).expect("build unit triangle");
    let far = unit_bvh
        .unsigned_distance(&[[1.0e38, 0.0, 0.0]])
        .expect("far finite query")
        .remove(0);
    assert_eq!(far.face_id, 0);
    assert!(far.distance.is_finite() && far.distance > 1.0e37);
    for mode in [SignedDistanceMode::Watertight, SignedDistanceMode::RayStab] {
        let hit = unit_bvh
            .signed_distance(&[[1.0e38, 0.0, 0.0]], mode)
            .expect("far signed query")
            .remove(0);
        assert!(
            hit.distance.is_finite() && hit.distance > 0.0,
            "{mode:?} far query gave {hit:?}"
        );
    }
}

#[test]
fn unrepresentable_finite_distances_return_invalid_input_not_inf() {
    // Repeated vertex at -f32::MAX; query at (+MAX, +MAX, 0) is roughly
    // 7.6e38 away, beyond f32::MAX, but still finite in f64.
    let vertices = [
        -f32::MAX,
        0.0,
        0.0, //
        -f32::MAX,
        0.0,
        0.0, //
        -f32::MAX,
        0.0,
        0.0,
    ];
    let bvh = MeshBvh::build(&vertices, &[0u32, 1, 2]).expect("build finite point triangle");
    let query = [f32::MAX, f32::MAX, 0.0];

    let error = bvh
        .unsigned_distance(&[query])
        .expect_err("unrepresentable distance must be rejected");
    assert!(matches!(error, WgMeshError::InvalidInput(_)));
    for mode in [SignedDistanceMode::Watertight, SignedDistanceMode::RayStab] {
        let error = bvh
            .signed_distance(&[query], mode)
            .expect_err("unrepresentable signed distance must be rejected");
        assert!(matches!(error, WgMeshError::InvalidInput(_)));
    }

    // Infallible APIs do not panic; they saturate at f32::MAX.
    let closest = bvh.closest_point(query);
    assert_eq!(closest.unsigned_distance, f32::MAX);
    assert!(closest.position.iter().all(|value| value.is_finite()));
    assert!(closest.uvw.iter().all(|value| value.is_finite()));
    assert_eq!(bvh.closest_points(&[query]), vec![closest]);

    // A finite cutoff cannot be satisfied by an unrepresentable distance.
    assert_eq!(bvh.closest_points_within(&[query], f32::MAX), vec![None]);
}

#[test]
fn unsigned_distance_ties_select_lower_face_id() {
    // Two coincident triangles with identical geometry; face 0 must win.
    let vertices = [
        0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ];
    let faces = [0u32, 1, 2, 3, 4, 5];
    let bvh = MeshBvh::build(&vertices, &faces).expect("build duplicates");
    let hit = bvh
        .unsigned_distance(&[[0.25, 0.25, 2.0]])
        .expect("query")
        .remove(0);
    assert_eq!(hit.face_id, 0);
    assert_close(hit.distance, 2.0, 1e-6, "duplicate distance");
}

#[test]
fn unsigned_distance_empty_and_hostile_inputs() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube");

    assert_eq!(bvh.unsigned_distance(&[]).expect("empty").len(), 0);

    for point in [
        [f32::NAN, 0.0, 0.0],
        [0.0, f32::INFINITY, 0.0],
        [0.0, 0.0, f32::NEG_INFINITY],
    ] {
        let error = bvh
            .unsigned_distance(&[point])
            .expect_err("non-finite point must fail");
        assert!(matches!(error, WgMeshError::InvalidInput(_)));
    }

    // Upfront validation rejects the whole batch even with a valid first
    // point.
    let error = bvh
        .unsigned_distance(&[[0.5, 0.5, 0.5], [f32::NAN, 0.0, 0.0]])
        .expect_err("batch validation must reject");
    assert!(matches!(error, WgMeshError::InvalidInput(_)));
}

// ---------------------------------------------------------------------------
// Watertight signed distance
// ---------------------------------------------------------------------------

#[test]
fn watertight_sign_inside_outside_cube() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube");
    let unsigned = bvh
        .unsigned_distance(&[
            [0.75, 0.25, 0.1],
            [0.5, 0.5, 0.5],
            [0.75, 0.25, 2.0],
            [2.0, 2.0, 2.0],
        ])
        .expect("unsigned");
    let signed = bvh
        .signed_distance(
            &[
                [0.75, 0.25, 0.1],
                [0.5, 0.5, 0.5],
                [0.75, 0.25, 2.0],
                [2.0, 2.0, 2.0],
            ],
            SignedDistanceMode::Watertight,
        )
        .expect("watertight");

    for (hit, reference) in signed.iter().zip(unsigned.iter()) {
        assert_eq!(hit.face_id, reference.face_id);
        assert_eq!(hit.distance.abs(), reference.distance);
    }
    assert!(signed[0].distance < 0.0, "inside cube is negative");
    assert_close(signed[0].distance, -0.1, 1e-6, "inside near face");
    assert!(signed[1].distance < 0.0, "cube center is negative");
    assert_close(signed[1].distance, -0.5, 1e-6, "cube center");
    assert!(signed[2].distance > 0.0, "outside cube is positive");
    assert_close(signed[2].distance, 1.0, 1e-6, "outside near face");
    assert!(signed[3].distance > 0.0, "outside corner is positive");
    assert_close(signed[3].distance, 3.0f32.sqrt(), 1e-6, "outside corner");
}

#[test]
fn watertight_sign_inside_outside_sphere_and_torus() {
    let (sphere_vertices, sphere_faces) = sphere_outward(16, 24, 1.0);
    let sphere_bvh = MeshBvh::build(&sphere_vertices, &sphere_faces).expect("build sphere");
    let sphere_points = [[0.2, 0.1, -0.15], [0.0, 0.0, 0.0], [1.5, 0.2, -0.1]];
    let sphere_unsigned = sphere_bvh
        .unsigned_distance(&sphere_points)
        .expect("unsigned");
    let sphere_signed = sphere_bvh
        .signed_distance(&sphere_points, SignedDistanceMode::Watertight)
        .expect("watertight");
    assert!(sphere_signed[0].distance < 0.0, "inside sphere");
    assert!(sphere_signed[1].distance < 0.0, "sphere center");
    assert!(sphere_signed[2].distance > 0.0, "outside sphere");
    for (hit, reference) in sphere_signed.iter().zip(sphere_unsigned.iter()) {
        assert_eq!(hit.face_id, reference.face_id);
        assert_close(
            hit.distance.abs(),
            reference.distance,
            1e-6,
            "sphere signed magnitude",
        );
    }

    let (torus_vertices, torus_faces) = torus_outward(1.0, 0.35, 24, 16);
    let torus_bvh = MeshBvh::build(&torus_vertices, &torus_faces).expect("build torus");
    let torus_points = [[1.2, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let torus_unsigned = torus_bvh
        .unsigned_distance(&torus_points)
        .expect("unsigned");
    let torus_signed = torus_bvh
        .signed_distance(&torus_points, SignedDistanceMode::Watertight)
        .expect("watertight");
    assert!(torus_signed[0].distance < 0.0, "inside torus tube");
    assert!(torus_signed[1].distance > 0.0, "torus hole is outside");
    assert!(torus_signed[2].distance > 0.0, "outside torus");
    for (hit, reference) in torus_signed.iter().zip(torus_unsigned.iter()) {
        assert_eq!(hit.face_id, reference.face_id);
        assert_close(
            hit.distance.abs(),
            reference.distance,
            1e-6,
            "torus signed magnitude",
        );
    }
}

#[test]
fn watertight_edge_and_vertex_normal_averaging() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube");

    // Closest point on the y = 1 / z = 1 edge: averaged normals (+y, +z).
    let edge = bvh
        .signed_distance(&[[0.5, 2.0, 2.0]], SignedDistanceMode::Watertight)
        .expect("edge query")
        .remove(0);
    assert!(edge.distance > 0.0, "outside edge is positive");
    assert_close(edge.distance, 2.0f32.sqrt(), 1e-6, "edge distance");

    // Closest point at the (1, 1, 1) corner: averaged normals (+x, +y, +z).
    let corner = bvh
        .signed_distance(&[[2.0, 2.0, 2.0]], SignedDistanceMode::Watertight)
        .expect("corner query")
        .remove(0);
    assert!(corner.distance > 0.0, "outside corner is positive");
    assert_close(corner.distance, 3.0f32.sqrt(), 1e-6, "corner distance");

    // An inside point nearest the same corner region stays negative.
    let inside_corner = bvh
        .signed_distance(&[[0.9, 0.9, 0.9]], SignedDistanceMode::Watertight)
        .expect("inside corner query")
        .remove(0);
    assert!(
        inside_corner.distance < 0.0,
        "inside near corner must be negative, got {}",
        inside_corner.distance
    );
}

#[test]
fn watertight_averages_nearby_unit_normals_and_threshold() {
    // Query `(1, 2, 0)` has closest point `(0, 0, 0)` on face 0, whose unit
    // normal `(+1, 0, 0)` alone would give a positive side. Face 1 has a
    // much smaller area and an opposite-side unit normal; when its squared
    // distance to the closest point is `< 1e-6` it joins the average and
    // flips the sign to negative. Averaging by raw face-normal magnitude
    // (area weighting) would also fail this test because face 1 is smaller.
    let query = [1.0, 2.0, 0.0];
    let expected = 5.0f32.sqrt();

    let (vertices, faces) = sharp_edge_mesh(0.0);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build sharp edge");
    let unsigned_hit = bvh.unsigned_distance(&[query]).expect("unsigned").remove(0);
    assert_eq!(unsigned_hit.face_id, 0);
    assert_close(unsigned_hit.distance, expected, 1e-5, "unsigned magnitude");
    let averaged = bvh
        .signed_distance(&[query], SignedDistanceMode::Watertight)
        .expect("watertight")
        .remove(0);
    assert_eq!(averaged.face_id, 0);
    assert!(
        averaged.distance < 0.0,
        "averaged nearby normal must flip the sign, got {}",
        averaged.distance
    );
    assert_close(averaged.distance, -expected, 1e-4, "averaged edge sign");

    // Just inside the `< 1e-6` squared-distance threshold: 0.0009^2 =
    // 8.1e-7, so face 1 is included and the sign remains negative.
    let (vertices, faces) = sharp_edge_mesh(0.0009);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build inside threshold");
    let inside = bvh
        .signed_distance(&[query], SignedDistanceMode::Watertight)
        .expect("watertight")
        .remove(0);
    assert_eq!(inside.face_id, 0);
    assert!(
        inside.distance < 0.0,
        "inside threshold must include face 1"
    );
    assert_close(inside.distance, -expected, 1e-4, "inside threshold");

    // Just outside the threshold: 0.0011^2 = 1.21e-6, so face 1 is
    // excluded and closest face 0's positive normal decides the sign.
    let (vertices, faces) = sharp_edge_mesh(0.0011);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build outside threshold");
    let outside = bvh
        .signed_distance(&[query], SignedDistanceMode::Watertight)
        .expect("watertight")
        .remove(0);
    assert_eq!(outside.face_id, 0);
    assert!(
        outside.distance > 0.0,
        "outside threshold must exclude face 1"
    );
    assert_close(outside.distance, expected, 1e-4, "outside threshold");
    assert_eq!(outside.distance.to_bits() & 0x8000_0000, 0);
}

#[test]
fn watertight_no_valid_normal_all_negative_delta_is_positive() {
    // Collinear degenerate triangle; all-negative point offset from the
    // closest vertex previously produced a `-0.0` dot product and negative
    // signed distance. The no-normal fallback must stay positive.
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    let bvh = MeshBvh::build(&vertices, &[0u32, 1, 2]).expect("build collinear");
    let hit = bvh
        .signed_distance(&[[-1.0, -1.0, -1.0]], SignedDistanceMode::Watertight)
        .expect("watertight")
        .remove(0);
    assert_eq!(hit.face_id, 0);
    let expected = 3.0f32.sqrt();
    assert_eq!(hit.distance, expected, "magnitude must match sqrt(3)");
    assert!(hit.distance > 0.0, "no-normal fallback must be positive");
    assert_eq!(hit.distance.to_bits() & 0x8000_0000, 0);
    assert_eq!(hit.distance.to_bits(), expected.to_bits());

    // Repeated-vertex triangle with a negative offset on every axis.
    let vertices = [0.5f32, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
    let bvh = MeshBvh::build(&vertices, &[0u32, 1, 2]).expect("build point triangle");
    let hit = bvh
        .signed_distance(&[[0.4, 0.4, 0.4]], SignedDistanceMode::Watertight)
        .expect("watertight")
        .remove(0);
    assert_eq!(hit.face_id, 0);
    assert!(
        hit.distance > 0.0,
        "point-triangle fallback must be positive"
    );
    assert_eq!(hit.distance.to_bits() & 0x8000_0000, 0);
    assert_close(
        hit.distance,
        (0.03f32).sqrt(),
        1e-6,
        "point fallback magnitude",
    );
}

#[test]
fn watertight_signed_zero_bits() {
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let bvh = MeshBvh::build(&vertices, &[0u32, 1, 2]).expect("build triangle");

    // Interior on-surface point yields +0.0 with a valid normal.
    let positive_zero = bvh
        .signed_distance(&[[0.25, 0.25, 0.0]], SignedDistanceMode::Watertight)
        .expect("on-surface query")
        .remove(0);
    assert_eq!(positive_zero.distance, 0.0);
    assert_eq!(positive_zero.distance.to_bits(), 0x0000_0000);
    assert_eq!(positive_zero.distance.to_bits() & 0x7fff_ffff, 0);

    // Negative-zero coordinates at a vertex produce a negative dot product
    // (-0.0) whose sign bit is preserved by copysign.
    let negative_zero = bvh
        .signed_distance(&[[-0.0, -0.0, -0.0]], SignedDistanceMode::Watertight)
        .expect("signed-zero query")
        .remove(0);
    assert_eq!(negative_zero.distance, 0.0);
    assert_eq!(negative_zero.distance.to_bits() & 0x7fff_ffff, 0);
    assert_eq!(
        negative_zero.distance.to_bits() & 0x8000_0000,
        0x8000_0000,
        "expected negative zero, got {:?}",
        negative_zero.distance
    );
}

#[test]
fn watertight_no_valid_normal_fallback_cases() {
    // All-degenerate collinear triangle: no valid normal anywhere -> positive.
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    let bvh = MeshBvh::build(&vertices, &[0u32, 1, 2]).expect("build collinear");
    let hit = bvh
        .signed_distance(&[[0.5, 1.0, 0.0]], SignedDistanceMode::Watertight)
        .expect("watertight")
        .remove(0);
    assert_eq!(hit.face_id, 0);
    assert_close(hit.distance, 1.0, 1e-6, "degenerate fallback distance");
    assert!(hit.uvw.iter().all(|value| value.is_finite()));

    // Repeated-vertex triangle: no valid normal -> positive.
    let vertices = [0.5f32, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
    let bvh = MeshBvh::build(&vertices, &[0u32, 1, 2]).expect("build point triangle");
    let hit = bvh
        .signed_distance(&[[0.5, 0.5, 1.5]], SignedDistanceMode::Watertight)
        .expect("watertight")
        .remove(0);
    assert_eq!(hit.distance, 1.0);

    // Closest triangle degenerate but another valid triangle exists far away:
    // no nearby valid normal -> positive fallback, still finite.
    let vertices = [
        0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, // degenerate face 0
        0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 0.0, 1.0, 2.0, // valid face 1
    ];
    let bvh = MeshBvh::build(&vertices, &[0u32, 1, 2, 3, 4, 5]).expect("build mixed");
    let hit = bvh
        .signed_distance(&[[0.5, 1.0, 0.0]], SignedDistanceMode::Watertight)
        .expect("watertight")
        .remove(0);
    assert_eq!(hit.face_id, 0);
    assert_close(hit.distance, 1.0, 1e-6, "mixed fallback distance");
}

#[test]
fn watertight_skips_zero_and_non_finite_normals() {
    // Valid triangle plus a farther degenerate triangle.
    let vertices = [
        0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, // valid face 0 (+z)
        5.0, 0.0, 0.0, 6.0, 0.0, 0.0, 7.0, 0.0, 0.0, // degenerate face 1
    ];
    let bvh = MeshBvh::build(&vertices, &[0u32, 1, 2, 3, 4, 5]).expect("build mixed");
    let points = [[0.25, 0.25, 1.0], [0.25, 0.25, -1.0]];
    let hits = bvh
        .signed_distance(&points, SignedDistanceMode::Watertight)
        .expect("watertight");
    assert_eq!(hits[0].face_id, 0);
    assert_close(hits[0].distance, 1.0, 1e-6, "above valid face");
    assert_eq!(hits[1].face_id, 0);
    assert_close(hits[1].distance, -1.0, 1e-6, "below valid face");

    // Finite vertices whose cross product overflows to a non-finite normal:
    // the normal is skipped and the positive fallback is used without NaN.
    let huge = [0.0f32, 0.0, 0.0, 1e30, 0.0, 0.0, 0.0, 1e30, 0.0];
    let bvh = MeshBvh::build(&huge, &[0u32, 1, 2]).expect("build huge finite triangle");
    let hit = bvh
        .signed_distance(&[[0.0, 0.0, 1.0]], SignedDistanceMode::Watertight)
        .expect("watertight")
        .remove(0);
    assert_eq!(hit.distance, 1.0);
}

#[test]
fn watertight_brute_force_random_signs() {
    let (cube_vertices, cube_faces) = cube();
    let cube_bvh = MeshBvh::build(&cube_vertices, &cube_faces).expect("build cube");
    let mut rng = Lcg::new(0xc0be_5eed);
    let mut cube_points = Vec::new();
    for _ in 0..120 {
        let inside = rng.next_u32() & 1 == 0;
        let point = if inside {
            [
                rng.range(0.15, 0.85),
                rng.range(0.15, 0.85),
                rng.range(0.15, 0.85),
            ]
        } else {
            // Rejection sample guarantees the point is outside the cube
            // with a margin; the label cannot disagree with the geometry.
            loop {
                let candidate = rng.point(-1.0, 2.0);
                if candidate.iter().any(|&value| value < -0.05 || value > 1.05) {
                    break candidate;
                }
            }
        };
        cube_points.push((inside, point));
    }
    let points: Vec<[f32; 3]> = cube_points.iter().map(|entry| entry.1).collect();
    let unsigned = cube_bvh.unsigned_distance(&points).expect("unsigned");
    let signed = cube_bvh
        .signed_distance(&points, SignedDistanceMode::Watertight)
        .expect("signed");
    for (((inside, point), hit), reference) in
        cube_points.iter().zip(signed.iter()).zip(unsigned.iter())
    {
        assert_eq!(hit.distance.abs(), reference.distance);
        if *inside {
            assert!(
                hit.distance < 0.0,
                "inside cube point {point:?} got {}",
                hit.distance
            );
        } else {
            assert!(
                hit.distance > 0.0,
                "outside cube point {point:?} got {}",
                hit.distance
            );
        }
    }

    let (sphere_vertices, sphere_faces) = sphere_outward(16, 24, 1.0);
    let sphere_bvh = MeshBvh::build(&sphere_vertices, &sphere_faces).expect("build sphere");
    let mut sphere_points = Vec::new();
    for _ in 0..80 {
        let inside = rng.next_u32() & 1 == 0;
        let point = if inside {
            // Rejection sample a point strictly inside the radius-0.7 ball.
            loop {
                let candidate = rng.point(-0.7, 0.7);
                if dot(candidate, candidate) < 0.49 {
                    break candidate;
                }
            }
        } else {
            loop {
                let point = rng.point(-1.8, 1.8);
                if dot(point, point) > 1.21 {
                    break point;
                }
            }
        };
        sphere_points.push((inside, point));
    }
    let points: Vec<[f32; 3]> = sphere_points.iter().map(|entry| entry.1).collect();
    let signed = sphere_bvh
        .signed_distance(&points, SignedDistanceMode::Watertight)
        .expect("signed");
    for ((inside, point), hit) in sphere_points.iter().zip(signed.iter()) {
        if *inside {
            assert!(
                hit.distance < 0.0,
                "inside sphere point {point:?} got {}",
                hit.distance
            );
        } else {
            assert!(
                hit.distance > 0.0,
                "outside sphere point {point:?} got {}",
                hit.distance
            );
        }
    }
}

#[test]
fn signed_distance_empty_and_hostile_inputs() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube");
    for mode in [SignedDistanceMode::Watertight, SignedDistanceMode::RayStab] {
        assert_eq!(bvh.signed_distance(&[], mode).expect("empty").len(), 0);
        for point in [
            [f32::NAN, 0.0, 0.0],
            [0.0, f32::INFINITY, 0.0],
            [0.0, 0.0, f32::NEG_INFINITY],
        ] {
            let error = bvh
                .signed_distance(&[point], mode)
                .expect_err("non-finite point must fail");
            assert!(matches!(error, WgMeshError::InvalidInput(_)));
        }
        let error = bvh
            .signed_distance(&[[0.5, 0.5, 0.5], [f32::NAN, 0.0, 0.0]], mode)
            .expect_err("upfront batch validation must fail");
        assert!(matches!(error, WgMeshError::InvalidInput(_)));
    }
}

// ---------------------------------------------------------------------------
// RayStab signed distance
// ---------------------------------------------------------------------------

#[test]
fn raystab_sign_inside_outside_cube() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube");
    let points = [
        [0.75, 0.25, 0.1],
        [0.5, 0.5, 0.5],
        [0.75, 0.25, 2.0],
        [2.0, 2.0, 2.0],
    ];
    let unsigned = bvh.unsigned_distance(&points).expect("unsigned");
    let signed = bvh
        .signed_distance(&points, SignedDistanceMode::RayStab)
        .expect("raystab");
    assert!(signed[0].distance < 0.0, "inside cube");
    assert!(signed[1].distance < 0.0, "cube center");
    assert!(signed[2].distance > 0.0, "outside cube");
    assert!(signed[3].distance > 0.0, "outside corner");
    for (hit, reference) in signed.iter().zip(unsigned.iter()) {
        assert_eq!(hit.face_id, reference.face_id);
        assert_eq!(hit.uvw, reference.uvw);
        assert_eq!(hit.distance.abs(), reference.distance);
    }
}

#[test]
fn raystab_sign_inside_outside_sphere_and_torus() {
    let (sphere_vertices, sphere_faces) = sphere_outward(16, 24, 1.0);
    let sphere_bvh = MeshBvh::build(&sphere_vertices, &sphere_faces).expect("build sphere");
    let sphere_points = [[0.2, 0.1, -0.15], [1.5, 0.2, -0.1]];
    let sphere_unsigned = sphere_bvh
        .unsigned_distance(&sphere_points)
        .expect("unsigned");
    let sphere_signed = sphere_bvh
        .signed_distance(&sphere_points, SignedDistanceMode::RayStab)
        .expect("raystab");
    assert!(sphere_signed[0].distance < 0.0, "inside sphere");
    assert!(sphere_signed[1].distance > 0.0, "outside sphere");
    for (hit, reference) in sphere_signed.iter().zip(sphere_unsigned.iter()) {
        assert_eq!(hit.face_id, reference.face_id);
        assert_eq!(hit.distance.abs(), reference.distance);
    }

    let (torus_vertices, torus_faces) = torus_outward(1.0, 0.35, 24, 16);
    let torus_bvh = MeshBvh::build(&torus_vertices, &torus_faces).expect("build torus");
    let torus_points = [[1.2, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let torus_unsigned = torus_bvh
        .unsigned_distance(&torus_points)
        .expect("unsigned");
    let torus_signed = torus_bvh
        .signed_distance(&torus_points, SignedDistanceMode::RayStab)
        .expect("raystab");
    assert!(torus_signed[0].distance < 0.0, "inside torus tube");
    assert!(torus_signed[1].distance > 0.0, "hole is outside");
    assert!(torus_signed[2].distance > 0.0, "outside torus");
    for (hit, reference) in torus_signed.iter().zip(torus_unsigned.iter()) {
        assert_eq!(hit.face_id, reference.face_id);
        assert_eq!(hit.distance.abs(), reference.distance);
    }
}

#[test]
fn raystab_open_meshes_are_positive() {
    let (vertices, faces) = square_plane();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build plane");
    let points = [[0.25, 0.25, 0.5], [0.25, 0.25, -0.5]];
    let unsigned = bvh.unsigned_distance(&points).expect("unsigned");
    let signed = bvh
        .signed_distance(&points, SignedDistanceMode::RayStab)
        .expect("raystab");
    for (hit, reference) in signed.iter().zip(unsigned.iter()) {
        assert!(hit.distance > 0.0, "open plane must be positive");
        assert_eq!(hit.distance, reference.distance);
    }

    // Plane with a hole: points above the sheet and above the hole are both
    // positive.
    let (vertices, faces) = square_with_hole();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build hole plane");
    let points = [[0.5, 0.0, 0.5], [0.0, 0.0, 0.5], [0.5, 0.0, -0.5]];
    let unsigned = bvh.unsigned_distance(&points).expect("unsigned");
    let signed = bvh
        .signed_distance(&points, SignedDistanceMode::RayStab)
        .expect("raystab");
    for (hit, reference) in signed.iter().zip(unsigned.iter()) {
        assert!(hit.distance > 0.0, "open mesh must stay positive");
        assert_eq!(hit.distance, reference.distance);
    }

    // Cube missing its top faces: an interior point can escape upward.
    let (cube_vertices, cube_faces) = cube();
    let mut open_faces = cube_faces;
    // Drop faces 2 and 3 (the z = 1 top).
    open_faces.drain(2 * 3..4 * 3);
    let bvh = MeshBvh::build(&cube_vertices, &open_faces).expect("build open cube");
    let hit = bvh
        .signed_distance(&[[0.5, 0.5, 0.5]], SignedDistanceMode::RayStab)
        .expect("raystab")
        .remove(0);
    assert!(hit.distance > 0.0, "open cube interior escapes -> positive");
}

#[test]
fn raystab_is_deterministic_and_batch_index_independent() {
    let (vertices, faces) = cube();
    let bvh = MeshBvh::build(&vertices, &faces).expect("build cube");
    let points = [[0.75, 0.25, 0.1], [2.0, 2.0, 2.0], [0.2, 0.4, 0.6]];

    let first = bvh
        .signed_distance(&points, SignedDistanceMode::RayStab)
        .expect("first");
    let second = bvh
        .signed_distance(&points, SignedDistanceMode::RayStab)
        .expect("second");
    assert_eq!(first, second, "repeated queries must be bitwise identical");

    let reversed: Vec<[f32; 3]> = points.iter().rev().copied().collect();
    let reversed_hits = bvh
        .signed_distance(&reversed, SignedDistanceMode::RayStab)
        .expect("reversed");
    for (index, hit) in first.iter().enumerate() {
        assert_eq!(*hit, reversed_hits[points.len() - 1 - index]);
    }

    // Querying a point alone vs inside a batch must give the same result.
    for (index, &point) in points.iter().enumerate() {
        let single = bvh
            .signed_distance(&[point], SignedDistanceMode::RayStab)
            .expect("single")
            .remove(0);
        assert_eq!(single, first[index]);
    }
}

#[test]
fn signed_modes_preserve_unsigned_metadata() {
    let (vertices, faces) = sphere_outward(12, 18, 1.0);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build sphere");
    let points = [[0.3, 0.1, -0.2], [1.4, 0.2, 0.1], [-0.6, -0.7, 0.3]];
    let unsigned = bvh.unsigned_distance(&points).expect("unsigned");
    for mode in [SignedDistanceMode::Watertight, SignedDistanceMode::RayStab] {
        let signed = bvh.signed_distance(&points, mode).expect("signed");
        for (hit, reference) in signed.iter().zip(unsigned.iter()) {
            assert_eq!(hit.face_id, reference.face_id);
            assert_eq!(hit.uvw, reference.uvw);
            assert_eq!(hit.distance.abs(), reference.distance);
        }
    }
}

#[test]
fn from_topology_matches_build() {
    let (vertices, faces) = torus_outward(1.0, 0.35, 20, 14);
    let topology = MeshBvhTopology::build(&vertices, &faces).expect("build topology");
    let borrowed = MeshBvh::from_topology(&vertices, &faces, &topology);
    let built = MeshBvh::build(&vertices, &faces).expect("build bvh");
    let mut rng = Lcg::new(0x70b0);
    let points: Vec<[f32; 3]> = (0..48).map(|_| rng.point(-1.8, 1.8)).collect();
    let origins: Vec<[f32; 3]> = (0..48).map(|_| rng.point(-2.0, 2.0)).collect();
    let directions: Vec<[f32; 3]> = (0..48).map(|_| rng.direction()).collect();

    assert_eq!(
        borrowed.closest_points(&points),
        built.closest_points(&points)
    );
    assert_eq!(
        borrowed.closest_points_within(&points, 0.5),
        built.closest_points_within(&points, 0.5)
    );
    assert_eq!(
        borrowed
            .ray_trace(&origins, &directions)
            .expect("borrowed ray"),
        built.ray_trace(&origins, &directions).expect("built ray")
    );
    assert_eq!(
        borrowed
            .unsigned_distance(&points)
            .expect("borrowed unsigned"),
        built.unsigned_distance(&points).expect("built unsigned")
    );
    for mode in [SignedDistanceMode::Watertight, SignedDistanceMode::RayStab] {
        assert_eq!(
            borrowed.signed_distance(&points, mode).expect("borrowed"),
            built.signed_distance(&points, mode).expect("built")
        );
    }
}
