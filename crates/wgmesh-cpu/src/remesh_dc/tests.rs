use std::collections::BTreeMap;

use super::*;

/// UV sphere of `radius` with an exact single point at each pole
/// (collapsed pole triangles are skipped so the input has no zero-area
/// triangles).
fn uv_sphere(stacks: usize, sectors: usize, radius: f32) -> (Vec<f32>, Vec<u32>) {
    let mut vertices = Vec::with_capacity((stacks + 1) * (sectors + 1) * 3);
    for i in 0..=stacks {
        let theta = std::f32::consts::PI * i as f32 / stacks as f32;
        for j in 0..=sectors {
            let phi = std::f32::consts::TAU * j as f32 / sectors as f32;
            if i == 0 || i == stacks {
                vertices.push(0.0);
                vertices.push(0.0);
                vertices.push(radius * theta.cos());
            } else {
                vertices.push(radius * theta.sin() * phi.cos());
                vertices.push(radius * theta.sin() * phi.sin());
                vertices.push(radius * theta.cos());
            }
        }
    }
    let at = |i: usize, j: usize| i * (sectors + 1) + j;
    let same = |a: usize, b: usize| {
        (0..3).all(|k| (vertices[a * 3 + k] - vertices[b * 3 + k]).abs() <= 1e-9)
    };
    let mut faces = Vec::new();
    for i in 0..stacks {
        for j in 0..sectors {
            let a = at(i, j);
            let b = at(i + 1, j);
            let c = at(i + 1, j + 1);
            let d = at(i, j + 1);
            if !same(a, b) && !same(b, c) && !same(c, a) {
                faces.extend([a as u32, b as u32, c as u32]);
            }
            if !same(a, c) && !same(c, d) && !same(d, a) {
                faces.extend([a as u32, c as u32, d as u32]);
            }
        }
    }
    (vertices, faces)
}

/// Unit cube `[0, 1]^3` with outward winding.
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

fn remesh(vertices: &[f32], faces: &[u32], options: &RemeshDcOptions) -> RemeshDcMesh {
    let bvh = MeshBvh::build(vertices, faces).expect("build bvh");
    remesh_narrow_band_dc(vertices, faces, &bvh, options).expect("remesh")
}

fn triangle_point(mesh: &RemeshDcMesh, index: u32) -> [f32; 3] {
    let base = index as usize * 3;
    [
        mesh.vertices[base],
        mesh.vertices[base + 1],
        mesh.vertices[base + 2],
    ]
}

/// Divergence-theorem signed volume of a closed triangle mesh. Positive
/// for outward winding.
fn signed_volume(mesh: &RemeshDcMesh) -> f64 {
    signed_volume_parts(&mesh.vertices, &mesh.faces)
}

fn signed_volume_parts(vertices: &[f32], faces: &[u32]) -> f64 {
    let mut volume = 0.0f64;
    for triangle in faces.as_chunks::<3>().0 {
        let mut points = [[0.0f64; 3]; 3];
        for (slot, &index) in points.iter_mut().zip(triangle.iter()) {
            let base = index as usize * 3;
            *slot = [
                vertices[base] as f64,
                vertices[base + 1] as f64,
                vertices[base + 2] as f64,
            ];
        }
        let [a, b, c] = points;
        volume += (a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))
            / 6.0;
    }
    volume
}

fn find_root(parents: &mut [u32], mut index: u32) -> u32 {
    while parents[index as usize] != index {
        let parent = parents[index as usize];
        let grandparent = parents[parent as usize];
        parents[index as usize] = grandparent;
        index = grandparent;
    }
    index
}

fn union(parents: &mut [u32], a: u32, b: u32) {
    let root_a = find_root(parents, a);
    let root_b = find_root(parents, b);
    if root_a != root_b {
        parents[root_b as usize] = root_a;
    }
}

/// Watertightness (every undirected edge shared by exactly two triangles),
/// the number of connected closed components, and the Euler characteristic
/// of each genus-0 component. Returns the per-component signed volumes.
fn assert_closed_triangle_mesh(mesh: &RemeshDcMesh, expected_components: usize) -> Vec<f64> {
    assert!(!mesh.faces.is_empty(), "remesh must produce faces");
    assert_eq!(mesh.faces.len() % 3, 0, "output faces are triangles");
    assert_eq!(
        0,
        mesh.faces.len() % 6,
        "the official splitter emits two triangles per quad"
    );
    assert_eq!(mesh.vertices.len() % 3, 0);
    assert!(
        mesh.vertices.iter().all(|value| value.is_finite()),
        "vertices must be finite"
    );
    let vertex_count = mesh.vertices.len() / 3;
    for &index in &mesh.faces {
        assert!(
            (index as usize) < vertex_count,
            "face index outside the vertex buffer"
        );
    }

    let mut edge_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut parents: Vec<u32> = (0..vertex_count as u32).collect();
    for triangle in mesh.faces.as_chunks::<3>().0 {
        union(&mut parents, triangle[0], triangle[1]);
        union(&mut parents, triangle[1], triangle[2]);
        for edge in 0..3 {
            let a = triangle[edge];
            let b = triangle[(edge + 1) % 3];
            assert_ne!(a, b, "degenerate triangle edge");
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    for (edge, count) in &edge_counts {
        assert_eq!(*count, 2, "edge {edge:?} used {count} times");
    }

    let mut component_of_vertex = vec![u32::MAX; vertex_count];
    let mut component_count = 0u32;
    for &index in &mesh.faces {
        if component_of_vertex[index as usize] == u32::MAX {
            let root = find_root(&mut parents, index);
            component_of_vertex[index as usize] = component_count;
            // Point every vertex of this component at the component id.
            for (vertex, slot) in component_of_vertex.iter_mut().enumerate() {
                if *slot == u32::MAX && find_root(&mut parents, vertex as u32) == root {
                    *slot = component_count;
                }
            }
            component_count += 1;
        }
    }
    assert_eq!(
        component_count as usize, expected_components,
        "connected component count"
    );
    assert!(
        component_of_vertex
            .iter()
            .all(|&component| component != u32::MAX),
        "the remesher must remove unreferenced vertices"
    );

    let mut volumes = vec![0.0f64; component_count as usize];
    for triangle in mesh.faces.as_chunks::<3>().0 {
        let a = triangle_point(mesh, triangle[0]);
        let b = triangle_point(mesh, triangle[1]);
        let c = triangle_point(mesh, triangle[2]);
        let a = [a[0] as f64, a[1] as f64, a[2] as f64];
        let b = [b[0] as f64, b[1] as f64, b[2] as f64];
        let c = [c[0] as f64, c[1] as f64, c[2] as f64];
        let determinant = a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        volumes[component_of_vertex[triangle[0] as usize] as usize] += determinant / 6.0;
    }

    let euler = vertex_count as i64 - edge_counts.len() as i64 + (mesh.faces.len() / 3) as i64;
    assert_eq!(
        euler,
        2 * component_count as i64,
        "each component must be a closed genus-0 surface"
    );
    volumes
}

/// Every emitted vertex must lie within one band cell plus the half cell
/// diagonal of the input surface.
fn assert_vertices_near_surface(
    mesh: &RemeshDcMesh,
    vertices: &[f32],
    faces: &[u32],
    options: &RemeshDcOptions,
    maximum_factor: f32,
) {
    let bvh = MeshBvh::build(vertices, faces).expect("build bvh");
    let spacing = options.scale / options.resolution as f32;
    let maximum_distance = maximum_factor * spacing + 1e-4;
    for chunk in mesh.vertices.as_chunks::<3>().0 {
        let point = [chunk[0], chunk[1], chunk[2]];
        let distance = bvh.closest_point(point).unsigned_distance;
        assert!(
            distance <= maximum_distance,
            "vertex {point:?} is {distance} from the surface (limit {maximum_distance})"
        );
    }
}

#[test]
fn grid_scale_matches_official_formula() {
    // Exact power-of-two division: bit-identical f32 arithmetic.
    assert_eq!(narrow_band_grid_scale(1.0, 512, 1.0), 515.0 / 512.0);
    assert_eq!(narrow_band_grid_scale(2.5, 100, 2.0), 106.0 / 100.0 * 2.5);

    // Reference convention: center = aabb.mean, scale = max extent.
    let options = RemeshDcOptions::from_aabb([[-0.5, -1.0, 0.0], [0.5, 1.0, 0.25]], 256, 1.0, 0.9);
    assert_eq!(options.center, [0.0, 0.0, 0.125]);
    assert_eq!(options.scale, narrow_band_grid_scale(2.0, 256, 1.0));
    assert_eq!(options.resolution, 256);
    assert_eq!(options.band, 1.0);
    assert_eq!(options.project_back, 0.9);
}

#[test]
fn base_resolution_halving_matches_official_loop() {
    // Reference: while base > 32 { assert even; /= 2 }.
    assert_eq!(base_resolution(2).unwrap(), 2);
    assert_eq!(base_resolution(16).unwrap(), 16);
    assert_eq!(base_resolution(32).unwrap(), 32);
    assert_eq!(base_resolution(64).unwrap(), 32);
    assert_eq!(base_resolution(512).unwrap(), 32);
    assert_eq!(base_resolution(4096).unwrap(), 32);
    assert_eq!(base_resolution(100).unwrap(), 25);
    assert_eq!(base_resolution(36).unwrap(), 18);
    assert_eq!(base_resolution(34).unwrap(), 17);
    // Odd resolutions above 32 fail the reference evenness assertion.
    assert!(base_resolution(33).is_err());
    assert!(base_resolution(1000).is_err());
}

#[test]
fn sphere_remesh_is_closed_and_outward_oriented() {
    let (vertices, faces) = uv_sphere(20, 28, 0.5);
    let options = RemeshDcOptions::from_aabb([[-0.5; 3], [0.5; 3]], 24, 1.0, 0.0);
    let mesh = remesh(&vertices, &faces, &options);
    let volumes = assert_closed_triangle_mesh(&mesh, 2);
    assert_vertices_near_surface(&mesh, &vertices, &faces, &options, 2.0);

    // `UDF - eps` has two closed components: the outer offset sphere at
    // +eps (positive/outward) and the inner offset sphere at -eps
    // (negative/inward).
    assert_eq!(2, volumes.len());
    let outer = volumes.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let inner = volumes.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        outer > 0.0,
        "the outer shell must wind outward: {volumes:?}"
    );
    assert!(inner < 0.0, "the inner shell must wind inward: {volumes:?}");
    assert!(
        outer > -inner,
        "the outer shell must enclose the inner one: {volumes:?}"
    );

    let eps = (options.band * options.scale / options.resolution as f32) as f64;
    let expected_outer = 4.0 / 3.0 * std::f64::consts::PI * (0.5 + eps).powi(3);
    let expected_inner = 4.0 / 3.0 * std::f64::consts::PI * (0.5 - eps).powi(3);
    assert!(
        (outer - expected_outer).abs() < 0.1 * expected_outer,
        "outer shell volume {outer} far from {expected_outer}"
    );
    assert!(
        (inner + expected_inner).abs() < 0.1 * expected_inner,
        "inner shell volume {inner} far from {}",
        -expected_inner
    );

    // The signed volume of the two shells cancels to the shell volume and
    // stays positive.
    let volume = signed_volume(&mesh);
    assert!(
        volume > 0.0,
        "outward winding must give a positive signed volume, got {volume}"
    );
    let expected_shell = expected_outer - expected_inner;
    assert!(
        (volume - expected_shell).abs() < 0.1 * expected_shell,
        "remeshed shell volume {volume} far from {expected_shell}"
    );
}

#[test]
fn box_remesh_is_closed() {
    let (vertices, faces) = cube();
    let options = RemeshDcOptions::from_aabb([[0.0; 3], [1.0; 3]], 24, 1.0, 0.0);
    let mesh = remesh(&vertices, &faces, &options);
    let volumes = assert_closed_triangle_mesh(&mesh, 2);
    assert_vertices_near_surface(&mesh, &vertices, &faces, &options, 2.0);

    // Two closed components: the outer Minkowski sum of the unit cube with
    // a ball of radius eps (positive) and the sharp eroded cube
    // `[eps, 1 - eps]^3` (negative).
    assert_eq!(2, volumes.len());
    let outer = volumes.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let inner = volumes.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        outer > 0.0,
        "the outer shell must wind outward: {volumes:?}"
    );
    assert!(inner < 0.0, "the inner shell must wind inward: {volumes:?}");

    let eps = (options.band * options.scale / options.resolution as f32) as f64;
    let expected_outer = 1.0
        + 6.0 * eps
        + 3.0 * std::f64::consts::PI * eps * eps
        + 4.0 / 3.0 * std::f64::consts::PI * eps.powi(3);
    let expected_inner = (1.0 - 2.0 * eps).powi(3);
    assert!(
        (outer - expected_outer).abs() < 0.1 * expected_outer,
        "outer shell volume {outer} far from {expected_outer}"
    );
    assert!(
        (inner + expected_inner).abs() < 0.1 * expected_inner,
        "inner shell volume {inner} far from {}",
        -expected_inner
    );

    let volume = signed_volume(&mesh);
    assert!(volume > 0.0, "outward winding must give a positive volume");
    let expected_shell = expected_outer - expected_inner;
    assert!(
        (volume - expected_shell).abs() < 0.1 * expected_shell,
        "remeshed shell volume {volume} far from {expected_shell}"
    );
}

#[test]
fn triangle_count_scales_with_resolution() {
    let (vertices, faces) = uv_sphere(16, 20, 0.5);
    let coarse = remesh(
        &vertices,
        &faces,
        &RemeshDcOptions::from_aabb([[-0.5; 3], [0.5; 3]], 16, 1.0, 0.0),
    );
    let fine = remesh(
        &vertices,
        &faces,
        &RemeshDcOptions::from_aabb([[-0.5; 3], [0.5; 3]], 32, 1.0, 0.0),
    );
    assert_eq!(0, coarse.faces.len() % 6);
    assert_eq!(0, fine.faces.len() % 6);
    let coarse_triangles = coarse.faces.len() / 3;
    let fine_triangles = fine.faces.len() / 3;
    // Surface area scales with resolution^2; allow a wide band around the
    // expected 4x ratio (the offset thickness shifts it slightly).
    assert!(
        fine_triangles > coarse_triangles * 2,
        "expected roughly 4x more triangles, got {coarse_triangles} -> {fine_triangles}"
    );
    assert!(
        fine_triangles < coarse_triangles * 8,
        "expected roughly 4x more triangles, got {coarse_triangles} -> {fine_triangles}"
    );
}

#[test]
fn non_power_of_two_resolution_uses_official_halving() {
    let (vertices, faces) = uv_sphere(14, 18, 0.5);
    // 36 halves to 18, then doubles back to 36 once.
    let options = RemeshDcOptions::from_aabb([[-0.5; 3], [0.5; 3]], 36, 1.0, 0.0);
    let mesh = remesh(&vertices, &faces, &options);
    assert_closed_triangle_mesh(&mesh, 2);
}

#[test]
fn project_back_monotonically_reduces_surface_distance() {
    let (vertices, faces) = uv_sphere(14, 18, 0.5);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build bvh");
    let base = RemeshDcOptions::from_aabb([[-0.5; 3], [0.5; 3]], 16, 1.0, 0.0);

    let mean_distance = |factor: f32| -> f32 {
        let options = RemeshDcOptions {
            project_back: factor,
            ..base
        };
        let mesh = remesh_narrow_band_dc(&vertices, &faces, &bvh, &options).expect("remesh");
        assert!(!mesh.vertices.is_empty());
        let total: f32 = mesh
            .vertices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|chunk| {
                bvh.closest_point([chunk[0], chunk[1], chunk[2]])
                    .unsigned_distance
            })
            .sum();
        total / (mesh.vertices.len() / 3) as f32
    };

    let none = mean_distance(0.0);
    let half = mean_distance(0.5);
    let full = mean_distance(1.0);
    assert!(none > 0.0, "the raw dual mesh must sit off the surface");
    assert!(
        half < none,
        "half projection must reduce the mean distance: {half} vs {none}"
    );
    assert!(
        full < half,
        "full projection must reduce it further: {full} vs {half}"
    );
    assert!(
        full < 1e-4,
        "full projection must land on the surface, got {full}"
    );
}

#[test]
fn band_controls_the_offset_surface() {
    let (vertices, faces) = uv_sphere(14, 18, 0.5);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build bvh");
    let base = RemeshDcOptions::from_aabb([[-0.5; 3], [0.5; 3]], 16, 1.0, 0.0);

    let mean_distance = |band: f32| -> (f32, usize) {
        let options = RemeshDcOptions { band, ..base };
        let mesh = remesh_narrow_band_dc(&vertices, &faces, &bvh, &options).expect("remesh");
        let total: f32 = mesh
            .vertices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|chunk| {
                bvh.closest_point([chunk[0], chunk[1], chunk[2]])
                    .unsigned_distance
            })
            .sum();
        (total / (mesh.vertices.len() / 3) as f32, mesh.faces.len())
    };

    // band = 0: every corner value is an unsigned distance (>= 0), so the
    // reference strict sign-change test never fires and the output is
    // empty.
    let (_, band_zero_faces) = mean_distance(0.0);
    assert_eq!(0, band_zero_faces, "band = 0 yields the empty mesh");

    // The extracted surface sits at distance eps = band * spacing.
    let spacing = base.scale / base.resolution as f32;
    let (one, one_faces) = mean_distance(1.0);
    let (two, two_faces) = mean_distance(2.0);
    assert!(one_faces > 0 && two_faces > 0);
    let eps_one = spacing;
    assert!(
        one > 0.5 * eps_one && one < 1.5 * eps_one,
        "band = 1 offset {one} not near eps {eps_one}"
    );
    assert!(
        two > one * 1.4,
        "band = 2 must sit farther out: {two} vs {one}"
    );
}

#[test]
fn remesh_is_deterministic() {
    let (vertices, faces) = uv_sphere(16, 20, 0.5);
    let options = RemeshDcOptions::from_aabb([[-0.5; 3], [0.5; 3]], 20, 1.0, 0.25);
    let first = remesh(&vertices, &faces, &options);
    let second = remesh(&vertices, &faces, &options);
    assert_eq!(first, second);
}

#[test]
fn quad_split_patterns_match_official_tables() {
    assert_eq!(QUAD_SPLIT_1_N, [0, 1, 2, 0, 2, 3]);
    assert_eq!(QUAD_SPLIT_1_P, [0, 2, 1, 0, 3, 2]);
    assert_eq!(QUAD_SPLIT_2_N, [0, 1, 3, 3, 1, 2]);
    assert_eq!(QUAD_SPLIT_2_P, [0, 3, 1, 3, 2, 1]);
}

#[test]
fn adaptive_split_matches_official_alignment_rule() {
    let flat = |points: [[f32; 3]; 4]| -> Vec<f32> {
        points.iter().flatten().copied().collect::<Vec<f32>>()
    };
    let quad = [0, 1, 2, 3];

    // Planar unit square: align0 = 1 > align1 = 0, so split 1 wins.
    // direction -1 uses the `_n` pattern, direction 1 the `_p` pattern.
    let planar = flat([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]);
    assert_eq!(
        [0, 1, 2, 0, 2, 3],
        triangulate_quad(&planar, quad, -1),
        "split 1 must win for a non-degenerate planar quad"
    );
    assert_eq!(
        [0, 2, 1, 0, 3, 2],
        triangulate_quad(&planar, quad, 1),
        "direction 1 selects the official `_p` pattern"
    );

    // Degenerate quad (all four corners coincide): align0 == align1 == 0,
    // and the strict `align0 > align1` tie chooses split 2, exactly like
    // the reference `torch.where`.
    let degenerate = flat([[0.0, 0.0, 0.0]; 4]);
    assert_eq!(
        [0, 1, 3, 3, 1, 2],
        triangulate_quad(&degenerate, quad, -1),
        "a tie chooses split 2 (`_n`)"
    );
    assert_eq!(
        [0, 3, 1, 3, 2, 1],
        triangulate_quad(&degenerate, quad, 1),
        "a tie chooses split 2 (`_p`)"
    );
}

#[test]
fn invalid_options_and_meshes_are_rejected() {
    let (vertices, faces) = uv_sphere(8, 10, 0.5);
    let valid = RemeshDcOptions::from_aabb([[-0.5; 3], [0.5; 3]], 16, 1.0, 0.0);
    let bvh = MeshBvh::build(&vertices, &faces).expect("build bvh");
    let run = |options: &RemeshDcOptions| remesh_narrow_band_dc(&vertices, &faces, &bvh, options);
    assert!(run(&valid).is_ok());

    assert!(
        run(&RemeshDcOptions {
            resolution: 1,
            ..valid
        })
        .is_err()
    );
    assert!(
        run(&RemeshDcOptions {
            resolution: MAX_GRID_SIZE_PER_AXIS + 1,
            ..valid
        })
        .is_err()
    );
    // Odd resolution above 32 fails the reference base-resolution halving.
    assert!(
        run(&RemeshDcOptions {
            resolution: 33,
            ..valid
        })
        .is_err()
    );
    assert!(
        run(&RemeshDcOptions {
            scale: 0.0,
            ..valid
        })
        .is_err()
    );
    assert!(
        run(&RemeshDcOptions {
            scale: f32::NAN,
            ..valid
        })
        .is_err()
    );
    assert!(
        run(&RemeshDcOptions {
            center: [f32::NAN, 0.0, 0.0],
            ..valid
        })
        .is_err()
    );
    // The grid cube must stay inside the finite f32 range.
    assert!(
        run(&RemeshDcOptions {
            center: [f32::MAX, 0.0, 0.0],
            scale: f32::MAX,
            ..valid
        })
        .is_err()
    );
    assert!(
        run(&RemeshDcOptions {
            band: -0.5,
            ..valid
        })
        .is_err()
    );
    assert!(
        run(&RemeshDcOptions {
            band: f32::INFINITY,
            ..valid
        })
        .is_err()
    );
    assert!(
        run(&RemeshDcOptions {
            project_back: f32::NAN,
            ..valid
        })
        .is_err()
    );
    assert!(
        run(&RemeshDcOptions {
            project_back: -0.5,
            ..valid
        })
        .is_err()
    );
    assert!(
        run(&RemeshDcOptions {
            project_back: f32::NEG_INFINITY,
            ..valid
        })
        .is_err()
    );

    // Malformed buffers are rejected before any grid work.
    assert!(remesh_narrow_band_dc(&vertices[..8], &faces, &bvh, &valid).is_err());
    assert!(remesh_narrow_band_dc(&vertices, &faces[..2], &bvh, &valid).is_err());
    assert!(remesh_narrow_band_dc(&[], &faces, &bvh, &valid).is_err());
    assert!(remesh_narrow_band_dc(&vertices, &[], &bvh, &valid).is_err());
    let mut bad_faces = faces.clone();
    bad_faces[0] = u32::MAX;
    assert!(remesh_narrow_band_dc(&vertices, &bad_faces, &bvh, &valid).is_err());
}

// ---- gated reference goldens ------------------------------------------

fn read_npy_gz_f32(path: &std::path::Path) -> Vec<f32> {
    use flate2::read::GzDecoder;
    use ndarray::Array2;
    use ndarray_npy::ReadNpyExt;

    let file = std::fs::File::open(path).expect("open fixture");
    let decoder = GzDecoder::new(std::io::BufReader::new(file));
    let array: Array2<f32> = Array2::read_npy(decoder).expect("read npy");
    array.iter().copied().collect()
}

fn read_npy_gz_u32(path: &std::path::Path) -> Vec<u32> {
    use flate2::read::GzDecoder;
    use ndarray::Array2;
    use ndarray_npy::ReadNpyExt;

    let file = std::fs::File::open(path).expect("open fixture");
    let decoder = GzDecoder::new(std::io::BufReader::new(file));
    let array: Array2<i32> = Array2::read_npy(decoder).expect("read npy");
    array.iter().map(|&value| value as u32).collect()
}

/// Order-insensitive vertex-set comparison: every golden vertex must have
/// its own computed vertex within `tolerance`. The reference vertex order
/// is a hash/index artifact, so it is not compared.
fn assert_vertex_sets_match(ours: &[f32], golden: &[f32], tolerance: f32, label: &str) {
    assert_eq!(ours.len(), golden.len(), "{label}: vertex buffer length");
    let cell = (tolerance * 2.0).max(1e-6);
    let cell_key = |point: [f32; 3]| -> (i32, i32, i32) {
        (
            (point[0] / cell).round() as i32,
            (point[1] / cell).round() as i32,
            (point[2] / cell).round() as i32,
        )
    };
    let mut buckets: FxHashMap<(i32, i32, i32), Vec<usize>> = FxHashMap::default();
    for (index, chunk) in ours.as_chunks::<3>().0.iter().enumerate() {
        buckets
            .entry(cell_key([chunk[0], chunk[1], chunk[2]]))
            .or_default()
            .push(index);
    }

    let mut used = vec![false; ours.len() / 3];
    let mut worst = 0.0f32;
    for chunk in golden.as_chunks::<3>().0 {
        let point = [chunk[0], chunk[1], chunk[2]];
        let (kx, ky, kz) = cell_key(point);
        let mut best = f32::INFINITY;
        let mut best_index = usize::MAX;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(indices) = buckets.get(&(kx + dx, ky + dy, kz + dz)) else {
                        continue;
                    };
                    for &index in indices {
                        if used[index] {
                            continue;
                        }
                        let candidate = [ours[index * 3], ours[index * 3 + 1], ours[index * 3 + 2]];
                        let distance = ((point[0] - candidate[0]).powi(2)
                            + (point[1] - candidate[1]).powi(2)
                            + (point[2] - candidate[2]).powi(2))
                        .sqrt();
                        if distance < best {
                            best = distance;
                            best_index = index;
                        }
                    }
                }
            }
        }
        assert!(
            best_index != usize::MAX && best <= tolerance,
            "{label}: no computed vertex within {tolerance} of golden {point:?} \
             (nearest unused distance {best})"
        );
        used[best_index] = true;
        worst = worst.max(best);
    }
    eprintln!("{label}: max golden/computed vertex distance {worst}");
}

/// Comparison against the reference `reference narrow-band remesh`
/// goldens produced by OR1 (`tests/fixtures/remesh/`, see
/// the reference behavior). Skips with a message when
/// the fixture directory is absent; does not fail CI without the fixtures.
#[test]
fn official_cumesh_goldens_match() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/remesh");
    if !root.is_dir() {
        eprintln!(
            "skipping official CuMesh remesh goldens: {} is absent",
            root.display()
        );
        return;
    }

    let mut compared = 0usize;
    for name in ["cube_res32", "cube_res64", "sphere_res32", "sphere_res64"] {
        let dir = root.join(name);
        if !dir.join("params.json").is_file() {
            eprintln!("skipping {name}: fixture directory is incomplete");
            continue;
        }
        let params: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("params.json")).expect("read remesh fixture params"),
        )
        .expect("parse remesh fixture params");
        let param_f32 = |key: &str| -> f32 {
            params[key]
                .as_f64()
                .unwrap_or_else(|| panic!("{name}: missing numeric param `{key}`"))
                as f32
        };
        let center: Vec<f32> = params["center"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: missing center array"))
            .iter()
            .map(|value| value.as_f64().expect("center entry") as f32)
            .collect();
        assert_eq!(3, center.len(), "{name}: center length");
        let options = RemeshDcOptions {
            center: [center[0], center[1], center[2]],
            scale: param_f32("scale"),
            resolution: params["resolution"]
                .as_u64()
                .unwrap_or_else(|| panic!("{name}: missing integer param `resolution`"))
                as u32,
            band: param_f32("band"),
            project_back: param_f32("project_back"),
        };

        let input_vertices = read_npy_gz_f32(&dir.join("input_vertices.npy.gz"));
        let input_faces = read_npy_gz_u32(&dir.join("input_faces.npy.gz"));
        let golden_vertices = read_npy_gz_f32(&dir.join("vertices.npy.gz"));
        let golden_faces = read_npy_gz_u32(&dir.join("faces.npy.gz"));

        let bvh = MeshBvh::build(&input_vertices, &input_faces).expect("build fixture bvh");
        let mesh = remesh_narrow_band_dc(&input_vertices, &input_faces, &bvh, &options)
            .unwrap_or_else(|error| panic!("{name}: remesh failed: {error}"));

        // Exact topology parity: the reference quad count is `faces / 6`.
        assert_eq!(
            golden_vertices.len(),
            mesh.vertices.len(),
            "{name}: vertex count"
        );
        assert_eq!(golden_faces.len(), mesh.faces.len(), "{name}: face count");
        assert_eq!(
            0,
            mesh.faces.len() % 6,
            "{name}: two triangles per official quad"
        );

        assert_vertex_sets_match(&mesh.vertices, &golden_vertices, 1e-4, name);

        let golden_volume = signed_volume_parts(&golden_vertices, &golden_faces);
        let volume = signed_volume(&mesh);
        assert!(golden_volume > 0.0, "{name}: golden winding is outward");
        assert!(
            (volume - golden_volume).abs() <= 1e-4 * golden_volume.abs().max(1.0),
            "{name}: volume {volume} vs golden {golden_volume}"
        );
        compared += 1;
    }
    assert!(compared > 0, "no official remesh goldens were compared");
}

/// Regression for the narrow-band cutoff boundary: rounding `eps + threshold`
/// or its square can prune a point whose queried distance still satisfies
/// `|distance - eps| < threshold`. The constants come from an f32 search for
/// a squared distance one ULP above `(eps + threshold)^2` whose square root
/// still passes the strict filter.
#[test]
fn narrow_band_cutoff_keeps_boundary_distance() {
    let eps = 6.800_295e12_f32;
    let threshold = 9.954_804e11_f32;
    let old_cutoff = eps + threshold;
    let old_sq = old_cutoff * old_cutoff;
    let boundary_sq = f32::from_bits(old_sq.to_bits() + 1);
    let boundary_distance = boundary_sq.sqrt();
    assert!(
        (boundary_distance - eps).abs() < threshold,
        "boundary distance must pass the exact narrow-band filter"
    );
    assert!(
        boundary_sq > old_sq,
        "old cutoff squared must reject the boundary distance"
    );

    let cutoff = narrow_band_cutoff(eps, threshold);
    assert!(cutoff.is_finite());
    assert!(
        boundary_sq <= cutoff * cutoff,
        "new cutoff must admit the boundary squared distance"
    );
}

#[test]
fn narrow_band_cutoff_saturates_and_rounds_up() {
    assert_eq!(narrow_band_cutoff(f32::MAX, f32::MAX), f32::MAX);
    let cutoff = narrow_band_cutoff(0.0, 1.0);
    assert!(cutoff.is_finite());
    assert!(cutoff >= 1.0);
}
