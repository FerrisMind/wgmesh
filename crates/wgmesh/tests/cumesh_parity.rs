mod common;

use common::{
    assert_caches, assert_valid_mesh, cpu_ctx, cube, grid, mesh_from, populate_caches, square,
    tetra, torus,
};
use wgmesh::{
    Backend, FillHolesOptions, GpuContext, Mesh, RemoveDegenerateOptions,
    RemoveSmallComponentsOptions, SimplifyOptions, WgMeshError,
};

fn assert_finite_and_unit(geometry: &wgmesh::Geometry, label: &str) {
    for (face_id, normal) in geometry.face_normals().iter().enumerate() {
        assert!(
            normal.iter().all(|coordinate| coordinate.is_finite()),
            "{label}: face {face_id} normal is not finite: {normal:?}"
        );
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        assert!(
            (length - 1.0).abs() < 1e-4,
            "{label}: face {face_id} normal is not unit: {normal:?} (length {length})"
        );
    }
    for (vertex, normal) in geometry.vertex_normals().iter().enumerate() {
        assert!(
            normal.iter().all(|coordinate| coordinate.is_finite()),
            "{label}: vertex {vertex} normal is not finite: {normal:?}"
        );
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        assert!(
            (length - 1.0).abs() < 1e-4,
            "{label}: vertex {vertex} normal is not unit: {normal:?} (length {length})"
        );
    }
}

#[test]
fn cumesh_remove_duplicate_faces_first_occurrence_and_order() {
    let ctx = cpu_ctx();
    let vertices: Vec<f32> = (0..6).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let faces = [3u32, 4, 5, 0, 1, 2, 5, 4, 3];
    let mut mesh = mesh_from(&ctx, &vertices, &faces);

    mesh.remove_duplicate_faces()
        .expect("remove_duplicate_faces failed");
    let data = assert_valid_mesh(&mut mesh);
    assert_eq!(data.as_flat_faces(), &[3, 4, 5, 0, 1, 2]);
    assert_eq!(data.as_flat_vertices(), vertices.as_slice());
}

#[test]
fn cumesh_fill_holes_three_edge_loop_centroid_fan() {
    let ctx = cpu_ctx();
    let vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0u32, 1, 2];
    let mut mesh = mesh_from(&ctx, &vertices, &faces);

    mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(10.0))
        .expect("fill_holes failed");
    let data = assert_valid_mesh(&mut mesh);
    assert_eq!(data.num_vertices(), 4);
    assert_eq!(data.num_faces(), 4);
    assert_eq!(
        data.positions(),
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 0.0],
        ]
    );
    assert_eq!(data.faces(), &[[0, 1, 2], [1, 0, 3], [2, 0, 3], [2, 1, 3]]);
}

#[test]
fn cumesh_fill_holes_square_fan_order() {
    let ctx = cpu_ctx();
    let (vertices, faces) = square();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);

    mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(10.0))
        .expect("fill_holes failed");
    let data = assert_valid_mesh(&mut mesh);
    assert_eq!(data.num_vertices(), 5);
    assert_eq!(data.num_faces(), 6);
    assert_eq!(
        &data.positions()[..4],
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    );
    assert_eq!(data.positions()[4], [0.5, 0.5, 0.0]);
    assert_eq!(
        data.faces(),
        &[
            [0, 1, 2],
            [0, 2, 3],
            [1, 0, 4],
            [3, 0, 4],
            [2, 1, 4],
            [3, 2, 4],
        ]
    );
}

#[test]
fn cumesh_fill_holes_perimeter_is_strict_less_than() {
    let ctx = cpu_ctx();
    let (vertices, faces) = square();

    let mut equal_perimeter = mesh_from(&ctx, &vertices, &faces);
    equal_perimeter
        .fill_holes(FillHolesOptions::default().with_max_hole_perimeter(4.0))
        .expect("fill_holes failed");
    let data = assert_valid_mesh(&mut equal_perimeter);
    assert_eq!(data.num_vertices(), 4);
    assert_eq!(data.num_faces(), 2);
    assert_eq!(data.as_flat_vertices(), vertices.as_slice());
    assert_eq!(data.as_flat_faces(), faces.as_slice());

    let mut above_perimeter = mesh_from(&ctx, &vertices, &faces);
    above_perimeter
        .fill_holes(FillHolesOptions::default().with_max_hole_perimeter(4.001))
        .expect("fill_holes failed");
    let data = assert_valid_mesh(&mut above_perimeter);
    assert_eq!(data.num_vertices(), 5);
    assert_eq!(data.num_faces(), 6);
}

#[test]
fn cumesh_remove_degenerate_faces_threshold() {
    let ctx = cpu_ctx();

    // Repeated-index face is dropped.
    let mut repeated = mesh_from(
        &ctx,
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        &[0, 0, 1],
    );
    repeated
        .remove_degenerate_faces(RemoveDegenerateOptions::default())
        .expect("remove_degenerate_faces failed");
    let data = assert_valid_mesh(&mut repeated);
    assert_eq!(data.num_vertices(), 0);
    assert_eq!(data.num_faces(), 0);

    // Collinear face has zero area and is dropped at defaults.
    let mut collinear = mesh_from(
        &ctx,
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        &[0, 1, 2],
    );
    collinear
        .remove_degenerate_faces(RemoveDegenerateOptions::default())
        .expect("remove_degenerate_faces failed");
    assert!(assert_valid_mesh(&mut collinear).is_empty());

    // Absolute threshold cap: area 2.5e-26 < 1e-24 is dropped.
    let mut tiny = mesh_from(
        &ctx,
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 1e-25, 0.0],
        &[0, 1, 2],
    );
    tiny.remove_degenerate_faces(RemoveDegenerateOptions::default())
        .expect("remove_degenerate_faces failed");
    assert!(assert_valid_mesh(&mut tiny).is_empty());

    // Just above the absolute cap is kept (height 1e-22 gives area 5e-23).
    let kept_vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 1e-22, 0.0];
    let mut kept = mesh_from(&ctx, &kept_vertices, &[0, 1, 2]);
    kept.remove_degenerate_faces(RemoveDegenerateOptions::default())
        .expect("remove_degenerate_faces failed");
    let data = assert_valid_mesh(&mut kept);
    assert_eq!(data.as_flat_vertices(), kept_vertices.as_slice());
    assert_eq!(data.as_flat_faces(), &[0, 1, 2]);

    // Equality with the effective threshold is kept; below it is dropped.
    let equality_vertices = [
        0.0f32, 0.0, 0.0, // 0: face 0, area 1.0
        2.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        10.0, 0.0, 0.0, // 3: face 1, area 0.5
        11.0, 0.0, 0.0, // 4
        10.5, 1.0, 0.0, // 5
    ];
    let mut equality = mesh_from(&ctx, &equality_vertices, &[0, 1, 2, 3, 4, 5]);
    equality
        .remove_degenerate_faces(
            RemoveDegenerateOptions::default()
                .with_abs_thresh(1.0)
                .with_rel_thresh(1.0),
        )
        .expect("remove_degenerate_faces failed");
    let data = assert_valid_mesh(&mut equality);
    assert_eq!(data.num_vertices(), 3);
    assert_eq!(
        data.as_flat_vertices(),
        &equality_vertices[..9],
        "face with area == threshold must be kept"
    );
    assert_eq!(data.as_flat_faces(), &[0, 1, 2]);
}

#[test]
fn cumesh_remove_non_manifold_faces_keeps_first_two() {
    let ctx = cpu_ctx();
    let vertices: Vec<f32> = (0..5).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let faces = [0u32, 1, 2, 0, 1, 3, 0, 1, 4];
    let mut mesh = mesh_from(&ctx, &vertices, &faces);

    mesh.remove_non_manifold_faces()
        .expect("remove_non_manifold_faces failed");
    let data = assert_valid_mesh(&mut mesh);
    assert_eq!(data.num_vertices(), 4);
    assert_eq!(
        data.as_flat_vertices(),
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0]
    );
    assert_eq!(data.as_flat_faces(), &[0, 1, 2, 0, 1, 3]);
}

#[test]
fn cumesh_repair_non_manifold_corner_order() {
    let ctx = cpu_ctx();
    let vertices: Vec<f32> = (0..6).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let faces = [0u32, 1, 2, 1, 0, 3, 2, 0, 4, 0, 2, 5];
    let mut mesh = mesh_from(&ctx, &vertices, &faces);

    mesh.repair_non_manifold_edges()
        .expect("repair_non_manifold_edges failed");
    let data = assert_valid_mesh(&mut mesh);
    assert_eq!(data.num_vertices(), 10);
    assert_eq!(data.num_faces(), 4);
    let expected_old = [0u32, 1, 2, 3, 2, 0, 4, 0, 2, 5];
    for (new_index, &old_index) in expected_old.iter().enumerate() {
        assert_eq!(
            data.positions()[new_index],
            [old_index as f32, 0.0, 0.0],
            "vertex {new_index} does not point at old vertex {old_index}"
        );
    }
    assert_eq!(data.faces(), &[[0, 1, 2], [1, 0, 3], [4, 5, 6], [7, 8, 9]]);
}

#[test]
fn cumesh_small_components_use_manifold_adjacency() {
    let ctx = cpu_ctx();

    // T09: the two triangles share only vertex 2, so they are separate
    // manifold components; areas 0.5 and 0.05 with min_area 0.25 keep only
    // the first triangle.
    let vertices = [
        0.0f32, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        1.0, 1.0, 0.0, // 3
        1.0, 1.1, 0.0, // 4
    ];
    let mut split = mesh_from(&ctx, &vertices, &[0, 1, 2, 2, 3, 4]);
    split
        .remove_small_connected_components(
            RemoveSmallComponentsOptions::default().with_min_area(0.25),
        )
        .expect("remove_small_connected_components failed");
    let data = assert_valid_mesh(&mut split);
    assert_eq!(data.num_vertices(), 3);
    assert_eq!(data.as_flat_vertices(), &vertices[..9]);
    assert_eq!(data.as_flat_faces(), &[0, 1, 2]);

    // T10: keep condition is `>=`, so an area equal to min_area is kept.
    let triangle_vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let mut equal_area = mesh_from(&ctx, &triangle_vertices, &[0, 1, 2]);
    equal_area
        .remove_small_connected_components(
            RemoveSmallComponentsOptions::default().with_min_area(0.5),
        )
        .expect("remove_small_connected_components failed");
    let data = assert_valid_mesh(&mut equal_area);
    assert_eq!(data.num_vertices(), 3);
    assert_eq!(data.as_flat_vertices(), triangle_vertices.as_slice());
    assert_eq!(data.as_flat_faces(), &[0, 1, 2]);
}

#[test]
fn cumesh_unify_orientations_anchor() {
    let ctx = cpu_ctx();

    // T12: isolated triangle negative signed volume is not flipped.
    let triangle_vertices = [0.0f32, 0.0, -1.0, 1.0, 0.0, -1.0, 0.0, 1.0, -1.0];
    let mut isolated = mesh_from(&ctx, &triangle_vertices, &[0, 1, 2]);
    isolated
        .unify_face_orientations()
        .expect("unify_face_orientations failed");
    let data = assert_valid_mesh(&mut isolated);
    assert_eq!(data.as_flat_vertices(), triangle_vertices.as_slice());
    assert_eq!(data.as_flat_faces(), &[0, 1, 2]);

    // T13: consistently inward closed tetrahedron keeps the minimum-face
    // anchor winding; no volume normalization is applied.
    let tetra_vertices = [
        0.0f32, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        0.0, 0.0, 1.0, // 3
    ];
    let inward_faces = [0u32, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2];
    let mut inward = mesh_from(&ctx, &tetra_vertices, &inward_faces);
    inward
        .unify_face_orientations()
        .expect("unify_face_orientations failed");
    let data = assert_valid_mesh(&mut inward);
    assert_eq!(data.as_flat_vertices(), tetra_vertices.as_slice());
    assert_eq!(data.as_flat_faces(), inward_faces.as_slice());
}

#[test]
fn simplify_reaches_target_on_grid_and_stays_valid() {
    let ctx = cpu_ctx();
    let (vertices, faces) = grid(4);
    let initial_faces = faces.len() / 3;
    assert_eq!(initial_faces, 32);

    for target in [1usize, 10usize] {
        let mut mesh = mesh_from(&ctx, &vertices, &faces);
        mesh.simplify(SimplifyOptions::default().with_target_faces(target))
            .expect("simplify failed");
        let face_count = mesh.num_faces();
        assert!(
            face_count > 0 && face_count <= target,
            "target {target} produced {face_count} faces"
        );
        assert!(face_count < initial_faces);
        let data = assert_valid_mesh(&mut mesh);
        assert!(
            data.positions()
                .iter()
                .all(|position| position.iter().all(|coordinate| coordinate.is_finite()))
        );
        assert!(
            data.faces()
                .iter()
                .flatten()
                .all(|&index| (index as usize) < data.num_vertices())
        );
    }
}

#[test]
fn simplify_noop_preserves_unreferenced_vertices_and_order() {
    let ctx = cpu_ctx();
    let vertices = [
        0.0f32, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        9.0, 9.0, 9.0, // 3 unreferenced
    ];
    let faces = [2u32, 1, 0];
    let options = [
        SimplifyOptions::default().with_target_faces(10),
        SimplifyOptions::default().with_target_faces(1),
        SimplifyOptions::default(),
    ];

    for options in options {
        let mut mesh = mesh_from(&ctx, &vertices, &faces);
        mesh.simplify(options).expect("simplify no-op failed");
        let data = assert_valid_mesh(&mut mesh);
        assert_eq!(data.num_vertices(), 4);
        assert_eq!(data.num_faces(), 1);
        assert_eq!(data.as_flat_vertices(), vertices.as_slice());
        assert_eq!(data.as_flat_faces(), faces.as_slice());
    }
}

#[test]
fn cube_geometry_connectivity_invariants() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    let data = assert_valid_mesh(&mut mesh);
    assert_eq!(data.num_vertices(), 8);
    assert_eq!(data.num_faces(), 12);

    let geometry = match mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("geometry failed: {err}"),
    };
    assert_eq!(geometry.face_areas().len(), 12);
    for (face_id, &area) in geometry.face_areas().iter().enumerate() {
        assert!(
            (area - 0.5).abs() < 1e-6,
            "cube face {face_id} area {area} != 0.5"
        );
    }
    assert_finite_and_unit(&geometry, "cube");

    let connectivity = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("connectivity failed: {err}"),
    };
    let edges = connectivity.num_edges();
    assert_eq!(edges, 18);
    assert_eq!(connectivity.num_boundaries(), 0);
    assert_eq!(connectivity.num_boundary_loops(), 0);
    assert_eq!(connectivity.num_face_components(), 1);
    assert_eq!(connectivity.manifold_face_adj().len(), 18);
    assert_eq!(connectivity.manifold_bound_adj().len(), 0);
    assert!(connectivity.vert_is_manifold().iter().all(|&value| value));
    assert!(connectivity.vert_is_boundary().iter().all(|&value| !value));
    assert!(
        connectivity
            .face_components()
            .ids()
            .iter()
            .all(|&id| id == 0)
    );
    assert_eq!(connectivity.boundary_components().count(), 0);
    assert_eq!(
        data.num_vertices() as isize - edges as isize + data.num_faces() as isize,
        2,
        "cube must satisfy V - E + F = 2"
    );
    for (face_id, row) in connectivity.edge2face().rows().enumerate() {
        assert_eq!(
            row.len(),
            2,
            "closed cube edge {face_id} must have two incident faces"
        );
    }
}

#[test]
fn torus_connectivity_components_and_euler() {
    let ctx = cpu_ctx();
    let (vertices, faces) = torus();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    let data = assert_valid_mesh(&mut mesh);
    let vertex_count = data.num_vertices();
    let face_count = data.num_faces();
    assert_eq!(vertex_count, 96);
    assert_eq!(face_count, 192);

    let geometry = match mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("geometry failed: {err}"),
    };
    assert_finite_and_unit(&geometry, "torus");
    assert!(
        geometry
            .face_areas()
            .iter()
            .all(|&area| area.is_finite() && area > 0.0)
    );

    let connectivity = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("connectivity failed: {err}"),
    };
    let edges = connectivity.num_edges();
    assert_eq!(connectivity.num_face_components(), 1);
    assert_eq!(connectivity.num_boundaries(), 0);
    assert_eq!(connectivity.num_boundary_loops(), 0);
    assert_eq!(connectivity.num_boundary_components(), 0);
    assert_eq!(connectivity.manifold_face_adj().len(), edges);
    assert_eq!(connectivity.manifold_bound_adj().len(), 0);
    assert!(connectivity.vert_is_manifold().iter().all(|&value| value));
    assert!(connectivity.vert_is_boundary().iter().all(|&value| !value));
    assert!(
        connectivity
            .face_components()
            .ids()
            .iter()
            .all(|&id| id == 0)
    );
    assert_eq!(
        vertex_count as isize - edges as isize + face_count as isize,
        0,
        "torus must satisfy V - E + F = 0"
    );
    for (edge_id, row) in connectivity.edge2face().rows().enumerate() {
        assert_eq!(
            row.len(),
            2,
            "closed torus edge {edge_id} must have two incident faces"
        );
    }
}

fn run_hostile_pipeline(mesh: &mut Mesh) {
    let _ = assert_valid_mesh(mesh);
    mesh.remove_duplicate_faces()
        .expect("remove_duplicate_faces failed");
    let _ = assert_valid_mesh(mesh);
    mesh.remove_degenerate_faces(RemoveDegenerateOptions::default())
        .expect("remove_degenerate_faces failed");
    let _ = assert_valid_mesh(mesh);
    mesh.remove_non_manifold_faces()
        .expect("remove_non_manifold_faces failed");
    let _ = assert_valid_mesh(mesh);
    mesh.repair_non_manifold_edges()
        .expect("repair_non_manifold_edges failed");
    let _ = assert_valid_mesh(mesh);
    mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(1.0))
        .expect("fill_holes failed");
    let _ = assert_valid_mesh(mesh);
    mesh.remove_small_connected_components(RemoveSmallComponentsOptions::default())
        .expect("remove_small_connected_components failed");
    let _ = assert_valid_mesh(mesh);
    mesh.unify_face_orientations()
        .expect("unify_face_orientations failed");
    let _ = assert_valid_mesh(mesh);
    mesh.simplify(SimplifyOptions::default().with_target_faces(1))
        .expect("simplify failed");
    let _ = assert_valid_mesh(mesh);
    mesh.remove_unreferenced_vertices()
        .expect("remove_unreferenced_vertices failed");
    let _ = assert_valid_mesh(mesh);
    let mask = vec![true; mesh.num_faces()];
    mesh.remove_faces(&mask).expect("remove_faces failed");
    assert!(assert_valid_mesh(mesh).is_empty());
}

#[test]
fn hostile_mesh_pipeline_never_panics_or_leaves_invalid_indices() {
    let ctx = cpu_ctx();

    let mut empty = mesh_from(&ctx, &[], &[]);
    run_hostile_pipeline(&mut empty);

    // Duplicate, rotated duplicate, repeated-index, non-manifold fan and
    // unreferenced vertices built on top of a valid tetrahedron.
    let (mut vertices, mut faces) = tetra();
    vertices.extend_from_slice(&[
        2.0, 0.0, 0.0, // 4
        0.0, 2.0, 0.0, // 5
        0.0, 0.0, 2.0, // 6
        9.0, 9.0, 9.0, // 7 unreferenced
    ]);
    faces.extend_from_slice(&[
        0, 2, 1, // duplicate of tetra face 0
        1, 0, 2, // rotated unordered duplicate
        0, 0, 1, // repeated index
        0, 1, 4, 0, 1, 5, 0, 1, 6, // non-manifold fan
        3, 4, 5, // separate component
    ]);
    let mut mixed = mesh_from(&ctx, &vertices, &faces);
    run_hostile_pipeline(&mut mixed);

    // Disjoint triangle soup with worn triangles.
    let soup_vertices = [
        0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 5.0, 5.0, 6.0, 5.0, 5.0, 5.0, 6.0, 5.0,
    ];
    let soup_faces = [0u32, 1, 2, 0, 2, 1, 0, 0, 0, 3, 4, 5, 5, 4, 3];
    let mut soup = mesh_from(&ctx, &soup_vertices, &soup_faces);
    run_hostile_pipeline(&mut soup);

    // Invalid inputs are rejected with errors; valid ops never error.
    assert!(matches!(
        Mesh::from_cpu(
            &ctx,
            &[0.0, 0.0, 0.0, f32::NAN, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[0, 1, 2],
        ),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        Mesh::from_cpu(
            &ctx,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[0, 1, 3],
        ),
        Err(WgMeshError::IndexOutOfBounds { index: 3, len: 3 })
    ));
    assert!(matches!(
        Mesh::from_cpu(
            &ctx,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[0, 1],
        ),
        Err(WgMeshError::InvalidInput(_))
    ));

    let (cube_vertices, cube_faces) = cube();
    let mut mesh = mesh_from(&ctx, &cube_vertices, &cube_faces);
    let before_errors = assert_valid_mesh(&mut mesh);
    assert!(matches!(
        mesh.remove_faces(&[false]),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.simplify(SimplifyOptions::default().with_target_faces(0)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(-1.0)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.remove_degenerate_faces(RemoveDegenerateOptions::default().with_abs_thresh(-1.0)),
        Err(WgMeshError::InvalidInput(_))
    ));
    assert!(matches!(
        mesh.remove_small_connected_components(
            RemoveSmallComponentsOptions::default().with_min_area(-1.0)
        ),
        Err(WgMeshError::InvalidInput(_))
    ));
    // Rejected operations leave the mesh valid and unchanged.
    let after_errors = assert_valid_mesh(&mut mesh);
    assert_eq!(after_errors, before_errors);
}

fn run_cached_op<F>(ctx: &GpuContext, label: &str, vertices: &[f32], faces: &[u32], op: F)
where
    F: FnOnce(&mut Mesh) -> wgmesh::Result<wgmesh::OpStats>,
{
    let mut mesh = mesh_from(ctx, vertices, faces);
    assert_caches(&mesh, false, false);
    populate_caches(&mut mesh);
    assert_caches(&mesh, true, true);

    let stats = match op(&mut mesh) {
        Ok(stats) => stats,
        Err(err) => panic!("{label} failed: {err}"),
    };
    assert_eq!(stats.backend(), Backend::Cpu, "{label}: backend");
    assert_eq!(stats.adapter_name(), None, "{label}: adapter");
    assert_eq!(stats.stages(), 1, "{label}: stages");
    assert_eq!(stats.dispatches(), 0, "{label}: dispatches");
    assert_caches(&mesh, false, false);

    let data = assert_valid_mesh(&mut mesh);
    assert_caches(&mesh, true, true);
    let geometry = match mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("{label}: geometry recompute failed: {err}"),
    };
    let connectivity = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("{label}: connectivity recompute failed: {err}"),
    };
    assert_eq!(geometry.face_areas().len(), data.num_faces(), "{label}");
    assert_eq!(geometry.face_normals().len(), data.num_faces(), "{label}");
    assert_eq!(
        geometry.vertex_normals().len(),
        data.num_vertices(),
        "{label}"
    );
    assert_eq!(connectivity.face2edge().len(), data.num_faces(), "{label}");
    assert_eq!(
        connectivity.vert2face().len(),
        data.num_vertices(),
        "{label}"
    );
}

#[test]
fn facade_pipeline_after_each_cleanup_keeps_valid_caches() {
    let ctx = cpu_ctx();

    let (cube_vertices, cube_faces) = cube();
    run_cached_op(&ctx, "simplify", &cube_vertices, &cube_faces, |mesh| {
        mesh.simplify(SimplifyOptions::default().with_target_faces(6))
    });

    let (square_vertices, square_faces) = square();
    run_cached_op(
        &ctx,
        "remove_faces",
        &square_vertices,
        &square_faces,
        |mesh| mesh.remove_faces(&[false, true]),
    );

    let mut with_extra = square_vertices.clone();
    with_extra.extend_from_slice(&[9.0, 9.0, 9.0]);
    run_cached_op(
        &ctx,
        "remove_unreferenced_vertices",
        &with_extra,
        &square_faces,
        Mesh::remove_unreferenced_vertices,
    );

    let mut duplicate_faces = square_faces.clone();
    duplicate_faces.extend_from_slice(&[0, 1, 2]);
    run_cached_op(
        &ctx,
        "remove_duplicate_faces",
        &square_vertices,
        &duplicate_faces,
        Mesh::remove_duplicate_faces,
    );

    let mut degenerate_faces = square_faces.clone();
    degenerate_faces.extend_from_slice(&[0, 0, 1]);
    run_cached_op(
        &ctx,
        "remove_degenerate_faces",
        &square_vertices,
        &degenerate_faces,
        |mesh| mesh.remove_degenerate_faces(RemoveDegenerateOptions::default()),
    );

    let triangle_vertices = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    run_cached_op(&ctx, "fill_holes", &triangle_vertices, &[0, 1, 2], |mesh| {
        mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(10.0))
    });

    let non_manifold_vertices: Vec<f32> = (0..5).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let non_manifold_faces = [0u32, 1, 2, 0, 1, 3, 0, 1, 4];
    run_cached_op(
        &ctx,
        "repair_non_manifold_edges",
        &non_manifold_vertices,
        &non_manifold_faces,
        Mesh::repair_non_manifold_edges,
    );
    run_cached_op(
        &ctx,
        "remove_non_manifold_faces",
        &non_manifold_vertices,
        &non_manifold_faces,
        Mesh::remove_non_manifold_faces,
    );

    let component_vertices = [
        0.0f32, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        1.0, 1.0, 0.0, // 3
        1.0, 1.1, 0.0, // 4
    ];
    run_cached_op(
        &ctx,
        "remove_small_connected_components",
        &component_vertices,
        &[0, 1, 2, 2, 3, 4],
        |mesh| {
            mesh.remove_small_connected_components(
                RemoveSmallComponentsOptions::default().with_min_area(0.25),
            )
        },
    );

    let unify_vertices = [
        0.0f32, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        0.0, 0.0, 1.0, // 3
    ];
    run_cached_op(
        &ctx,
        "unify_face_orientations",
        &unify_vertices,
        &[0, 1, 2, 0, 1, 3],
        Mesh::unify_face_orientations,
    );
}
