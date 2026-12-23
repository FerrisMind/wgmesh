use super::*;
use crate::MeshData;
use crate::connectivity;

fn mesh(positions: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> MeshData {
    MeshData::new(positions, faces).expect("test mesh should be valid")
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

fn assert_close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < 1e-6,
        "expected {expected}, got {actual}"
    );
}

fn assert_vec3_close(actual: [f32; 3], expected: [f32; 3]) {
    for axis in 0..3 {
        assert_close(actual[axis], expected[axis]);
    }
}

#[test]
fn face_area_matches_cumesh_half_cross() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    );
    let geometry = compute(&data).expect("mesh is valid");
    let areas = geometry.face_areas();

    assert_eq!(areas.len(), 2);
    assert_close(areas[0], 3.0);
    assert_close(areas[1], 0.5 * 2.0_f32.sqrt());
}

#[test]
fn face_normals_are_unit_ccw() {
    let xy = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    );
    let xy_geometry = compute(&xy).expect("mesh is valid");
    assert_vec3_close(xy_geometry.face_normals()[0], [0.0, 0.0, 1.0]);
    assert_close(
        xy_geometry.face_normals()[0]
            .iter()
            .map(|component| component * component)
            .sum::<f32>()
            .sqrt(),
        1.0,
    );

    let yz = mesh(
        vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![[0, 1, 2]],
    );
    let yz_geometry = compute(&yz).expect("mesh is valid");
    assert_vec3_close(yz_geometry.face_normals()[0], [1.0, 0.0, 0.0]);
}

#[test]
fn vertex_normals_are_area_weighted_and_normalized() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 3.0],
        ],
        vec![[0, 1, 2], [0, 3, 1]],
    );
    let geometry = compute(&data).expect("mesh is valid");
    let expected = [0.0, 3.0 / 10.0_f32.sqrt(), 1.0 / 10.0_f32.sqrt()];

    assert_vec3_close(geometry.vertex_normals()[0], expected);
    assert_vec3_close(geometry.vertex_normals()[1], expected);
    assert_vec3_close(geometry.vertex_normals()[2], [0.0, 0.0, 1.0]);
    assert_vec3_close(geometry.vertex_normals()[3], [0.0, 1.0, 0.0]);
    let normal = geometry.vertex_normals()[0];
    assert_close(
        (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt(),
        1.0,
    );
}

#[test]
fn isolated_vertex_normal_is_zero() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 5.0, 5.0],
        ],
        vec![[0, 1, 2]],
    );
    let geometry = compute(&data).expect("mesh is valid");

    assert_eq!(geometry.vertex_normals()[3], [0.0, 0.0, 0.0]);
    assert_vec3_close(geometry.vertex_normals()[0], [0.0, 0.0, 1.0]);
}

#[test]
fn degenerate_face_geometry_is_zero_not_nan() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [0, 0, 3]],
    );
    let geometry = compute(&data).expect("mesh is valid");

    assert_eq!(geometry.face_areas(), &[0.0, 0.0]);
    assert_eq!(geometry.face_normals(), &[[0.0; 3], [0.0; 3]]);
    assert_eq!(
        geometry.vertex_normals(),
        &[[0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]]
    );
    assert!(geometry.face_areas().iter().all(|area| area.is_finite()));
    assert!(
        geometry
            .face_normals()
            .iter()
            .all(|normal| normal.iter().all(|component| component.is_finite()))
    );
    assert!(
        geometry
            .vertex_normals()
            .iter()
            .all(|normal| normal.iter().all(|component| component.is_finite()))
    );
}

#[test]
fn canceling_vertex_normals_fall_back_to_first_face_direction() {
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        vec![[0, 1, 2], [0, 2, 1]],
    );
    let geometry = compute(&data).expect("mesh is valid");

    assert_vec3_close(geometry.face_normals()[0], [0.0, 0.0, 1.0]);
    assert_vec3_close(geometry.face_normals()[1], [0.0, 0.0, -1.0]);
    for normal in geometry.vertex_normals() {
        assert_vec3_close(*normal, [0.0, 0.0, 1.0]);
    }
}

#[test]
fn geometry_lengths_match_mesh() {
    let data = cube();
    let geometry = compute(&data).expect("cube is valid");

    assert_eq!(geometry.face_areas().len(), data.num_faces());
    assert_eq!(geometry.face_normals().len(), data.num_faces());
    assert_eq!(geometry.vertex_normals().len(), data.num_vertices());

    let empty = compute(&MeshData::default()).expect("empty mesh is valid");
    assert!(empty.face_areas().is_empty());
    assert!(empty.face_normals().is_empty());
    assert!(empty.vertex_normals().is_empty());
}

#[test]
fn geometry_compute_with_cached_connectivity_matches_convenience() {
    let data = cube();
    let connectivity = connectivity::compute(&data).expect("cube is valid");
    let convenience = compute(&data).expect("cube is valid");
    let cached = compute_with_connectivity(&data, &connectivity).expect("cache matches cube");

    assert_eq!(convenience, cached);

    let other = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    );
    let other_connectivity = connectivity::compute(&other).expect("triangle is valid");
    let mismatch = compute_with_connectivity(&data, &other_connectivity);
    assert!(matches!(mismatch, Err(WgMeshError::InternalError(_))));
}

#[test]
fn backend_constructor_accepts_parts() {
    let geometry = Geometry::new(
        vec![1.5, 2.5],
        vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    )
    .expect("matching lengths are valid");

    assert_eq!(geometry.face_areas(), &[1.5, 2.5]);
    assert_eq!(geometry.face_normals(), &[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]);
    assert_eq!(
        geometry.vertex_normals(),
        &[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    );
}

#[test]
fn backend_constructor_rejects_mismatched_face_lengths() {
    let err = Geometry::new(vec![1.0, 2.0], vec![[0.0, 0.0, 1.0]], Vec::new())
        .expect_err("face areas and normals must have equal length");
    assert!(matches!(err, WgMeshError::InvalidInput(_)));
    assert!(err.to_string().contains("face areas"));
}

#[test]
fn backend_constructor_accepts_empty() {
    let geometry =
        Geometry::new(Vec::new(), Vec::new(), Vec::new()).expect("empty geometry is valid");
    assert!(geometry.face_areas().is_empty());
    assert!(geometry.face_normals().is_empty());
    assert!(geometry.vertex_normals().is_empty());
    assert_eq!(geometry, Geometry::default());
}

#[test]
fn backend_constructor_matches_computed_geometry() {
    let data = cube();
    let computed = compute(&data).expect("cube is valid");
    let rebuilt = Geometry::new(
        computed.face_areas().to_vec(),
        computed.face_normals().to_vec(),
        computed.vertex_normals().to_vec(),
    )
    .expect("computed parts are valid backend input");

    assert_eq!(rebuilt, computed);
}
