#![cfg(feature = "uvunwrap")]

use std::error::Error as _;

use wgmesh_core::{UvUnwrapData, WgMeshError};
use wgmesh_uv::{Density, Options, Packing, uv_unwrap_uvunwrap};

fn assert_preserves_uvunwrap_source(error: &WgMeshError) -> &uvunwrap::Error {
    error
        .source()
        .expect("uvunwrap error must be preserved as source")
        .downcast_ref::<uvunwrap::Error>()
        .expect("source must downcast to uvunwrap::Error")
}

fn square() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let faces = vec![[0, 1, 2], [0, 2, 3]];
    (vertices, faces)
}

fn tetrahedron() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let vertices = vec![
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    let faces = vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
    (vertices, faces)
}

fn assert_valid_mapping(input: &[[f32; 3]], input_faces: &[[u32; 3]], data: &UvUnwrapData) {
    assert_eq!(data.faces().len(), input_faces.len());
    assert_eq!(data.vertices().len(), data.uvs().len());
    let mapping = data
        .vmapping()
        .expect("uvunwrap backend always returns a mapping");
    assert_eq!(mapping.len(), data.vertices().len());
    assert!(!mapping.is_empty());
    for (i, &source) in mapping.iter().enumerate() {
        assert!((source as usize) < input.len());
        assert_eq!(data.vertices()[i], input[source as usize]);
    }
    for uv in data.uvs() {
        assert!(uv.iter().all(|value| value.is_finite()));
    }
    for face in data.faces() {
        for &index in face {
            assert!((index as usize) < data.vertices().len());
        }
    }
    assert!(data.chart_count() >= 1);
    assert!(data.atlas_width() > 0);
    assert!(data.atlas_height() > 0);
    assert!(data.atlas_width() <= 1024);
    assert!(data.atlas_height() <= 1024);
}

#[test]
fn square_produces_valid_uv_unwrap_data() {
    let (vertices, faces) = square();
    let data = uv_unwrap_uvunwrap(&vertices, &faces, Options::default())
        .expect("square unwrap should succeed");
    assert_valid_mapping(&vertices, &faces, &data);
    assert_eq!(data.faces().len(), 2);
    assert!(data.chart_count() <= 2);
}

#[test]
fn tetrahedron_produces_valid_uv_unwrap_data() {
    let (vertices, faces) = tetrahedron();
    let data = uv_unwrap_uvunwrap(&vertices, &faces, Options::default())
        .expect("tetrahedron unwrap should succeed");
    assert_valid_mapping(&vertices, &faces, &data);
    assert_eq!(data.faces().len(), 4);
}

#[test]
fn repeated_calls_are_identical() {
    let (vertices, faces) = square();
    let options = Options::default();
    let first = uv_unwrap_uvunwrap(&vertices, &faces, options).expect("first call");
    let second = uv_unwrap_uvunwrap(&vertices, &faces, options).expect("second call");
    assert_eq!(first, second);

    let (vertices, faces) = tetrahedron();
    let first = uv_unwrap_uvunwrap(&vertices, &faces, options).expect("first tetra call");
    let second = uv_unwrap_uvunwrap(&vertices, &faces, options).expect("second tetra call");
    assert_eq!(first.vertices(), second.vertices());
    assert_eq!(first.faces(), second.faces());
    assert_eq!(first.uvs(), second.uvs());
    assert_eq!(first.vmapping(), second.vmapping());
    assert_eq!(first.chart_count(), second.chart_count());
    assert_eq!(first.atlas_width(), second.atlas_width());
    assert_eq!(first.atlas_height(), second.atlas_height());
}

#[test]
fn invalid_input_and_options_map_to_invalid_input() {
    let (vertices, faces) = square();
    let bad_indices = vec![[0, 1, 9]];
    let error = uv_unwrap_uvunwrap(&vertices, &bad_indices, Options::default())
        .expect_err("out-of-range index must fail");
    assert!(matches!(error, WgMeshError::InvalidInput(_)), "{error:?}");
    assert!(matches!(
        assert_preserves_uvunwrap_source(&error),
        uvunwrap::Error::IndexOutOfRange { .. }
    ));

    let mut bad_vertices = vertices.clone();
    bad_vertices[1] = [f32::NAN, 0.0, 0.0];
    let error = uv_unwrap_uvunwrap(&bad_vertices, &faces, Options::default())
        .expect_err("non-finite position must fail");
    assert!(matches!(error, WgMeshError::InvalidInput(_)), "{error:?}");
    assert!(matches!(
        assert_preserves_uvunwrap_source(&error),
        uvunwrap::Error::NonFinitePosition { .. }
    ));

    let bad_options = Options {
        max_chart_angle: 0.0,
        ..Options::default()
    };
    let error =
        uv_unwrap_uvunwrap(&vertices, &faces, bad_options).expect_err("invalid option must fail");
    assert!(matches!(error, WgMeshError::InvalidInput(_)), "{error:?}");
    assert!(matches!(
        assert_preserves_uvunwrap_source(&error),
        uvunwrap::Error::InvalidOption { .. }
    ));

    let bad_page_options = Options {
        density: Density::Auto { page_size: 0 },
        ..Options::default()
    };
    let error = uv_unwrap_uvunwrap(&vertices, &faces, bad_page_options)
        .expect_err("invalid page size must fail");
    assert!(matches!(error, WgMeshError::InvalidInput(_)), "{error:?}");
    assert!(matches!(
        assert_preserves_uvunwrap_source(&error),
        uvunwrap::Error::InvalidOption { .. }
    ));
}

#[test]
fn empty_single_mesh_returns_ok_empty() {
    let data = uv_unwrap_uvunwrap(&[], &[], Options::default())
        .expect("empty input is valid for uvunwrap");
    assert!(data.vertices().is_empty());
    assert!(data.faces().is_empty());
    assert!(data.uvs().is_empty());
    assert_eq!(data.vmapping(), Some([].as_slice()));
    assert_eq!(data.chart_count(), 0);
    assert_eq!(data.atlas_width(), 0);
    assert_eq!(data.atlas_height(), 0);
}

fn multi_page_triangles(count: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut vertices = Vec::with_capacity(count * 3);
    let mut faces = Vec::with_capacity(count);
    for i in 0..count {
        let base = (i * 3) as u32;
        let x = (i as f32) * 4.0;
        vertices.push([x, 0.0, 0.0]);
        vertices.push([x + 1.0, 0.0, 0.0]);
        vertices.push([x, 1.0, 0.0]);
        faces.push([base, base + 1, base + 2]);
    }
    (vertices, faces)
}

#[test]
fn multi_page_output_is_rejected() {
    let (vertices, faces) = multi_page_triangles(200);
    let options = Options {
        density: Density::Auto { page_size: 8 },
        padding: 0,
        packing: Packing::Fast,
        ..Options::default()
    };

    // Calibration: confirm the fixture really packs onto several pages.
    let mut flat_indices = Vec::with_capacity(faces.len() * 3);
    for face in &faces {
        flat_indices.extend_from_slice(face);
    }
    let input = uvunwrap::MeshInput::new(&vertices, &flat_indices);
    let upstream_options = uvunwrap::Options {
        density: uvunwrap::Density::Auto { page_size: 8 },
        padding: 0,
        packing: uvunwrap::Packing::Fast,
        ..uvunwrap::Options::default()
    };
    let atlas = uvunwrap::generate(&[input], &upstream_options).expect("fixture must unwrap");
    assert!(
        atlas.page_count > 1,
        "fixture page_count = {}, expected multi-page",
        atlas.page_count
    );

    let error = uv_unwrap_uvunwrap(&vertices, &faces, options)
        .expect_err("multi-page output must be rejected");
    match error {
        WgMeshError::InvalidInput(message) => {
            assert!(message.message().contains("single-page"), "{message}");
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}
