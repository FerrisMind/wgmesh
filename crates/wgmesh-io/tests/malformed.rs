mod common;

use common::{binary_ply_bytes, binary_stl_bytes, fixture_path, sample_mesh, two_triangles};
use wgmesh_core::WgMeshError;
use wgmesh_io::{
    MeshFormat, PlyEncoding, parse_mesh, parse_obj_with_uvs, parse_ply_with_encoding,
    write_obj_with_uv,
};

fn is_input_error(error: &WgMeshError) -> bool {
    matches!(error, WgMeshError::InvalidInput(_))
}

fn source_downcasts_to<'a, T: std::error::Error + 'static>(
    error: &'a WgMeshError,
    what: &str,
) -> &'a T {
    let source = std::error::Error::source(error)
        .unwrap_or_else(|| panic!("{what} source must be preserved"));
    source.downcast_ref::<T>().unwrap_or_else(|| {
        panic!(
            "{what} source must downcast to {}",
            std::any::type_name::<T>()
        )
    })
}

#[test]
fn external_parse_error_sources_are_preserved() {
    let obj_utf8 = [b'v', b' ', b'0', b' ', b'0', b' ', b'0', b'\n', 0xff];
    let error = parse_mesh(&obj_utf8, MeshFormat::Obj).expect_err("invalid OBJ UTF-8 fails");
    source_downcasts_to::<std::str::Utf8Error>(&error, "OBJ UTF-8");

    let error = parse_mesh(b"v 0 zero 0\n", MeshFormat::Obj).expect_err("bad OBJ float fails");
    source_downcasts_to::<std::num::ParseFloatError>(&error, "OBJ float");

    let error = parse_mesh(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf x 2 3\n", MeshFormat::Obj)
        .expect_err("bad OBJ index fails");
    source_downcasts_to::<std::num::ParseIntError>(&error, "OBJ index");

    let stl = b"solid s\nfacet normal 0 0 0\nouter loop\nvertex 0 0 x\n";
    let error = parse_mesh(stl, MeshFormat::Stl).expect_err("bad STL float fails");
    source_downcasts_to::<std::num::ParseFloatError>(&error, "STL float");

    let mut ply_header_utf8 = b"ply\nformat ascii 1.0\ncomment ".to_vec();
    ply_header_utf8.push(0xff);
    let error = parse_mesh(&ply_header_utf8, MeshFormat::Ply).expect_err("bad PLY header UTF-8");
    source_downcasts_to::<std::str::Utf8Error>(&error, "PLY header UTF-8");

    let error = parse_mesh(
        b"ply\nformat ascii 1.0\nelement vertex nope\nend_header\n",
        MeshFormat::Ply,
    )
    .expect_err("bad PLY element count fails");
    source_downcasts_to::<std::num::ParseIntError>(&error, "PLY element count");

    let mut ply_body_utf8 = b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_vec();
    ply_body_utf8.push(0xff);
    let error = parse_mesh(&ply_body_utf8, MeshFormat::Ply).expect_err("bad PLY body UTF-8");
    source_downcasts_to::<std::str::Utf8Error>(&error, "PLY body UTF-8");

    let error = parse_mesh(
        b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 zero 0\n",
        MeshFormat::Ply,
    )
    .expect_err("bad PLY float fails");
    source_downcasts_to::<std::num::ParseFloatError>(&error, "PLY float");
}

#[test]
fn obj_malformed_inputs_return_errors() {
    let cases = [
        "v 0 0\n",
        "v 0 0 0 0 0\n",
        "v 0 zero 0\n",
        "v inf 0 0\n",
        "v nan 0 0\n",
        "v 0 0 0\nf 1 2\n",
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3 1\n",
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf x 2 3\n",
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1// 2 3\n",
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n",
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/1/2/3 2 3\n",
        "v 0/0 0 0\n",
    ];
    for text in cases {
        let result = parse_mesh(text.as_bytes(), MeshFormat::Obj);
        assert!(
            matches!(result, Err(ref error) if is_input_error(error)),
            "expected InvalidInput for {text:?}, got {result:?}"
        );
    }
    let invalid_utf8 = [b'v', b' ', b'0', b' ', b'0', b' ', b'0', b'\n', 0xff];
    assert!(parse_mesh(&invalid_utf8, MeshFormat::Obj).is_err());
}

#[test]
fn obj_out_of_range_indices_return_index_error() {
    let positive = parse_mesh(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n", MeshFormat::Obj);
    assert!(matches!(
        positive,
        Err(WgMeshError::IndexOutOfBounds { index: 4, len: 3 })
    ));
    let negative = parse_mesh(b"v 0 0 0\nv 1 0 0\nf -3 1 2\n", MeshFormat::Obj);
    assert!(matches!(
        negative,
        Err(WgMeshError::IndexOutOfBounds { .. })
    ));
    let too_many = parse_mesh(
        b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 999999999999999999999999\n",
        MeshFormat::Obj,
    );
    assert!(matches!(too_many, Err(ref error) if is_input_error(error)));
    let normal = parse_mesh(
        b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1//1 2//1 3//1\n",
        MeshFormat::Obj,
    );
    assert!(matches!(
        normal,
        Err(WgMeshError::IndexOutOfBounds { index: 1, len: 0 })
    ));
    let negative_normal = parse_mesh(
        b"v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//-2 2//-2 3//-2\n",
        MeshFormat::Obj,
    );
    assert!(matches!(
        negative_normal,
        Err(WgMeshError::IndexOutOfBounds { .. })
    ));
}

#[test]
fn obj_rejects_fourth_face_corner_before_parsing_it() {
    let result = parse_mesh(
        b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3 not-an-index\n",
        MeshFormat::Obj,
    );
    match result {
        Err(WgMeshError::InvalidInput(message)) => {
            assert!(
                message.message().contains("triangles"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected triangle-only InvalidInput, got {other:?}"),
    }
}

#[test]
fn obj_uv_errors_are_reported() {
    let missing_uv = parse_obj_with_uvs(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
    assert!(matches!(missing_uv, Err(ref error) if is_input_error(error)));

    let out_of_range = parse_obj_with_uvs(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2/2 3/3\n");
    assert!(matches!(
        out_of_range,
        Err(WgMeshError::IndexOutOfBounds { index: 2, len: 1 })
    ));

    let short_vt = parse_obj_with_uvs(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0\nf 1/1 2/1 3/1\n");
    assert!(matches!(short_vt, Err(ref error) if is_input_error(error)));

    let mesh = sample_mesh();
    let mismatch = write_obj_with_uv(&mesh, &[[0.0, 0.0]], &[[0, 0, 0]]);
    assert!(matches!(mismatch, Err(ref error) if is_input_error(error)));

    let bad_index = write_obj_with_uv(&mesh, &[[0.0, 0.0]], &[[0, 0, 0], [0, 0, 1]]);
    assert!(matches!(
        bad_index,
        Err(WgMeshError::IndexOutOfBounds { index: 1, len: 1 })
    ));

    let non_finite = write_obj_with_uv(&mesh, &[[0.0, f32::NAN]], &[[0, 0, 0], [0, 0, 0]]);
    assert!(matches!(non_finite, Err(ref error) if is_input_error(error)));
}

#[test]
fn ply_malformed_headers_return_errors() {
    let cases = [
        "",
        "notply\nformat ascii 1.0\nend_header\n",
        "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\n",
        "ply\nformat binary_middle_endian 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        "ply\nformat ascii 2.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        "ply\nformat ascii 1.0\nunknown_directive 1\nend_header\n",
        "ply\nformat ascii 1.0\nproperty float x\nend_header\n",
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float128 x\nend_header\n",
        "ply\nformat ascii 1.0\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n",
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nend_header\n0 0\n",
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty int material\nend_header\n0 0 0\n1\n",
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar float vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n",
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list float int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n",
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nformat ascii 1.0\nend_header\n",
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty int x\nproperty int y\nproperty int z\nend_header\n0 0 0\n",
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty int y\nproperty float z\nend_header\n0 0 0\n",
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty double x\nproperty float y\nproperty list uchar int z\nend_header\n0 0 0 0\n",
    ];
    for text in cases {
        let result = parse_mesh(text.as_bytes(), MeshFormat::Ply);
        assert!(
            matches!(result, Err(ref error) if is_input_error(error)),
            "expected InvalidInput for {text:?}, got {result:?}"
        );
    }
}

#[test]
fn ply_malformed_bodies_return_errors() {
    let header = "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n";
    let ascii_cases = [
        format!("{header}0 0 0\n1 0 0\n"),
        format!("{header}0 0 0\n1 0 0\nbad\n3 0 1 2\n"),
        format!("{header}nan 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"),
        format!("{header}0 0 0\n1 0 0\n0 1 0\n3 -1 0 1\n"),
        format!("{header}0 0 0\n1 0 0\n0 1 0\n2 0 1\n"),
        format!("{header}0 0 0\n1 0 0\n0 1 0\n0\n"),
    ];
    for text in ascii_cases {
        let result = parse_mesh(text.as_bytes(), MeshFormat::Ply);
        assert!(
            matches!(result, Err(ref error) if is_input_error(error)),
            "expected InvalidInput, got {result:?} for {text:?}"
        );
    }
    let out_of_range = parse_mesh(
        format!("{header}0 0 0\n1 0 0\n0 1 0\n3 0 1 99\n").as_bytes(),
        MeshFormat::Ply,
    );
    assert!(matches!(
        out_of_range,
        Err(WgMeshError::IndexOutOfBounds { .. })
    ));

    let binary_header = "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n";
    let truncated_body = vec![0u8; 8];
    let mut truncated = binary_header.as_bytes().to_vec();
    truncated.extend_from_slice(&truncated_body);
    let result = parse_mesh(&truncated, MeshFormat::Ply);
    assert!(matches!(result, Err(ref error) if is_input_error(error)));

    let wrong_encoding = parse_ply_with_encoding(&binary_ply_bytes(false), PlyEncoding::Ascii);
    assert!(matches!(wrong_encoding, Err(ref error) if is_input_error(error)));
}

#[test]
fn stl_malformed_inputs_return_errors() {
    let valid = binary_stl_bytes(&two_triangles(), b"WgMesh test binary STL");
    for cut in [1, 10, 40, 49] {
        let truncated = &valid[..valid.len() - cut];
        let result = parse_mesh(truncated, MeshFormat::Stl);
        assert!(
            matches!(result, Err(ref error) if is_input_error(error)),
            "truncated by {cut} bytes should fail, got {result:?}"
        );
    }
    let short_binary = [0u8; 83];
    assert!(parse_mesh(&short_binary, MeshFormat::Stl).is_err());

    let mut wrong_count = valid.clone();
    wrong_count[80..84].copy_from_slice(&1u32.to_le_bytes());
    assert!(parse_mesh(&wrong_count, MeshFormat::Stl).is_err());

    let ascii_cases = [
        "",
        "notsolid\n",
        "solid x\nfoo\nendsolid x\n",
        "solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n",
        "solid x\nfacet normal 0 0 1\nvertex 0 0 0\nendloop\nendfacet\nendsolid x\n",
        "solid x\nfacet normal 0 0\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid x\n",
        "solid x\nfacet normal 0 0 1 2\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid x\n",
        "solid x\nfacet normal 0 0 1\nouter loop\nvertex nan 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid x\n",
        "solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0 1\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid x\n",
        "solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid x\n",
        "solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendsolid x\n",
        "solid x\nendsolid x\nextra\n",
        "solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid x\ntrailing\n",
    ];
    for text in ascii_cases {
        let result = parse_mesh(text.as_bytes(), MeshFormat::Stl);
        assert!(
            matches!(result, Err(ref error) if is_input_error(error)),
            "expected InvalidInput for {text:?}, got {result:?}"
        );
    }
}

#[test]
fn truncated_and_mutated_inputs_never_panic() {
    let obj = std::fs::read(fixture_path("triangle.obj")).expect("OBJ fixture reads");
    let ply_ascii = std::fs::read(fixture_path("quad_ascii.ply")).expect("PLY fixture reads");
    let ply_binary = binary_ply_bytes(false);
    let stl_ascii = std::fs::read(fixture_path("triangle_ascii.stl")).expect("STL fixture reads");
    let stl_binary = binary_stl_bytes(&two_triangles(), b"WgMesh test binary STL");
    let sources: [(&[u8], MeshFormat); 5] = [
        (&obj, MeshFormat::Obj),
        (&ply_ascii, MeshFormat::Ply),
        (&ply_binary, MeshFormat::Ply),
        (&stl_ascii, MeshFormat::Stl),
        (&stl_binary, MeshFormat::Stl),
    ];
    for (bytes, format) in sources {
        assert!(
            parse_mesh(bytes, format).is_ok(),
            "full fixture should parse as {format}"
        );
        for end in 0..bytes.len() {
            let _ = parse_mesh(&bytes[..end], format);
        }
        for index in (0..bytes.len()).step_by(7) {
            let mut mutated = bytes.to_vec();
            mutated[index] ^= 0xff;
            let _ = parse_mesh(&mutated, format);
        }
    }
}
