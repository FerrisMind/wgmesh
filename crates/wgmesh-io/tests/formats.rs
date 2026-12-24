mod common;

use common::{
    binary_ply_bytes, binary_stl_bytes, fixture_path, sample_mesh, temp_path, two_triangles,
};
use wgmesh_core::{MeshData, WgMeshError};
use wgmesh_io::{
    MAX_INPUT_BYTES, MeshFormat, ObjUvs, StlEncoding, load_mesh, load_mesh_with_format,
    load_obj_with_uvs, parse_mesh, parse_obj_with_uvs, parse_ply_with_encoding, save_mesh,
    save_mesh_with_format, save_obj_with_uvs, save_stl_with_encoding, write_mesh,
    write_obj_with_uv, write_ply_with_encoding, write_stl_with_encoding,
};

#[test]
fn obj_fixture_parses_and_roundtrips() {
    let path = fixture_path("triangle.obj");
    let mesh = load_mesh(&path).expect("fixture loads");
    assert_eq!(
        mesh.positions(),
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(mesh.faces(), &[[0, 1, 2]]);

    let bytes = write_mesh(&mesh, MeshFormat::Obj).expect("OBJ write succeeds");
    let parsed = parse_mesh(&bytes, MeshFormat::Obj).expect("OBJ parse succeeds");
    assert_eq!(parsed, mesh);
}

#[test]
fn obj_accepts_index_variants_and_negative_relative_indices() {
    let text = "\
v 0 0 0
v 1 0 0
v 0 1 0
v 1 1 0
vt 0 0
vt 1 0
vt 0 1
vn 0 0 1
f -4//1 -3//1 -2//1
f 2/2/1 3/3/1 4/1/1
";
    let mesh = parse_mesh(text.as_bytes(), MeshFormat::Obj).expect("OBJ parses");
    assert_eq!(
        mesh.faces(),
        &[[0, 1, 2], [1, 2, 3]],
        "negative indices resolve relative to the current vertex count"
    );
}

#[test]
fn obj_empty_mesh_roundtrips() {
    let mesh = MeshData::default();
    let bytes = write_mesh(&mesh, MeshFormat::Obj).expect("OBJ write succeeds");
    assert!(bytes.is_empty());
    let parsed = parse_mesh(&bytes, MeshFormat::Obj).expect("empty OBJ parses");
    assert_eq!(parsed, mesh);
}

#[test]
fn obj_uv_export_emits_vt_and_roundtrips_uvs() {
    let mesh = sample_mesh();
    let uvs = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [1.0, 1.0]];
    let face_uvs = [[0, 1, 2], [1, 3, 2]];
    let bytes = write_obj_with_uv(&mesh, &uvs, &face_uvs).expect("OBJ UV write succeeds");
    let text = std::str::from_utf8(&bytes).expect("OBJ output is UTF-8");
    assert_eq!(
        text.matches("\nvt ").count() + usize::from(text.starts_with("vt ")),
        4
    );
    assert!(text.contains("f 1/1 2/2 3/3"));
    assert!(text.contains("f 1/2 3/4 4/3"));

    let (parsed, parsed_uvs) = parse_obj_with_uvs(&bytes).expect("OBJ UV parse succeeds");
    assert_eq!(parsed, mesh);
    assert_eq!(
        parsed_uvs,
        ObjUvs {
            texcoords: uvs.to_vec(),
            face_uv_indices: face_uvs.to_vec(),
        }
    );
    let geometry_only = parse_mesh(&bytes, MeshFormat::Obj).expect("UV directives are ignored");
    assert_eq!(geometry_only, mesh);
}

#[test]
fn obj_uv_negative_indices_resolve() {
    let text = "\
v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 1 0
vt 0 1
vn 0 0 1
f -3/-3/-1 -2/-2/-1 -1/-1/-1
";
    let (mesh, uvs) = parse_obj_with_uvs(text.as_bytes()).expect("negative UV indices resolve");
    assert_eq!(mesh.faces(), &[[0, 1, 2]]);
    assert_eq!(
        uvs,
        ObjUvs {
            texcoords: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            face_uv_indices: vec![[0, 1, 2]],
        }
    );
}

#[test]
fn obj_uv_files_save_and_load() {
    let (directory, path) = temp_path("obj-uv", "mesh.obj");
    let mesh = sample_mesh();
    let uvs = ObjUvs {
        texcoords: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [1.0, 1.0]],
        face_uv_indices: vec![[0, 1, 2], [1, 3, 2]],
    };
    save_obj_with_uvs(&path, &mesh, &uvs).expect("OBJ UV file saves");
    let (loaded, loaded_uvs) = load_obj_with_uvs(&path).expect("OBJ UV file loads");
    assert_eq!(loaded, mesh);
    assert_eq!(loaded_uvs, uvs);
    std::fs::remove_dir_all(directory).expect("cleanup temp directory");
}

#[test]
fn stl_ascii_fixture_parses() {
    let path = fixture_path("triangle_ascii.stl");
    let mesh = load_mesh(&path).expect("ASCII STL fixture loads");
    assert_eq!(
        mesh.positions(),
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(mesh.faces(), &[[0, 1, 2]]);
}

#[test]
fn stl_ascii_welds_shared_vertices() {
    let text = "\
solid two
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
  facet normal 0 0 0
    outer loop
      vertex 1 0 0
      vertex 1 1 0
      vertex 0 1 0
    endloop
  endfacet
endsolid two
";
    let mesh = parse_mesh(text.as_bytes(), MeshFormat::Stl).expect("ASCII STL parses");
    assert_eq!(mesh.num_vertices(), 4);
    assert_eq!(mesh.faces(), &[[0, 1, 2], [1, 3, 2]]);
}

#[test]
fn stl_binary_parses_and_welds_shared_vertices() {
    let bytes = binary_stl_bytes(&two_triangles(), b"WgMesh test binary STL");
    let mesh = parse_mesh(&bytes, MeshFormat::Stl).expect("binary STL parses");
    assert_eq!(
        mesh.positions(),
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0]
        ]
    );
    assert_eq!(mesh.faces(), &[[0, 1, 2], [1, 3, 2]]);
}

#[test]
fn stl_binary_detection_wins_over_solid_header_text() {
    let bytes = binary_stl_bytes(&two_triangles(), b"solid but actually binary");
    assert_eq!(bytes.len(), 84 + 2 * 50);
    let mesh = parse_mesh(&bytes, MeshFormat::Stl).expect("binary STL with solid header parses");
    assert_eq!(mesh.num_faces(), 2);
}

#[test]
fn stl_empty_mesh_roundtrips() {
    let mesh = MeshData::default();
    let binary = write_mesh(&mesh, MeshFormat::Stl).expect("binary STL write succeeds");
    assert_eq!(binary.len(), 84);
    assert_eq!(
        parse_mesh(&binary, MeshFormat::Stl).expect("empty binary STL parses"),
        mesh
    );
    let ascii = write_stl_with_encoding(&mesh, StlEncoding::Ascii).expect("ASCII STL write");
    assert_eq!(
        parse_mesh(&ascii, MeshFormat::Stl).expect("empty ASCII STL parses"),
        mesh
    );
}

#[test]
fn stl_ascii_encoding_both_directions() {
    let mesh = sample_mesh();
    let bytes = write_stl_with_encoding(&mesh, StlEncoding::Ascii).expect("ASCII STL write");
    let text = std::str::from_utf8(&bytes).expect("ASCII STL is UTF-8");
    assert!(text.starts_with("solid "));
    assert!(text.trim_end().ends_with("endsolid wgmesh"));
    let parsed = parse_mesh(&bytes, MeshFormat::Stl).expect("ASCII STL parses");
    assert_eq!(parsed, mesh);

    let binary = write_stl_with_encoding(&mesh, StlEncoding::Binary).expect("binary STL write");
    assert_eq!(
        parse_mesh(&binary, MeshFormat::Stl).expect("binary STL parses"),
        mesh
    );
}

#[test]
fn stl_ascii_detected_with_misleading_extension() {
    let (directory, path) = temp_path("stl-misleading", "mesh.obj");
    std::fs::write(
        &path,
        std::fs::read(fixture_path("triangle_ascii.stl")).unwrap(),
    )
    .unwrap();
    let mesh = load_mesh_with_format(&path, MeshFormat::Stl).expect("explicit STL format loads");
    assert_eq!(mesh.num_faces(), 1);
    assert_eq!(mesh.num_vertices(), 3);
    std::fs::remove_dir_all(directory).expect("cleanup temp directory");
}

#[test]
fn ply_ascii_fixture_parses_with_triangulated_polygon() {
    let path = fixture_path("quad_ascii.ply");
    let mesh = load_mesh(&path).expect("ASCII PLY fixture loads");
    assert_eq!(
        mesh.positions(),
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0]
        ]
    );
    assert_eq!(mesh.faces(), &[[0, 1, 2], [0, 2, 3]]);
}

#[test]
fn ply_ascii_reordered_elements_and_extra_elements_parse() {
    let text = "\
ply
format ascii 1.0
element face 1
property list uchar int vertex_indices
element vertex 3
property float z
property float x
property float y
element edge 1
property int vertex1
property int vertex2
end_header
3 0 1 2
0 0 0
0 1 0
0 0 1
0 1
";
    let mesh = parse_mesh(text.as_bytes(), MeshFormat::Ply).expect("reordered PLY parses");
    assert_eq!(
        mesh.positions(),
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(mesh.faces(), &[[0, 1, 2]]);
}

#[test]
fn ply_skips_unknown_list_properties_and_elements() {
    let text = "\
ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property list uchar float extra_vertex_list
element face 1
property list uchar int vertex_indices
property list uchar int extra_face_list
element junk 1
property list uchar double junk_values
property int scalar
end_header
0 0 0 2 0.5 1.5
1 0 0 0
0 1 0 1 2.0
3 0 1 2 2 7 8
3 1.5 2.5 3.5 9
";
    let mesh = parse_mesh(text.as_bytes(), MeshFormat::Ply).expect("PLY with lists parses");
    assert_eq!(
        mesh.positions(),
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(mesh.faces(), &[[0, 1, 2]]);
}

#[test]
fn ply_zero_property_huge_count_element_skips_quickly() {
    let text = "\
ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
element junk 18446744073709551615
element face 1
property list uchar int vertex_indices
end_header
0 0 0
1 0 0
0 1 0
3 0 1 2
";
    let mesh = parse_mesh(text.as_bytes(), MeshFormat::Ply).expect("zero-property element skips");
    assert_eq!(mesh.num_vertices(), 3);
    assert_eq!(mesh.faces(), &[[0, 1, 2]]);
}

#[test]
fn ply_binary_little_and_big_endian_parse() {
    let expected = sample_mesh_triangle();
    for big_endian in [false, true] {
        let bytes = binary_ply_bytes(big_endian);
        let mesh = parse_mesh(&bytes, MeshFormat::Ply).expect("binary PLY parses");
        assert_eq!(mesh, expected, "big_endian={big_endian}");
        if !big_endian {
            let with_encoding =
                parse_ply_with_encoding(&bytes, wgmesh_io::PlyEncoding::BinaryLittleEndian)
                    .expect("explicit little-endian parse");
            assert_eq!(with_encoding, expected);
        }
    }
}

fn sample_mesh_triangle() -> MeshData {
    MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .expect("triangle mesh is valid")
}

#[test]
fn ply_default_binary_and_ascii_roundtrip_through_files() {
    let mesh = sample_mesh();
    let (directory, binary_path) = temp_path("ply-binary", "mesh.ply");
    save_mesh(&binary_path, &mesh).expect("PLY saves");
    let bytes = std::fs::read(&binary_path).expect("PLY file reads");
    assert!(bytes.starts_with(b"ply\nformat binary_little_endian 1.0\n"));
    assert_eq!(load_mesh(&binary_path).expect("PLY loads"), mesh);

    let ascii_bytes =
        write_ply_with_encoding(&mesh, wgmesh_io::PlyEncoding::Ascii).expect("ASCII PLY write");
    let ascii_path = directory.join("ascii.ply");
    std::fs::write(&ascii_path, &ascii_bytes).expect("ASCII PLY writes");
    assert_eq!(load_mesh(&ascii_path).expect("ASCII PLY loads"), mesh);
    std::fs::remove_dir_all(directory).expect("cleanup temp directory");
}

#[test]
fn save_and_load_all_inferred_extensions() {
    let mesh = sample_mesh();
    let (directory, _) = temp_path("inferred", "placeholder.txt");
    for (file_name, format) in [
        ("mesh.obj", MeshFormat::Obj),
        ("mesh.ply", MeshFormat::Ply),
        ("mesh.stl", MeshFormat::Stl),
    ] {
        let path = directory.join(file_name);
        save_mesh(&path, &mesh).expect("save inferred format");
        let loaded = load_mesh(&path).expect("load inferred format");
        assert_eq!(loaded, mesh, "extension {file_name}");
        let explicit = load_mesh_with_format(&path, format).expect("load explicit format");
        assert_eq!(explicit, mesh);
    }
    let unknown = directory.join("mesh.bin");
    save_mesh_with_format(&unknown, &mesh, MeshFormat::Obj).expect("save explicit format");
    let load_error = load_mesh(&unknown).expect_err("unknown extension is rejected");
    assert!(matches!(load_error, WgMeshError::InvalidInput(_)));
    let save_error = save_mesh(&unknown, &mesh).expect_err("unknown extension is rejected");
    assert!(matches!(save_error, WgMeshError::InvalidInput(_)));
    let directory_text = directory.to_string_lossy().into_owned();
    for message in [load_error.to_string(), save_error.to_string()] {
        assert!(message.contains("mesh.bin"), "missing file name: {message}");
        assert!(
            !message.contains(&directory_text),
            "error leaks directory path: {message}"
        );
    }
    let broken = directory.join("broken.obj");
    std::fs::write(&broken, b"v 0 0\n").expect("malformed OBJ writes");
    let broken_error = load_mesh(&broken).expect_err("malformed OBJ is rejected");
    let broken_message = broken_error.to_string();
    assert!(broken_message.contains("broken.obj"), "{broken_message}");
    assert!(
        !broken_message.contains(&directory_text),
        "error leaks directory path: {broken_message}"
    );
    std::fs::remove_dir_all(directory).expect("cleanup temp directory");
}

#[test]
fn format_detection_is_case_insensitive() {
    assert_eq!(MeshFormat::from_extension("OBJ"), Some(MeshFormat::Obj));
    assert_eq!(MeshFormat::from_extension("Ply"), Some(MeshFormat::Ply));
    assert_eq!(MeshFormat::from_extension("stl"), Some(MeshFormat::Stl));
    assert_eq!(MeshFormat::from_extension(".obj"), None);
    assert_eq!(MeshFormat::from_extension("gltf"), None);
    assert_eq!(
        MeshFormat::from_path(std::path::Path::new("dir/Model.PLY")),
        Some(MeshFormat::Ply)
    );
    assert_eq!(
        MeshFormat::from_path(std::path::Path::new("dir/model")),
        None
    );
    assert_eq!(MeshFormat::Obj.extension(), "obj");
    assert_eq!(MeshFormat::Ply.extension(), "ply");
    assert_eq!(MeshFormat::Stl.extension(), "stl");
}

#[test]
fn stl_save_with_encoding_writes_ascii_and_binary() {
    let mesh = sample_mesh();
    let (directory, _) = temp_path("stl-encoding", "placeholder.stl");
    let ascii_path = directory.join("ascii.stl");
    let binary_path = directory.join("binary.stl");
    save_stl_with_encoding(&ascii_path, &mesh, StlEncoding::Ascii).expect("ASCII STL saves");
    save_stl_with_encoding(&binary_path, &mesh, StlEncoding::Binary).expect("binary STL saves");
    let ascii = std::fs::read(&ascii_path).expect("ASCII STL reads");
    let binary = std::fs::read(&binary_path).expect("binary STL reads");
    assert!(
        std::str::from_utf8(&ascii)
            .expect("ASCII STL is UTF-8")
            .starts_with("solid ")
    );
    assert_eq!(binary.len(), 84 + 50 * 2);
    assert_eq!(load_mesh(&ascii_path).expect("ASCII STL loads"), mesh);
    assert_eq!(load_mesh(&binary_path).expect("binary STL loads"), mesh);
    std::fs::remove_dir_all(directory).expect("cleanup temp directory");
}

fn entry_names(directory: &std::path::Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(directory)
        .expect("directory readable")
        .map(|entry| {
            entry
                .expect("directory entry readable")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

#[test]
fn stl_ascii_accepts_utf8_bom_without_changing_binary_detection() {
    let fixture = fixture_path("triangle_ascii.stl");
    let ascii = std::fs::read(&fixture).expect("ASCII STL fixture reads");
    let mut with_bom = vec![0xEF, 0xBB, 0xBF];
    with_bom.extend_from_slice(&ascii);
    let parsed = parse_mesh(&with_bom, MeshFormat::Stl).expect("BOM-prefixed ASCII STL parses");
    assert_eq!(
        parsed,
        load_mesh(&fixture).expect("ASCII STL fixture loads")
    );

    // A binary STL whose 80-byte header starts with a BOM and the word
    // "solid" must still be detected as binary by its exact size/count.
    let triangles = two_triangles();
    let header = b"\xEF\xBB\xBFsolid misleading binary header";
    let binary = binary_stl_bytes(&triangles, header);
    let binary_mesh = parse_mesh(&binary, MeshFormat::Stl).expect("binary BOM header parses");
    assert_eq!(binary_mesh.num_faces(), 2);
    assert_eq!(binary_mesh.num_vertices(), 4);
}

#[test]
fn atomic_save_replaces_existing_file_without_leaving_temp_files() {
    let mesh = sample_mesh();
    let (directory, path) = temp_path("atomic-replace", "out.obj");
    std::fs::write(&path, b"sentinel").expect("old output writes");
    save_mesh(&path, &mesh).expect("atomic save replaces existing file");
    assert_eq!(load_mesh(&path).expect("saved mesh loads"), mesh);
    assert_eq!(entry_names(&directory), ["out.obj"]);
    std::fs::remove_dir_all(directory).expect("cleanup temp directory");
}

#[test]
fn atomic_save_preserves_directory_target_and_cleans_temp() {
    let mesh = sample_mesh();
    let (directory, path) = temp_path("atomic-directory", "out.obj");
    std::fs::create_dir(&path).expect("target directory created");
    std::fs::write(path.join("keep.txt"), b"keep").expect("sentinel inside directory writes");
    let error = save_mesh(&path, &mesh).expect_err("directory target must fail");
    assert!(matches!(error, WgMeshError::IoError(_)), "{error:?}");
    assert!(error.to_string().contains("out.obj"), "{error}");
    assert!(path.is_dir(), "target directory must remain");
    assert_eq!(
        std::fs::read(path.join("keep.txt")).expect("sentinel remains"),
        b"keep"
    );
    assert_eq!(entry_names(&directory), ["out.obj"]);
    std::fs::remove_dir_all(directory).expect("cleanup temp directory");
}

#[test]
fn load_errors_include_sanitized_filename_for_range_and_io_errors() {
    let (directory, path) = temp_path("error-context", "bad-range.obj");
    std::fs::write(&path, b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n").expect("bad OBJ writes");
    let error = load_mesh(&path).expect_err("out-of-range OBJ must fail");
    let message = error.to_string();
    assert!(message.contains("bad-range.obj"), "{message}");
    assert!(
        message.contains("index 4 out of bounds for length 3"),
        "{message}"
    );
    let directory_text = directory.to_string_lossy().into_owned();
    assert!(!message.contains(&directory_text), "{message}");

    let missing = directory.join("missing.obj");
    let error = load_mesh(&missing).expect_err("missing file must fail");
    let message = error.to_string();
    assert!(message.contains("missing.obj"), "{message}");
    assert!(!message.contains(&directory_text), "{message}");
    let mut source = std::error::Error::source(&error);
    let mut found_not_found = false;
    while let Some(current) = source {
        if let Some(io_error) = current.downcast_ref::<std::io::Error>()
            && io_error.kind() == std::io::ErrorKind::NotFound
        {
            found_not_found = true;
        }
        source = current.source();
    }
    assert!(
        found_not_found,
        "original io::Error::NotFound lost from source chain"
    );
    std::fs::remove_dir_all(directory).expect("cleanup temp directory");
}

#[test]
fn filename_wrapping_preserves_parse_and_named_io_sources() {
    let (directory, utf8_path) = temp_path("source-context", "bad-utf8.obj");
    std::fs::write(
        &utf8_path,
        [b'v', b' ', b'0', b' ', b'0', b' ', b'0', b'\n', 0xff],
    )
    .expect("invalid UTF-8 OBJ writes");
    let error = load_mesh(&utf8_path).expect_err("invalid UTF-8 OBJ must fail");
    assert!(matches!(error, WgMeshError::InvalidInput(_)), "{error:?}");
    let message = error.to_string();
    assert!(message.contains("bad-utf8.obj"), "{message}");
    let source = std::error::Error::source(&error).expect("UTF-8 source preserved");
    assert!(
        source.downcast_ref::<std::str::Utf8Error>().is_some(),
        "filename wrapping must keep the UTF-8 error source"
    );

    let missing = directory.join("missing.obj");
    let error = load_mesh(&missing).expect_err("missing file must fail");
    let outer = std::error::Error::source(&error).expect("outer io source");
    let outer_io = outer
        .downcast_ref::<std::io::Error>()
        .expect("outer source is io::Error");
    assert_eq!(outer_io.kind(), std::io::ErrorKind::NotFound);
    assert!(outer_io.to_string().contains("missing.obj"), "{outer_io}");
    let original = outer
        .source()
        .expect("original io::Error is preserved below the named wrapper");
    let original_io = original
        .downcast_ref::<std::io::Error>()
        .expect("original source is io::Error");
    assert_eq!(original_io.kind(), std::io::ErrorKind::NotFound);
    assert!(
        !original_io.to_string().contains("missing.obj"),
        "the original OS error must not be replaced by the named prefix: {original_io}"
    );
    std::fs::remove_dir_all(directory).expect("cleanup temp directory");
}

#[test]
fn oversized_input_is_rejected_before_allocation_with_filename() {
    let (directory, path) = temp_path("oversized", "huge.obj");
    let file = std::fs::File::create(&path).expect("oversized placeholder creates");
    file.set_len(MAX_INPUT_BYTES + 1)
        .expect("placeholder reaches limit + 1");
    drop(file);
    let error = load_mesh(&path).expect_err("oversized mesh must be rejected");
    assert!(matches!(error, WgMeshError::LimitExceeded(_)), "{error:?}");
    let message = error.to_string();
    assert!(message.contains("huge.obj"), "{message}");
    assert!(
        message.contains("maximum supported input size"),
        "{message}"
    );
    let directory_text = directory.to_string_lossy().into_owned();
    assert!(!message.contains(&directory_text), "{message}");
    std::fs::remove_dir_all(directory).expect("cleanup temp directory");
}
