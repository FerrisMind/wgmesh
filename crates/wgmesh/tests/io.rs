use std::fs;
use std::path::PathBuf;

use wgmesh::MeshData;
use wgmesh::io::{
    MeshFormat, ObjUvs, StlEncoding, load_mesh, load_obj_with_uvs, save_mesh, save_obj_with_uvs,
    save_stl_with_encoding,
};

fn temp_dir(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("wgmesh-facade-io-{}-{name}", std::process::id()))
}

fn triangle() -> MeshData {
    match MeshData::from_flat(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[0, 1, 2]) {
        Ok(data) => data,
        Err(err) => panic!("triangle creation failed: {err}"),
    }
}

#[test]
fn facade_io_reexports_load_and_save_mesh() {
    let mesh = triangle();
    let directory = temp_dir("formats");
    if let Err(err) = fs::create_dir_all(&directory) {
        panic!("create temp dir failed: {err}");
    }
    let path = directory.join("triangle.obj");
    if let Err(err) = save_mesh(&path, &mesh) {
        panic!("save_mesh failed: {err}");
    }
    let loaded = match load_mesh(&path) {
        Ok(data) => data,
        Err(err) => panic!("load_mesh failed: {err}"),
    };
    assert_eq!(loaded, mesh);
    let format = MeshFormat::from_path(&path);
    assert_eq!(format, Some(MeshFormat::Obj));

    let stl_path = directory.join("triangle.stl");
    if let Err(err) = save_stl_with_encoding(&stl_path, &mesh, StlEncoding::Ascii) {
        panic!("save_stl_with_encoding failed: {err}");
    }
    let loaded = match load_mesh(&stl_path) {
        Ok(data) => data,
        Err(err) => panic!("STL load failed: {err}"),
    };
    assert_eq!(loaded, mesh);

    let _ = fs::remove_dir_all(&directory);
}

#[test]
fn facade_io_reexports_obj_uvs() {
    let mesh = triangle();
    let uvs = ObjUvs {
        texcoords: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        face_uv_indices: vec![[0, 1, 2]],
    };
    let directory = temp_dir("uvs");
    if let Err(err) = fs::create_dir_all(&directory) {
        panic!("create temp dir failed: {err}");
    }
    let path = directory.join("uvs.obj");
    if let Err(err) = save_obj_with_uvs(&path, &mesh, &uvs) {
        panic!("save_obj_with_uvs failed: {err}");
    }
    let (loaded, loaded_uvs) = match load_obj_with_uvs(&path) {
        Ok(result) => result,
        Err(err) => panic!("load_obj_with_uvs failed: {err}"),
    };
    assert_eq!(loaded, mesh);
    assert_eq!(loaded_uvs.texcoords, uvs.texcoords);
    assert_eq!(loaded_uvs.face_uv_indices, uvs.face_uv_indices);

    let _ = fs::remove_dir_all(&directory);
}
