//! Mesh file I/O for WgMesh.
//!
//! This crate parses and writes Wavefront OBJ, Stanford PLY and STL meshes.
//! All readers validate their output through [`wgmesh_core::MeshData`] and
//! report malformed content as [`wgmesh_core::WgMeshError::InvalidInput`].
//!
//! OBJ input and output are triangle meshes. PLY and STL polygons are
//! triangulated with a fan when read, and STL vertices are welded by exact
//! coordinate bit pattern because STL stores unshared triangles.
//!
//! # Examples
//!
//! ```
//! use wgmesh_core::MeshData;
//! use wgmesh_io::{MeshFormat, parse_mesh, write_mesh};
//!
//! let mesh = MeshData::from_flat(
//!     &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
//!     &[0, 1, 2],
//! )?;
//! let bytes = write_mesh(&mesh, MeshFormat::Obj)?;
//! let parsed = parse_mesh(&bytes, MeshFormat::Obj)?;
//! assert_eq!(parsed, mesh);
//! # Ok::<(), wgmesh_core::WgMeshError>(())
//! ```

#![forbid(unsafe_code)]

mod format;
mod obj;
mod ply;
mod stl;

use std::fs;
use std::path::Path;

use wgmesh_core::{MeshData, Result, WgMeshError};

pub use format::MeshFormat;
pub use obj::ObjUvs;
pub use ply::PlyEncoding;
pub use stl::StlEncoding;

/// Returns a sanitized display name for `path` without directory components.
fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || "<unnamed>".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Adds a sanitized file-name prefix to content and I/O errors.
fn with_file_name(error: WgMeshError, name: &str) -> WgMeshError {
    match error {
        WgMeshError::InvalidInput(message) => {
            WgMeshError::InvalidInput(format!("{name}: {message}"))
        }
        WgMeshError::IoError(error) => WgMeshError::IoError(std::io::Error::new(
            error.kind(),
            format!("{name}: {error}"),
        )),
        other => other,
    }
}

/// Loads a mesh, inferring the format from the path extension.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] if `path` has no supported
/// extension or the file content is malformed, and [`WgMeshError::IoError`]
/// if reading the file fails.
pub fn load_mesh(path: impl AsRef<Path>) -> Result<MeshData> {
    let path = path.as_ref();
    let format = MeshFormat::from_path(path).ok_or_else(|| {
        WgMeshError::InvalidInput(format!(
            "unsupported or missing mesh file extension for {}",
            file_name(path)
        ))
    })?;
    load_mesh_with_format(path, format)
}

/// Loads a mesh with an explicit format.
///
/// Error messages include only the file name, never directory components.
///
/// # Errors
///
/// Returns [`WgMeshError::IoError`] if reading the file fails and
/// propagates the parse errors documented on [`parse_mesh`].
pub fn load_mesh_with_format(path: impl AsRef<Path>, format: MeshFormat) -> Result<MeshData> {
    let path = path.as_ref();
    let name = file_name(path);
    let bytes =
        fs::read(path).map_err(|error| with_file_name(WgMeshError::IoError(error), &name))?;
    parse_mesh(&bytes, format).map_err(|error| with_file_name(error, &name))
}

/// Parses mesh bytes in the given format.
///
/// OBJ input must contain only triangle faces; PLY and STL polygons are
/// triangulated. STL input auto-detects ASCII and binary content.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] if the content is malformed or
/// uses an unsupported encoding, [`WgMeshError::IndexOutOfBounds`] if a
/// face references a missing vertex, and [`WgMeshError::LimitExceeded`] if
/// the mesh exceeds `u32` limits.
pub fn parse_mesh(bytes: &[u8], format: MeshFormat) -> Result<MeshData> {
    match format {
        MeshFormat::Obj => obj::parse(bytes),
        MeshFormat::Ply => ply::parse(bytes, None),
        MeshFormat::Stl => stl::parse(bytes),
    }
}

/// Serializes a mesh in the given format.
///
/// OBJ output is text, PLY output is binary little-endian and STL output is
/// binary, so every format roundtrips through [`parse_mesh`].
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] if `mesh` violates the
/// [`MeshData`] contract and [`WgMeshError::LimitExceeded`] if the mesh does
/// not fit the format limits.
pub fn write_mesh(mesh: &MeshData, format: MeshFormat) -> Result<Vec<u8>> {
    match format {
        MeshFormat::Obj => obj::write(mesh),
        MeshFormat::Ply => ply::write(mesh, PlyEncoding::BinaryLittleEndian),
        MeshFormat::Stl => stl::write(mesh),
    }
}

/// Saves a mesh to a path, inferring the format from the extension.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] if `path` has no supported
/// extension or `mesh` is invalid, [`WgMeshError::LimitExceeded`] if the
/// mesh does not fit the format limits, and [`WgMeshError::IoError`] if
/// writing the file fails.
pub fn save_mesh(path: impl AsRef<Path>, mesh: &MeshData) -> Result<()> {
    let path = path.as_ref();
    let format = MeshFormat::from_path(path).ok_or_else(|| {
        WgMeshError::InvalidInput(format!(
            "unsupported or missing mesh file extension for {}",
            file_name(path)
        ))
    })?;
    save_mesh_with_format(path, mesh, format)
}

/// Saves a mesh to a path in an explicit format.
///
/// `.stl` output written through [`save_mesh`] or this function uses binary
/// STL; use [`save_stl_with_encoding`] to request ASCII STL.
///
/// # Errors
///
/// Propagates the serialization errors documented on [`write_mesh`] and
/// returns [`WgMeshError::IoError`] if writing the file fails.
pub fn save_mesh_with_format(
    path: impl AsRef<Path>,
    mesh: &MeshData,
    format: MeshFormat,
) -> Result<()> {
    let path = path.as_ref();
    let bytes = write_mesh(mesh, format)?;
    fs::write(path, bytes)
        .map_err(|error| with_file_name(WgMeshError::IoError(error), &file_name(path)))?;
    Ok(())
}

/// Saves a mesh, inferring the format from the path extension.
///
/// This is an alias for [`save_mesh`].
///
/// # Errors
///
/// Propagates the errors documented on [`save_mesh`].
pub fn save_mesh_inferred(path: impl AsRef<Path>, mesh: &MeshData) -> Result<()> {
    save_mesh(path, mesh)
}

/// Serializes a mesh as OBJ with per-corner UV coordinates.
///
/// `uvs` follows OBJ `vt` order and `face_uvs` holds one index into `uvs`
/// per face corner, in the same corner order as [`MeshData::faces`].
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] if `mesh` is invalid, `face_uvs`
/// length does not match the face count, or a UV coordinate is non-finite.
/// Returns [`WgMeshError::IndexOutOfBounds`] if a `face_uvs` entry points
/// past `uvs`.
pub fn write_obj_with_uv(
    mesh: &MeshData,
    uvs: &[[f32; 2]],
    face_uvs: &[[u32; 3]],
) -> Result<Vec<u8>> {
    obj::write_with_uv(mesh, uvs, face_uvs)
}

/// Parses OBJ bytes together with per-corner texture coordinates.
///
/// Every face corner must reference a `vt` entry. `vt` lines and face
/// texture indices are collected into [`ObjUvs`].
///
/// # Errors
///
/// Propagates the OBJ parse errors documented on [`parse_mesh`], and returns
/// [`WgMeshError::InvalidInput`] if a `vt` line is malformed or a face corner
/// lacks a texture index.
pub fn parse_obj_with_uvs(bytes: &[u8]) -> Result<(MeshData, ObjUvs)> {
    obj::parse_with_uvs(bytes)
}

/// Loads an OBJ file together with per-corner texture coordinates.
///
/// # Errors
///
/// Returns [`WgMeshError::IoError`] if reading the file fails and propagates
/// the parse errors documented on [`parse_obj_with_uvs`].
pub fn load_obj_with_uvs(path: impl AsRef<Path>) -> Result<(MeshData, ObjUvs)> {
    let path = path.as_ref();
    let name = file_name(path);
    let bytes =
        fs::read(path).map_err(|error| with_file_name(WgMeshError::IoError(error), &name))?;
    parse_obj_with_uvs(&bytes).map_err(|error| with_file_name(error, &name))
}

/// Writes a mesh and its OBJ UV data to a file.
///
/// # Errors
///
/// Propagates the serialization errors documented on [`write_obj_with_uv`]
/// and returns [`WgMeshError::IoError`] if writing the file fails.
pub fn save_obj_with_uvs(path: impl AsRef<Path>, mesh: &MeshData, uvs: &ObjUvs) -> Result<()> {
    let path = path.as_ref();
    let bytes = obj::write_with_uv(mesh, &uvs.texcoords, &uvs.face_uv_indices)?;
    fs::write(path, bytes)
        .map_err(|error| with_file_name(WgMeshError::IoError(error), &file_name(path)))?;
    Ok(())
}

/// Parses PLY bytes, requiring the encoding declared in the header to match
/// `encoding`.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] if the header, encoding or body is
/// malformed or does not match `encoding`, and propagates the validation
/// errors documented on [`parse_mesh`].
pub fn parse_ply_with_encoding(bytes: &[u8], encoding: PlyEncoding) -> Result<MeshData> {
    ply::parse(bytes, Some(encoding))
}

/// Serializes a mesh as PLY using the selected encoding.
///
/// # Errors
///
/// Propagates the errors documented on [`write_mesh`].
pub fn write_ply_with_encoding(mesh: &MeshData, encoding: PlyEncoding) -> Result<Vec<u8>> {
    ply::write(mesh, encoding)
}

/// Serializes a mesh as STL using the selected encoding.
///
/// # Errors
///
/// Propagates the errors documented on [`write_mesh`].
pub fn write_stl_with_encoding(mesh: &MeshData, encoding: StlEncoding) -> Result<Vec<u8>> {
    stl::write_with_encoding(mesh, encoding)
}

/// Saves a mesh as STL using the selected encoding.
///
/// # Errors
///
/// Propagates the serialization errors documented on [`write_stl_with_encoding`]
/// and returns [`WgMeshError::IoError`] if writing the file fails.
pub fn save_stl_with_encoding(
    path: impl AsRef<Path>,
    mesh: &MeshData,
    encoding: StlEncoding,
) -> Result<()> {
    let path = path.as_ref();
    let bytes = stl::write_with_encoding(mesh, encoding)?;
    fs::write(path, bytes)
        .map_err(|error| with_file_name(WgMeshError::IoError(error), &file_name(path)))?;
    Ok(())
}
