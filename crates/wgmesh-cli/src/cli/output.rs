//! Output format validation and failure-safe mesh writing.

use std::path::Path;
use wgmesh::ErrorDetail;

#[cfg(feature = "xatlas")]
use wgmesh::UvUnwrapResult;
use wgmesh::io::{MeshFormat, save_mesh_with_format};
#[cfg(feature = "xatlas")]
use wgmesh::io::{ObjUvs, save_obj_with_uvs};
use wgmesh::{MeshData, Result, WgMeshError};

use super::report::file_name;

/// Validates that `path` has a supported mesh file extension.
///
/// This runs before any mesh work so an unsupported output format fails
/// without creating or modifying the output file.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] naming only the file name when the
/// extension is missing or unsupported.
pub fn validate_output_format(path: &Path) -> Result<MeshFormat> {
    MeshFormat::from_path(path).ok_or_else(|| {
        WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "unsupported or missing mesh file extension for {}",
            file_name(path)
        )))
    })
}

/// Writes `mesh` to `path` only after full serialization succeeds.
///
/// Bytes are serialized in memory first, written to a unique temporary
/// sibling file and atomically renamed into place, so failures leave no
/// output file behind and preserve any existing output file.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] for an unsupported extension or
/// invalid serialization, [`WgMeshError::LimitExceeded`] when the format
/// cannot represent the mesh, and [`WgMeshError::IoError`] on write failures.
pub fn write_mesh_output(path: &Path, mesh: &MeshData) -> Result<()> {
    let format = validate_output_format(path)?;
    save_mesh_with_format(path, mesh, format)
}

/// Validates that `path` has the `.obj` extension required by `unwrap`.
///
/// The extension comparison is ASCII case-insensitive. This runs before any
/// mesh loading or unwrap work so an invalid output path fails without
/// creating or modifying the output file. It is separate from
/// [`validate_output_format`] so existing output format behavior is
/// unchanged.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] naming only the file name when the
/// extension is missing or differs from `.obj`.
#[cfg(feature = "xatlas")]
pub fn validate_unwrap_output_path(path: &Path) -> Result<()> {
    let is_obj = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("obj"));
    if !is_obj {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "unwrap requires an .obj output file; got {}",
            file_name(path)
        ))));
    }
    Ok(())
}

/// Writes an unwrap result as an OBJ with per-corner UVs to `path`.
///
/// The output mesh uses one UV per output vertex, so each face UV index
/// equals its vertex index. OBJ bytes are serialized in memory first, written
/// to a unique temporary sibling file and atomically renamed into place, so
/// failures leave no partial output file behind and keep any existing file
/// untouched.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] for a non-`.obj` extension or
/// invalid serialization, and [`WgMeshError::IoError`] on write failures.
#[cfg(feature = "xatlas")]
pub fn write_unwrap_output(path: &Path, result: &UvUnwrapResult) -> Result<()> {
    validate_unwrap_output_path(path)?;
    let mesh = MeshData::new(result.vertices().to_vec(), result.faces().to_vec())?;
    let uvs = ObjUvs {
        texcoords: result.uvs().to_vec(),
        face_uv_indices: result.faces().to_vec(),
    };
    save_obj_with_uvs(path, &mesh, &uvs)
}
