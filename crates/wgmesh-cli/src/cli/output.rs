//! Output format validation and failure-safe mesh writing.

use std::fs;
use std::path::Path;

use wgmesh::io::{MeshFormat, write_mesh, write_obj_with_uv};
use wgmesh::{MeshData, Result, UvUnwrapResult, WgMeshError};

use super::report::{file_name, io_error};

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
        WgMeshError::InvalidInput(format!(
            "unsupported or missing mesh file extension for {}",
            file_name(path)
        ))
    })
}

/// Writes `mesh` to `path` only after full serialization succeeds.
///
/// Bytes are serialized in memory first, written to a temporary sibling file
/// and renamed into place, so failures leave no output file behind.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] for an unsupported extension or
/// invalid serialization, [`WgMeshError::LimitExceeded`] when the format
/// cannot represent the mesh, and [`WgMeshError::IoError`] on write failures.
pub fn write_mesh_output(path: &Path, mesh: &MeshData) -> Result<()> {
    let format = validate_output_format(path)?;
    let bytes = write_mesh(mesh, format)?;
    let name = file_name(path);
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let temp = parent.join(format!(".{name}.tmp-{}", std::process::id()));
    if let Err(error) = fs::write(&temp, &bytes) {
        let _ = fs::remove_file(&temp);
        return Err(io_error(&name, error));
    }
    match fs::rename(&temp, path) {
        Ok(()) => Ok(()),
        Err(error) => {
            let result = replace_existing(&temp, path, &name, error);
            if result.is_err() {
                let _ = fs::remove_file(&temp);
            }
            result
        }
    }
}

/// Replaces an existing output file when the platform refuses to rename over it.
fn replace_existing(
    temp: &Path,
    path: &Path,
    name: &str,
    rename_error: std::io::Error,
) -> Result<()> {
    if !path.exists() {
        return Err(io_error(name, rename_error));
    }
    fs::remove_file(path).map_err(|error| io_error(name, error))?;
    fs::rename(temp, path).map_err(|error| io_error(name, error))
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
pub fn validate_unwrap_output_path(path: &Path) -> Result<()> {
    let is_obj = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("obj"));
    if !is_obj {
        return Err(WgMeshError::InvalidInput(format!(
            "unwrap requires an .obj output file; got {}",
            file_name(path)
        )));
    }
    Ok(())
}

/// Writes an unwrap result as an OBJ with per-corner UVs to `path`.
///
/// The output mesh uses one UV per output vertex, so each face UV index
/// equals its vertex index. OBJ bytes are serialized in memory first, written
/// to a temporary sibling file and renamed into place, so failures leave no
/// partial output file behind and keep any existing file untouched.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] for a non-`.obj` extension or
/// invalid serialization, and [`WgMeshError::IoError`] on write failures.
pub fn write_unwrap_output(path: &Path, result: &UvUnwrapResult) -> Result<()> {
    validate_unwrap_output_path(path)?;
    let mesh = MeshData::new(result.vertices().to_vec(), result.faces().to_vec())?;
    let bytes = write_obj_with_uv(&mesh, result.uvs(), result.faces())?;
    let name = file_name(path);
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let temp = parent.join(format!(".{name}.tmp-{}", std::process::id()));
    if let Err(error) = fs::write(&temp, &bytes) {
        let _ = fs::remove_file(&temp);
        return Err(io_error(&name, error));
    }
    match fs::rename(&temp, path) {
        Ok(()) => Ok(()),
        Err(error) => {
            let result = replace_existing(&temp, path, &name, error);
            if result.is_err() {
                let _ = fs::remove_file(&temp);
            }
            result
        }
    }
}
