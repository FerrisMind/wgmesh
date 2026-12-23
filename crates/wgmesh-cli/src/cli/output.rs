//! Output format validation and failure-safe mesh writing.

use std::fs;
use std::path::Path;

use wgmesh::io::{MeshFormat, write_mesh};
use wgmesh::{MeshData, Result, WgMeshError};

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
