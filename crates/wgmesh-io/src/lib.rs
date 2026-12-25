//! Mesh file I/O for WgMesh.
//!
//! This crate is an internal implementation detail. Use the `wgmesh` facade
//! for the supported public API.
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

use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use wgmesh_core::{ErrorDetail, MeshData, Result, WgMeshError};

mod format;
mod obj;
mod ply;
mod stl;

pub use format::MeshFormat;
pub use obj::ObjUvs;
pub use ply::PlyEncoding;
pub use stl::StlEncoding;

/// Maximum file size accepted by [`load_mesh`], [`load_mesh_with_format`] and
/// [`load_obj_with_uvs`], in bytes (1 GiB).
///
/// Reads are bounded before allocating the full file: oversized files fail
/// with [`WgMeshError::LimitExceeded`] instead of exhausting memory.
pub const MAX_INPUT_BYTES: u64 = 1024 * 1024 * 1024;

/// Atomic write temporary/backup name disambiguator within this process.
static UNIQUE_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Returns a sanitized display name for `path` without directory components.
fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || "<unnamed>".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// I/O error wrapper that keeps the original error reachable through
/// [`std::error::Error::source`] while adding the sanitized file name.
#[derive(Debug)]
struct NamedIoError {
    name: String,
    source: io::Error,
}

impl fmt::Display for NamedIoError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.name, self.source)
    }
}

impl std::error::Error for NamedIoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Adds a sanitized file-name prefix to content and I/O errors.
///
/// I/O errors retain their [`std::error::Error::source`] chain through
/// [`NamedIoError`]. Message-carrying errors keep any preserved source while
/// prefixing the sanitized file name. Parse errors with structured payloads
/// that cannot carry a message ([`WgMeshError::IndexOutOfBounds`]) are
/// converted to [`WgMeshError::InvalidInput`] with the sanitized file name in
/// the message.
fn with_file_name(error: WgMeshError, name: &str) -> WgMeshError {
    match error {
        WgMeshError::InvalidInput(detail) => WgMeshError::InvalidInput(detail.with_prefix(name)),
        WgMeshError::LimitExceeded(detail) => WgMeshError::LimitExceeded(detail.with_prefix(name)),
        WgMeshError::IndexOutOfBounds { index, len } => {
            WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "{name}: index {index} out of bounds for length {len}"
            )))
        }
        WgMeshError::IoError(source) => {
            let kind = source.kind();
            WgMeshError::IoError(io::Error::new(
                kind,
                NamedIoError {
                    name: name.to_owned(),
                    source,
                },
            ))
        }
        other => other,
    }
}

/// Reads a file with a hard upper byte bound, returning `LimitExceeded` before
/// reading oversized content.
fn read_bounded(path: &Path, name: &str) -> Result<Vec<u8>> {
    let file =
        File::open(path).map_err(|error| with_file_name(WgMeshError::IoError(error), name))?;
    let metadata = file
        .metadata()
        .map_err(|error| with_file_name(WgMeshError::IoError(error), name))?;
    if metadata.is_file() && metadata.len() > MAX_INPUT_BYTES {
        return Err(with_file_name(
            WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                "file size {} bytes exceeds maximum supported input size {MAX_INPUT_BYTES} bytes",
                metadata.len()
            ))),
            name,
        ));
    }
    let capacity = usize::try_from(metadata.len().min(16 * 1024 * 1024)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(capacity);
    let mut reader = file.take(MAX_INPUT_BYTES.saturating_add(1));
    reader
        .read_to_end(&mut bytes)
        .map_err(|error| with_file_name(WgMeshError::IoError(error), name))?;
    if bytes.len() as u64 > MAX_INPUT_BYTES {
        return Err(with_file_name(
            WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                "file content exceeds maximum supported input size {MAX_INPUT_BYTES} bytes"
            ))),
            name,
        ));
    }
    Ok(bytes)
}

/// Parent directory used for sibling temporary files.
fn sibling_parent(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Creates a uniquely named temporary sibling file with
/// `OpenOptions::create_new(true)`.
fn create_temp_sibling(
    parent: &Path,
    target_name: &std::ffi::OsStr,
) -> io::Result<(PathBuf, File)> {
    for _ in 0..1024 {
        let id = UNIQUE_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut name = OsString::from(".");
        name.push(target_name);
        name.push(format!(".tmp-{}-{id}", std::process::id()));
        let candidate = parent.join(name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not allocate a unique temporary file name",
    ))
}

/// Returns an unused unique backup sibling path for replacement fallback.
#[cfg(windows)]
fn unique_backup_sibling(parent: &Path, target_name: &std::ffi::OsStr) -> io::Result<PathBuf> {
    for _ in 0..1024 {
        let id = UNIQUE_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut name = OsString::from(".");
        name.push(target_name);
        name.push(format!(".bak-{}-{id}", std::process::id()));
        let candidate = parent.join(name);
        match fs::symlink_metadata(&candidate) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(candidate),
            Ok(_) => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not allocate a unique backup file name",
    ))
}

/// Writes `bytes` to a unique sibling temporary file, then replaces `path`
/// with it.
///
/// A failed write or rename removes the temporary file and leaves any
/// existing target untouched. On Unix the rename is atomic and replaces the
/// target directly. On Windows, where rename cannot replace an existing file,
/// the existing target is moved to a unique backup sibling first and restored
/// if installing the new file fails. This fallback is safe against ordinary
/// errors but is not crash-atomic: an abrupt termination between those two
/// renames leaves the previous output only at the hidden backup sibling.
fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let name = file_name(path);
    let target_name = path.file_name().ok_or_else(|| {
        WgMeshError::InvalidInput(ErrorDetail::new(format!("{name}: path has no file name")))
    })?;
    if let Ok(metadata) = fs::symlink_metadata(path)
        && metadata.is_dir()
    {
        return Err(with_file_name(
            WgMeshError::IoError(io::Error::other("output path is a directory")),
            &name,
        ));
    }
    let parent = sibling_parent(path);
    let (temp_path, mut file) = create_temp_sibling(parent, target_name)
        .map_err(|error| with_file_name(WgMeshError::IoError(error), &name))?;
    let write_result = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    if let Err(error) = write_result {
        let _ = fs::remove_file(&temp_path);
        return Err(with_file_name(WgMeshError::IoError(error), &name));
    }

    match fs::rename(&temp_path, path) {
        Ok(()) => Ok(()),
        Err(rename_error) => {
            let result = replace_after_rename_failure(
                &temp_path,
                path,
                parent,
                target_name,
                &name,
                rename_error,
            );
            if result.is_err() {
                let _ = fs::remove_file(&temp_path);
            }
            result
        }
    }
}

#[cfg(windows)]
fn replace_after_rename_failure(
    temp_path: &Path,
    path: &Path,
    parent: &Path,
    target_name: &std::ffi::OsStr,
    name: &str,
    rename_error: io::Error,
) -> Result<()> {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(with_file_name(WgMeshError::IoError(rename_error), name));
        }
        Err(error) => return Err(with_file_name(WgMeshError::IoError(error), name)),
        Ok(metadata) if metadata.is_dir() => {
            return Err(with_file_name(
                WgMeshError::IoError(io::Error::other("output path is a directory")),
                name,
            ));
        }
        Ok(_) => {}
    }
    let backup = unique_backup_sibling(parent, target_name)
        .map_err(|error| with_file_name(WgMeshError::IoError(error), name))?;
    fs::rename(path, &backup).map_err(|error| with_file_name(WgMeshError::IoError(error), name))?;
    match fs::rename(temp_path, path) {
        Ok(()) => {
            if let Err(error) = fs::remove_file(&backup) {
                let error = io::Error::new(
                    error.kind(),
                    format!("output was replaced but removing its backup failed: {error}"),
                );
                return Err(with_file_name(WgMeshError::IoError(error), name));
            }
            Ok(())
        }
        Err(error) => match fs::rename(&backup, path) {
            Ok(()) => Err(with_file_name(WgMeshError::IoError(error), name)),
            Err(restore_error) => Err(with_file_name(
                WgMeshError::IoError(io::Error::new(
                    error.kind(),
                    format!(
                        "output replacement failed ({error}) and restoring the previous output failed ({restore_error})"
                    ),
                )),
                name,
            )),
        },
    }
}

#[cfg(not(windows))]
fn replace_after_rename_failure(
    _temp_path: &Path,
    _path: &Path,
    _parent: &Path,
    _target_name: &std::ffi::OsStr,
    name: &str,
    rename_error: io::Error,
) -> Result<()> {
    Err(with_file_name(WgMeshError::IoError(rename_error), name))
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
        WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "unsupported or missing mesh file extension for {}",
            file_name(path)
        )))
    })?;
    load_mesh_with_format(path, format)
}

/// Loads a mesh with an explicit format.
///
/// Error messages include only the file name, never directory components.
/// Files larger than [`MAX_INPUT_BYTES`] are rejected before full allocation
/// with [`WgMeshError::LimitExceeded`].
///
/// # Errors
///
/// Returns [`WgMeshError::IoError`] if reading the file fails,
/// [`WgMeshError::LimitExceeded`] if the file exceeds [`MAX_INPUT_BYTES`], and
/// propagates parse errors documented on [`parse_mesh`], prefixed with the
/// sanitized file name. Out-of-range face references
/// ([`WgMeshError::IndexOutOfBounds`]) are reported as
/// [`WgMeshError::InvalidInput`] with the file name so the error carries file
/// context; [`parse_mesh`] keeps the structured variant for byte-slice callers.
pub fn load_mesh_with_format(path: impl AsRef<Path>, format: MeshFormat) -> Result<MeshData> {
    let path = path.as_ref();
    let name = file_name(path);
    let bytes = read_bounded(path, &name)?;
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
        WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "unsupported or missing mesh file extension for {}",
            file_name(path)
        )))
    })?;
    save_mesh_with_format(path, mesh, format)
}

/// Saves a mesh to a path in an explicit format.
///
/// `.stl` output written through [`save_mesh`] or this function uses binary
/// STL; use [`save_stl_with_encoding`] to request ASCII STL.
///
/// The write goes to a uniquely named sibling temporary file created without
/// following pre-existing paths, and is renamed into place only after the full
/// write succeeds. On Unix the rename is atomic. On Windows the existing
/// target is moved to a unique backup sibling first and restored if installing
/// the new file fails; this fallback is process-error-safe but not
/// crash-atomic, and an abrupt termination between the two renames leaves the
/// previous output at that hidden backup sibling. On failure the temporary
/// file is removed and any existing target file is preserved.
///
/// # Errors
///
/// Propagates the serialization errors documented on [`write_mesh`] and
/// returns [`WgMeshError::IoError`] if writing or replacing the file fails.
pub fn save_mesh_with_format(
    path: impl AsRef<Path>,
    mesh: &MeshData,
    format: MeshFormat,
) -> Result<()> {
    let path = path.as_ref();
    let bytes = write_mesh(mesh, format)?;
    atomic_write(path, &bytes)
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
/// Files larger than [`MAX_INPUT_BYTES`] are rejected before full allocation
/// with [`WgMeshError::LimitExceeded`].
///
/// # Errors
///
/// Returns [`WgMeshError::IoError`] if reading the file fails,
/// [`WgMeshError::LimitExceeded`] if the file exceeds [`MAX_INPUT_BYTES`], and
/// propagates the parse errors documented on [`parse_obj_with_uvs`], prefixed
/// with the sanitized file name (out-of-range references are reported as
/// [`WgMeshError::InvalidInput`] with the file name, matching
/// [`load_mesh_with_format`]).
pub fn load_obj_with_uvs(path: impl AsRef<Path>) -> Result<(MeshData, ObjUvs)> {
    let path = path.as_ref();
    let name = file_name(path);
    let bytes = read_bounded(path, &name)?;
    parse_obj_with_uvs(&bytes).map_err(|error| with_file_name(error, &name))
}

/// Writes a mesh and its OBJ UV data to a file atomically.
///
/// See [`save_mesh_with_format`] for the temporary-file and replacement
/// guarantees.
///
/// # Errors
///
/// Propagates the serialization errors documented on [`write_obj_with_uv`]
/// and returns [`WgMeshError::IoError`] if writing or replacing the file
/// fails.
pub fn save_obj_with_uvs(path: impl AsRef<Path>, mesh: &MeshData, uvs: &ObjUvs) -> Result<()> {
    let path = path.as_ref();
    let bytes = obj::write_with_uv(mesh, &uvs.texcoords, &uvs.face_uv_indices)?;
    atomic_write(path, &bytes)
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

/// Saves a mesh as STL using the selected encoding atomically.
///
/// See [`save_mesh_with_format`] for the temporary-file and replacement
/// guarantees.
///
/// # Errors
///
/// Propagates the serialization errors documented on [`write_stl_with_encoding`]
/// and returns [`WgMeshError::IoError`] if writing or replacing the file
/// fails.
pub fn save_stl_with_encoding(
    path: impl AsRef<Path>,
    mesh: &MeshData,
    encoding: StlEncoding,
) -> Result<()> {
    let path = path.as_ref();
    let bytes = stl::write_with_encoding(mesh, encoding)?;
    atomic_write(path, &bytes)
}
