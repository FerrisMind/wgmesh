//! Mesh file format identifiers and extension matching.

use std::fmt;
use std::path::Path;

/// Supported mesh file formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MeshFormat {
    /// Wavefront OBJ text format.
    Obj,
    /// Stanford PLY polygon format.
    Ply,
    /// STL triangle format.
    Stl,
}

impl MeshFormat {
    /// Returns the format for a file extension, ignoring ASCII case.
    ///
    /// The extension must not include the leading dot, so `"OBJ"` matches
    /// [`MeshFormat::Obj`].
    #[must_use]
    pub fn from_extension(extension: &str) -> Option<Self> {
        if extension.eq_ignore_ascii_case("obj") {
            Some(Self::Obj)
        } else if extension.eq_ignore_ascii_case("ply") {
            Some(Self::Ply)
        } else if extension.eq_ignore_ascii_case("stl") {
            Some(Self::Stl)
        } else {
            None
        }
    }

    /// Infers the format from the extension of `path`.
    ///
    /// Returns `None` when the path has no extension, the extension is not
    /// valid UTF-8, or it does not match a supported format.
    #[must_use]
    pub fn from_path(path: &Path) -> Option<Self> {
        path.extension()
            .and_then(|extension| extension.to_str())
            .and_then(Self::from_extension)
    }

    /// Returns the canonical lowercase extension without a leading dot.
    #[must_use]
    pub fn extension(self) -> &'static str {
        match self {
            Self::Obj => "obj",
            Self::Ply => "ply",
            Self::Stl => "stl",
        }
    }
}

impl fmt::Display for MeshFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.extension())
    }
}
