//! Explicit unsupported stubs for commands reserved for future milestones.

use clap::Args;
use wgmesh::ErrorDetail;
use wgmesh::{Result, WgMeshError};

/// Arguments accepted by reserved commands.
///
/// The arguments are accepted so the command surface stays stable, but no
/// operation runs and no output file is created.
#[derive(Debug, Args)]
pub struct StubArgs {
    /// Reserved command arguments, parsed but unused.
    #[arg(
        trailing_var_arg = true,
        allow_hyphen_values = true,
        num_args = 0..
    )]
    pub args: Vec<String>,
}

/// Returns the unsupported error for `command`.
///
/// # Errors
///
/// Always returns [`WgMeshError::BackendUnsupported`] with the milestone
/// message; the binary maps it to exit status 1.
pub fn unsupported(command: &'static str) -> Result<()> {
    Err(WgMeshError::BackendUnsupported(ErrorDetail::new(format!(
        "{command} is not implemented in this milestone"
    ))))
}
