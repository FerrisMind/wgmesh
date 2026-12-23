//! Backend resolution for mesh operations.
//!
//! In M1 all mesh operations execute on the CPU, so `Backend::Auto` resolves to
//! `Backend::Cpu` even when the caller supplied a GPU context. Explicit
//! `Backend::Gpu(_)` requests are rejected until the GPU mesh pipelines land
//! in M2.

use wgmesh_core::{Backend, Result, WgMeshError};

/// Resolves the effective backend for a mesh operation.
///
/// `requested` is the backend the caller asked for (usually
/// [`wgmesh_gpu::GpuContext::requested_backend`]) and `context_backend` is the
/// effective backend of the context that will execute the operation.
///
/// # Errors
///
/// Returns [`WgMeshError::BackendUnsupported`] when a GPU backend is requested
/// with a GPU-capable context (M1 refuses GPU mesh operations), and
/// [`WgMeshError::NoAdapter`] when a GPU backend is requested but the context
/// has no GPU adapter.
pub(crate) fn resolve_mesh_backend(
    requested: Backend,
    context_backend: Backend,
) -> Result<Backend> {
    match requested {
        Backend::Cpu => Ok(Backend::Cpu),
        Backend::Auto => Ok(Backend::Cpu), // M1: GPU mesh pipelines land in M2.
        Backend::Gpu(_) => match context_backend {
            Backend::Gpu(_) => Err(WgMeshError::BackendUnsupported(
                "GPU mesh backend is not available in M1; use Backend::Cpu or Backend::Auto".into(),
            )),
            _ => Err(WgMeshError::NoAdapter(
                "GPU backend requested but no GPU adapter is available".into(),
            )),
        },
    }
}

#[cfg(test)]
mod tests;
