//! Backend resolution for mesh operations.
//!
//! [`Backend::Cpu`] always selects the CPU backend. [`Backend::Auto`] selects
//! the GPU backend when the context owns a GPU adapter and the mesh can be
//! uploaded, and otherwise stays on the CPU. Explicit [`Backend::Gpu`]
//! requests require a GPU context and never fall back to the CPU.

use wgmesh_core::ErrorDetail;
use wgmesh_core::{Backend, Result, WgMeshError};

/// Resolves the effective backend for a mesh operation.
///
/// `requested` is the backend the caller asked for (usually
/// [`wgmesh_gpu::GpuContext::requested_backend`]) and `context_backend` is the
/// effective backend of the context that will execute the operation.
///
/// Rules:
/// - [`Backend::Cpu`] resolves to [`Backend::Cpu`].
/// - [`Backend::Auto`] resolves to the context's GPU backend when the context
///   has a GPU adapter and to [`Backend::Cpu`] otherwise. Callers still attempt
///   the GPU upload and fall back to CPU storage if it fails.
/// - [`Backend::Gpu`] resolves to the context's GPU backend when the context
///   has a GPU adapter; otherwise the request fails and never falls back.
///
/// # Errors
///
/// Returns [`WgMeshError::NoAdapter`] when a GPU backend is requested but the
/// context has no GPU adapter.
pub(crate) fn resolve_mesh_backend(
    requested: Backend,
    context_backend: Backend,
) -> Result<Backend> {
    match requested {
        Backend::Cpu => Ok(Backend::Cpu),
        Backend::Auto => Ok(match context_backend {
            Backend::Gpu(_) => context_backend,
            Backend::Auto | Backend::Cpu => Backend::Cpu,
        }),
        Backend::Gpu(_) => match context_backend {
            Backend::Gpu(_) => Ok(context_backend),
            Backend::Auto | Backend::Cpu => Err(WgMeshError::NoAdapter(ErrorDetail::new(
                "GPU backend requested but no GPU adapter is available",
            ))),
        },
    }
}

/// Returns whether an operation error from a GPU-backed mesh should switch an
/// [`Backend::Auto`] mesh to CPU storage.
///
/// Only unsupported-operation and device-limit preflight failures trigger the
/// one-way CPU fallback. Input validation errors, explicit GPU requests and
/// other runtime failures propagate unchanged.
pub(crate) fn should_fallback_to_cpu(requested: Backend, error: &WgMeshError) -> bool {
    matches!(requested, Backend::Auto)
        && matches!(
            error,
            WgMeshError::BackendUnsupported(_) | WgMeshError::LimitExceeded(_)
        )
}

#[cfg(test)]
mod tests;
