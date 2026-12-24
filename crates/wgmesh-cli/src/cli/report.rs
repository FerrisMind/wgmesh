//! Shared reporting helpers: backend names, JSON output and sanitized paths.

use std::fmt;
use std::io::{self, Write};
use std::path::Path;
use std::time::Duration;

use serde::Serialize;
use wgmesh::{Backend, ErrorDetail, GpuContext, Mesh, OpStats, WgMeshError};

/// I/O error wrapper keeping the original source while adding a sanitized name.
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

/// Returns the sanitized display name of `path` without directory components.
///
/// Emitted diagnostics never include absolute or parent directory paths.
pub fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || "<unnamed>".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Returns the stable lowercase name of a backend.
pub fn backend_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Auto => "auto",
        Backend::Gpu(_) => "gpu",
        Backend::Cpu => "cpu",
    }
}

/// Converts a duration to milliseconds rounded to microsecond precision.
pub fn elapsed_ms(duration: Duration) -> f64 {
    (duration.as_secs_f64() * 1_000_000.0).round() / 1_000.0
}

/// Creates an I/O error prefixed with only the sanitized file name.
///
/// The original [`io::Error`] remains reachable through
/// [`std::error::Error::source`].
pub fn io_error(name: &str, error: io::Error) -> WgMeshError {
    let kind = error.kind();
    WgMeshError::IoError(io::Error::new(
        kind,
        NamedIoError {
            name: name.to_owned(),
            source: error,
        },
    ))
}

/// Serializes `report` as one JSON object on stdout.
///
/// # Errors
///
/// Returns [`WgMeshError::InternalError`] if serialization fails and
/// [`WgMeshError::IoError`] if writing stdout fails.
pub fn print_json<T: Serialize>(report: &T) -> Result<(), WgMeshError> {
    let line = serde_json::to_string(report).map_err(|error| {
        WgMeshError::InternalError(ErrorDetail::with_source(
            format!("failed to encode JSON: {error}"),
            error,
        ))
    })?;
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{line}").map_err(|error| io_error("stdout", error))
}

/// Writes a text line to stdout.
///
/// # Errors
///
/// Returns [`WgMeshError::IoError`] if writing stdout fails.
pub fn print_line(text: &str) -> Result<(), WgMeshError> {
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{text}").map_err(|error| io_error("stdout", error))
}

/// Reports verbose diagnostics on stderr when `verbose` is enabled.
pub fn verbose(verbose: bool, message: impl AsRef<str>) {
    if verbose {
        eprintln!("wgmesh: {}", message.as_ref());
    }
}

/// Flattened per-operation statistics shared by command reports.
#[derive(Debug, Serialize)]
pub struct OpStatsReport {
    /// Effective backend that executed the operation.
    pub backend: String,
    /// Backend originally requested on the command line.
    pub requested_backend: String,
    /// Adapter name, or `null` for CPU execution.
    pub adapter: Option<String>,
    /// Processing stages executed by the operation.
    pub stages: u32,
    /// GPU compute dispatches issued by the operation.
    pub dispatches: u32,
    /// Wall-clock duration in milliseconds.
    pub elapsed_ms: f64,
}

impl OpStatsReport {
    /// Builds a report from `mesh` and operation statistics.
    pub fn new(mesh: &Mesh, stats: &OpStats) -> Self {
        Self {
            backend: backend_name(stats.backend()).to_owned(),
            requested_backend: backend_name(mesh.requested_backend()).to_owned(),
            adapter: stats.adapter_name().map(str::to_owned),
            stages: stats.stages(),
            dispatches: stats.dispatches(),
            elapsed_ms: elapsed_ms(stats.elapsed()),
        }
    }
}

/// Returns the context's wgpu backend name when `backend` executed on the GPU.
///
/// CPU execution returns `None` so JSON reports emit `null`; GPU execution
/// reads the backend from the CLI context, matching the `info` command.
pub fn wgpu_backend_name(ctx: &GpuContext, backend: Backend) -> Option<String> {
    if matches!(backend, Backend::Gpu(_)) {
        ctx.wgpu_backend().map(|backend| backend.to_string())
    } else {
        None
    }
}

/// Operation statistics for the M3 commands that also report `wgpu_backend`.
///
/// [`OpStatsReport`] is left unchanged so existing `clean` and `simplify`
/// JSON output keeps its exact fields. Adapter, backend and stage counts come
/// from the operation's [`OpStats`]; `wgpu_backend` comes from the CLI
/// [`GpuContext`] and is `null` for CPU execution.
#[derive(Debug, Serialize)]
pub struct ContextOpStatsReport {
    /// Effective backend that executed the operation.
    pub backend: String,
    /// Backend originally requested on the command line.
    pub requested_backend: String,
    /// Adapter name, or `null` for CPU execution.
    pub adapter: Option<String>,
    /// CLI context wgpu backend name, or `null` for CPU execution.
    pub wgpu_backend: Option<String>,
    /// Processing stages executed by the operation.
    pub stages: u32,
    /// GPU compute dispatches issued by the operation.
    pub dispatches: u32,
    /// Wall-clock duration in milliseconds.
    pub elapsed_ms: f64,
}

impl ContextOpStatsReport {
    /// Builds a report from `mesh`, operation statistics and the CLI context.
    pub fn new(mesh: &Mesh, stats: &OpStats, ctx: &GpuContext) -> Self {
        Self {
            backend: backend_name(stats.backend()).to_owned(),
            requested_backend: backend_name(mesh.requested_backend()).to_owned(),
            adapter: stats.adapter_name().map(str::to_owned),
            wgpu_backend: wgpu_backend_name(ctx, stats.backend()),
            stages: stats.stages(),
            dispatches: stats.dispatches(),
            elapsed_ms: elapsed_ms(stats.elapsed()),
        }
    }
}

#[cfg(test)]
mod tests;
