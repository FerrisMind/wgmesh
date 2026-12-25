//! Backend selection and adapter preference types.

/// Preference for GPU adapter selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AdapterPreference {
    /// Let the platform choose the adapter.
    #[default]
    Auto,
    /// Prefer a discrete or otherwise high-performance adapter.
    HighPerformance,
    /// Prefer an integrated or low-power adapter.
    LowPower,
}

/// Execution backend requested by the caller.
///
/// Backend selection happens in two steps. First, context creation resolves
/// the requested backend to the context's effective backend: [`Backend::Cpu`]
/// creates a CPU-only context, [`Backend::Gpu`] requires a usable adapter, and
/// [`Backend::Auto`] uses a GPU adapter when one is available and otherwise
/// falls back to a CPU context. Second, a mesh operation resolves the
/// context's requested backend to the effective execution backend:
///
/// * [`Backend::Cpu`] always executes on the CPU.
/// * [`Backend::Gpu`] keeps mesh data on the GPU and executes operations with
///   the GPU pipelines. Requests against a CPU context return `NoAdapter`, and
///   unsupported operations or device-limit failures return errors; explicit
///   GPU requests never fall back to the CPU.
/// * [`Backend::Auto`] uses GPU storage and execution when the context owns a
///   GPU adapter and upload or operation preflight succeeds. A CPU context, a
///   failed upload, or an unsupported/limit operation switches that mesh to
///   CPU storage (permanently) and reports the actual backend.
///
/// The effective backend is reported by mesh handles and operation statistics;
/// the originally requested value is kept separately for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Backend {
    /// Prefer the GPU when available, falling back to the CPU.
    #[default]
    Auto,
    /// Require a GPU adapter with the given selection preference.
    Gpu(AdapterPreference),
    /// Execute on the CPU.
    Cpu,
}
