//! Per-operation execution statistics.

use std::time::Duration;

use crate::backend::Backend;

/// Statistics reported after a mesh operation completes.
///
/// `backend` is the effective backend that executed the operation, not the
/// backend originally requested. CPU operations report `stages = 1`,
/// `dispatches = 0` and no adapter name. GPU operations report the pipeline's
/// executed stage and dispatch counts and the selected adapter name; an
/// `Auto` request that fell back to CPU reports the CPU values.
///
/// # Examples
///
/// ```
/// use std::time::Duration;
/// use wgmesh_core::{Backend, OpStats};
///
/// let stats = OpStats::new(Backend::Cpu, None, 1, 0, Duration::from_millis(2));
/// assert_eq!(stats.backend(), Backend::Cpu);
/// assert_eq!(stats.stages(), 1);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct OpStats {
    backend: Backend,
    adapter_name: Option<String>,
    stages: u32,
    dispatches: u32,
    elapsed: Duration,
}

impl OpStats {
    /// Creates statistics for a completed operation.
    pub fn new(
        backend: Backend,
        adapter_name: Option<String>,
        stages: u32,
        dispatches: u32,
        elapsed: Duration,
    ) -> Self {
        Self {
            backend,
            adapter_name,
            stages,
            dispatches,
            elapsed,
        }
    }

    /// Returns the effective backend that executed the operation.
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// Returns the adapter name, if the operation ran on a named adapter.
    pub fn adapter_name(&self) -> Option<&str> {
        self.adapter_name.as_deref()
    }

    /// Returns the number of processing stages executed.
    pub fn stages(&self) -> u32 {
        self.stages
    }

    /// Returns the number of GPU dispatches issued.
    pub fn dispatches(&self) -> u32 {
        self.dispatches
    }

    /// Returns the wall-clock duration of the operation.
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }
}
