/// Preference for GPU adapter selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AdapterPreference {
    #[default]
    Auto,
    HighPerformance,
    LowPower,
}

/// Execution backend requested by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Backend {
    #[default]
    Auto,
    Gpu(AdapterPreference),
    Cpu,
}
