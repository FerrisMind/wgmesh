//! Command line definitions, global option mapping and dispatch.

mod bvh;
mod clean;
mod info;
mod output;
mod remesh;
mod report;
mod simplify;
mod stubs;
#[cfg(feature = "xatlas")]
mod unwrap;

use clap::{Args, CommandFactory, Parser, Subcommand, ValueEnum, error::ErrorKind};
use wgmesh::{AdapterPreference, Backend, Result};

/// WgMesh command line interface.
#[derive(Debug, Parser)]
#[command(name = "wgmesh", version, about = "Mesh processing toolkit")]
pub struct Cli {
    /// Global options accepted before or after the subcommand.
    #[command(flatten)]
    pub global: GlobalArgs,
    /// Selected command.
    #[command(subcommand)]
    pub command: Command,
}

/// Options shared by all commands.
#[derive(Debug, Clone, Args)]
pub struct GlobalArgs {
    /// Execution backend: auto, gpu or cpu.
    #[arg(long, global = true, value_enum, default_value_t = BackendArg::Auto)]
    pub backend: BackendArg,
    /// GPU adapter preference when `--backend gpu` is selected.
    #[arg(long, global = true, value_enum, default_value_t = AdapterArg::Auto)]
    pub adapter: AdapterArg,
    /// Emit exactly one JSON object on stdout for successful commands.
    #[arg(long, global = true)]
    pub json: bool,
    /// Print diagnostics to stderr.
    #[arg(short, long, global = true)]
    pub verbose: bool,
}

impl Cli {
    /// Parses arguments and rejects invalid global option combinations.
    ///
    /// Invalid values and conflicts are reported through clap, which exits
    /// with status 2.
    pub fn parse_and_validate() -> Self {
        let cli = Self::parse();
        if let Err(error) = cli.global.validate().and_then(|()| cli.validate_command()) {
            error.exit();
        }
        cli
    }

    /// Validates subcommand flag combinations that clap attributes cannot express.
    fn validate_command(&self) -> core::result::Result<(), clap::Error> {
        match &self.command {
            Command::Bvh(args) => {
                if args.mode != bvh::BvhModeArg::Signed && args.signed_mode.is_some() {
                    return Err(Cli::command().error(
                        ErrorKind::ArgumentConflict,
                        "--signed-mode requires --mode signed",
                    ));
                }
                if args.mode == bvh::BvhModeArg::Ray && args.uvw {
                    return Err(Cli::command().error(
                        ErrorKind::ArgumentConflict,
                        "--uvw requires --mode unsigned or --mode signed",
                    ));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

impl GlobalArgs {
    /// Validates flag combinations that clap attributes cannot express.
    fn validate(&self) -> core::result::Result<(), clap::Error> {
        if self.backend != BackendArg::Gpu && self.adapter != AdapterArg::Auto {
            return Err(Cli::command().error(
                ErrorKind::ArgumentConflict,
                "--adapter requires --backend gpu",
            ));
        }
        Ok(())
    }

    /// Maps the parsed global options to the facade backend request.
    fn requested_backend(&self) -> Backend {
        match self.backend {
            BackendArg::Auto => Backend::Auto,
            BackendArg::Gpu => Backend::Gpu(self.adapter.preference()),
            BackendArg::Cpu => Backend::Cpu,
        }
    }
}

/// Requested backend on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BackendArg {
    /// Use the GPU when available and supported, otherwise the CPU.
    Auto,
    /// Require a GPU adapter.
    Gpu,
    /// Always execute on the CPU.
    Cpu,
}

/// Requested GPU adapter preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum AdapterArg {
    /// Let the platform choose.
    Auto,
    /// Prefer a discrete or high-performance adapter.
    HighPerformance,
    /// Prefer an integrated or low-power adapter.
    LowPower,
}

impl AdapterArg {
    /// Maps to the facade adapter preference.
    fn preference(self) -> AdapterPreference {
        match self {
            Self::Auto => AdapterPreference::Auto,
            Self::HighPerformance => AdapterPreference::HighPerformance,
            Self::LowPower => AdapterPreference::LowPower,
        }
    }
}

/// Supported and reserved CLI commands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Report mesh counts, backend details and analysis metrics.
    Info(info::InfoArgs),
    /// Run selected cleanup stages in the documented order.
    Clean(clean::CleanArgs),
    /// Simplify a mesh toward a target face count with QEM.
    Simplify(simplify::SimplifyArgs),
    /// Remesh a mesh with narrow-band dual contouring.
    Remesh(remesh::RemeshArgs),
    /// Unwrap UVs into a packed atlas and write an OBJ with UVs.
    #[cfg(feature = "xatlas")]
    Unwrap(unwrap::UnwrapArgs),
    /// Query distances or ray hits through the mesh BVH.
    Bvh(bvh::BvhArgs),
    /// Reserved for a future release.
    Bench(stubs::StubArgs),
}

/// Runs the parsed command.
///
/// # Errors
///
/// Propagates I/O, mesh, backend and validation errors; the binary maps them
/// to exit status 1.
pub fn run(cli: Cli) -> Result<()> {
    let requested = cli.global.requested_backend();
    tracing::debug!(
        backend = report::backend_name(requested),
        json = cli.global.json,
        verbose = cli.global.verbose,
        "parsed command line"
    );
    match cli.command {
        Command::Info(args) => info::run(&cli.global, requested, args),
        Command::Clean(args) => clean::run(&cli.global, requested, args),
        Command::Simplify(args) => simplify::run(&cli.global, requested, args),
        Command::Remesh(args) => remesh::run(&cli.global, requested, args),
        #[cfg(feature = "xatlas")]
        Command::Unwrap(args) => unwrap::run(&cli.global, requested, args),
        Command::Bvh(args) => bvh::run(&cli.global, requested, args),
        Command::Bench(_) => stubs::unsupported("bench"),
    }
}
