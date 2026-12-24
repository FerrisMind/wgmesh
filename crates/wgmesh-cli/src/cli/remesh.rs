//! `wgmesh remesh` command: narrow-band dual-contouring remeshing.

use clap::Args;
use serde::Serialize;
use wgmesh::io::load_mesh;
use wgmesh::{Backend, GpuContext, Mesh, RemeshOptions, Result};

use super::GlobalArgs;
use super::output::{validate_output_format, write_mesh_output};
use super::report::{
    ContextOpStatsReport, backend_name, file_name, print_json, print_line, verbose,
};

/// Arguments for `wgmesh remesh`.
#[derive(Debug, Args)]
pub struct RemeshArgs {
    /// Input mesh file; the format is inferred from the extension.
    pub input: std::path::PathBuf,
    /// Output mesh file; the format is inferred from the extension.
    pub output: std::path::PathBuf,
    /// Target grid resolution per axis (2..=4096, halving evenly to <= 32).
    #[arg(long, value_name = "N", default_value_t = 128)]
    pub resolution: u32,
    /// Narrow-band half-width in cells.
    #[arg(long, value_name = "B", default_value_t = 1.0)]
    pub band: f32,
    /// Project-back factor toward the original surface (`0` disables).
    #[arg(long, value_name = "P", default_value_t = 0.0)]
    pub project_back: f32,
}

#[derive(Debug, Serialize)]
struct RemeshReport {
    vertices: usize,
    faces: usize,
    #[serde(flatten)]
    stats: ContextOpStatsReport,
}

/// Executes `wgmesh remesh`.
///
/// The output format and remesh options are validated before any mesh work so
/// invalid requests fail without creating an output file. The output mesh is
/// written only after a successful remesh and readback.
///
/// # Errors
///
/// Returns [`wgmesh::WgMeshError::InvalidInput`] for invalid options or an
/// unsupported output format, and propagates mesh loading, context creation,
/// remesh, readback, output write and stdout write failures.
pub fn run(global: &GlobalArgs, requested: Backend, args: RemeshArgs) -> Result<()> {
    let options = build_options(&args)?;
    validate_output_format(&args.output)?;

    let input_name = file_name(&args.input);
    let output_name = file_name(&args.output);
    verbose(global.verbose, format!("loading {input_name}"));
    let data = load_mesh(&args.input)?;
    let ctx = GpuContext::new(requested)?;
    let mut mesh = Mesh::from_mesh_data(&ctx, data)?;
    verbose(
        global.verbose,
        format!(
            "loaded {input_name}: {} vertices, {} faces, backend {}",
            mesh.num_vertices(),
            mesh.num_faces(),
            backend_name(mesh.backend())
        ),
    );
    verbose(
        global.verbose,
        format!(
            "remeshing resolution {}, band {}, project_back {}",
            options.resolution(),
            options.band(),
            options.project_back()
        ),
    );

    let stats = mesh.remesh(options)?;
    let data = mesh.to_cpu()?;
    verbose(
        global.verbose,
        format!(
            "remeshed to {} vertices, {} faces, backend {}",
            data.num_vertices(),
            data.num_faces(),
            backend_name(stats.backend())
        ),
    );
    verbose(global.verbose, format!("writing {output_name}"));
    write_mesh_output(&args.output, &data)?;
    verbose(global.verbose, format!("wrote {output_name}"));

    let report = RemeshReport {
        vertices: data.num_vertices(),
        faces: data.num_faces(),
        stats: ContextOpStatsReport::new(&mesh, &stats, &ctx),
    };
    if global.json {
        print_json(&report)
    } else {
        print_text(&report)
    }
}

fn build_options(args: &RemeshArgs) -> Result<RemeshOptions> {
    let options = RemeshOptions::default()
        .with_resolution(args.resolution)
        .with_band(args.band)
        .with_project_back(args.project_back);
    options.validate()?;
    Ok(options)
}

fn print_text(report: &RemeshReport) -> Result<()> {
    print_line(&format!("vertices: {}", report.vertices))?;
    print_line(&format!("faces: {}", report.faces))?;
    print_line(&format!("backend: {}", report.stats.backend))?;
    print_line(&format!(
        "requested_backend: {}",
        report.stats.requested_backend
    ))?;
    print_line(&format!(
        "adapter: {}",
        report.stats.adapter.as_deref().unwrap_or("none")
    ))?;
    print_line(&format!(
        "wgpu_backend: {}",
        report.stats.wgpu_backend.as_deref().unwrap_or("none")
    ))?;
    print_line(&format!("stages: {}", report.stats.stages))?;
    print_line(&format!("dispatches: {}", report.stats.dispatches))?;
    print_line(&format!("elapsed_ms: {:.3}", report.stats.elapsed_ms))
}
