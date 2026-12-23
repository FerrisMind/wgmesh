//! `wgmesh simplify` command: QEM simplification with statistics.

use clap::Args;
use serde::Serialize;
use wgmesh::io::load_mesh;
use wgmesh::{Backend, GpuContext, Mesh, Result, SimplifyOptions};

use super::GlobalArgs;
use super::output::{validate_output_format, write_mesh_output};
use super::report::{OpStatsReport, backend_name, file_name, print_json, print_line, verbose};

/// Arguments for `wgmesh simplify`.
#[derive(Debug, Args)]
pub struct SimplifyArgs {
    /// Input mesh file; the format is inferred from the extension.
    pub input: std::path::PathBuf,
    /// Output mesh file; the format is inferred from the extension.
    pub output: std::path::PathBuf,
    /// Target face count; must be greater than zero.
    #[arg(long, value_name = "N")]
    pub target_faces: usize,
    /// Collapse cost threshold.
    #[arg(long, value_name = "F")]
    pub thresh: Option<f32>,
    /// Edge-length penalty weight.
    #[arg(long, value_name = "F")]
    pub lambda_edge_length: Option<f32>,
    /// Skinny-triangle penalty weight.
    #[arg(long, value_name = "F")]
    pub lambda_skinny: Option<f32>,
}

#[derive(Debug, Serialize)]
struct SimplifyReport {
    vertices_before: usize,
    faces_before: usize,
    vertices: usize,
    faces: usize,
    target_faces: usize,
    #[serde(flatten)]
    stats: OpStatsReport,
}

/// Executes `wgmesh simplify`.
///
/// # Errors
///
/// Returns [`wgmesh::WgMeshError::InvalidInput`] for invalid options or an
/// unsupported output format, and propagates mesh loading, context creation,
/// simplification, readback and output write failures. No output file is
/// created when any step fails.
pub fn run(global: &GlobalArgs, requested: Backend, args: SimplifyArgs) -> Result<()> {
    let options = build_options(&args)?;
    validate_output_format(&args.output)?;

    let input_name = file_name(&args.input);
    let output_name = file_name(&args.output);
    verbose(global.verbose, format!("loading {input_name}"));
    let data = load_mesh(&args.input)?;
    let ctx = GpuContext::new(requested)?;
    let mut mesh = Mesh::from_mesh_data(&ctx, data)?;
    let vertices_before = mesh.num_vertices();
    let faces_before = mesh.num_faces();
    verbose(
        global.verbose,
        format!(
            "loaded {input_name}: {vertices_before} vertices, {faces_before} faces, backend {}",
            backend_name(mesh.backend())
        ),
    );

    let stats = mesh.simplify(options)?;
    let data = mesh.to_cpu()?;
    verbose(
        global.verbose,
        format!(
            "simplified to {} vertices, {} faces, backend {}",
            data.num_vertices(),
            data.num_faces(),
            backend_name(stats.backend())
        ),
    );
    verbose(global.verbose, format!("writing {output_name}"));
    write_mesh_output(&args.output, &data)?;
    verbose(global.verbose, format!("wrote {output_name}"));

    let report = SimplifyReport {
        vertices_before,
        faces_before,
        vertices: data.num_vertices(),
        faces: data.num_faces(),
        target_faces: options.target_faces(),
        stats: OpStatsReport::new(&mesh, &stats),
    };
    if global.json {
        print_json(&report)
    } else {
        print_text(&report)
    }
}

fn build_options(args: &SimplifyArgs) -> Result<SimplifyOptions> {
    let mut options = SimplifyOptions::default().with_target_faces(args.target_faces);
    if let Some(thresh) = args.thresh {
        options = options.with_thresh(thresh);
    }
    if let Some(lambda_edge_length) = args.lambda_edge_length {
        options = options.with_lambda_edge_length(lambda_edge_length);
    }
    if let Some(lambda_skinny) = args.lambda_skinny {
        options = options.with_lambda_skinny(lambda_skinny);
    }
    options.validate()?;
    Ok(options)
}

fn print_text(report: &SimplifyReport) -> Result<()> {
    print_line(&format!(
        "vertices: {} -> {}",
        report.vertices_before, report.vertices
    ))?;
    print_line(&format!(
        "faces: {} -> {} (target {})",
        report.faces_before, report.faces, report.target_faces
    ))?;
    print_line(&format!("backend: {}", report.stats.backend))?;
    print_line(&format!(
        "requested_backend: {}",
        report.stats.requested_backend
    ))?;
    print_line(&format!(
        "adapter: {}",
        report.stats.adapter.as_deref().unwrap_or("none")
    ))?;
    print_line(&format!("stages: {}", report.stats.stages))?;
    print_line(&format!("dispatches: {}", report.stats.dispatches))?;
    print_line(&format!("elapsed_ms: {:.3}", report.stats.elapsed_ms))
}
