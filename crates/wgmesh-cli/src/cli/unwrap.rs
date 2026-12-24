//! `wgmesh unwrap` command: UV unwrap with OBJ+UV output.

use clap::Args;
use serde::Serialize;
use wgmesh::io::load_mesh;
use wgmesh::{Backend, GpuContext, Mesh, PackOptions, Result, UvUnwrapOptions};

use super::GlobalArgs;
use super::output::{validate_unwrap_output_path, write_unwrap_output};
use super::report::{
    ContextOpStatsReport, backend_name, file_name, print_json, print_line, verbose,
};

/// Arguments for `wgmesh unwrap`.
///
/// The output must use the `.obj` extension and receives one UV coordinate
/// per output vertex. The report `charts` count is the reference chart-partition
/// count, not the xatlas global chart count.
#[derive(Debug, Args)]
pub struct UnwrapArgs {
    /// Input mesh file; the format is inferred from the extension.
    pub input: std::path::PathBuf,
    /// Output OBJ file with UVs; the `.obj` extension is required.
    pub output: std::path::PathBuf,
    /// Atlas page size in texels (at least 1).
    #[arg(
        long,
        value_name = "N",
        default_value_t = 1024,
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    pub page_size: u32,
    /// Atlas padding in texels.
    #[arg(long, value_name = "P", default_value_t = 2)]
    pub padding: u32,
}

#[derive(Debug, Serialize)]
struct UnwrapReport {
    vertices: usize,
    faces: usize,
    /// the reference chart-partition count (`UvUnwrapResult::chart_count()`), not
    /// the xatlas global chart count.
    charts: u32,
    atlas_width: u32,
    atlas_height: u32,
    #[serde(flatten)]
    stats: ContextOpStatsReport,
}

/// Executes `wgmesh unwrap`.
///
/// The unwrap options and `.obj` output format are validated before any mesh
/// work so invalid requests fail without creating or modifying an output
/// file. The output is written atomically only after a successful unwrap.
///
/// # Errors
///
/// Returns [`wgmesh::WgMeshError::InvalidInput`] for invalid options or a
/// non-`.obj` output path, and propagates mesh loading, context creation,
/// unwrap, output write and stdout write failures.
pub fn run(global: &GlobalArgs, requested: Backend, args: UnwrapArgs) -> Result<()> {
    let options = build_options(&args)?;
    validate_unwrap_output_path(&args.output)?;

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
            "unwrapping page_size {}, padding {}",
            options.pack().resolution(),
            options.pack().padding()
        ),
    );

    let result = mesh.uv_unwrap(options)?;
    verbose(
        global.verbose,
        format!(
            "unwrapped to {} vertices, {} faces, {} charts, atlas {}x{}, backend {}",
            result.vertices().len(),
            result.faces().len(),
            result.chart_count(),
            result.atlas_width(),
            result.atlas_height(),
            backend_name(result.stats().backend())
        ),
    );
    verbose(global.verbose, format!("writing {output_name}"));
    write_unwrap_output(&args.output, &result)?;
    verbose(global.verbose, format!("wrote {output_name}"));

    let report = UnwrapReport {
        vertices: result.vertices().len(),
        faces: result.faces().len(),
        charts: result.chart_count(),
        atlas_width: result.atlas_width(),
        atlas_height: result.atlas_height(),
        stats: ContextOpStatsReport::new(&mesh, result.stats(), &ctx),
    };
    if global.json {
        print_json(&report)
    } else {
        print_text(&report)
    }
}

fn build_options(args: &UnwrapArgs) -> Result<UvUnwrapOptions> {
    let options = UvUnwrapOptions::default().with_pack(
        PackOptions::default()
            .with_resolution(args.page_size)
            .with_padding(args.padding),
    );
    options.validate()?;
    Ok(options)
}

fn print_text(report: &UnwrapReport) -> Result<()> {
    print_line(&format!("vertices: {}", report.vertices))?;
    print_line(&format!("faces: {}", report.faces))?;
    print_line(&format!("charts: {}", report.charts))?;
    print_line(&format!("atlas_width: {}", report.atlas_width))?;
    print_line(&format!("atlas_height: {}", report.atlas_height))?;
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
