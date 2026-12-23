//! `wgmesh info` command: mesh counts, backend details and analysis metrics.

use std::time::Instant;

use clap::Args;
use serde::Serialize;
use wgmesh::io::load_mesh;
use wgmesh::{Backend, GpuContext, Mesh, Result};

use super::GlobalArgs;
use super::report::{backend_name, elapsed_ms, file_name, print_json, print_line, verbose};

/// Arguments for `wgmesh info`.
#[derive(Debug, Args)]
pub struct InfoArgs {
    /// Mesh file to inspect; the format is inferred from the extension.
    pub mesh: std::path::PathBuf,
    /// Report mesh counts without computing geometry and connectivity.
    #[arg(long)]
    pub skip_analysis: bool,
}

#[derive(Debug, Serialize)]
struct InfoReport {
    vertices: usize,
    faces: usize,
    edges: Option<usize>,
    boundaries: Option<usize>,
    face_components: Option<usize>,
    boundary_loops: Option<usize>,
    euler_characteristic: Option<i64>,
    backend: String,
    requested_backend: String,
    adapter: Option<String>,
    wgpu_backend: Option<String>,
    stages: u32,
    dispatches: u32,
    elapsed_ms: f64,
    skipped_analysis: bool,
}

/// Executes `wgmesh info`.
///
/// `stages` reports one analysis stage when geometry and connectivity are
/// computed and zero when analysis is skipped. `dispatches` is zero because
/// the facade analysis caches do not expose GPU pass counts; `elapsed_ms`
/// measures the analysis call in the CLI.
///
/// # Errors
///
/// Propagates mesh loading, context creation, mesh construction and analysis
/// errors, and stdout write failures.
pub fn run(global: &GlobalArgs, requested: Backend, args: InfoArgs) -> Result<()> {
    let name = file_name(&args.mesh);
    verbose(global.verbose, format!("loading {name}"));
    let data = load_mesh(&args.mesh)?;
    let ctx = GpuContext::new(requested)?;
    let mut mesh = Mesh::from_mesh_data(&ctx, data)?;
    let vertices = mesh.num_vertices();
    let faces = mesh.num_faces();
    verbose(
        global.verbose,
        format!(
            "loaded {name}: {vertices} vertices, {faces} faces, backend {}",
            backend_name(mesh.backend())
        ),
    );

    let analysis = if args.skip_analysis {
        Analysis::default()
    } else {
        let started = Instant::now();
        mesh.geometry()?;
        let connectivity = mesh.connectivity()?;
        let elapsed = started.elapsed();
        Analysis {
            edges: Some(connectivity.num_edges()),
            boundaries: Some(connectivity.num_boundaries()),
            face_components: Some(connectivity.num_face_components()),
            boundary_loops: Some(connectivity.num_boundary_loops()),
            elapsed,
        }
    };

    let gpu_backed = matches!(mesh.backend(), Backend::Gpu(_));
    let adapter = if gpu_backed {
        ctx.adapter_info().ok().map(|info| info.name.clone())
    } else {
        None
    };
    let wgpu_backend = if gpu_backed {
        ctx.wgpu_backend().map(|backend| backend.to_string())
    } else {
        None
    };
    let analysis_ran = !args.skip_analysis;
    let report = InfoReport {
        vertices,
        faces,
        edges: analysis.edges,
        boundaries: analysis.boundaries,
        face_components: analysis.face_components,
        boundary_loops: analysis.boundary_loops,
        euler_characteristic: analysis
            .edges
            .map(|edges| vertices as i64 - edges as i64 + faces as i64),
        backend: backend_name(mesh.backend()).to_owned(),
        requested_backend: backend_name(mesh.requested_backend()).to_owned(),
        adapter,
        wgpu_backend,
        stages: u32::from(analysis_ran),
        dispatches: 0,
        elapsed_ms: elapsed_ms(analysis.elapsed),
        skipped_analysis: args.skip_analysis,
    };

    if global.json {
        print_json(&report)
    } else {
        print_text(&name, &report)
    }
}

#[derive(Debug, Default)]
struct Analysis {
    edges: Option<usize>,
    boundaries: Option<usize>,
    face_components: Option<usize>,
    boundary_loops: Option<usize>,
    elapsed: std::time::Duration,
}

fn print_text(name: &str, report: &InfoReport) -> Result<()> {
    let mut lines = vec![
        format!("mesh: {name}"),
        format!("vertices: {}", report.vertices),
        format!("faces: {}", report.faces),
    ];
    if report.skipped_analysis {
        lines.push("analysis: skipped".to_owned());
    } else {
        lines.push(format!("edges: {}", display_option(report.edges)));
        lines.push(format!("boundaries: {}", display_option(report.boundaries)));
        lines.push(format!(
            "face_components: {}",
            display_option(report.face_components)
        ));
        lines.push(format!(
            "boundary_loops: {}",
            display_option(report.boundary_loops)
        ));
        lines.push(format!(
            "euler_characteristic: {}",
            display_option(report.euler_characteristic)
        ));
    }
    lines.push(format!("backend: {}", report.backend));
    lines.push(format!("requested_backend: {}", report.requested_backend));
    lines.push(format!(
        "adapter: {}",
        report.adapter.as_deref().unwrap_or("none")
    ));
    lines.push(format!(
        "wgpu_backend: {}",
        report.wgpu_backend.as_deref().unwrap_or("none")
    ));
    lines.push(format!("stages: {}", report.stages));
    lines.push(format!("dispatches: {}", report.dispatches));
    lines.push(format!("elapsed_ms: {:.3}", report.elapsed_ms));
    for line in lines {
        print_line(&line)?;
    }
    Ok(())
}

fn display_option<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(|| "null".to_owned(), |value| value.to_string())
}
