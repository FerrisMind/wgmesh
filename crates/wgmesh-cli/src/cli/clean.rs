//! `wgmesh clean` command: ordered cleanup stages with per-stage reporting.

use clap::Args;
use serde::Serialize;
use wgmesh::ErrorDetail;
use wgmesh::io::load_mesh;
use wgmesh::{
    Backend, FillHolesOptions, GpuContext, Mesh, OpStats, RemoveDegenerateOptions,
    RemoveSmallComponentsOptions, Result, WgMeshError,
};

use super::GlobalArgs;
use super::output::{validate_output_format, write_mesh_output};
use super::report::{OpStatsReport, backend_name, file_name, print_json, print_line, verbose};

/// Arguments for `wgmesh clean`.
#[derive(Debug, Args)]
pub struct CleanArgs {
    /// Input mesh file; the format is inferred from the extension.
    pub input: std::path::PathBuf,
    /// Output mesh file; the format is inferred from the extension.
    pub output: std::path::PathBuf,
    /// Remove duplicate faces, keeping the first occurrence.
    ///
    /// The spec-compatible `--remove-duplicates` spelling is accepted as an
    /// alias.
    #[arg(long, alias = "remove-duplicates")]
    pub remove_duplicate_faces: bool,
    /// Remove repeated-index and degenerate faces.
    #[arg(long)]
    pub remove_degenerate_faces: bool,
    /// Absolute area threshold for degenerate faces.
    #[arg(long, value_name = "THRESH", requires = "remove_degenerate_faces")]
    pub degenerate_abs_thresh: Option<f32>,
    /// Relative area threshold for degenerate faces.
    #[arg(long, value_name = "THRESH", requires = "remove_degenerate_faces")]
    pub degenerate_rel_thresh: Option<f32>,
    /// Fill boundary holes with perimeter below `MAX_PERIMETER`.
    #[arg(long, value_name = "MAX_PERIMETER")]
    pub fill_holes: Option<f32>,
    /// Repair non-manifold edges by splitting vertices.
    #[arg(long, conflicts_with = "remove_non_manifold_faces")]
    pub repair_non_manifold_edges: bool,
    /// Drop faces beyond the first two incident to a non-manifold edge.
    #[arg(long, conflicts_with = "repair_non_manifold_edges")]
    pub remove_non_manifold_faces: bool,
    /// Remove connected components whose area is below `MIN_AREA`.
    #[arg(long, value_name = "MIN_AREA")]
    pub remove_small_components: Option<f32>,
    /// Make face winding consistent across manifold adjacency.
    #[arg(long)]
    pub unify_face_orientations: bool,
    /// Remove vertices not referenced by any face.
    #[arg(long)]
    pub remove_unreferenced_vertices: bool,
}

#[derive(Debug, Clone, Copy)]
enum StageKind {
    RemoveDuplicateFaces,
    RemoveDegenerateFaces(RemoveDegenerateOptions),
    FillHoles(FillHolesOptions),
    RepairNonManifoldEdges,
    RemoveNonManifoldFaces,
    RemoveSmallConnectedComponents(RemoveSmallComponentsOptions),
    UnifyFaceOrientations,
    RemoveUnreferencedVertices,
}

impl StageKind {
    fn name(self) -> &'static str {
        match self {
            Self::RemoveDuplicateFaces => "remove_duplicate_faces",
            Self::RemoveDegenerateFaces(_) => "remove_degenerate_faces",
            Self::FillHoles(_) => "fill_holes",
            Self::RepairNonManifoldEdges => "repair_non_manifold_edges",
            Self::RemoveNonManifoldFaces => "remove_non_manifold_faces",
            Self::RemoveSmallConnectedComponents(_) => "remove_small_components",
            Self::UnifyFaceOrientations => "unify_face_orientations",
            Self::RemoveUnreferencedVertices => "remove_unreferenced_vertices",
        }
    }

    fn apply(self, mesh: &mut Mesh) -> Result<OpStats> {
        match self {
            Self::RemoveDuplicateFaces => mesh.remove_duplicate_faces(),
            Self::RemoveDegenerateFaces(options) => mesh.remove_degenerate_faces(options),
            Self::FillHoles(options) => mesh.fill_holes(options),
            Self::RepairNonManifoldEdges => mesh.repair_non_manifold_edges(),
            Self::RemoveNonManifoldFaces => mesh.remove_non_manifold_faces(),
            Self::RemoveSmallConnectedComponents(options) => {
                mesh.remove_small_connected_components(options)
            }
            Self::UnifyFaceOrientations => mesh.unify_face_orientations(),
            Self::RemoveUnreferencedVertices => mesh.remove_unreferenced_vertices(),
        }
    }
}

#[derive(Debug, Serialize)]
struct CleanReport {
    vertices: usize,
    faces: usize,
    stages: Vec<StageReport>,
    backend: String,
    requested_backend: String,
    adapter: Option<String>,
}

#[derive(Debug, Serialize)]
struct StageReport {
    name: &'static str,
    vertices_before: usize,
    vertices_after: usize,
    faces_before: usize,
    faces_after: usize,
    #[serde(flatten)]
    stats: OpStatsReport,
}

/// Executes `wgmesh clean`.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] for unsupported output formats or
/// invalid stage options, and propagates mesh loading, context creation,
/// cleanup stage, readback and output write failures. No output file is
/// created when any step fails.
pub fn run(global: &GlobalArgs, requested: Backend, args: CleanArgs) -> Result<()> {
    validate_output_format(&args.output)?;
    let stages = build_stages(&args)?;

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

    let mut reports = Vec::with_capacity(stages.len());
    for stage in stages {
        let name = stage.name();
        let vertices_before = mesh.num_vertices();
        let faces_before = mesh.num_faces();
        verbose(global.verbose, format!("stage {name}: start"));
        let stats = stage.apply(&mut mesh)?;
        let report = StageReport {
            name,
            vertices_before,
            vertices_after: mesh.num_vertices(),
            faces_before,
            faces_after: mesh.num_faces(),
            stats: OpStatsReport::new(&mesh, &stats),
        };
        verbose(
            global.verbose,
            format!(
                "stage {name}: vertices {} -> {}, faces {} -> {}, backend {}",
                report.vertices_before,
                report.vertices_after,
                report.faces_before,
                report.faces_after,
                report.stats.backend
            ),
        );
        reports.push(report);
    }

    let data = mesh.to_cpu()?;
    verbose(global.verbose, format!("writing {output_name}"));
    write_mesh_output(&args.output, &data)?;
    verbose(global.verbose, format!("wrote {output_name}"));

    let adapter = if matches!(mesh.backend(), Backend::Gpu(_)) {
        ctx.adapter_info().ok().map(|info| info.name.clone())
    } else {
        None
    };
    let report = CleanReport {
        vertices: data.num_vertices(),
        faces: data.num_faces(),
        stages: reports,
        backend: backend_name(mesh.backend()).to_owned(),
        requested_backend: backend_name(mesh.requested_backend()).to_owned(),
        adapter,
    };
    if global.json {
        print_json(&report)
    } else {
        print_text(&report)
    }
}

fn build_stages(args: &CleanArgs) -> Result<Vec<StageKind>> {
    if args.repair_non_manifold_edges && args.remove_non_manifold_faces {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(
            "--repair-non-manifold-edges conflicts with --remove-non-manifold-faces",
        )));
    }
    let mut stages = Vec::new();
    if args.remove_duplicate_faces {
        stages.push(StageKind::RemoveDuplicateFaces);
    }
    if args.remove_degenerate_faces {
        let mut options = RemoveDegenerateOptions::default();
        if let Some(abs_thresh) = args.degenerate_abs_thresh {
            options = options.with_abs_thresh(abs_thresh);
        }
        if let Some(rel_thresh) = args.degenerate_rel_thresh {
            options = options.with_rel_thresh(rel_thresh);
        }
        options.validate()?;
        stages.push(StageKind::RemoveDegenerateFaces(options));
    }
    if let Some(max_hole_perimeter) = args.fill_holes {
        let options = FillHolesOptions::default().with_max_hole_perimeter(max_hole_perimeter);
        options.validate()?;
        stages.push(StageKind::FillHoles(options));
    }
    if args.repair_non_manifold_edges {
        stages.push(StageKind::RepairNonManifoldEdges);
    }
    if args.remove_non_manifold_faces {
        stages.push(StageKind::RemoveNonManifoldFaces);
    }
    if let Some(min_area) = args.remove_small_components {
        let options = RemoveSmallComponentsOptions::default().with_min_area(min_area);
        options.validate()?;
        stages.push(StageKind::RemoveSmallConnectedComponents(options));
    }
    if args.unify_face_orientations {
        stages.push(StageKind::UnifyFaceOrientations);
    }
    if args.remove_unreferenced_vertices {
        stages.push(StageKind::RemoveUnreferencedVertices);
    }
    Ok(stages)
}

fn print_text(report: &CleanReport) -> Result<()> {
    for stage in &report.stages {
        print_line(&format!(
            "stage {}: vertices {} -> {}, faces {} -> {}, backend {}, stages {}, dispatches {}, elapsed_ms {:.3}",
            stage.name,
            stage.vertices_before,
            stage.vertices_after,
            stage.faces_before,
            stage.faces_after,
            stage.stats.backend,
            stage.stats.stages,
            stage.stats.dispatches,
            stage.stats.elapsed_ms
        ))?;
    }
    if report.stages.is_empty() {
        print_line("stages: none")?;
    }
    print_line(&format!("vertices: {}", report.vertices))?;
    print_line(&format!("faces: {}", report.faces))?;
    print_line(&format!("backend: {}", report.backend))?;
    print_line(&format!("requested_backend: {}", report.requested_backend))?;
    print_line(&format!(
        "adapter: {}",
        report.adapter.as_deref().unwrap_or("none")
    ))
}
