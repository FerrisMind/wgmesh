//! `wgmesh bvh` command: unsigned/signed distance and ray-trace queries.
//!
//! # Query file format
//!
//! The query file is UTF-8 text. Lines are trimmed; blank lines and lines
//! whose first non-whitespace character is `#` are ignored. Every data line is
//! split on whitespace and must contain exactly three finite floats (`x y z`)
//! for `--mode unsigned` or `--mode signed`, or exactly six finite floats
//! (`ox oy oz dx dy dz`) for `--mode ray`. Ray directions must be non-zero and
//! keep the miss position `origin + 1000 * direction` finite on every axis. An
//! empty file or a file with only comments is valid and yields an empty query
//! list. Parse errors report the physical line number and the sanitized query
//! file name.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use wgmesh::ErrorDetail;

use clap::{Args, ValueEnum};
use serde::Serialize;
use wgmesh::io::{MAX_INPUT_BYTES, load_mesh};
use wgmesh::{
    Backend, DistanceOptions, DistanceResult, GpuContext, Mesh, RayTraceResult, Result,
    SignedDistanceMode, SignedDistanceOptions, WgMeshError,
};

use super::GlobalArgs;
use super::report::{
    ContextOpStatsReport, backend_name, file_name, io_error, print_json, print_line, verbose,
};

/// Maximum ray distance used by the miss sentinel.
const MAX_RAY_DISTANCE: f32 = 1000.0;

/// Maximum absolute distance-query coordinate accepted by the facade.
const MAX_QUERY_COORDINATE: f32 = 1e18;

/// Absolute `f64` bound on `abs(origin) + 1000 * abs(direction)`.
const MAX_OUTPUT_BOUND: f64 = f32::MAX as f64;

/// Arguments for `wgmesh bvh`.
#[derive(Debug, Args)]
pub struct BvhArgs {
    /// Input mesh file; the format is inferred from the extension.
    pub input: std::path::PathBuf,
    /// Query file: UTF-8 text; blank and `#` lines are ignored, data lines hold
    /// `x y z` for unsigned/signed or `ox oy oz dx dy dz` for ray.
    #[arg(long, value_name = "FILE")]
    pub query: std::path::PathBuf,
    /// Query mode: unsigned distance, signed distance or ray trace.
    #[arg(long, value_enum, value_name = "MODE")]
    pub mode: BvhModeArg,
    /// Signed-distance mode; valid only with `--mode signed` (defaults to watertight).
    #[arg(long, value_enum, value_name = "MODE")]
    pub signed_mode: Option<SignedModeArg>,
    /// Include barycentric UVW coordinates for unsigned/signed queries.
    #[arg(long)]
    pub uvw: bool,
}

/// Query mode requested on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BvhModeArg {
    /// Unbounded closest-point distance and closest face id.
    Unsigned,
    /// Closest-point distance signed by the requested signed mode.
    Signed,
    /// Ray hit or miss records for origin/direction pairs.
    Ray,
}

impl BvhModeArg {
    /// Returns the stable lowercase mode name used in reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::Unsigned => "unsigned",
            Self::Signed => "signed",
            Self::Ray => "ray",
        }
    }
}

/// Signed-distance evaluation mode requested on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SignedModeArg {
    /// Closest point plus averaged nearby unit normals.
    Watertight,
    /// Closest point signed by 32 Fibonacci-lattice stab rays in both directions.
    #[value(name = "raystab")]
    RayStab,
}

impl SignedModeArg {
    /// Returns the stable lowercase signed-mode name used in reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::Watertight => "watertight",
            Self::RayStab => "raystab",
        }
    }

    /// Maps to the facade signed-distance mode.
    fn distance_mode(self) -> SignedDistanceMode {
        match self {
            Self::Watertight => SignedDistanceMode::Watertight,
            Self::RayStab => SignedDistanceMode::RayStab,
        }
    }
}

#[derive(Debug, Serialize)]
struct BvhReport {
    mode: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    signed_mode: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    uvw: Option<bool>,
    queries: Vec<QueryReport>,
    #[serde(flatten)]
    stats: ContextOpStatsReport,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum QueryReport {
    Distance(DistanceQueryReport),
    Ray(RayQueryReport),
}

#[derive(Debug, Serialize)]
struct DistanceQueryReport {
    distance: f32,
    face_id: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    uvw: Option<[f32; 3]>,
}

#[derive(Debug, Serialize)]
struct RayQueryReport {
    position: [f32; 3],
    face_id: Option<u32>,
    depth: f32,
}

struct QuerySet {
    points: Vec<[f32; 3]>,
    origins: Vec<[f32; 3]>,
    directions: Vec<[f32; 3]>,
}

/// Executes `wgmesh bvh`.
///
/// # Errors
///
/// Returns [`wgmesh::WgMeshError::InvalidInput`] with a line number for
/// malformed query files, and propagates mesh loading, context creation, mesh
/// construction, query and stdout write failures.
pub fn run(global: &GlobalArgs, requested: Backend, args: BvhArgs) -> Result<()> {
    let query_name = file_name(&args.query);
    verbose(global.verbose, format!("reading query file {query_name}"));
    let queries = parse_query_file(&args.query, &query_name, args.mode)?;
    let signed_mode = args.signed_mode.unwrap_or(SignedModeArg::Watertight);

    let input_name = file_name(&args.input);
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

    let (signed_mode_name, uvw_report, query_reports, stats) = match args.mode {
        BvhModeArg::Unsigned => {
            let options = DistanceOptions::default().with_uvw(args.uvw);
            let result = mesh.unsigned_distance(&queries.points, options)?;
            let reports = distance_reports(&result, args.uvw)?;
            let stats = result.stats().clone();
            (None, Some(args.uvw), reports, stats)
        }
        BvhModeArg::Signed => {
            let options = SignedDistanceOptions::default()
                .with_mode(signed_mode.distance_mode())
                .with_uvw(args.uvw);
            verbose(
                global.verbose,
                format!("signed mode {}", signed_mode.name()),
            );
            let result = mesh.signed_distance(&queries.points, options)?;
            let reports = distance_reports(&result, args.uvw)?;
            let stats = result.stats().clone();
            (Some(signed_mode.name()), Some(args.uvw), reports, stats)
        }
        BvhModeArg::Ray => {
            let result = mesh.ray_trace(&queries.origins, &queries.directions)?;
            let reports = ray_reports(&result);
            let stats = result.stats().clone();
            (None, None, reports, stats)
        }
    };

    let report = BvhReport {
        mode: args.mode.name(),
        signed_mode: signed_mode_name,
        uvw: uvw_report,
        queries: query_reports,
        stats: ContextOpStatsReport::new(&mesh, &stats, &ctx),
    };
    if global.json {
        print_json(&report)
    } else {
        print_text(&report)
    }
}

/// Reads a query file with the same hard byte bound as mesh inputs.
fn read_query_file(path: &Path, name: &str) -> Result<Vec<u8>> {
    let file = File::open(path).map_err(|error| io_error(name, error))?;
    let metadata = file.metadata().map_err(|error| io_error(name, error))?;
    if metadata.is_file() && metadata.len() > MAX_INPUT_BYTES {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "query file {name}: size {} bytes exceeds maximum supported input size {MAX_INPUT_BYTES} bytes",
            metadata.len()
        ))));
    }
    let capacity = usize::try_from(metadata.len().min(16 * 1024 * 1024)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(capacity);
    file.take(MAX_INPUT_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| io_error(name, error))?;
    if bytes.len() as u64 > MAX_INPUT_BYTES {
        return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "query file {name}: content exceeds maximum supported input size {MAX_INPUT_BYTES} bytes"
        ))));
    }
    Ok(bytes)
}

/// Parses the query file for `mode`, reporting sanitized line-numbered errors.
fn parse_query_file(path: &Path, name: &str, mode: BvhModeArg) -> Result<QuerySet> {
    let bytes = read_query_file(path, name)?;
    let text = String::from_utf8(bytes).map_err(|error| {
        let valid = error.utf8_error().valid_up_to();
        let line = 1 + error.as_bytes()[..valid]
            .iter()
            .filter(|&&byte| byte == b'\n')
            .count();
        line_error_with_source(name, line, "invalid UTF-8", error)
    })?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);

    let mut set = QuerySet {
        points: Vec::new(),
        origins: Vec::new(),
        directions: Vec::new(),
    };
    for (index, raw_line) in text.lines().enumerate() {
        let line_number = index + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        match mode {
            BvhModeArg::Unsigned | BvhModeArg::Signed => {
                if tokens.len() != 3 {
                    return Err(line_error(
                        name,
                        line_number,
                        format!("expected 3 coordinates, got {}", tokens.len()),
                    ));
                }
                let point = parse_triple(&tokens, name, line_number, "point")?;
                validate_distance_point(point, name, line_number)?;
                set.points.push(point);
            }
            BvhModeArg::Ray => {
                if tokens.len() != 6 {
                    return Err(line_error(
                        name,
                        line_number,
                        format!(
                            "expected 6 values (ox oy oz dx dy dz), got {}",
                            tokens.len()
                        ),
                    ));
                }
                let origin = parse_triple(&tokens[..3], name, line_number, "ray origin")?;
                let direction = parse_triple(&tokens[3..], name, line_number, "ray direction")?;
                validate_ray(origin, direction, name, line_number)?;
                set.origins.push(origin);
                set.directions.push(direction);
            }
        }
    }
    Ok(set)
}

/// Builds a query-file error naming only the sanitized file name and line.
fn line_error(name: &str, line: usize, message: impl AsRef<str>) -> WgMeshError {
    WgMeshError::InvalidInput(ErrorDetail::new(format!(
        "query file {name} line {line}: {}",
        message.as_ref()
    )))
}

/// Builds a query-file error while preserving the external error as its source.
fn line_error_with_source(
    name: &str,
    line: usize,
    message: impl AsRef<str>,
    source: impl std::error::Error + Send + Sync + 'static,
) -> WgMeshError {
    WgMeshError::InvalidInput(ErrorDetail::with_source(
        format!("query file {name} line {line}: {}", message.as_ref()),
        source,
    ))
}

/// Parses three finite floats from consecutive whitespace-separated tokens.
fn parse_triple(tokens: &[&str], name: &str, line: usize, label: &str) -> Result<[f32; 3]> {
    let mut values = [0.0_f32; 3];
    for (axis, token) in tokens.iter().enumerate() {
        let value = token.parse::<f32>().map_err(|error| {
            line_error_with_source(
                name,
                line,
                format!("invalid number for {label}: {token:?}"),
                error,
            )
        })?;
        if !value.is_finite() {
            return Err(line_error(name, line, format!("{label} must be finite")));
        }
        values[axis] = value;
    }
    Ok(values)
}

/// Validates the distance-query coordinate bound with source line context.
fn validate_distance_point(point: [f32; 3], name: &str, line: usize) -> Result<()> {
    if point.iter().any(|value| value.abs() > MAX_QUERY_COORDINATE) {
        return Err(line_error(
            name,
            line,
            format!(
                "point exceeds the supported distance-query coordinate range (|coordinate| <= {MAX_QUERY_COORDINATE:e})"
            ),
        ));
    }
    Ok(())
}

/// Validates a ray direction and the D3 finite-output bound for its miss point.
fn validate_ray(origin: [f32; 3], direction: [f32; 3], name: &str, line: usize) -> Result<()> {
    if direction[0] == 0.0 && direction[1] == 0.0 && direction[2] == 0.0 {
        return Err(line_error(name, line, "ray direction must be non-zero"));
    }
    let max_distance = f64::from(MAX_RAY_DISTANCE);
    for axis in 0..3 {
        let origin_abs = f64::from(origin[axis]).abs();
        let direction_abs = f64::from(direction[axis]).abs();
        if origin_abs > MAX_OUTPUT_BOUND
            || direction_abs > (MAX_OUTPUT_BOUND - origin_abs) / max_distance
        {
            return Err(line_error(
                name,
                line,
                "ray origin and direction exceed the finite output range",
            ));
        }
        let miss = origin[axis] + MAX_RAY_DISTANCE * direction[axis];
        if !miss.is_finite() {
            return Err(line_error(
                name,
                line,
                "ray origin and direction exceed the finite output range",
            ));
        }
    }
    Ok(())
}

fn distance_reports(result: &DistanceResult, return_uvw: bool) -> Result<Vec<QueryReport>> {
    if return_uvw
        && result
            .uvw()
            .is_none_or(|values| values.len() != result.len())
    {
        return Err(WgMeshError::InternalError(ErrorDetail::new(
            "distance result is missing requested UVW output",
        )));
    }
    let uvw = result.uvw();
    let reports = result
        .distances()
        .iter()
        .zip(result.face_ids())
        .enumerate()
        .map(|(index, (&distance, &face_id))| {
            QueryReport::Distance(DistanceQueryReport {
                distance,
                face_id,
                uvw: uvw.map(|values| values[index]),
            })
        })
        .collect();
    Ok(reports)
}

fn ray_reports(result: &RayTraceResult) -> Vec<QueryReport> {
    result
        .positions()
        .iter()
        .zip(result.face_ids())
        .zip(result.depths())
        .map(|((&position, &face_id), &depth)| {
            QueryReport::Ray(RayQueryReport {
                position,
                face_id,
                depth,
            })
        })
        .collect()
}

fn print_text(report: &BvhReport) -> Result<()> {
    for (index, query) in report.queries.iter().enumerate() {
        match query {
            QueryReport::Distance(query) => {
                let mut line = format!(
                    "query {index}: distance {:.6}, face_id {}",
                    query.distance, query.face_id
                );
                if let Some(uvw) = query.uvw {
                    line.push_str(&format!(
                        ", uvw [{:.6}, {:.6}, {:.6}]",
                        uvw[0], uvw[1], uvw[2]
                    ));
                }
                print_line(&line)?;
            }
            QueryReport::Ray(query) => {
                let face_id = query
                    .face_id
                    .map_or_else(|| "none".to_owned(), |id| id.to_string());
                print_line(&format!(
                    "query {index}: position [{:.6}, {:.6}, {:.6}], face_id {face_id}, depth {:.6}",
                    query.position[0], query.position[1], query.position[2], query.depth
                ))?;
            }
        }
    }
    print_line(&format!("mode: {}", report.mode))?;
    if let Some(signed_mode) = report.signed_mode {
        print_line(&format!("signed_mode: {signed_mode}"))?;
    }
    if let Some(uvw) = report.uvw {
        print_line(&format!("uvw: {uvw}"))?;
    }
    print_line(&format!("queries: {}", report.queries.len()))?;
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

#[cfg(test)]
mod tests;
