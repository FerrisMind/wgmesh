//! Criterion stage benchmarks for the `wgmesh` facade.
//!
//! Synthetic triangle-grid meshes at 5000, 50000, 500000 and 1000000 faces
//! (overridable with `WGMESH_BENCH_SIZES`) run through the locked stage IDs on
//! the CPU backend and, when a compute adapter is available, on the GPU backend
//! (`Backend::Gpu(AdapterPreference::Auto)`). Only public facade APIs are used.
//!
//! `WGMESH_BENCH_SMOKE=1` restricts sizes to 5000 and sets the Criterion
//! sample size to 10. `WGMESH_BENCH_SKIP_PROBE=1` skips the probe phase (the
//! `op_stats` metadata map stays empty). The metadata field `probe_skipped` is
//! `true` whenever the probe did not run, either because of
//! `WGMESH_BENCH_SKIP_PROBE=1` or because `--list` was requested. The GPU
//! benchmark selects its adapter through
//! `wgmesh_gpu_testkit::TestSelection` (`WGMESH_TEST_BACKEND`,
//! `WGMESH_TEST_ADAPTER`) and honours `WGMESH_REQUIRE_GPU`.
//!
//! Before Criterion registers a backend stage, the bench tries the stage
//! once; `--list` and `--ignored` run no trials because neither runs a
//! benchmark. The trial is the stage itself on a fresh throwaway mesh for
//! `upload`, `preprocess`, `charts`, `xatlas_total`, `simplify` and
//! `remesh`, one `to_cpu()` on the prepared mesh for `readback`, and the
//! warm-up call on the prepared mesh for `bvh_ray`, `bvh_unsigned` and
//! `bvh_signed`; `xatlas_only` and the optional bunny stage have no trial.
//! Trials run only for benchmarks Criterion's filter may select: no FILTER
//! means all, `--exact` means that one ID, a plain-literal FILTER (after one
//! leading `^` and one trailing `$` are stripped) means the IDs containing
//! it, and anything else means all. A trial that fails with a device limit
//! skips the stage with an explicit message instead of aborting the
//! remaining benchmarks; any other failure aborts the run.

#![forbid(unsafe_code)]

use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use criterion::measurement::WallTime;
use criterion::{BatchSize, BenchmarkGroup, Criterion, Throughput};
use serde_json::{Map, Value, json};
use wgmesh::{
    AdapterPreference, Backend, ChartData, ComputeChartsOptions, DistanceOptions, GpuContext, Mesh,
    MeshData, OpStats, RemeshOptions, SignedDistanceOptions, SimplifyOptions, UvUnwrapOptions,
    WgMeshError, uv_unwrap_with_charts,
};
use wgmesh_gpu_testkit::TestSelection;

const QUERY_COUNT: usize = 256;
const REMESH_RESOLUTION: u32 = 64;
const REMESH_BAND: f32 = 1.0;

const STAGE_IDS: [&str; 11] = [
    "upload",
    "preprocess",
    "charts",
    "readback",
    "xatlas_total",
    "xatlas_only",
    "simplify",
    "remesh",
    "bvh_ray",
    "bvh_unsigned",
    "bvh_signed",
];

#[derive(Clone)]
struct BackendConfig {
    label: &'static str,
    ctx: GpuContext,
    is_gpu: bool,
}

struct BenchMesh {
    data: MeshData,
    vertices: Vec<f32>,
    faces: Vec<u32>,
}

fn require_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| {
        let value = value.to_string_lossy();
        !matches!(value.to_ascii_lowercase().as_str(), "0" | "false")
    })
}

fn env_string(name: &str) -> Value {
    match std::env::var(name) {
        Ok(value) => Value::String(value),
        Err(std::env::VarError::NotPresent) => Value::Null,
        Err(std::env::VarError::NotUnicode(_)) => json!("<non-unicode>"),
    }
}

fn bench_sizes() -> Vec<usize> {
    if let Some(raw) = std::env::var_os("WGMESH_BENCH_SIZES") {
        let raw = raw.to_string_lossy();
        let sizes: Vec<usize> = raw
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(|part| {
                part.parse::<usize>().unwrap_or_else(|err| {
                    panic!("invalid WGMESH_BENCH_SIZES entry {part:?}: {err}")
                })
            })
            .collect();
        if sizes.is_empty() {
            panic!("WGMESH_BENCH_SIZES must contain at least one size");
        }
        if sizes.contains(&0) {
            panic!("WGMESH_BENCH_SIZES entries must be positive");
        }
        return sizes;
    }
    if require_flag("WGMESH_BENCH_SMOKE") {
        return vec![5000];
    }
    vec![5000, 50_000, 500_000, 1_000_000]
}

fn profile_name() -> &'static str {
    if cfg!(debug_assertions) {
        "debug"
    } else {
        "release-bench"
    }
}

fn compile_time_features() -> Vec<&'static str> {
    let mut features = Vec::new();
    if cfg!(feature = "xatlas") {
        features.push("xatlas");
    }
    if cfg!(feature = "uvunwrap") {
        features.push("uvunwrap");
    }
    if cfg!(feature = "serde") {
        features.push("serde");
    }
    features
}

fn output_root() -> PathBuf {
    if let Some(home) = std::env::var_os("CRITERION_HOME") {
        PathBuf::from(home)
    } else if let Some(target) = std::env::var_os("CARGO_TARGET_DIR") {
        PathBuf::from(target).join("criterion")
    } else {
        PathBuf::from("target").join("criterion")
    }
}

fn backend_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Cpu => "cpu",
        Backend::Gpu(_) => "gpu",
        Backend::Auto => "auto",
    }
}

fn adapter_json(info: &wgpu::AdapterInfo) -> Value {
    json!({
        "name": info.name,
        "driver": info.driver,
        "driver_info": info.driver_info,
        "vendor": info.vendor,
        "device": info.device,
        "device_type": format!("{:?}", info.device_type),
        "device_pci_bus_id": info.device_pci_bus_id,
        "subgroup_min_size": info.subgroup_min_size,
        "subgroup_max_size": info.subgroup_max_size,
    })
}

fn config_json(cfg: &BackendConfig) -> Value {
    if cfg.is_gpu {
        let info = cfg
            .ctx
            .adapter_info()
            .expect("GPU benchmark context has adapter info");
        let backend = cfg
            .ctx
            .wgpu_backend()
            .expect("GPU benchmark context has wgpu backend");
        json!({
            "backend": "gpu(AdapterPreference::Auto)",
            "adapter": adapter_json(info),
            "wgpu_backend": format!("{backend:?}"),
            "supports_compute": cfg.ctx.supports_compute(),
        })
    } else {
        json!({
            "backend": "cpu",
            "adapter": Value::Null,
            "wgpu_backend": Value::Null,
            "supports_compute": false,
        })
    }
}

fn write_metadata(value: &Value) {
    let root = output_root();
    fs::create_dir_all(&root).unwrap_or_else(|err| {
        panic!(
            "failed to create benchmark metadata directory {}: {err}",
            root.display()
        )
    });
    let path = root.join("wgmesh-stages-metadata.json");
    let text = serde_json::to_string_pretty(value).expect("serialize stage metadata");
    fs::write(&path, text)
        .unwrap_or_else(|err| panic!("failed to write metadata {}: {err}", path.display()));
    eprintln!("wrote stage benchmark metadata: {}", path.display());
}

fn skip_or_fail(reason: &str) {
    if require_flag("WGMESH_REQUIRE_GPU") {
        panic!("GPU required for stage benchmarks but unavailable: {reason}");
    }
    eprintln!("skipping GPU stage benchmarks: {reason}");
}

fn grid_mesh(target_faces: usize) -> BenchMesh {
    assert!(target_faces > 0, "benchmark sizes must be positive");
    let quads = target_faces / 2;
    let (cols, rows) = if quads == 0 {
        (1usize, 1usize)
    } else {
        let mut cols = (quads as f64).sqrt().floor() as usize;
        while cols > 1 && !quads.is_multiple_of(cols) {
            cols -= 1;
        }
        (cols, quads / cols)
    };

    let mut vertices = Vec::with_capacity((cols + 1) * (rows + 1) * 3);
    for j in 0..=rows {
        for i in 0..=cols {
            let fi = i as f32;
            let fj = j as f32;
            let x = fi / cols as f32;
            let z = fj / rows as f32;
            let y = 0.05 * (fi * 0.9).sin() * (fj * 1.1).cos();
            vertices.extend_from_slice(&[x, y, z]);
        }
    }

    let mut faces = Vec::with_capacity(target_faces * 3);
    let stride = cols + 1;
    for j in 0..rows {
        for i in 0..cols {
            let v00 = (j * stride + i) as u32;
            let v10 = v00 + 1;
            let v01 = v00 + stride as u32;
            let v11 = v01 + 1;
            faces.extend_from_slice(&[v00, v01, v11]);
            faces.extend_from_slice(&[v00, v11, v10]);
        }
    }
    if target_faces % 2 == 1 {
        faces.extend_from_slice(&[0, stride as u32, 1]);
    }
    assert_eq!(faces.len(), target_faces * 3, "grid face count mismatch");
    let data = MeshData::from_flat(&vertices, &faces)
        .unwrap_or_else(|err| panic!("synthetic grid mesh is invalid: {err}"));
    assert_eq!(data.num_faces(), target_faces, "synthetic face count");
    BenchMesh {
        data,
        vertices,
        faces,
    }
}

fn ray_queries() -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let mut origins = Vec::with_capacity(QUERY_COUNT);
    let mut directions = Vec::with_capacity(QUERY_COUNT);
    for k in 0..QUERY_COUNT {
        let x = ((k * 37) % 100) as f32 / 100.0;
        let z = ((k * 53) % 100) as f32 / 100.0;
        origins.push([x, 0.5, z]);
        directions.push([0.0, -1.0, 0.0]);
    }
    (origins, directions)
}

fn distance_queries() -> Vec<[f32; 3]> {
    let mut points = Vec::with_capacity(QUERY_COUNT);
    for k in 0..QUERY_COUNT {
        let x = ((k * 37) % 100) as f32 / 100.0;
        let z = ((k * 53) % 100) as f32 / 100.0;
        let y = if k % 2 == 0 { 0.15 } else { -0.15 };
        points.push([x, y, z]);
    }
    points
}

fn simplify_options(faces: usize) -> SimplifyOptions {
    SimplifyOptions::default().with_target_faces((faces / 2).max(1))
}

fn remesh_options() -> RemeshOptions {
    RemeshOptions::default()
        .with_resolution(REMESH_RESOLUTION)
        .with_band(REMESH_BAND)
}

fn cpu_charts(cpu_ctx: &GpuContext, data: &MeshData) -> ChartData {
    let mut mesh = Mesh::from_mesh_data(cpu_ctx, data.clone())
        .unwrap_or_else(|err| panic!("CPU charts setup mesh failed: {err}"));
    mesh.compute_charts(ComputeChartsOptions::default())
        .unwrap_or_else(|err| panic!("CPU charts setup failed: {err}"));
    mesh.charts()
        .unwrap_or_else(|err| panic!("CPU charts cache missing: {err}"))
        .clone()
}

/// Passes a device-limit error up as `Err`; any other failure panics with `what`.
fn limit_or_panic<T>(result: Result<T, WgMeshError>, what: &str) -> Result<T, WgMeshError> {
    match result {
        Err(err @ WgMeshError::LimitExceeded(_)) => Err(err),
        other => Ok(other.unwrap_or_else(|err| panic!("{what} failed: {err}"))),
    }
}

/// Conservative check whether Criterion's command line may run `id`: `false`
/// when `--ignored` is present, when an exact FILTER differs from `id`, or
/// when a plain-literal FILTER cannot occur in `id`. `--list` is handled by
/// `supported`; unrecognised option shapes and regular expressions return
/// `true`, so an unsupported stage fails as it did before trials existed.
fn filter_may_run(id: &str) -> bool {
    let args: Vec<String> = std::env::args().skip(1).collect();
    filter_may_run_with_args(id, &args)
}

/// Long options that consume a value in Criterion 0.8.2's command line.
fn long_option_takes_value(option: &str) -> bool {
    matches!(
        option,
        "color"
            | "colour"
            | "save-baseline"
            | "baseline"
            | "baseline-lenient"
            | "format"
            | "profile-time"
            | "load-baseline"
            | "sample-size"
            | "warm-up-time"
            | "measurement-time"
            | "nresamples"
            | "noise-threshold"
            | "confidence-level"
            | "significance-level"
            | "plotting-backend"
            | "output-format"
    )
}

/// Long flags without a value in Criterion 0.8.2's command line.
fn long_flag_is_known(flag: &str) -> bool {
    matches!(
        flag,
        "verbose"
            | "quiet"
            | "noplot"
            | "discard-baseline"
            | "list"
            | "ignored"
            | "exact"
            | "quick"
            | "test"
            | "bench"
            | "nocapture"
            | "show-output"
            | "include-ignored"
            | "version"
    )
}

/// Argument-slice form of `filter_may_run`, so the walk can be checked without
/// touching the process arguments.
/// Options that take a value consume either an attached `=value` or the next
/// token; `--` makes the next token the positional FILTER. `--ignored` returns
/// `false` for every ID whatever the other arguments are; otherwise an
/// unrecognised option shape returns `true` because Criterion may run every
/// benchmark.
fn filter_may_run_with_args(id: &str, args: &[String]) -> bool {
    // `--ignored` overrides every filter: Criterion runs no benchmark then.
    if args.iter().any(|arg| arg == "--ignored") {
        return false;
    }
    let mut filter: Option<&str> = None;
    let mut exact = false;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "--" {
            if filter.is_none() && index + 1 < args.len() {
                filter = Some(args[index + 1].as_str());
            }
            break;
        }
        if let Some(option) = arg.strip_prefix("--") {
            let (name, has_attached) = match option.split_once('=') {
                Some((name, _)) => (name, true),
                None => (option, false),
            };
            if long_option_takes_value(name) {
                index += if has_attached { 1 } else { 2 };
                continue;
            }
            if has_attached || !long_flag_is_known(name) {
                return true;
            }
            if name == "exact" {
                exact = true;
            }
            index += 1;
            continue;
        }
        if arg.starts_with('-') && arg != "-" {
            if !matches!(arg, "-v" | "-n" | "-V") {
                return true;
            }
            index += 1;
            continue;
        }
        if filter.is_none() {
            filter = Some(arg);
        }
        index += 1;
    }
    let Some(filter) = filter else {
        return true;
    };
    if exact {
        return id == filter;
    }
    let body = filter.strip_prefix('^').unwrap_or(filter);
    let body = body.strip_suffix('$').unwrap_or(body);
    // A real regular expression may match in ways a substring test cannot see.
    if body.is_empty() || body.contains(|ch: char| "\\.+*?()[]{}|^$".contains(ch)) {
        return true;
    }
    id.contains(body)
}

/// Runs a stage once before it is registered. A device limit at this mesh size
/// makes the stage unsupported on the backend; the run then skips the stage
/// with an explicit message instead of aborting every remaining benchmark.
fn supported<T>(
    label: &str,
    stage: &str,
    size: usize,
    run: impl FnOnce() -> Result<T, WgMeshError>,
) -> bool {
    if is_list_request() {
        return true;
    }
    let full_id = format!("stages/{label}/{stage}/{size}");
    if !filter_may_run(&full_id) {
        return true;
    }
    match run() {
        Ok(_) => true,
        Err(err @ WgMeshError::LimitExceeded(_)) => {
            eprintln!("skipping {label}/{stage}/{size}: {err}");
            false
        }
        Err(err) => panic!("{label}/{stage}/{size} failed: {err}"),
    }
}

fn bench_upload(group: &mut BenchmarkGroup<'_, WallTime>, cfg: &BackendConfig, mesh: &BenchMesh) {
    let size = mesh.faces.len() / 3;
    let vertices = &mesh.vertices;
    let faces = &mesh.faces;
    let run = |verts: &[f32], fc: &[u32]| -> Result<Mesh, WgMeshError> {
        let mesh = limit_or_panic(Mesh::from_cpu(&cfg.ctx, verts, fc), "upload stage")?;
        if cfg.is_gpu {
            // `Mesh::from_cpu` stages its buffer writes on the wgpu queue
            // (`queue.write_buffer`). Without a submit, pending staging
            // memory and deferred buffer destruction grow unboundedly
            // across benchmark iterations. An empty submit flushes the
            // staged writes and maintains the device; its cost is part of
            // the measured GPU upload stage.
            let queue = match cfg.ctx.queue() {
                Ok(queue) => queue,
                Err(err @ WgMeshError::LimitExceeded(_)) => return Err(err),
                Err(err) => panic!("upload stage queue unavailable: {err}"),
            };
            if queue
                .submit(std::iter::empty::<wgpu::CommandBuffer>())
                .is_none()
            {
                panic!("upload stage queue flush failed");
            }
        }
        Ok(mesh)
    };
    if !supported(cfg.label, "upload", size, || {
        let verts = vertices.clone();
        let fc = faces.clone();
        let mesh = run(&verts, &fc)?;
        drop(mesh);
        Ok(())
    }) {
        return;
    }
    group.bench_function(format!("{}/upload/{size}", cfg.label), |b| {
        b.iter_batched(
            || (vertices.clone(), faces.clone()),
            |(verts, fc)| {
                let mesh = Mesh::from_cpu(&cfg.ctx, &verts, &fc)
                    .unwrap_or_else(|err| panic!("upload stage failed: {err}"));
                if cfg.is_gpu {
                    // `Mesh::from_cpu` stages its buffer writes on the wgpu queue
                    // (`queue.write_buffer`). Without a submit, pending staging
                    // memory and deferred buffer destruction grow unboundedly
                    // across benchmark iterations. An empty submit flushes the
                    // staged writes and maintains the device; its cost is part of
                    // the measured GPU upload stage.
                    let queue = cfg
                        .ctx
                        .queue()
                        .unwrap_or_else(|err| panic!("upload stage queue unavailable: {err}"));
                    if queue
                        .submit(std::iter::empty::<wgpu::CommandBuffer>())
                        .is_none()
                    {
                        panic!("upload stage queue flush failed");
                    }
                }
                black_box(mesh)
            },
            BatchSize::LargeInput,
        );
    });
}

fn bench_preprocess(
    group: &mut BenchmarkGroup<'_, WallTime>,
    cfg: &BackendConfig,
    mesh: &BenchMesh,
    size: usize,
) {
    let data = &mesh.data;
    if !supported(cfg.label, "preprocess", size, || {
        let mut trial = limit_or_panic(
            Mesh::from_mesh_data(&cfg.ctx, data.clone()),
            "preprocess setup",
        )?;
        let connectivity = limit_or_panic(trial.connectivity(), "preprocess connectivity")?;
        black_box(connectivity.num_edges());
        let geometry = limit_or_panic(trial.geometry(), "preprocess geometry")?;
        black_box(geometry.face_areas().len());
        Ok(())
    }) {
        return;
    }
    group.bench_function(format!("{}/preprocess/{size}", cfg.label), |b| {
        b.iter_batched(
            || {
                Mesh::from_mesh_data(&cfg.ctx, data.clone())
                    .unwrap_or_else(|err| panic!("preprocess setup failed: {err}"))
            },
            |mut mesh| {
                {
                    let connectivity = mesh
                        .connectivity()
                        .unwrap_or_else(|err| panic!("preprocess connectivity failed: {err}"));
                    black_box(connectivity.num_edges());
                }
                {
                    let geometry = mesh
                        .geometry()
                        .unwrap_or_else(|err| panic!("preprocess geometry failed: {err}"));
                    black_box(geometry.face_areas().len());
                }
            },
            BatchSize::PerIteration,
        );
    });
}

fn bench_charts(
    group: &mut BenchmarkGroup<'_, WallTime>,
    cfg: &BackendConfig,
    mesh: &BenchMesh,
    size: usize,
) {
    let mut prepared = Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone())
        .unwrap_or_else(|err| panic!("charts setup failed: {err}"));
    let run = |mesh: &mut Mesh| {
        limit_or_panic(
            mesh.compute_charts(ComputeChartsOptions::default()),
            "charts stage",
        )
    };
    if !supported(cfg.label, "charts", size, || {
        let mut trial = limit_or_panic(
            Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone()),
            "charts setup",
        )?;
        run(&mut trial)?;
        Ok(())
    }) {
        return;
    }
    group.bench_function(format!("{}/charts/{size}", cfg.label), |b| {
        b.iter(|| {
            let stats = prepared
                .compute_charts(ComputeChartsOptions::default())
                .unwrap_or_else(|err| panic!("charts stage failed: {err}"));
            black_box(stats)
        });
    });
}

fn bench_readback(
    group: &mut BenchmarkGroup<'_, WallTime>,
    cfg: &BackendConfig,
    mesh: &BenchMesh,
    size: usize,
) {
    let prepared = Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone())
        .unwrap_or_else(|err| panic!("readback setup failed: {err}"));
    let run = |mesh: &Mesh| limit_or_panic(mesh.to_cpu(), "readback stage");
    if !supported(cfg.label, "readback", size, || run(&prepared)) {
        return;
    }
    group.bench_function(format!("{}/readback/{size}", cfg.label), |b| {
        b.iter_batched(
            || (),
            |_| {
                black_box(
                    prepared
                        .to_cpu()
                        .unwrap_or_else(|err| panic!("readback stage failed: {err}")),
                )
            },
            BatchSize::LargeInput,
        );
    });
}

fn bench_xatlas_total(
    group: &mut BenchmarkGroup<'_, WallTime>,
    cfg: &BackendConfig,
    mesh: &BenchMesh,
    size: usize,
) {
    let data = &mesh.data;
    let run = |mesh: &mut Mesh| {
        limit_or_panic(
            mesh.uv_unwrap(UvUnwrapOptions::default()),
            "xatlas_total stage",
        )
    };
    if !supported(cfg.label, "xatlas_total", size, || {
        let mut trial = limit_or_panic(
            Mesh::from_mesh_data(&cfg.ctx, data.clone()),
            "xatlas_total setup",
        )?;
        run(&mut trial)?;
        Ok(())
    }) {
        return;
    }
    group.bench_function(format!("{}/xatlas_total/{size}", cfg.label), |b| {
        b.iter_batched(
            || {
                Mesh::from_mesh_data(&cfg.ctx, data.clone())
                    .unwrap_or_else(|err| panic!("xatlas_total setup failed: {err}"))
            },
            |mut mesh| {
                black_box(
                    mesh.uv_unwrap(UvUnwrapOptions::default())
                        .unwrap_or_else(|err| panic!("xatlas_total stage failed: {err}")),
                )
            },
            BatchSize::PerIteration,
        );
    });
}

fn bench_xatlas_only(
    group: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    mesh: &BenchMesh,
    size: usize,
    cpu_ctx: &GpuContext,
    charts: &OnceLock<ChartData>,
) {
    let positions = mesh.data.positions();
    let faces = mesh.data.faces();
    let options = UvUnwrapOptions::default();
    group.bench_function(format!("{label}/xatlas_only/{size}"), |b| {
        let charts = charts.get_or_init(|| {
            eprintln!("stages: computing CPU charts for xatlas_only ({size} faces)");
            cpu_charts(cpu_ctx, &mesh.data)
        });
        b.iter(|| {
            let output = uv_unwrap_with_charts(positions, faces, charts, &options)
                .unwrap_or_else(|err| panic!("xatlas_only stage failed: {err}"));
            black_box(output)
        });
    });
}

fn bench_simplify(
    group: &mut BenchmarkGroup<'_, WallTime>,
    cfg: &BackendConfig,
    mesh: &BenchMesh,
    size: usize,
) {
    let data = &mesh.data;
    let options = simplify_options(size);
    let run = |mesh: &mut Mesh| limit_or_panic(mesh.simplify(options), "simplify stage");
    if !supported(cfg.label, "simplify", size, || {
        let mut trial = limit_or_panic(
            Mesh::from_mesh_data(&cfg.ctx, data.clone()),
            "simplify setup",
        )?;
        run(&mut trial)?;
        Ok(())
    }) {
        return;
    }
    group.bench_function(format!("{}/simplify/{size}", cfg.label), |b| {
        b.iter_batched(
            || {
                Mesh::from_mesh_data(&cfg.ctx, data.clone())
                    .unwrap_or_else(|err| panic!("simplify setup failed: {err}"))
            },
            |mut mesh| {
                let stats = mesh
                    .simplify(options)
                    .unwrap_or_else(|err| panic!("simplify stage failed: {err}"));
                black_box(stats)
            },
            BatchSize::PerIteration,
        );
    });
}

fn bench_remesh(
    group: &mut BenchmarkGroup<'_, WallTime>,
    cfg: &BackendConfig,
    mesh: &BenchMesh,
    size: usize,
) {
    let data = &mesh.data;
    let options = remesh_options();
    let run = |mesh: &mut Mesh| limit_or_panic(mesh.remesh(options), "remesh stage");
    if !supported(cfg.label, "remesh", size, || {
        let mut trial =
            limit_or_panic(Mesh::from_mesh_data(&cfg.ctx, data.clone()), "remesh setup")?;
        run(&mut trial)?;
        Ok(())
    }) {
        return;
    }
    group.bench_function(format!("{}/remesh/{size}", cfg.label), |b| {
        b.iter_batched(
            || {
                Mesh::from_mesh_data(&cfg.ctx, data.clone())
                    .unwrap_or_else(|err| panic!("remesh setup failed: {err}"))
            },
            |mut mesh| {
                let stats = mesh
                    .remesh(options)
                    .unwrap_or_else(|err| panic!("remesh stage failed: {err}"));
                black_box(stats)
            },
            BatchSize::PerIteration,
        );
    });
}

fn bench_bvh_ray(
    group: &mut BenchmarkGroup<'_, WallTime>,
    cfg: &BackendConfig,
    mesh: &BenchMesh,
    size: usize,
    origins: &[[f32; 3]],
    directions: &[[f32; 3]],
) {
    let mut prepared = Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone())
        .unwrap_or_else(|err| panic!("bvh_ray setup failed: {err}"));
    let run =
        |mesh: &mut Mesh, what: &str| limit_or_panic(mesh.ray_trace(origins, directions), what);
    if !supported(cfg.label, "bvh_ray", size, || {
        run(&mut prepared, "bvh_ray warmup")
    }) {
        return;
    }
    group.bench_function(format!("{}/bvh_ray/{size}", cfg.label), |b| {
        b.iter(|| {
            black_box(
                prepared
                    .ray_trace(origins, directions)
                    .unwrap_or_else(|err| panic!("bvh_ray stage failed: {err}")),
            )
        });
    });
}

fn bench_bvh_unsigned(
    group: &mut BenchmarkGroup<'_, WallTime>,
    cfg: &BackendConfig,
    mesh: &BenchMesh,
    size: usize,
    points: &[[f32; 3]],
) {
    let mut prepared = Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone())
        .unwrap_or_else(|err| panic!("bvh_unsigned setup failed: {err}"));
    let run = |mesh: &mut Mesh, what: &str| {
        limit_or_panic(
            mesh.unsigned_distance(points, DistanceOptions::default()),
            what,
        )
    };
    if !supported(cfg.label, "bvh_unsigned", size, || {
        run(&mut prepared, "bvh_unsigned warmup")
    }) {
        return;
    }
    group.bench_function(format!("{}/bvh_unsigned/{size}", cfg.label), |b| {
        b.iter(|| {
            black_box(
                prepared
                    .unsigned_distance(points, DistanceOptions::default())
                    .unwrap_or_else(|err| panic!("bvh_unsigned stage failed: {err}")),
            )
        });
    });
}

fn bench_bvh_signed(
    group: &mut BenchmarkGroup<'_, WallTime>,
    cfg: &BackendConfig,
    mesh: &BenchMesh,
    size: usize,
    points: &[[f32; 3]],
) {
    let mut prepared = Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone())
        .unwrap_or_else(|err| panic!("bvh_signed setup failed: {err}"));
    let run = |mesh: &mut Mesh, what: &str| {
        limit_or_panic(
            mesh.signed_distance(points, SignedDistanceOptions::default()),
            what,
        )
    };
    if !supported(cfg.label, "bvh_signed", size, || {
        run(&mut prepared, "bvh_signed warmup")
    }) {
        return;
    }
    group.bench_function(format!("{}/bvh_signed/{size}", cfg.label), |b| {
        b.iter(|| {
            black_box(
                prepared
                    .signed_distance(points, SignedDistanceOptions::default())
                    .unwrap_or_else(|err| panic!("bvh_signed stage failed: {err}")),
            )
        });
    });
}

fn bench_config_groups(
    group: &mut BenchmarkGroup<'_, WallTime>,
    cfg: &BackendConfig,
    mesh: &BenchMesh,
    cpu_ctx: &GpuContext,
    charts: &OnceLock<ChartData>,
    rays: &(Vec<[f32; 3]>, Vec<[f32; 3]>),
    points: &[[f32; 3]],
) {
    let size = mesh.faces.len() / 3;
    group.throughput(Throughput::Elements(size as u64));
    bench_upload(group, cfg, mesh);
    bench_preprocess(group, cfg, mesh, size);
    bench_charts(group, cfg, mesh, size);
    bench_readback(group, cfg, mesh, size);
    bench_xatlas_total(group, cfg, mesh, size);
    bench_xatlas_only(group, cfg.label, mesh, size, cpu_ctx, charts);
    bench_simplify(group, cfg, mesh, size);
    bench_remesh(group, cfg, mesh, size);
    let (origins, directions) = rays;
    bench_bvh_ray(group, cfg, mesh, size, origins, directions);
    bench_bvh_unsigned(group, cfg, mesh, size, points);
    bench_bvh_signed(group, cfg, mesh, size, points);
}

fn stats_json(stats: &OpStats) -> Value {
    json!({
        "backend": backend_name(stats.backend()),
        "adapter_name": stats.adapter_name(),
        "stages": stats.stages(),
        "dispatches": stats.dispatches(),
        "elapsed_ns": stats.elapsed().as_nanos() as u64,
    })
}

fn record_stats(map: &mut Map<String, Value>, key: String, stats: &OpStats) {
    map.insert(key, stats_json(stats));
}

fn probe_config(
    cfg: &BackendConfig,
    mesh: &BenchMesh,
    rays: &(Vec<[f32; 3]>, Vec<[f32; 3]>),
    points: &[[f32; 3]],
    stats: &mut Map<String, Value>,
) {
    let size = mesh.faces.len() / 3;
    let (origins, directions) = rays;

    let mut charts_mesh = Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone())
        .unwrap_or_else(|err| panic!("probe charts setup failed: {err}"));
    let chart_stats = charts_mesh
        .compute_charts(ComputeChartsOptions::default())
        .unwrap_or_else(|err| panic!("probe charts failed: {err}"));
    record_stats(stats, format!("{}/charts/{size}", cfg.label), &chart_stats);

    let mut xatlas_mesh = Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone())
        .unwrap_or_else(|err| panic!("probe xatlas_total setup failed: {err}"));
    let xatlas_result = xatlas_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .unwrap_or_else(|err| panic!("probe xatlas_total failed: {err}"));
    record_stats(
        stats,
        format!("{}/xatlas_total/{size}", cfg.label),
        xatlas_result.stats(),
    );

    let mut simplify_mesh = Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone())
        .unwrap_or_else(|err| panic!("probe simplify setup failed: {err}"));
    let simplify_stats = simplify_mesh
        .simplify(simplify_options(size))
        .unwrap_or_else(|err| panic!("probe simplify failed: {err}"));
    record_stats(
        stats,
        format!("{}/simplify/{size}", cfg.label),
        &simplify_stats,
    );

    let mut remesh_mesh = Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone())
        .unwrap_or_else(|err| panic!("probe remesh setup failed: {err}"));
    let remesh_stats = remesh_mesh
        .remesh(remesh_options())
        .unwrap_or_else(|err| panic!("probe remesh failed: {err}"));
    record_stats(stats, format!("{}/remesh/{size}", cfg.label), &remesh_stats);

    let mut ray_mesh = Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone())
        .unwrap_or_else(|err| panic!("probe bvh_ray setup failed: {err}"));
    let ray_cold = ray_mesh
        .ray_trace(origins, directions)
        .unwrap_or_else(|err| panic!("probe bvh_ray cold failed: {err}"));
    let ray_warm = ray_mesh
        .ray_trace(origins, directions)
        .unwrap_or_else(|err| panic!("probe bvh_ray warm failed: {err}"));
    record_stats(
        stats,
        format!("{}/bvh_ray/{size}/first_call", cfg.label),
        ray_cold.stats(),
    );
    record_stats(
        stats,
        format!("{}/bvh_ray/{size}", cfg.label),
        ray_warm.stats(),
    );

    let mut unsigned_mesh = Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone())
        .unwrap_or_else(|err| panic!("probe bvh_unsigned setup failed: {err}"));
    let unsigned_cold = unsigned_mesh
        .unsigned_distance(points, DistanceOptions::default())
        .unwrap_or_else(|err| panic!("probe bvh_unsigned cold failed: {err}"));
    let unsigned_warm = unsigned_mesh
        .unsigned_distance(points, DistanceOptions::default())
        .unwrap_or_else(|err| panic!("probe bvh_unsigned warm failed: {err}"));
    record_stats(
        stats,
        format!("{}/bvh_unsigned/{size}/first_call", cfg.label),
        unsigned_cold.stats(),
    );
    record_stats(
        stats,
        format!("{}/bvh_unsigned/{size}", cfg.label),
        unsigned_warm.stats(),
    );

    let mut signed_mesh = Mesh::from_mesh_data(&cfg.ctx, mesh.data.clone())
        .unwrap_or_else(|err| panic!("probe bvh_signed setup failed: {err}"));
    let signed_cold = signed_mesh
        .signed_distance(points, SignedDistanceOptions::default())
        .unwrap_or_else(|err| panic!("probe bvh_signed cold failed: {err}"));
    let signed_warm = signed_mesh
        .signed_distance(points, SignedDistanceOptions::default())
        .unwrap_or_else(|err| panic!("probe bvh_signed warm failed: {err}"));
    record_stats(
        stats,
        format!("{}/bvh_signed/{size}/first_call", cfg.label),
        signed_cold.stats(),
    );
    record_stats(
        stats,
        format!("{}/bvh_signed/{size}", cfg.label),
        signed_warm.stats(),
    );
}

fn probe_xatlas_total(cfg: &BackendConfig, data: &MeshData, stats: &mut Map<String, Value>) {
    let mut mesh = Mesh::from_mesh_data(&cfg.ctx, data.clone())
        .unwrap_or_else(|err| panic!("probe bunny xatlas_total setup failed: {err}"));
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .unwrap_or_else(|err| panic!("probe bunny xatlas_total failed: {err}"));
    record_stats(
        stats,
        format!("{}/bunny/xatlas_total", cfg.label),
        result.stats(),
    );
}

fn bunny_path() -> Result<PathBuf, String> {
    if let Some(path) = std::env::var_os("WGMESH_BUNNY_PATH") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Ok(path);
        }
        return Err(format!(
            "WGMESH_BUNNY_PATH does not point to a file: {}",
            path.display()
        ));
    }
    let cache = std::env::var_os("WGMESH_TEST_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
            let workspace_root = manifest_dir
                .parent()
                .and_then(Path::parent)
                .unwrap_or_else(|| panic!("cannot resolve workspace root"));
            workspace_root.join("target").join("test-cache")
        });
    let path = cache.join("bunny").join("bun_zipper.ply");
    if path.is_file() {
        Ok(path)
    } else {
        Err(format!("bunny cache file is absent: {}", path.display()))
    }
}

fn is_list_request() -> bool {
    std::env::args().any(|arg| arg == "--list")
}

fn main() {
    let smoke = require_flag("WGMESH_BENCH_SMOKE");
    let skip_probe = require_flag("WGMESH_BENCH_SKIP_PROBE");
    let sizes = bench_sizes();
    let selection = TestSelection::from_env()
        .unwrap_or_else(|err| panic!("invalid benchmark GPU test selection: {err}"));

    let cpu_ctx = GpuContext::new(Backend::Cpu)
        .unwrap_or_else(|err| panic!("CPU benchmark context creation failed: {err}"));
    let mut configs = vec![BackendConfig {
        label: "cpu",
        ctx: cpu_ctx.clone(),
        is_gpu: false,
    }];

    let mut gpu_skip_reason: Option<String> = None;
    let gpu_ctx = match GpuContext::with_adapter(
        Backend::Gpu(AdapterPreference::Auto),
        selection.backends,
        selection.adapter_filter.as_deref(),
    ) {
        Ok(ctx) if ctx.supports_compute() => Some(ctx),
        Ok(_) => {
            let reason = "GPU context has no compute adapter".to_owned();
            skip_or_fail(&reason);
            gpu_skip_reason = Some(reason);
            None
        }
        Err(
            err @ (WgMeshError::NoAdapter(_)
            | WgMeshError::BackendUnsupported(_)
            | WgMeshError::DeviceLost(_)),
        ) => {
            let reason = err.to_string();
            skip_or_fail(&reason);
            gpu_skip_reason = Some(reason);
            None
        }
        Err(err) => panic!("unexpected GPU context error: {err}"),
    };
    if let Some(gpu) = gpu_ctx.clone() {
        configs.push(BackendConfig {
            label: "gpu",
            ctx: gpu,
            is_gpu: true,
        });
    }

    let rays = ray_queries();
    let points = distance_queries();

    let bunny = match bunny_path() {
        Ok(path) => {
            let data = wgmesh::io::load_mesh(&path)
                .unwrap_or_else(|err| panic!("failed to load bunny {}: {err}", path.display()));
            Some((path, data))
        }
        Err(reason) => {
            eprintln!("skipping optional bunny stage: {reason}");
            None
        }
    };

    let mut op_stats = Map::new();
    let probe_skipped = skip_probe || is_list_request();
    if !probe_skipped {
        for &size in &sizes {
            let mesh = grid_mesh(size);
            for cfg in &configs {
                probe_config(cfg, &mesh, &rays, &points, &mut op_stats);
            }
        }
        if let Some((_, bunny_data)) = &bunny {
            for cfg in &configs {
                probe_xatlas_total(cfg, bunny_data, &mut op_stats);
            }
        }
    }

    let gpu_info = configs.iter().find(|cfg| cfg.is_gpu).map(config_json);
    let gpu_adapter = gpu_info
        .as_ref()
        .map(|info| info["adapter"].clone())
        .unwrap_or(Value::Null);
    let gpu_wgpu_backend = gpu_info
        .as_ref()
        .map(|info| info["wgpu_backend"].clone())
        .unwrap_or(Value::Null);
    let overall_backend = if gpu_info.is_some() {
        "cpu+gpu(AdapterPreference::Auto)"
    } else {
        "cpu"
    };
    let bunny_meta = match &bunny {
        Some((path, data)) => json!({
            "skipped": false,
            "path": path.display().to_string(),
            "vertices": data.num_vertices(),
            "faces": data.num_faces(),
            "stage": "xatlas_total",
        }),
        None => json!({
            "skipped": true,
            "reason": "WGMESH_BUNNY_PATH/cache file absent (no download attempted)",
            "stage": "xatlas_total",
        }),
    };

    let metadata = json!({
        "benchmark": "stages",
        "criterion_version": "0.8.2",
        "backend": overall_backend,
        "requested_gpu_backend": "gpu(AdapterPreference::Auto)",
        "adapter": gpu_adapter,
        "wgpu_backend": gpu_wgpu_backend,
        "cpu": config_json(&BackendConfig {
            label: "cpu",
            ctx: cpu_ctx.clone(),
            is_gpu: false,
        }),
        "gpu": gpu_info.unwrap_or_else(|| json!({
            "backend": "unavailable",
            "adapter": Value::Null,
            "wgpu_backend": Value::Null,
            "skipped": true,
            "skip_reason": gpu_skip_reason,
        })),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "package": "wgmesh",
        "package_version": env!("CARGO_PKG_VERSION"),
        "rust_version": env!("CARGO_PKG_RUST_VERSION"),
        "profile": profile_name(),
        "debug_assertions": cfg!(debug_assertions),
        "compile_time_features": compile_time_features(),
        "features": compile_time_features(),
        "sizes": sizes,
        "smoke": smoke,
        "probe_skipped": probe_skipped,
        "sample_size": if smoke { 10 } else { 100 },
        "selection": {
            "WGMESH_TEST_BACKEND": env_string("WGMESH_TEST_BACKEND"),
            "WGMESH_TEST_ADAPTER": env_string("WGMESH_TEST_ADAPTER"),
            "WGMESH_REQUIRE_GPU": env_string("WGMESH_REQUIRE_GPU"),
            "backends_mask": format!("{:?}", selection.backends),
            "adapter_filter": selection.adapter_filter,
        },
        "stage_ids": STAGE_IDS,
        "stage_definitions": {
            "upload": "Mesh::from_cpu on the backend context; GPU upload also submits an empty queue flush per iteration so staged write_buffer transfers are submitted and reclaimed (CPU baseline is validation/clone)",
            "preprocess": "Mesh::connectivity followed by Mesh::geometry on a fresh mesh",
            "charts": "Mesh::compute_charts(ComputeChartsOptions::default())",
            "readback": "Mesh::to_cpu on a prepared mesh (GPU readback; CPU clone baseline)",
            "xatlas_total": "Mesh::uv_unwrap(UvUnwrapOptions::default())",
            "xatlas_only": "uv_unwrap_with_charts on CPU-precomputed charts",
            "simplify": "Mesh::simplify(SimplifyOptions::default().with_target_faces(faces / 2))",
            "remesh": "Mesh::remesh(RemeshOptions::default().with_resolution(64).with_band(1.0))",
            "bvh_ray": "Mesh::ray_trace with 256 deterministic rays",
            "bvh_unsigned": "Mesh::unsigned_distance with 256 deterministic points",
            "bvh_signed": "Mesh::signed_distance(Watertight) with 256 deterministic points",
        },
        "stage_options": {
            "simplify_target_faces": "max(faces / 2, 1)",
            "remesh_resolution": REMESH_RESOLUTION,
            "remesh_band": REMESH_BAND,
            "query_count": QUERY_COUNT,
            "query_warmup": "one untimed query call per prepared mesh before query stages",
            "upload_gpu_flush": "one empty queue submit per GPU upload iteration to flush staged write_buffer transfers and maintain the device",
            "xatlas_only_charts": "CPU chart computation on the original grid (no cleanup)",
            "grid": "rippled quad grid (2 triangles per quad; odd sizes append one triangle)",
        },
        "op_stats": op_stats,
        "op_stats_unavailable_stages": ["upload", "preprocess", "readback", "xatlas_only"],
        "op_stats_unavailable_reason": "the public facade API does not return OpStats for these stages",
        "xatlas_accounting": {
            "xatlas_total": "includes cleanup + charts + xatlas compute/pack + assembly via Mesh::uv_unwrap",
            "xatlas_only": "measures uv_unwrap_with_charts on CPU-precomputed charts",
            "xatlas_compute_vs_pack": "not separately exposed by the public facade API",
        },
        "notes": [
            "xatlas_total includes cleanup+charts+xatlas compute/pack+assembly and xatlas_only measures uv_unwrap_with_charts on CPU charts; xatlas compute vs pack are not separately exposed",
            "query OpStats are recorded after one warm call; first_call entries record the cold BVH build call",
            "CPU-backed meshes build the CPU BVH on the first query call and reuse it until clear_cache or a mutating operation; GPU-backed meshes lazily build and cache the GPU BVH after the first call",
            "preprocess and query stages include facade readback of results on GPU; upload/readback CPU baselines measure validation/clone",
            "GPU upload iterations include an empty queue submit flush so pending write_buffer staging memory stays bounded; CPU upload is unchanged",
            "xatlas_only is CPU-only and runs on CPU-precomputed charts for both backend configurations",
            "Throughput::Elements(faces) is used for every stage"
        ],
        "bunny": bunny_meta,
    });
    write_metadata(&metadata);

    let mut criterion = Criterion::default();
    if smoke {
        criterion = criterion.sample_size(10);
    }
    let mut criterion = criterion.configure_from_args();
    let mut group = criterion.benchmark_group("stages");
    for &size in &sizes {
        let mesh = grid_mesh(size);
        let charts: OnceLock<ChartData> = OnceLock::new();
        for cfg in &configs {
            bench_config_groups(&mut group, cfg, &mesh, &cpu_ctx, &charts, &rays, &points);
        }
    }
    if let Some((_, bunny_data)) = &bunny {
        group.throughput(Throughput::Elements(bunny_data.num_faces() as u64));
        for cfg in &configs {
            group.bench_function(format!("{}/bunny/xatlas_total", cfg.label), |b| {
                b.iter_batched(
                    || {
                        Mesh::from_mesh_data(&cfg.ctx, bunny_data.clone())
                            .unwrap_or_else(|err| panic!("bunny xatlas_total setup failed: {err}"))
                    },
                    |mut mesh| {
                        black_box(
                            mesh.uv_unwrap(UvUnwrapOptions::default())
                                .unwrap_or_else(|err| panic!("bunny xatlas_total failed: {err}")),
                        )
                    },
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
    criterion.final_summary();
}
