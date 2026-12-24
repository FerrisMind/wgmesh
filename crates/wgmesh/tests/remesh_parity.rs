#![forbid(unsafe_code)]

mod parity_common;

use std::fs;

use parity_common::{
    assert_cpu_stats, assert_gpu_stats, assert_remesh_output_valid, assert_remesh_parity,
    assert_vertex_sets_within, cpu_context, gpu_context, read_npy_gz_f32, read_npy_gz_u32,
    remesh_fixture_dir, signed_mesh_volume,
};
use serde_json::Value;
use wgmesh::{Backend, GpuContext, Mesh, MeshData, OpStats, RemeshOptions};

const FIXTURES: [&str; 4] = ["cube_res32", "cube_res64", "sphere_res32", "sphere_res64"];

struct Fixture {
    options: RemeshOptions,
    input: MeshData,
    golden: MeshData,
    params: Value,
}

fn param_f32(params: &Value, key: &str, name: &str) -> f32 {
    params
        .get(key)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("{name}: params missing numeric field {key}")) as f32
}

fn param_center(params: &Value, name: &str) -> [f32; 3] {
    let entries = params["center"]
        .as_array()
        .unwrap_or_else(|| panic!("{name}: params missing center"));
    assert_eq!(entries.len(), 3, "{name}: center length");
    [
        entries[0].as_f64().expect("center x") as f32,
        entries[1].as_f64().expect("center y") as f32,
        entries[2].as_f64().expect("center z") as f32,
    ]
}

fn load_fixture(name: &'static str) -> Fixture {
    let dir = remesh_fixture_dir(name);
    let params_path = dir.join("params.json");
    let params_text = fs::read_to_string(&params_path)
        .unwrap_or_else(|err| panic!("{name}: failed to read params: {err}"));
    let params: Value = serde_json::from_str(&params_text)
        .unwrap_or_else(|err| panic!("{name}: failed to parse params: {err}"));
    let resolution = params["resolution"]
        .as_u64()
        .unwrap_or_else(|| panic!("{name}: params missing resolution")) as u32;
    let band = param_f32(&params, "band", name);
    let project_back = param_f32(&params, "project_back", name);
    let center = param_center(&params, name);
    let scale = param_f32(&params, "scale", name);
    let options = RemeshOptions::default()
        .with_resolution(resolution)
        .with_band(band)
        .with_project_back(project_back)
        .with_grid(center, scale);

    let input_vertices = read_npy_gz_f32(&dir.join("input_vertices.npy.gz"));
    let input_faces = read_npy_gz_u32(&dir.join("input_faces.npy.gz"));
    let input = MeshData::from_flat(&input_vertices, &input_faces)
        .unwrap_or_else(|err| panic!("{name}: invalid input mesh: {err}"));
    let golden_vertices = read_npy_gz_f32(&dir.join("vertices.npy.gz"));
    let golden_faces = read_npy_gz_u32(&dir.join("faces.npy.gz"));
    let golden = MeshData::from_flat(&golden_vertices, &golden_faces)
        .unwrap_or_else(|err| panic!("{name}: invalid golden mesh: {err}"));
    Fixture {
        options,
        input,
        golden,
        params,
    }
}

fn run_remesh(
    ctx: &GpuContext,
    data: &MeshData,
    options: RemeshOptions,
    label: &str,
) -> (MeshData, OpStats) {
    let mut mesh = Mesh::from_mesh_data(ctx, data.clone())
        .unwrap_or_else(|err| panic!("{label}: from_mesh_data failed: {err}"));
    let stats = mesh
        .remesh(options)
        .unwrap_or_else(|err| panic!("{label}: remesh failed: {err}"));
    let output = mesh
        .to_cpu()
        .unwrap_or_else(|err| panic!("{label}: to_cpu failed: {err}"));
    (output, stats)
}

fn assert_bitwise_equal(first: &MeshData, second: &MeshData, label: &str) {
    assert_eq!(
        first.num_vertices(),
        second.num_vertices(),
        "{label}: vertices"
    );
    assert_eq!(first.num_faces(), second.num_faces(), "{label}: faces");
    assert_eq!(first.faces(), second.faces(), "{label}: face indices");
    for (vertex, (a, b)) in first
        .positions()
        .iter()
        .zip(second.positions().iter())
        .enumerate()
    {
        for axis in 0..3 {
            assert_eq!(
                a[axis].to_bits(),
                b[axis].to_bits(),
                "{label}: vertex {vertex} axis {axis} differs"
            );
        }
    }
}

fn assert_volume_matches_golden(actual: &MeshData, golden: &MeshData, label: &str) {
    let actual_volume = signed_mesh_volume(actual);
    let golden_volume = signed_mesh_volume(golden);
    assert!(
        golden_volume > 0.0,
        "{label}: golden winding must be outward"
    );
    let tolerance = 1e-4 * golden_volume.abs().max(1.0);
    assert!(
        (actual_volume - golden_volume).abs() <= tolerance,
        "{label}: volume {actual_volume} vs golden {golden_volume} (tolerance {tolerance})"
    );
}

fn assert_cpu_fixture_golden(name: &'static str) {
    let fixture = load_fixture(name);
    let ctx = cpu_context();
    let (output, stats) = run_remesh(
        &ctx,
        &fixture.input,
        fixture.options,
        &format!("cpu {name}"),
    );
    assert_cpu_stats(&stats, &format!("cpu {name}"));
    assert_eq!(
        output.num_vertices(),
        fixture.golden.num_vertices(),
        "{name}: cpu vertex count"
    );
    assert_eq!(
        output.num_faces(),
        fixture.golden.num_faces(),
        "{name}: cpu face count"
    );
    assert_remesh_output_valid(&output, &format!("cpu {name}"), true);
    assert_vertex_sets_within(
        output.positions(),
        fixture.golden.positions(),
        1e-4,
        &format!("cpu {name} vertex set"),
    );
    assert_volume_matches_golden(&output, &fixture.golden, &format!("cpu {name} volume"));
    let volume = signed_mesh_volume(&output);
    let golden_volume = signed_mesh_volume(&fixture.golden);
    eprintln!(
        "{name}: cpu vertices={} faces={} volume={volume:.6} golden_volume={golden_volume:.6}",
        output.num_vertices(),
        output.num_faces()
    );
    if name.ends_with("_res32") {
        let (repeat, repeat_stats) = run_remesh(
            &ctx,
            &fixture.input,
            fixture.options,
            &format!("cpu {name} repeat"),
        );
        assert_cpu_stats(&repeat_stats, &format!("cpu {name} repeat"));
        assert_eq!(repeat, output, "{name}: cpu remesh must be deterministic");
    }
}

#[test]
fn official_cube_res32_cpu_golden_parity() {
    assert_cpu_fixture_golden("cube_res32");
}

#[test]
fn official_cube_res64_cpu_golden_parity() {
    assert_cpu_fixture_golden("cube_res64");
}

#[test]
fn official_sphere_res32_cpu_golden_parity() {
    assert_cpu_fixture_golden("sphere_res32");
}

#[test]
fn official_sphere_res64_cpu_golden_parity() {
    assert_cpu_fixture_golden("sphere_res64");
}

#[test]
fn official_cumesh_goldens_match_gpu_parity() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    for name in FIXTURES {
        let fixture = load_fixture(name);
        let (output, stats) = run_remesh(
            &ctx,
            &fixture.input,
            fixture.options,
            &format!("gpu {name}"),
        );
        assert_gpu_stats(&ctx, &stats, &format!("gpu {name}"), true);
        assert!(
            stats.stages() > 0 && stats.dispatches() > 0,
            "{name}: gpu remesh must report real stages/dispatches"
        );
        assert_eq!(
            output.num_vertices(),
            fixture.golden.num_vertices(),
            "{name}: gpu vertex count"
        );
        assert_eq!(
            output.num_faces(),
            fixture.golden.num_faces(),
            "{name}: gpu face count"
        );
        assert_remesh_output_valid(&output, &format!("gpu {name}"), true);
        assert_remesh_parity(&output, &fixture.golden, &format!("gpu {name}"));
        assert_volume_matches_golden(&output, &fixture.golden, &format!("gpu {name} volume"));
        let volume = signed_mesh_volume(&output);
        let golden_volume = signed_mesh_volume(&fixture.golden);
        eprintln!(
            "{name}: gpu vertices={} faces={} volume={volume:.6} golden_volume={golden_volume:.6} stages={} dispatches={} elapsed={:?}",
            output.num_vertices(),
            output.num_faces(),
            stats.stages(),
            stats.dispatches(),
            stats.elapsed()
        );
        if name == "cube_res32" {
            let (repeat, repeat_stats) = run_remesh(
                &ctx,
                &fixture.input,
                fixture.options,
                &format!("gpu {name} repeat"),
            );
            assert_gpu_stats(&ctx, &repeat_stats, &format!("gpu {name} repeat"), true);
            assert_bitwise_equal(&output, &repeat, &format!("gpu {name} repeat"));
        }
    }
}

#[test]
fn fixture_metadata_matches_official_cumesh_generator() {
    for name in FIXTURES {
        let fixture = load_fixture(name);
        let params = &fixture.params;
        assert_eq!(
            params["generator"].as_str(),
            Some("scripts/generate_cumesh_remesh_goldens.py"),
            "{name}: generator"
        );
        assert_eq!(
            params["official_function"].as_str(),
            Some("cumesh.remeshing.remesh_narrow_band_dc"),
            "{name}: official function"
        );
        assert_eq!(
            params["torch_version"].as_str(),
            Some("2.5.1+cu124"),
            "{name}: torch version"
        );
        assert_eq!(params["band"].as_f64(), Some(1.0), "{name}: band");
        assert_eq!(
            params["project_back"].as_f64(),
            Some(0.0),
            "{name}: project_back"
        );
        assert_eq!(
            fixture.input.num_vertices(),
            params["input_vertices"].as_u64().expect("input vertices") as usize,
            "{name}: input vertices"
        );
        assert_eq!(
            fixture.input.num_faces(),
            params["input_faces"].as_u64().expect("input faces") as usize,
            "{name}: input faces"
        );
        assert_eq!(
            fixture.golden.num_vertices(),
            params["output_vertices"].as_u64().expect("output vertices") as usize,
            "{name}: output vertices"
        );
        assert_eq!(
            fixture.golden.num_faces(),
            params["output_faces"].as_u64().expect("output faces") as usize,
            "{name}: output faces"
        );
        assert!(
            fixture.options.grid().is_some(),
            "{name}: explicit params grid must be configured"
        );
        assert!(params["sha256"]["vertices"].as_str().is_some());
        assert!(params["sha256"]["faces"].as_str().is_some());
    }
}

fn mesh_aabb(data: &MeshData) -> [[f32; 3]; 2] {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for position in data.positions() {
        for axis in 0..3 {
            min[axis] = min[axis].min(position[axis]);
            max[axis] = max[axis].max(position[axis]);
        }
    }
    [min, max]
}

#[test]
fn explicit_fixture_grid_matches_derived_grid_from_params() {
    for name in FIXTURES {
        let fixture = load_fixture(name);
        let derived = RemeshOptions::default()
            .with_resolution(fixture.options.resolution())
            .with_band(fixture.options.band())
            .with_project_back(fixture.options.project_back());
        let grid = derived
            .resolve_grid(mesh_aabb(&fixture.input))
            .unwrap_or_else(|err| panic!("{name}: resolve_grid failed: {err}"));
        let explicit = fixture.options.grid().expect("explicit fixture grid");
        for axis in 0..3 {
            assert!(
                (grid.center()[axis] - explicit.center()[axis]).abs() <= 1e-6,
                "{name}: derived center axis {axis} {} vs fixture {}",
                grid.center()[axis],
                explicit.center()[axis]
            );
        }
        assert!(
            (grid.scale() - explicit.scale()).abs() <= 1e-6,
            "{name}: derived scale {} vs fixture {}",
            grid.scale(),
            explicit.scale()
        );
    }

    // Explicit params grid and derived grid must produce identical output.
    let fixture = load_fixture("cube_res32");
    let ctx = cpu_context();
    let (explicit, explicit_stats) = run_remesh(
        &ctx,
        &fixture.input,
        fixture.options,
        "cpu explicit fixture grid",
    );
    assert_cpu_stats(&explicit_stats, "cpu explicit fixture grid");
    let derived = RemeshOptions::default()
        .with_resolution(fixture.options.resolution())
        .with_band(fixture.options.band())
        .with_project_back(fixture.options.project_back());
    let (derived_output, derived_stats) =
        run_remesh(&ctx, &fixture.input, derived, "cpu derived fixture grid");
    assert_cpu_stats(&derived_stats, "cpu derived fixture grid");
    assert_eq!(
        explicit, derived_output,
        "explicit params grid and derived grid outputs must match exactly"
    );
}

fn run_project_back_parity(name: &'static str, resolution: u32, label: &str) {
    let fixture = load_fixture(name);
    let cpu_ctx = cpu_context();
    let unprojected = RemeshOptions::default()
        .with_resolution(resolution)
        .with_band(1.0)
        .with_project_back(0.0);
    let projected = unprojected.with_project_back(0.9);
    let (cpu_unprojected, cpu_unprojected_stats) = run_remesh(
        &cpu_ctx,
        &fixture.input,
        unprojected,
        &format!("{label} cpu unprojected"),
    );
    assert_cpu_stats(&cpu_unprojected_stats, &format!("{label} cpu unprojected"));
    let (cpu_projected, cpu_projected_stats) = run_remesh(
        &cpu_ctx,
        &fixture.input,
        projected,
        &format!("{label} cpu projected"),
    );
    assert_cpu_stats(&cpu_projected_stats, &format!("{label} cpu projected"));
    assert_remesh_output_valid(&cpu_projected, &format!("{label} cpu projected"), true);
    assert_eq!(
        cpu_projected.num_faces(),
        cpu_unprojected.num_faces(),
        "{label}: project_back must preserve face count"
    );
    assert_eq!(
        cpu_projected.num_vertices(),
        cpu_unprojected.num_vertices(),
        "{label}: project_back must preserve vertex count"
    );
    assert_eq!(
        cpu_projected.faces(),
        cpu_unprojected.faces(),
        "{label}: triangulation alignment must be computed pre-projection on CPU"
    );
    assert_ne!(
        cpu_projected.positions(),
        cpu_unprojected.positions(),
        "{label}: project_back 0.9 must move vertices"
    );
    let cpu_volume = signed_mesh_volume(&cpu_projected);
    assert!(
        cpu_volume.is_finite(),
        "{label}: projected volume must be finite"
    );
    eprintln!(
        "{label}: cpu vertices={} faces={} volume={cpu_volume:.6}",
        cpu_projected.num_vertices(),
        cpu_projected.num_faces()
    );

    let Some(gpu_ctx) = gpu_context() else {
        return;
    };
    let (gpu_unprojected, gpu_unprojected_stats) = run_remesh(
        &gpu_ctx,
        &fixture.input,
        unprojected,
        &format!("{label} gpu unprojected"),
    );
    assert_gpu_stats(
        &gpu_ctx,
        &gpu_unprojected_stats,
        &format!("{label} gpu unprojected"),
        true,
    );
    let (gpu_projected, gpu_projected_stats) = run_remesh(
        &gpu_ctx,
        &fixture.input,
        projected,
        &format!("{label} gpu projected"),
    );
    assert_gpu_stats(
        &gpu_ctx,
        &gpu_projected_stats,
        &format!("{label} gpu projected"),
        true,
    );
    assert_remesh_output_valid(&gpu_projected, &format!("{label} gpu projected"), true);
    assert_eq!(
        gpu_projected.num_vertices(),
        gpu_unprojected.num_vertices(),
        "{label}: gpu project_back preserves vertex count"
    );
    assert_eq!(
        gpu_projected.num_faces(),
        gpu_unprojected.num_faces(),
        "{label}: gpu project_back preserves face count"
    );
    assert_eq!(
        gpu_projected.faces(),
        gpu_unprojected.faces(),
        "{label}: gpu triangulation alignment must be computed pre-projection"
    );
    assert_ne!(
        gpu_projected.positions(),
        gpu_unprojected.positions(),
        "{label}: gpu project_back must move vertices"
    );
    assert_remesh_parity(
        &gpu_projected,
        &cpu_projected,
        &format!("{label} gpu vs cpu"),
    );
    assert_volume_matches_golden(
        &gpu_projected,
        &cpu_projected,
        &format!("{label} gpu vs cpu volume"),
    );
    eprintln!(
        "{label}: gpu vertices={} faces={} volume={:.6} stages={} dispatches={}",
        gpu_projected.num_vertices(),
        gpu_projected.num_faces(),
        signed_mesh_volume(&gpu_projected),
        gpu_projected_stats.stages(),
        gpu_projected_stats.dispatches()
    );
}

#[test]
fn project_back_sphere_small_res_cpu_and_gpu_parity() {
    run_project_back_parity("sphere_res32", 16, "sphere res16 project_back 0.9");
}

#[test]
fn project_back_cube_res16_cpu_and_gpu_parity() {
    run_project_back_parity("cube_res32", 16, "cube res16 project_back 0.9");
}

#[test]
fn band_zero_remesh_returns_empty_cpu_and_gpu() {
    let fixture = load_fixture("cube_res32");
    let options = RemeshOptions::default()
        .with_resolution(8)
        .with_band(0.0)
        .with_project_back(0.0);
    let cpu_ctx = cpu_context();
    let (cpu_empty, cpu_stats) = run_remesh(&cpu_ctx, &fixture.input, options, "cpu band zero");
    assert_cpu_stats(&cpu_stats, "cpu band zero");
    assert!(cpu_empty.is_empty(), "cpu band zero output must be empty");
    assert_eq!(cpu_empty.num_vertices(), 0);
    assert_eq!(cpu_empty.num_faces(), 0);
    assert_remesh_output_valid(&cpu_empty, "cpu band zero", false);

    let Some(ctx) = gpu_context() else {
        return;
    };
    let (gpu_empty, gpu_stats) = run_remesh(&ctx, &fixture.input, options, "gpu band zero");
    assert_gpu_stats(&ctx, &gpu_stats, "gpu band zero", false);
    assert!(gpu_empty.is_empty(), "gpu band zero output must be empty");
    assert_eq!(gpu_empty.num_vertices(), 0);
    assert_eq!(gpu_empty.num_faces(), 0);
    assert_remesh_output_valid(&gpu_empty, "gpu band zero", false);
    eprintln!(
        "band zero: gpu stages={} dispatches={} vertices={} faces={}",
        gpu_stats.stages(),
        gpu_stats.dispatches(),
        gpu_empty.num_vertices(),
        gpu_empty.num_faces()
    );
}

#[test]
fn gpu_pool_reuse_and_clear_used_determinism() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu_ctx = cpu_context();
    let fixture = load_fixture("cube_res32");
    let options = RemeshOptions::default()
        .with_resolution(16)
        .with_band(1.0)
        .with_project_back(0.0);

    let mut mesh = Mesh::from_mesh_data(&ctx, fixture.input.clone()).expect("gpu pool mesh");
    let stats_first = mesh.remesh(options).expect("gpu pool reuse first remesh");
    assert_gpu_stats(&ctx, &stats_first, "gpu pool reuse first", true);
    let first = mesh.to_cpu().expect("gpu pool first to_cpu");
    assert_remesh_output_valid(&first, "gpu pool reuse first", true);
    let (cpu_first, _) = run_remesh(&cpu_ctx, &fixture.input, options, "cpu pool first");
    assert_remesh_parity(&first, &cpu_first, "gpu pool reuse first vs cpu");

    // A second remesh on the same executor/pool with a different input
    // topology (the previous output) and different used counts.
    let stats_second = mesh.remesh(options).expect("gpu pool reuse second remesh");
    assert_gpu_stats(&ctx, &stats_second, "gpu pool reuse second", true);
    let second = mesh.to_cpu().expect("gpu pool second to_cpu");
    assert_remesh_output_valid(&second, "gpu pool reuse second", true);
    let (cpu_second, _) = run_remesh(&cpu_ctx, &first, options, "cpu pool second");
    assert_remesh_parity(&second, &cpu_second, "gpu pool reuse second vs cpu");
    assert_ne!(
        first.num_faces(),
        0,
        "gpu pool reuse first must produce topology"
    );
    eprintln!(
        "gpu pool reuse: first {}V/{}F second {}V/{}F (cpu second {}V/{}F)",
        first.num_vertices(),
        first.num_faces(),
        second.num_vertices(),
        second.num_faces(),
        cpu_second.num_vertices(),
        cpu_second.num_faces()
    );

    // Fresh executor repeat must be bitwise identical to the pooled run.
    let mut fresh = Mesh::from_mesh_data(&ctx, fixture.input.clone()).expect("gpu fresh mesh");
    let fresh_stats = fresh.remesh(options).expect("gpu fresh remesh");
    assert_gpu_stats(&ctx, &fresh_stats, "gpu pool fresh repeat", true);
    let fresh_out = fresh.to_cpu().expect("gpu fresh to_cpu");
    assert_bitwise_equal(&first, &fresh_out, "gpu pool fresh repeat");

    // Zero-valid-quad (band 0) after non-empty remesh on the same pooled
    // executor must clear the used bitmask and return an empty output.
    let zero_options = RemeshOptions::default()
        .with_resolution(16)
        .with_band(0.0)
        .with_project_back(0.0);
    let zero_stats = mesh
        .remesh(zero_options)
        .expect("gpu zero-quad after non-empty");
    assert_gpu_stats(&ctx, &zero_stats, "gpu zero-quad after non-empty", false);
    let zero = mesh.to_cpu().expect("gpu zero-quad to_cpu");
    assert!(
        zero.is_empty(),
        "zero-quad remesh after non-empty must return empty output (stale used bits cleared)"
    );
    assert_eq!(zero.num_vertices(), 0);
    assert_eq!(zero.num_faces(), 0);
    eprintln!(
        "gpu pool zero-quad after non-empty: stages={} dispatches={} vertices={} faces={}",
        zero_stats.stages(),
        zero_stats.dispatches(),
        zero.num_vertices(),
        zero.num_faces()
    );
    assert!(
        matches!(
            mesh.remesh(options),
            Err(wgmesh::WgMeshError::InvalidInput(_))
        ),
        "remesh after empty output must reject the empty mesh"
    );
}

#[test]
fn gpu_remesh_reports_real_stats_and_adapter() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let fixture = load_fixture("cube_res32");
    let options = RemeshOptions::default()
        .with_resolution(8)
        .with_band(1.0)
        .with_project_back(0.0);
    let (output, stats) = run_remesh(&ctx, &fixture.input, options, "gpu real stats");
    assert_remesh_output_valid(&output, "gpu real stats", true);
    assert_gpu_stats(&ctx, &stats, "gpu real stats", true);
    assert_eq!(stats.backend(), ctx.backend());
    assert!(
        stats.backend() != Backend::Cpu,
        "gpu remesh stats must report the GPU backend"
    );
    assert!(
        stats.adapter_name().is_some(),
        "adapter name must be present"
    );
    assert!(stats.stages() > 0, "stages {}", stats.stages());
    assert!(stats.dispatches() > 0, "dispatches {}", stats.dispatches());
    assert!(
        stats.dispatches() >= stats.stages(),
        "dispatches {} < stages {}",
        stats.dispatches(),
        stats.stages()
    );
    eprintln!(
        "gpu real stats: backend={:?} adapter={:?} stages={} dispatches={} elapsed={:?}",
        stats.backend(),
        stats.adapter_name(),
        stats.stages(),
        stats.dispatches(),
        stats.elapsed()
    );
}
