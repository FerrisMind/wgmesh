//! End-to-end parity and robustness gate for the facade `uv_unwrap` flow.
//!
//! Piecewise CPU/GPU chart parity is covered by the `wgmesh-gpu` tests; this
//! file checks the facade composition (degenerate cleanup, chart computation,
//! xatlas wrapping and UV assembly) over committed fixtures and small
//! generated meshes. Parity claims are structural: the deterministic CPU
//! chart reference, CPU/GPU agreement under the chart margin rule, xatlas
//! protocol/validity checks and the existing robust extension. Exact
//! comparison against the committed reference goldens is covered separately
//! by `m4_cumesh_goldens.rs` (`charts_default_exact_cpu_and_gpu`,
//! `charts_variants_exact_cpu_and_gpu`,
//! `uv_internal_chart_partition_exact_cpu_and_gpu` and
//! `uv_output_exact_cpu_and_gpu`).

#![forbid(unsafe_code)]
#![cfg(feature = "xatlas")]

mod parity_common;

use std::time::{Duration, Instant};

use parity_common::{
    assert_cpu_stats, assert_gpu_stats, cpu_context, cube, fixture_path, gpu_context, grid,
    load_bunny, square, tetra,
};
use wgmesh::{
    Backend, ChartData, ComputeChartsOptions, GpuContext, Mesh, MeshData, UvAtlas, UvUnwrapOptions,
    UvUnwrapResult, uv_unwrap_robust,
};

const BUNNY_VERTICES: usize = 35_947;
const BUNNY_FACES: usize = 69_451;
const BUNNY_BUDGET_SECS: u64 = 600;

fn mesh_from_flat(ctx: &GpuContext, vertices: &[f32], faces: &[u32]) -> Mesh {
    match Mesh::from_cpu(ctx, vertices, faces) {
        Ok(mesh) => mesh,
        Err(err) => panic!("fixture mesh failed: {err}"),
    }
}

fn mesh_from_data(ctx: &GpuContext, data: MeshData) -> Mesh {
    match Mesh::from_mesh_data(ctx, data) {
        Ok(mesh) => mesh,
        Err(err) => panic!("mesh data failed: {err}"),
    }
}

fn load_fixture_data(relative: &str) -> MeshData {
    match wgmesh::io::load_mesh(fixture_path(relative)) {
        Ok(data) => data,
        Err(err) => panic!("failed to load fixture {relative}: {err}"),
    }
}

fn assert_chart_invariants(charts: &ChartData, expected_faces: usize, label: &str) {
    let chart_count = charts.chart_count() as usize;
    assert_eq!(charts.chart_ids().len(), expected_faces, "{label}: faces");
    assert_eq!(charts.num_faces(), expected_faces, "{label}: num_faces");
    assert_eq!(
        charts.chart_vertex_offset().len(),
        chart_count + 1,
        "{label}: vertex offsets"
    );
    assert_eq!(
        charts.chart_face_offset().len(),
        chart_count + 1,
        "{label}: face offsets"
    );
    assert_eq!(
        charts.chart_faces().len(),
        expected_faces * 3,
        "{label}: chart faces"
    );
    assert_eq!(
        charts.chart_vertex_offset().first().copied(),
        Some(0),
        "{label}: vertex offset start"
    );
    assert_eq!(
        charts.chart_face_offset().first().copied(),
        Some(0),
        "{label}: face offset start"
    );
    assert_eq!(
        charts.chart_vertex_offset().last().copied(),
        Some(charts.vertex_map().len() as u32),
        "{label}: vertex offset end"
    );
    assert_eq!(
        charts.chart_face_offset().last().copied(),
        Some(expected_faces as u32),
        "{label}: face offset end"
    );
    assert!(
        charts
            .chart_vertex_offset()
            .windows(2)
            .all(|pair| pair[0] <= pair[1]),
        "{label}: vertex offsets monotonic"
    );
    assert!(
        charts
            .chart_face_offset()
            .windows(2)
            .all(|pair| pair[0] <= pair[1]),
        "{label}: face offsets monotonic"
    );
    for &chart in charts.chart_ids() {
        assert!(
            (chart as usize) < chart_count,
            "{label}: chart id {chart} out of {chart_count}"
        );
    }
    for chart in 0..chart_count {
        let vertex_start = charts.chart_vertex_offset()[chart] as usize;
        let vertex_end = charts.chart_vertex_offset()[chart + 1] as usize;
        let face_start = charts.chart_face_offset()[chart] as usize;
        let face_end = charts.chart_face_offset()[chart + 1] as usize;
        let expected = charts
            .chart_ids()
            .iter()
            .filter(|&&id| id as usize == chart)
            .count();
        assert_eq!(face_end - face_start, expected, "{label}: chart faces");
        for &rank in &charts.chart_faces()[face_start * 3..face_end * 3] {
            let rank = rank as usize;
            assert!(
                rank >= vertex_start && rank < vertex_end,
                "{label}: chart face rank {rank} outside [{vertex_start}, {vertex_end})"
            );
        }
    }
    if expected_faces == 0 {
        assert_eq!(charts.chart_count(), 0, "{label}: empty chart count");
        assert!(charts.is_empty(), "{label}: empty charts");
    } else {
        assert!(charts.chart_count() >= 1, "{label}: chart count");
    }
}

fn assert_cpu_uv_stats(result: &UvUnwrapResult, label: &str) {
    let stats = result.stats();
    assert_eq!(stats.backend(), Backend::Cpu, "{label}: backend");
    assert_eq!(stats.adapter_name(), None, "{label}: adapter");
    assert_eq!(stats.stages(), 3, "{label}: stages");
    assert_eq!(stats.dispatches(), 0, "{label}: dispatches");
}

fn assert_uv_result_valid(result: &UvUnwrapResult, expect_vmaps: bool, label: &str) {
    let vertices = result.vertices();
    let faces = result.faces();
    let uvs = result.uvs();
    assert_eq!(vertices.len(), uvs.len(), "{label}: vertices/uvs length");
    for (index, vertex) in vertices.iter().enumerate() {
        assert!(
            vertex.iter().all(|value| value.is_finite()),
            "{label}: vertex {index} not finite: {vertex:?}"
        );
    }
    for (index, uv) in uvs.iter().enumerate() {
        for value in *uv {
            assert!(value.is_finite(), "{label}: uv {index} not finite: {uv:?}");
            assert!(
                (-1e-5..=1.0 + 1e-5).contains(&value),
                "{label}: uv {index} {value} not normalized"
            );
        }
    }
    for (index, face) in faces.iter().enumerate() {
        for &vertex in face {
            assert!(
                (vertex as usize) < vertices.len(),
                "{label}: face {index} index {vertex} out of {}",
                vertices.len()
            );
        }
    }
    match result.vmapping() {
        Some(mapping) => {
            assert!(expect_vmaps, "{label}: unexpected vmapping");
            assert_eq!(mapping.len(), vertices.len(), "{label}: vmapping length");
        }
        None => assert!(!expect_vmaps, "{label}: expected vmapping"),
    }
    if faces.is_empty() {
        assert_eq!(result.chart_count(), 0, "{label}: empty chart count");
        assert_eq!(result.atlas_width(), 0, "{label}: empty atlas width");
        assert_eq!(result.atlas_height(), 0, "{label}: empty atlas height");
        assert!(result.is_empty(), "{label}: empty result");
    } else {
        assert!(result.chart_count() >= 1, "{label}: chart count");
        assert!(
            result.atlas_width() > 0 && result.atlas_height() > 0,
            "{label}: atlas {}x{}",
            result.atlas_width(),
            result.atlas_height()
        );
        assert!(!result.is_empty(), "{label}: non-empty result");
    }
}

fn assert_vmapping_matches_cleaned(result: &UvUnwrapResult, mesh: &Mesh, label: &str) {
    let mapping = result.vmapping().expect("vmapping requested");
    let cleaned = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("{label}: cleaned to_cpu failed: {err}"),
    };
    assert_eq!(
        mapping.len(),
        result.vertices().len(),
        "{label}: vmapping length"
    );
    for (output_index, &source) in mapping.iter().enumerate() {
        let source = source as usize;
        assert!(
            source < cleaned.num_vertices(),
            "{label}: mapping {output_index} source {source} out of {}",
            cleaned.num_vertices()
        );
        assert_eq!(
            result.vertices()[output_index],
            cleaned.positions()[source],
            "{label}: output vertex {output_index} does not match cleaned position {source}"
        );
    }
}

fn assert_refine0_chart_options(
    result: &UvUnwrapResult,
    mesh: &Mesh,
    compute_options: ComputeChartsOptions,
    label: &str,
) {
    let cached = mesh
        .charts()
        .expect("charts cached after uv_unwrap")
        .clone();
    let cleaned = mesh.to_cpu().expect("cleaned mesh to_cpu");
    let mut predicted_mesh = mesh_from_data(&cpu_context(), cleaned);
    predicted_mesh
        .compute_charts(compute_options)
        .expect("CPU compute_charts prediction");
    let predicted = predicted_mesh.charts().expect("predicted charts cached");
    assert_eq!(
        &cached, predicted,
        "{label}: cached charts must match direct CPU compute_charts"
    );
    assert_eq!(
        result.chart_count(),
        predicted.chart_count(),
        "{label}: chart count"
    );
    assert_eq!(
        result.faces().len(),
        mesh.num_faces(),
        "{label}: output faces match cleaned faces"
    );
}

fn canonical_torus() -> (Vec<f32>, Vec<u32>) {
    use std::f32::consts::PI;

    let major = 4usize;
    let minor = 4usize;
    let mut vertices = Vec::with_capacity(major * minor * 3);
    for i in 0..major {
        let u = 2.0 * PI * i as f32 / major as f32;
        for j in 0..minor {
            let v = 2.0 * PI * j as f32 / minor as f32;
            let radius = 2.0 + v.cos();
            vertices.extend_from_slice(&[radius * u.cos(), radius * u.sin(), v.sin()]);
        }
    }
    let mut faces = Vec::with_capacity(major * minor * 6);
    for i in 0..major {
        let next_i = (i + 1) % major;
        for j in 0..minor {
            let next_j = (j + 1) % minor;
            let a = (i * minor + j) as u32;
            let b = (next_i * minor + j) as u32;
            let c = (i * minor + next_j) as u32;
            let d = (next_i * minor + next_j) as u32;
            faces.extend_from_slice(&[a, b, d]);
            faces.extend_from_slice(&[a, d, c]);
        }
    }
    (vertices, faces)
}

fn canonical_fixtures() -> Vec<(&'static str, Vec<f32>, Vec<u32>)> {
    let (square_v, square_f) = square();
    let (tetra_v, tetra_f) = tetra();
    let (cube_v, cube_f) = cube();
    let (grid_v, grid_f) = grid(3);
    let (torus_v, torus_f) = canonical_torus();
    vec![
        ("square", square_v, square_f),
        ("tetra", tetra_v, tetra_f),
        ("cube", cube_v, cube_f),
        ("grid3", grid_v, grid_f),
        ("torus", torus_v, torus_f),
    ]
}

fn cpu_chart_partition(
    ctx: &GpuContext,
    vertices: &[f32],
    faces: &[u32],
    options: ComputeChartsOptions,
) -> ChartData {
    let mut mesh = mesh_from_flat(ctx, vertices, faces);
    let stats = mesh
        .compute_charts(options)
        .expect("CPU compute_charts succeeds");
    assert_cpu_stats(&stats, "CPU charts reference");
    mesh.charts().expect("CPU charts cached").clone()
}

/// D3 margin check: recompute the CPU reference with threshold and smooth
/// strength perturbed by +/-1e-4. An entry is margin-stable iff all four
/// perturbed charts equal the baseline `ChartData`.
fn margin_stable(
    ctx: &GpuContext,
    vertices: &[f32],
    faces: &[u32],
    baseline: &ChartData,
    label: &str,
) -> bool {
    let base = ComputeChartsOptions::default();
    let threshold = base.threshold_cone_half_angle_rad();
    let smooth = base.smooth_strength();
    let clamp = |value: f32| value.clamp(0.0, std::f32::consts::PI);
    let probes = [
        base.with_threshold_cone_half_angle_rad(clamp(threshold + 1e-4)),
        base.with_threshold_cone_half_angle_rad(clamp(threshold - 1e-4)),
        base.with_smooth_strength(smooth + 1e-4),
        base.with_smooth_strength(smooth - 1e-4),
    ];
    for options in probes {
        let perturbed = cpu_chart_partition(ctx, vertices, faces, options);
        if &perturbed != baseline {
            eprintln!(
                "{label}: margin-tight under CPU perturbation (chart_count {} vs baseline {})",
                perturbed.chart_count(),
                baseline.chart_count()
            );
            return false;
        }
    }
    true
}

fn total_uv_area(result: &UvUnwrapResult) -> f64 {
    let uvs = result.uvs();
    let mut area = 0.0_f64;
    for face in result.faces() {
        let a = uvs[face[0] as usize];
        let b = uvs[face[1] as usize];
        let c = uvs[face[2] as usize];
        let ab_x = f64::from(b[0]) - f64::from(a[0]);
        let ab_y = f64::from(b[1]) - f64::from(a[1]);
        let ac_x = f64::from(c[0]) - f64::from(a[0]);
        let ac_y = f64::from(c[1]) - f64::from(a[1]);
        area += 0.5 * (ab_x * ac_y - ab_y * ac_x).abs();
    }
    area
}

fn compare_uv_outputs(
    cpu: &UvUnwrapResult,
    gpu: &UvUnwrapResult,
    label: &str,
    charts_margin_stable: bool,
) {
    let topology_equal = cpu.vertices() == gpu.vertices() && cpu.faces() == gpu.faces();
    let raw_uv_diffs = cpu
        .uvs()
        .iter()
        .zip(gpu.uvs())
        .filter(|(a, b)| a != b)
        .count();
    if charts_margin_stable && topology_equal {
        assert_eq!(cpu.chart_count(), gpu.chart_count(), "{label}: chart count");
        assert_eq!(cpu.atlas_width(), gpu.atlas_width(), "{label}: atlas width");
        assert_eq!(
            cpu.atlas_height(),
            gpu.atlas_height(),
            "{label}: atlas height"
        );
        assert_eq!(cpu.uvs().len(), gpu.uvs().len(), "{label}: uv count");
        for (index, (a, b)) in cpu.uvs().iter().zip(gpu.uvs()).enumerate() {
            for axis in 0..2 {
                assert!(
                    (a[axis] - b[axis]).abs() <= 1e-5,
                    "{label}: uv {index} axis {axis} differs: {a:?} vs {b:?}"
                );
            }
        }
        eprintln!(
            "{label}: CPU/GPU topology and positions exact (vertices={}, faces={}), uv tolerance 1e-5, raw uv diffs={raw_uv_diffs}/{}",
            cpu.vertices().len(),
            cpu.faces().len(),
            cpu.uvs().len()
        );
    } else {
        assert_eq!(
            cpu.faces().len(),
            gpu.faces().len(),
            "{label}: face count must match cleaned topology"
        );
        // Fallback metrics stay meaningful even when margin-tight chart
        // boundaries legitimately differ between CPU and GPU: chart counts must
        // stay in the same order of magnitude, UVs must remain finite and
        // packed, and total UV surface coverage must be comparable.
        let cpu_charts = u64::from(cpu.chart_count()).max(1);
        let gpu_charts = u64::from(gpu.chart_count()).max(1);
        let chart_delta = cpu_charts.abs_diff(gpu_charts);
        let chart_tolerance = (cpu_charts / 4).max(1);
        assert!(
            chart_delta <= chart_tolerance,
            "{label}: fallback chart count difference {chart_delta} exceeds {chart_tolerance} \
             (CPU {cpu_charts} vs GPU {gpu_charts})"
        );
        for (index, uv) in gpu.uvs().iter().enumerate() {
            assert!(
                uv.iter()
                    .all(|value| value.is_finite() && (0.0..=1.0).contains(value)),
                "{label}: GPU UV {index} out of range: {uv:?}"
            );
        }
        let cpu_uv_area = total_uv_area(cpu);
        let gpu_uv_area = total_uv_area(gpu);
        assert!(
            cpu_uv_area.is_finite() && cpu_uv_area > 0.0,
            "{label}: CPU UV area invalid: {cpu_uv_area}"
        );
        assert!(
            gpu_uv_area.is_finite() && gpu_uv_area > 0.0,
            "{label}: GPU UV area invalid: {gpu_uv_area}"
        );
        let area_ratio = gpu_uv_area / cpu_uv_area;
        assert!(
            (0.25..=4.0).contains(&area_ratio),
            "{label}: fallback UV area ratio {area_ratio:.3} out of bounds \
             (CPU {cpu_uv_area:.6}, GPU {gpu_uv_area:.6})"
        );
        eprintln!(
            "{label}: CPU/GPU output differs (margin_stable={charts_margin_stable}, vertices_equal={}, faces_equal={}, chart_count cpu={} gpu={}, atlas cpu={}x{} gpu={}x{}, raw_uv_diffs={raw_uv_diffs}/{}, uv_area_ratio={area_ratio:.3}); outputs validated structurally and by fallback metrics",
            cpu.vertices() == gpu.vertices(),
            cpu.faces() == gpu.faces(),
            cpu.chart_count(),
            gpu.chart_count(),
            cpu.atlas_width(),
            cpu.atlas_height(),
            gpu.atlas_width(),
            gpu.atlas_height(),
            cpu.uvs().len(),
        );
    }
}

fn degenerate_mesh_data() -> MeshData {
    match MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [5.0, 5.0, 5.0],
        ],
        vec![[0, 1, 2], [0, 1, 3], [0, 0, 2]],
    ) {
        Ok(data) => data,
        Err(err) => panic!("degenerate fixture failed: {err}"),
    }
}

#[test]
fn cpu_uv_unwrap_square_valid() {
    let ctx = cpu_context();
    let (vertices, faces) = square();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU square uv_unwrap");
    assert_uv_result_valid(&result, false, "square");
    assert_eq!(result.faces().len(), 2, "square faces");
    assert_eq!(mesh.num_faces(), 2);
    let charts = mesh.charts().expect("square charts cached");
    assert_eq!(charts.chart_count(), result.chart_count());
    assert_chart_invariants(charts, 2, "square charts");
    assert_cpu_uv_stats(&result, "square");
}

#[test]
fn cpu_uv_unwrap_tetra_vmaps_match_cleaned_positions() {
    let ctx = cpu_context();
    let (vertices, faces) = tetra();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default().with_return_vmaps(true))
        .expect("CPU tetra uv_unwrap with vmaps");
    assert_uv_result_valid(&result, true, "tetra");
    assert_eq!(result.faces().len(), 4, "tetra faces");
    assert_eq!(mesh.num_faces(), 4);
    assert_vmapping_matches_cleaned(&result, &mesh, "tetra");
    let charts = mesh.charts().expect("tetra charts cached");
    assert_eq!(result.chart_count(), charts.chart_count());
    assert_chart_invariants(charts, 4, "tetra charts");
    assert_cpu_uv_stats(&result, "tetra");
}

#[test]
fn cpu_uv_unwrap_cube_valid_and_deterministic() {
    let ctx = cpu_context();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU cube uv_unwrap");
    assert_uv_result_valid(&result, false, "cube");
    assert_eq!(result.faces().len(), 12, "cube faces");
    assert_eq!(mesh.num_faces(), 12);
    let charts = mesh.charts().expect("cube charts cached").clone();
    assert_eq!(result.chart_count(), charts.chart_count());
    assert_chart_invariants(&charts, 12, "cube charts");
    assert_cpu_uv_stats(&result, "cube");

    let mut other = mesh_from_flat(&ctx, &vertices, &faces);
    let repeated = other
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("repeated CPU cube uv_unwrap");
    assert_eq!(
        result.data(),
        repeated.data(),
        "cube raw output deterministic"
    );
    assert_eq!(result.chart_count(), repeated.chart_count());
    eprintln!(
        "cube: charts={} atlas={}x{} vertices={} faces={}",
        result.chart_count(),
        result.atlas_width(),
        result.atlas_height(),
        result.vertices().len(),
        result.faces().len()
    );
}

#[test]
fn cpu_uv_unwrap_torus_valid() {
    let ctx = cpu_context();
    let (vertices, faces) = canonical_torus();
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU torus uv_unwrap");
    assert_uv_result_valid(&result, false, "torus");
    assert_eq!(
        result.faces().len(),
        mesh.num_faces(),
        "torus cleaned faces"
    );
    assert!(!result.faces().is_empty(), "torus output non-empty");
    let charts = mesh.charts().expect("torus charts cached");
    assert_eq!(result.chart_count(), charts.chart_count());
    assert_chart_invariants(charts, mesh.num_faces(), "torus charts");
    assert_cpu_uv_stats(&result, "torus");
    eprintln!(
        "torus: input_faces={} cleaned_faces={} charts={} atlas={}x{}",
        faces.len() / 3,
        mesh.num_faces(),
        result.chart_count(),
        result.atlas_width(),
        result.atlas_height()
    );
}

#[test]
fn cpu_uv_unwrap_committed_fixtures_valid() {
    let ctx = cpu_context();
    let fixtures = [
        "cube.obj",
        "tetra.obj",
        "square_with_hole.obj",
        "duplicate_faces.obj",
        "flipped_orientation.obj",
        "non_manifold.obj",
        "torus.obj",
    ];
    for fixture in fixtures {
        let data = load_fixture_data(fixture);
        let input_faces = data.num_faces();
        let mut mesh = mesh_from_data(&ctx, data);
        let result = mesh
            .uv_unwrap(UvUnwrapOptions::default())
            .unwrap_or_else(|err| panic!("{fixture}: uv_unwrap failed: {err}"));
        assert_uv_result_valid(&result, false, fixture);
        let cleaned_faces = mesh.num_faces();
        assert_eq!(
            result.faces().len(),
            cleaned_faces,
            "{fixture}: result face count must equal cleaned face count"
        );
        let charts = mesh
            .charts()
            .unwrap_or_else(|err| panic!("{fixture}: charts missing: {err}"));
        assert_eq!(
            result.chart_count(),
            charts.chart_count(),
            "{fixture}: chart count"
        );
        assert_chart_invariants(charts, cleaned_faces, fixture);
        assert_cpu_uv_stats(&result, fixture);
        eprintln!(
            "{fixture}: input_faces={input_faces} cleaned_faces={cleaned_faces} charts={} atlas={}x{}",
            result.chart_count(),
            result.atlas_width(),
            result.atlas_height()
        );
    }
}

#[test]
fn degenerate_and_repeated_faces_are_cleaned_before_charts() {
    let ctx = cpu_context();
    let data = degenerate_mesh_data();
    assert_eq!(data.num_faces(), 3);
    assert_eq!(data.num_vertices(), 5);
    let mut mesh = mesh_from_data(&ctx, data);
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default().with_return_vmaps(true))
        .expect("degenerate uv_unwrap");
    assert_uv_result_valid(&result, true, "degenerate");
    assert_eq!(mesh.num_faces(), 1, "two degenerate/repeated faces dropped");
    assert_eq!(mesh.num_vertices(), 3, "unreferenced vertices removed");
    assert_eq!(result.faces().len(), 1, "result faces follow cleaned mesh");
    assert_vmapping_matches_cleaned(&result, &mesh, "degenerate");
    let charts = mesh.charts().expect("cleaned charts cached");
    assert_chart_invariants(charts, 1, "degenerate charts");
    assert_eq!(result.chart_count(), charts.chart_count());
    assert_eq!(charts.chart_ids().len(), mesh.num_faces());
    assert_cpu_uv_stats(&result, "degenerate");
}

#[test]
fn return_vmaps_toggle_behavior() {
    let ctx = cpu_context();
    let (vertices, faces) = cube();
    let mut without_mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let without = without_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("cube without vmaps");
    assert_uv_result_valid(&without, false, "cube no vmaps");
    assert!(without.vmapping().is_none());

    let mut with_mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let with = with_mesh
        .uv_unwrap(UvUnwrapOptions::default().with_return_vmaps(true))
        .expect("cube with vmaps");
    assert_uv_result_valid(&with, true, "cube with vmaps");
    assert_vmapping_matches_cleaned(&with, &with_mesh, "cube vmaps");
    assert_eq!(
        without.vertices(),
        with.vertices(),
        "positions independent of vmap flag"
    );
    assert_eq!(
        without.faces(),
        with.faces(),
        "faces independent of vmap flag"
    );
    assert_eq!(without.uvs(), with.uvs(), "uvs independent of vmap flag");
    assert_cpu_uv_stats(&without, "cube no vmaps");
    assert_cpu_uv_stats(&with, "cube with vmaps");
}

#[test]
fn custom_chart_options_match_cpu_compute_charts() {
    let ctx = cpu_context();
    let (vertices, faces) = canonical_torus();
    let base = ComputeChartsOptions::default();
    let cases = [
        ("default", base),
        ("refine0", base.with_refine_iterations(0)),
        ("global0", base.with_global_iterations(0)),
        ("threshold0", base.with_threshold_cone_half_angle_rad(0.0)),
        (
            "threshold_pi",
            base.with_threshold_cone_half_angle_rad(std::f32::consts::PI),
        ),
    ];
    let mut counts = Vec::new();
    for (label, compute_options) in cases {
        let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
        let result = mesh
            .uv_unwrap(UvUnwrapOptions::default().with_compute_charts(compute_options))
            .unwrap_or_else(|err| panic!("{label}: uv_unwrap failed: {err}"));
        assert_uv_result_valid(&result, false, label);
        assert_refine0_chart_options(&result, &mesh, compute_options, label);
        if label == "global0" {
            assert_eq!(
                result.chart_count() as usize,
                mesh.num_faces(),
                "global_iterations=0 leaves every face as its own chart"
            );
        }
        counts.push((label, result.chart_count()));
    }
    eprintln!("torus chart option counts: {counts:?}");
}

#[test]
fn xatlas_fixture_models_end_to_end_robustness_gate() {
    let ctx = cpu_context();
    let models = [
        "xatlas/cube.obj",
        "xatlas/degenerate_edge.obj",
        "xatlas/double_sided.obj",
        "xatlas/duplicate_edge.obj",
        "xatlas/zero_area_face.obj",
        "xatlas/zero_length_edge.obj",
    ];
    for model in models {
        let data = load_fixture_data(model);
        let input_faces = data.num_faces();
        let mut mesh = mesh_from_data(&ctx, data);
        let result = mesh
            .uv_unwrap(UvUnwrapOptions::default())
            .unwrap_or_else(|err| panic!("{model}: uv_unwrap failed: {err}"));
        assert_uv_result_valid(&result, false, model);
        let cleaned_faces = mesh.num_faces();
        assert_eq!(
            result.faces().len(),
            cleaned_faces,
            "{model}: result face count must equal cleaned face count"
        );
        let charts = mesh
            .charts()
            .unwrap_or_else(|err| panic!("{model}: charts missing: {err}"));
        assert_eq!(
            result.chart_count(),
            charts.chart_count(),
            "{model}: chart count"
        );
        assert_chart_invariants(charts, cleaned_faces, model);
        assert_cpu_uv_stats(&result, model);
        if cleaned_faces == 0 {
            assert!(result.faces().is_empty(), "{model}: empty result faces");
            assert_eq!(result.chart_count(), 0, "{model}: empty chart count");
            assert_eq!(result.atlas_width(), 0, "{model}: empty atlas width");
            assert_eq!(result.atlas_height(), 0, "{model}: empty atlas height");
        }
        eprintln!(
            "{model}: input_faces={input_faces} cleaned_faces={cleaned_faces} charts={} atlas={}x{}",
            result.chart_count(),
            result.atlas_width(),
            result.atlas_height()
        );
    }
}

#[test]
fn robust_uv_unwrap_extension_remains_deterministic() {
    let (flat_vertices, faces) = cube();
    let vertices: Vec<[f32; 3]> = flat_vertices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|chunk| [chunk[0] - 0.5, chunk[1] - 0.5, chunk[2] - 0.5])
        .collect();
    let first: UvAtlas = uv_unwrap_robust(&vertices, &faces, 512).expect("robust UV unwrap");
    let second: UvAtlas =
        uv_unwrap_robust(&vertices, &faces, 512).expect("robust UV unwrap repeat");
    assert_eq!(first, second, "robust UV atlas deterministic");
    assert_eq!(first.indices.len(), faces.len());
    assert_eq!(first.face_ids.len(), faces.len() / 3);
    assert_eq!(first.uvs.len(), first.vertices.len());
    assert_eq!(first.vmapping.len(), first.vertices.len());
    assert!(first.chart_count >= 1, "chart count {}", first.chart_count);
    assert!(
        first.cluster_count >= 1,
        "cluster count {}",
        first.cluster_count
    );
    assert!(!first.clusters_fell_back, "clusters fell back");
    for uv in &first.uvs {
        for value in *uv {
            assert!(value.is_finite());
            assert!((-1e-6..=1.0 + 1e-6).contains(&value));
        }
    }
    for &index in &first.indices {
        assert!((index as usize) < first.vertices.len());
    }
    for &source in &first.vmapping {
        assert!((source as usize) < vertices.len());
    }
    let mut seen = vec![false; first.face_ids.len()];
    for &face_id in &first.face_ids {
        assert!((face_id as usize) < seen.len());
        seen[face_id as usize] = true;
    }
    assert!(
        seen.iter().all(|&present| present),
        "face ids cover all faces"
    );
}

#[test]
fn cpu_uv_unwrap_empty_mesh_returns_valid_empty_result() {
    let ctx = cpu_context();
    let mut mesh = mesh_from_data(&ctx, MeshData::default());
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU empty uv_unwrap");
    assert_uv_result_valid(&result, false, "empty");
    assert!(result.is_empty());
    assert_eq!(result.chart_count(), 0);
    assert_eq!(result.atlas_width(), 0);
    assert_eq!(result.atlas_height(), 0);
    assert!(result.vmapping().is_none());
    assert_cpu_uv_stats(&result, "empty");
    let charts = mesh.charts().expect("empty charts cached");
    assert_eq!(charts.chart_count(), 0);
    assert!(charts.is_empty());
    assert_chart_invariants(charts, 0, "empty charts");

    let mut with_vmaps = mesh_from_data(&ctx, MeshData::default());
    let result = with_vmaps
        .uv_unwrap(UvUnwrapOptions::default().with_return_vmaps(true))
        .expect("CPU empty uv_unwrap with vmaps");
    assert_uv_result_valid(&result, true, "empty vmaps");
    assert_eq!(result.vmapping(), Some([].as_slice()));
    assert_cpu_uv_stats(&result, "empty vmaps");
}

#[test]
fn cpu_uv_unwrap_single_triangle_valid() {
    let ctx = cpu_context();
    let vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0, 1, 2];
    let mut mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU single triangle uv_unwrap");
    assert_uv_result_valid(&result, false, "triangle");
    assert_eq!(result.faces().len(), 1, "single triangle face");
    assert_eq!(result.chart_count(), 1, "single triangle chart count");
    let charts = mesh.charts().expect("triangle charts cached");
    assert_eq!(charts.chart_count(), 1);
    assert_chart_invariants(charts, 1, "triangle charts");
    assert_cpu_uv_stats(&result, "triangle");
}

#[test]
fn cpu_uv_unwrap_all_degenerate_after_cleanup_returns_empty() {
    let ctx = cpu_context();
    let data = match MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![[0, 1, 2], [0, 0, 1]],
    ) {
        Ok(data) => data,
        Err(err) => panic!("all-degenerate fixture failed: {err}"),
    };
    let mut mesh = mesh_from_data(&ctx, data);
    let result = mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("all-degenerate uv_unwrap");
    assert_uv_result_valid(&result, false, "all-degenerate");
    assert_eq!(mesh.num_faces(), 0, "all faces dropped by cleanup");
    assert_eq!(mesh.num_vertices(), 0, "all vertices compacted away");
    assert!(result.is_empty());
    assert_eq!(result.chart_count(), 0);
    assert_eq!(result.atlas_width(), 0);
    assert_eq!(result.atlas_height(), 0);
    assert_eq!(result.faces().len(), 0);
    assert_cpu_uv_stats(&result, "all-degenerate");
    let charts = mesh.charts().expect("all-degenerate charts cached");
    assert_eq!(charts.chart_count(), 0);
    assert!(charts.is_empty());
}

#[test]
fn cleanup_threshold_boundary_strict_area_drop_and_equality_kept() {
    // Extension E7 (F6): existing WgMesh `remove_degenerate_faces` computes
    // `area = 0.5 * length(cross(v1 - v0, v2 - v1))` and
    // `thresh = (rel_thresh * max_edge_len_sq).min(abs_thresh)` using
    // squared edge lengths (`rel = 1e-12`, `abs = 1e-24` defaults). the reference
    // the reference behavior instead uses edge norms with
    // `fminf(rel_thresh * max_edge_len * max_edge_len, abs_thresh)` and
    // `norm(cross) / 2.0`. The arithmetic orders can differ near the
    // boundary, so this pins the existing WgMesh boundary rule (strict
    // `area < thresh` drops, equality is kept) and claims no exact the reference
    // cleanup parity.
    //
    // At the default thresholds the absolute cap `1e-24` is smaller than the
    // smallest nonzero area representable by `0.5 * sqrt(x*x + y*y + z*z)` in
    // f32 (cross component squares underflow to zero/subnormal first), so the
    // reachable boundary points are: unit-scale collinear area `0 < 1e-24`
    // (dropped), and distinct-index zero-length edges with `thresh = 0` and
    // `area = 0` (`area < thresh` is false, so the face is kept).
    let rel_thresh = 1e-12f32;
    let abs_thresh = 1e-24f32;
    let boundary_mesh = |positions: Vec<[f32; 3]>| match MeshData::new(positions, vec![[0, 1, 2]]) {
        Ok(data) => data,
        Err(err) => panic!("boundary fixture failed: {err}"),
    };
    let measure = |data: &MeshData| -> (f32, f32) {
        let positions = data.positions();
        let (v0, v1, v2) = (positions[0], positions[1], positions[2]);
        let e0 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let e1 = [v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]];
        let cross = [
            e0[1] * e1[2] - e0[2] * e1[1],
            e0[2] * e1[0] - e0[0] * e1[2],
            e0[0] * e1[1] - e0[1] * e1[0],
        ];
        let area = 0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        let dist_sq = |a: [f32; 3], b: [f32; 3]| -> f32 {
            let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
            dx * dx + dy * dy + dz * dz
        };
        let max_edge_len_sq = dist_sq(v0, v1).max(dist_sq(v1, v2)).max(dist_sq(v2, v0));
        let thresh = (rel_thresh * max_edge_len_sq).min(abs_thresh);
        (area, thresh)
    };

    let below = boundary_mesh(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]);
    let equality = boundary_mesh(vec![[0.0, 0.0, 0.0]; 3]);
    let (below_area, below_thresh) = measure(&below);
    let (equality_area, equality_thresh) = measure(&equality);
    assert_eq!(below_thresh, abs_thresh, "unit-scale threshold caps at abs");
    assert!(
        below_area < below_thresh,
        "below fixture area {below_area} must be strictly under threshold {below_thresh}"
    );
    assert_eq!(
        equality_thresh, 0.0,
        "zero-length edges give a zero threshold"
    );
    assert_eq!(
        equality_area, equality_thresh,
        "equality fixture must sit exactly on the existing threshold"
    );

    let ctx = cpu_context();
    let mut equality_mesh = mesh_from_data(&ctx, equality);
    let equality_result = equality_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("equality boundary uv_unwrap");
    assert_eq!(
        equality_mesh.num_faces(),
        1,
        "area == threshold is kept by strict area < thresh"
    );
    assert_eq!(equality_mesh.num_vertices(), 3);
    assert_eq!(equality_result.faces().len(), 1);
    assert_eq!(equality_result.vertices().len(), 3);
    assert!(equality_result.vmapping().is_none());
    for vertex in equality_result.vertices() {
        assert!(vertex.iter().all(|value| value.is_finite()));
    }
    for uv in equality_result.uvs() {
        assert!(uv.iter().all(|value| value.is_finite()));
    }
    let equality_charts = equality_mesh
        .charts()
        .expect("equality boundary charts cached");
    assert_eq!(
        equality_result.chart_count(),
        equality_charts.chart_count(),
        "equality boundary chart count consistency"
    );
    assert_chart_invariants(equality_charts, 1, "equality boundary charts");
    assert_cpu_uv_stats(&equality_result, "equality boundary");

    let mut below_mesh = mesh_from_data(&ctx, below);
    let below_result = below_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("below boundary uv_unwrap");
    assert_uv_result_valid(&below_result, false, "below boundary");
    assert_eq!(
        below_mesh.num_faces(),
        0,
        "area < threshold is dropped by cleanup"
    );
    assert_eq!(
        below_mesh.num_vertices(),
        0,
        "dropped face vertices removed"
    );
    assert!(below_result.is_empty());
    assert_eq!(below_result.chart_count(), 0);
    assert_cpu_uv_stats(&below_result, "below boundary");
    eprintln!(
        "cleanup boundary: below(area={below_area:e}, thresh={below_thresh:e}) equality(area={equality_area:e}, thresh={equality_thresh:e}) equality_result(charts={} atlas={}x{})",
        equality_result.chart_count(),
        equality_result.atlas_width(),
        equality_result.atlas_height()
    );
}

#[ignore = "bunny parity is opt-in; run with --ignored --release"]
#[test]
fn bunny_parity_cpu_default_options() {
    let Some(bunny) = load_bunny() else {
        return;
    };
    assert_eq!(bunny.num_vertices(), BUNNY_VERTICES, "bunny vertex count");
    assert_eq!(bunny.num_faces(), BUNNY_FACES, "bunny face count");
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    assert_eq!(options.compute_charts().global_iterations(), 3);
    assert_eq!(options.compute_charts().refine_iterations(), 100);
    assert!(options.return_vmaps());
    assert_eq!(options.chart(), wgmesh::ChartOptions::default());
    assert_eq!(options.pack(), wgmesh::PackOptions::default());
    let ctx = cpu_context();
    let mut mesh = mesh_from_data(&ctx, bunny);
    let started = Instant::now();
    let result = mesh.uv_unwrap(options).expect("bunny CPU uv_unwrap");
    let elapsed = started.elapsed();
    eprintln!(
        "bunny uv_unwrap: elapsed={elapsed:?} stats_elapsed={:?} input=({BUNNY_VERTICES} vertices / {BUNNY_FACES} faces) cleaned=({} vertices / {} faces) out=({} vertices / {} faces) charts={} atlas={}x{}",
        result.stats().elapsed(),
        mesh.num_vertices(),
        mesh.num_faces(),
        result.vertices().len(),
        result.faces().len(),
        result.chart_count(),
        result.atlas_width(),
        result.atlas_height()
    );
    assert_uv_result_valid(&result, true, "bunny");
    assert_vmapping_matches_cleaned(&result, &mesh, "bunny");
    assert_eq!(
        result.faces().len(),
        mesh.num_faces(),
        "bunny result face count must equal cleaned face count"
    );
    assert!(mesh.num_faces() <= BUNNY_FACES);
    let charts = mesh.charts().expect("bunny charts cached");
    assert_eq!(
        result.chart_count(),
        charts.chart_count(),
        "bunny chart count consistency"
    );
    assert_chart_invariants(charts, mesh.num_faces(), "bunny charts");
    assert_cpu_uv_stats(&result, "bunny");
    let budget = Duration::from_secs(BUNNY_BUDGET_SECS);
    assert!(
        elapsed <= budget,
        "bunny uv_unwrap wall time {elapsed:?} exceeded {BUNNY_BUDGET_SECS}s budget target"
    );
}

#[test]
fn gpu_compute_charts_fixture_set_matches_cpu_under_margin_rule() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu_ctx = cpu_context();
    let options = ComputeChartsOptions::default();
    for (label, vertices, faces) in canonical_fixtures() {
        let baseline = cpu_chart_partition(&cpu_ctx, &vertices, &faces, options);
        let stable = margin_stable(&cpu_ctx, &vertices, &faces, &baseline, label);
        let mut gpu_mesh = mesh_from_flat(&ctx, &vertices, &faces);
        let stats = gpu_mesh
            .compute_charts(options)
            .unwrap_or_else(|err| panic!("{label}: GPU compute_charts failed: {err}"));
        assert_gpu_stats(&ctx, &stats, label, true);
        let gpu_charts = gpu_mesh
            .charts()
            .unwrap_or_else(|err| panic!("{label}: GPU charts cache missing: {err}"));
        assert_chart_invariants(gpu_charts, faces.len() / 3, label);
        if stable {
            assert_eq!(
                gpu_charts, &baseline,
                "{label}: margin-stable CPU/GPU ChartData must match exactly"
            );
            eprintln!(
                "{label}: margin-stable exact chart parity, chart_count={}",
                gpu_charts.chart_count()
            );
        } else {
            let mut repeat = mesh_from_flat(&ctx, &vertices, &faces);
            repeat
                .compute_charts(options)
                .unwrap_or_else(|err| panic!("{label}: GPU compute_charts repeat failed: {err}"));
            let repeated = repeat.charts().expect("GPU repeat charts cached");
            assert_eq!(
                repeated, gpu_charts,
                "{label}: GPU charts deterministic repeat"
            );
            eprintln!(
                "{label}: margin-tight, reported chart_count cpu={} gpu={}",
                baseline.chart_count(),
                gpu_charts.chart_count()
            );
        }
    }
}

#[test]
fn gpu_uv_unwrap_cube_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu_ctx = cpu_context();
    let (vertices, faces) = cube();
    let baseline =
        cpu_chart_partition(&cpu_ctx, &vertices, &faces, ComputeChartsOptions::default());
    let stable = margin_stable(&cpu_ctx, &vertices, &faces, &baseline, "cube");

    let mut cpu_mesh = mesh_from_flat(&cpu_ctx, &vertices, &faces);
    let cpu_result = cpu_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU cube uv_unwrap");
    let mut gpu_mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let gpu_result = gpu_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("GPU cube uv_unwrap");
    assert_uv_result_valid(&cpu_result, false, "CPU cube");
    assert_uv_result_valid(&gpu_result, false, "GPU cube");
    assert_gpu_stats(&ctx, gpu_result.stats(), "GPU cube uv_unwrap", true);
    assert_eq!(
        cpu_mesh.num_faces(),
        gpu_mesh.num_faces(),
        "cube cleaned faces"
    );
    assert_eq!(cpu_result.faces().len(), 12);
    assert_eq!(gpu_result.faces().len(), 12);
    if stable {
        assert_eq!(
            cpu_mesh.charts().expect("CPU cube charts"),
            gpu_mesh.charts().expect("GPU cube charts"),
            "cube CPU/GPU chart partition"
        );
    }
    compare_uv_outputs(&cpu_result, &gpu_result, "cube", stable);
}

#[test]
fn gpu_uv_unwrap_torus_matches_cpu_under_margin_rule() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu_ctx = cpu_context();
    let (vertices, faces) = canonical_torus();
    let baseline =
        cpu_chart_partition(&cpu_ctx, &vertices, &faces, ComputeChartsOptions::default());
    let stable = margin_stable(&cpu_ctx, &vertices, &faces, &baseline, "torus");

    let mut cpu_mesh = mesh_from_flat(&cpu_ctx, &vertices, &faces);
    let cpu_result = cpu_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("CPU torus uv_unwrap");
    let mut gpu_mesh = mesh_from_flat(&ctx, &vertices, &faces);
    let gpu_result = gpu_mesh
        .uv_unwrap(UvUnwrapOptions::default())
        .expect("GPU torus uv_unwrap");
    assert_uv_result_valid(&cpu_result, false, "CPU torus");
    assert_uv_result_valid(&gpu_result, false, "GPU torus");
    assert_gpu_stats(&ctx, gpu_result.stats(), "GPU torus uv_unwrap", true);
    assert_eq!(
        cpu_mesh.num_faces(),
        gpu_mesh.num_faces(),
        "torus cleaned faces"
    );
    assert_eq!(cpu_result.faces().len(), cpu_mesh.num_faces());
    assert_eq!(gpu_result.faces().len(), gpu_mesh.num_faces());
    if stable {
        assert_eq!(
            cpu_mesh.charts().expect("CPU torus charts"),
            gpu_mesh.charts().expect("GPU torus charts"),
            "torus CPU/GPU chart partition"
        );
    }
    compare_uv_outputs(&cpu_result, &gpu_result, "torus", stable);
}

#[test]
fn gpu_uv_unwrap_degenerate_input_matches_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu_ctx = cpu_context();
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    let mut cpu_mesh = mesh_from_data(&cpu_ctx, degenerate_mesh_data());
    let cpu_result = cpu_mesh
        .uv_unwrap(options)
        .expect("CPU degenerate uv_unwrap");
    let mut gpu_mesh = mesh_from_data(&ctx, degenerate_mesh_data());
    let gpu_result = gpu_mesh
        .uv_unwrap(options)
        .expect("GPU degenerate uv_unwrap");
    assert_uv_result_valid(&cpu_result, true, "CPU degenerate");
    assert_uv_result_valid(&gpu_result, true, "GPU degenerate");
    assert_gpu_stats(&ctx, gpu_result.stats(), "GPU degenerate uv_unwrap", true);
    assert_eq!(cpu_mesh.num_faces(), 1, "CPU cleaned faces");
    assert_eq!(gpu_mesh.num_faces(), 1, "GPU cleaned faces");
    assert_eq!(cpu_mesh.num_vertices(), 3, "CPU compacted vertices");
    assert_eq!(gpu_mesh.num_vertices(), 3, "GPU compacted vertices");
    let cpu_cleaned = cpu_mesh.to_cpu().expect("CPU cleaned to_cpu");
    let gpu_cleaned = gpu_mesh.to_cpu().expect("GPU cleaned to_cpu");
    assert_eq!(
        cpu_cleaned.positions(),
        gpu_cleaned.positions(),
        "cleaned positions"
    );
    assert_eq!(cpu_cleaned.faces(), gpu_cleaned.faces(), "cleaned faces");
    assert_vmapping_matches_cleaned(&cpu_result, &cpu_mesh, "CPU degenerate");
    assert_vmapping_matches_cleaned(&gpu_result, &gpu_mesh, "GPU degenerate");
    let stable = margin_stable(
        &cpu_ctx,
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        &[0, 1, 2],
        &cpu_chart_partition(
            &cpu_ctx,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[0, 1, 2],
            ComputeChartsOptions::default(),
        ),
        "degenerate cleaned triangle",
    );
    if stable {
        assert_eq!(
            cpu_mesh.charts().expect("CPU degenerate charts"),
            gpu_mesh.charts().expect("GPU degenerate charts"),
            "degenerate cleaned chart partition"
        );
    }
    compare_uv_outputs(&cpu_result, &gpu_result, "degenerate", stable);
}
