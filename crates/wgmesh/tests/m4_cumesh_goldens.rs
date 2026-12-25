//! Offline reference golden parity tests for cleanup, charts and UV.
//!
//! The committed golden fixture was generated from the reference
//! implementation; these tests read JSON only and never invoke external
//! runtimes. Cleanup, chart and UV topology/mapping arrays (vertices, faces,
//! vmaps and chart partitions) are compared bit-for-bit. The reference host
//! build compiles xatlas with the host C++ compiler, so reference-golden UV
//! coordinates flow through the host libm (`atan2f`, `cosf`, `sinf`, `acosf`,
//! `sqrtf`); GCC and Clang on Linux can differ from the MSVC-generated golden
//! by a few ULP (observed maximum 2 ULP on the hosted Linux matrix).
//! `.cargo/config.toml` disables floating-point contraction for the xatlas C++
//! build so ARM FMA does not change chart or atlas layout. Reference-golden UV
//! coordinates therefore stay bit-exact on Windows MSVC (the golden toolchain
//! recorded in the fixture provenance) and allow at most four float32 ULP per
//! coordinate on other targets as a cross-libm margin; any larger difference
//! fails. GPU-vs-CPU UV output remains bit-exact. Documented
//! reference exceptions (the uninitialized `fill_holes` centroid z, the
//! repeated-index face kept by `fill_holes`, runtime launch error entries,
//! and the zero-area face normal robust extension) are encoded explicitly;
//! they are never silent skips.

#![forbid(unsafe_code)]

mod parity_common;

use std::sync::OnceLock;

use parity_common::{
    CLEANUP_OPS, FIXTURE_NAMES, assert_cpu_stats, assert_gpu_stats, assert_valid_mesh, cpu_context,
    fixture_path, gpu_context, load_fixture, load_fixture_mesh,
};
use serde_json::Value;
use wgmesh::{
    Backend, ChartData, ChartOptions, ComputeChartsOptions, FillHolesOptions, GpuContext, Mesh,
    OpStats, PackOptions, RemoveDegenerateOptions,
};
#[cfg(feature = "xatlas")]
use wgmesh::{UvUnwrapData, UvUnwrapOptions, UvUnwrapResult};

/// Maximum ULP distance allowed between an xatlas-produced UV coordinate and
/// its reference golden.
///
/// The golden was generated with MSVC on Windows (fixture provenance), so the
/// MSVC build keeps exact bit comparison. Other host toolchains link a
/// different libm for xatlas' `atan2f`/`cosf`/`sinf`/`acosf`/`sqrtf` calls,
/// which can move a packed UV coordinate by a few ULP (observed max 2 ULP on
/// Linux); four ULP leaves a narrow cross-libm margin without hiding drift.
#[cfg(feature = "xatlas")]
const UV_GOLDEN_MAX_ULP: u64 = if cfg!(all(target_os = "windows", target_env = "msvc")) {
    0
} else {
    4
};

const M4_GOLDENS_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/m4/cumesh_goldens.json"
);
const CUMESH_COMMIT: &str = "12289e1062f0603f2f0d0771b02e1395d247f26f";
const CUBVH_GITLINK: &str = "ce92267a24ef6ad7d2c8ccbc2ae2c021a6597e70";
const XATLAS_CLAIMED_COMMIT: &str = "f700c7790aaa030e794b52ba7791a05c085faf0c";
const LEGACY_ARTIFACT: &str = "crates/wgmesh/tests/fixtures/cumesh/cumesh_goldens.json";

static GOLDENS: OnceLock<Value> = OnceLock::new();

fn goldens() -> &'static Value {
    GOLDENS.get_or_init(|| {
        let text = std::fs::read_to_string(M4_GOLDENS_PATH).expect("read m4 cumesh goldens");
        serde_json::from_str(&text).expect("parse m4 cumesh goldens")
    })
}

fn fixture_golden(fixture: &str) -> &'static Value {
    &goldens()["fixtures"][fixture]
}

fn fixture_cleanup(fixture: &str, op: &str) -> &'static Value {
    &fixture_golden(fixture)["cleanup"][op]
}

fn fixture_chart(fixture: &str) -> &'static Value {
    &fixture_golden(fixture)["charts"]["default"]
}

fn fixture_uv(fixture: &str) -> &'static Value {
    &fixture_golden(fixture)["uv"]
}

fn parse_vertices(value: &Value) -> Vec<[f32; 3]> {
    value
        .as_array()
        .expect("position array")
        .iter()
        .map(|row| {
            let row = row.as_array().expect("position triple");
            assert_eq!(row.len(), 3, "position row must have 3 coordinates");
            [
                row[0].as_f64().expect("x") as f32,
                row[1].as_f64().expect("y") as f32,
                row[2].as_f64().expect("z") as f32,
            ]
        })
        .collect()
}

fn parse_faces(value: &Value) -> Vec<[u32; 3]> {
    value
        .as_array()
        .expect("face array")
        .iter()
        .map(|row| {
            let row = row.as_array().expect("face triple");
            assert_eq!(row.len(), 3, "face row must have 3 indices");
            [
                row[0].as_u64().expect("i") as u32,
                row[1].as_u64().expect("j") as u32,
                row[2].as_u64().expect("k") as u32,
            ]
        })
        .collect()
}

fn parse_u32s(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("u32 array")
        .iter()
        .map(|item| item.as_u64().expect("u32 value") as u32)
        .collect()
}

fn parse_chart_faces(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("chart faces rows")
        .iter()
        .flat_map(|row| {
            row.as_array()
                .expect("chart face row")
                .iter()
                .map(|item| item.as_u64().expect("chart face rank") as u32)
        })
        .collect()
}

#[cfg(feature = "xatlas")]
fn parse_uvs(value: &Value) -> Vec<[f32; 2]> {
    value
        .as_array()
        .expect("uv array")
        .iter()
        .map(|row| {
            let row = row.as_array().expect("uv pair");
            assert_eq!(row.len(), 2, "uv row must have 2 coordinates");
            [
                row[0].as_f64().expect("u") as f32,
                row[1].as_f64().expect("v") as f32,
            ]
        })
        .collect()
}

fn json_f32(value: &Value) -> f32 {
    value.as_f64().expect("f32 JSON value") as f32
}

fn assert_f32_bits(actual: Value, expected: f32, label: &str) {
    let actual = json_f32(&actual);
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{label}: {actual} bits 0x{:08x} != {expected} bits 0x{:08x}",
        actual.to_bits(),
        expected.to_bits()
    );
}

fn options_from(value: &Value) -> ComputeChartsOptions {
    ComputeChartsOptions::default()
        .with_threshold_cone_half_angle_rad(json_f32(&value["threshold_cone_half_angle_rad"]))
        .with_refine_iterations(value["refine_iterations"].as_u64().expect("refine") as u32)
        .with_global_iterations(value["global_iterations"].as_u64().expect("global") as u32)
        .with_smooth_strength(json_f32(&value["smooth_strength"]))
        .with_area_penalty_weight(json_f32(&value["area_penalty_weight"]))
        .with_perimeter_area_ratio_weight(json_f32(&value["perimeter_area_ratio_weight"]))
}

fn run_cleanup(mesh: &mut Mesh, op: &str, params: &Value) -> wgmesh::Result<OpStats> {
    match op {
        "remove_duplicate_faces" => mesh.remove_duplicate_faces(),
        "remove_degenerate_faces" => {
            let defaults = RemoveDegenerateOptions::default();
            let abs = params
                .get("abs_thresh")
                .map(json_f32)
                .unwrap_or_else(|| defaults.abs_thresh());
            let rel = params
                .get("rel_thresh")
                .map(json_f32)
                .unwrap_or_else(|| defaults.rel_thresh());
            mesh.remove_degenerate_faces(defaults.with_abs_thresh(abs).with_rel_thresh(rel))
        }
        "fill_holes" => {
            let perimeter = json_f32(&params["max_hole_perimeter"]);
            mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(perimeter))
        }
        "remove_non_manifold_faces" => mesh.remove_non_manifold_faces(),
        "unify_face_orientations" => mesh.unify_face_orientations(),
        other => panic!("unsupported golden cleanup operation {other}"),
    }
}

fn assert_stats_for_backend(ctx: &GpuContext, stats: &OpStats, label: &str, expect_work: bool) {
    match ctx.backend() {
        Backend::Cpu => assert_cpu_stats(stats, label),
        Backend::Gpu(_) => assert_gpu_stats(ctx, stats, label, expect_work),
        Backend::Auto => panic!("{label}: unresolved Auto backend"),
    }
}

fn position_diffs(actual: &[[f32; 3]], expected: &[[f32; 3]], label: &str) -> Vec<String> {
    let mut diffs = Vec::new();
    if actual.len() != expected.len() {
        diffs.push(format!(
            "{label}: vertex count {} != golden {}",
            actual.len(),
            expected.len()
        ));
    }
    let common = actual.len().min(expected.len());
    let mut differing = 0usize;
    let mut first = None;
    for index in 0..common {
        if actual[index]
            .iter()
            .zip(expected[index].iter())
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            differing += 1;
            if first.is_none() {
                first = Some((index, actual[index], expected[index]));
            }
        }
    }
    if let Some((index, wg, cu)) = first {
        diffs.push(format!(
            "{label}: {differing}/{common} vertices differ in float bits; first v[{index}] wg={wg:?} cu={cu:?}"
        ));
    }
    diffs
}

/// Maps a finite `f32` to a monotonic integer so ULP distances work across
/// the sign boundary (`-0.0` and `+0.0` differ by one ULP rather than matching).
#[cfg(feature = "xatlas")]
fn ordered_float_bits(value: f32) -> i64 {
    let bits = value.to_bits() as i32;
    let ordered = if bits < 0 { bits ^ i32::MAX } else { bits };
    i64::from(ordered)
}

/// Returns the ULP distance between two `f32` values, or `u64::MAX` when
/// either value is NaN.
#[cfg(feature = "xatlas")]
fn ulp_distance(a: f32, b: f32) -> u64 {
    if a.is_nan() || b.is_nan() {
        u64::MAX
    } else {
        ordered_float_bits(a).abs_diff(ordered_float_bits(b))
    }
}

#[cfg(feature = "xatlas")]
fn uv_coord_diffs_with_limit(
    actual: &[[f32; 2]],
    expected: &[[f32; 2]],
    max_ulp: u64,
    label: &str,
) -> Vec<String> {
    let mut diffs = Vec::new();
    if actual.len() != expected.len() {
        diffs.push(format!(
            "{label}: uv count {} != golden {}",
            actual.len(),
            expected.len()
        ));
    }
    let common = actual.len().min(expected.len());
    let mut differing = 0usize;
    let mut first = None;
    let mut max_abs_diff = 0.0_f32;
    let mut max_ulp_diff = 0_u64;
    for index in 0..common {
        let mut row_differs = false;
        for coordinate in 0..2 {
            let a = actual[index][coordinate];
            let b = expected[index][coordinate];
            max_abs_diff = max_abs_diff.max((a - b).abs());
            let ulp = ulp_distance(a, b);
            max_ulp_diff = max_ulp_diff.max(ulp);
            if ulp > max_ulp {
                row_differs = true;
            }
        }
        if row_differs {
            differing += 1;
            if first.is_none() {
                first = Some((index, actual[index], expected[index]));
            }
        }
    }
    if let Some((index, wg, cu)) = first {
        let bound = if max_ulp == 0 {
            "bit-exact".to_string()
        } else {
            format!("within {max_ulp} ULP")
        };
        diffs.push(format!(
            "{label}: {differing}/{common} uv rows outside golden bound ({bound}; max {max_ulp_diff} ULP, max abs diff {max_abs_diff}); first uv[{index}] wg={wg:?} cu={cu:?}"
        ));
    }
    diffs
}

#[cfg(feature = "xatlas")]
fn uv_coord_diffs(actual: &[[f32; 2]], expected: &[[f32; 2]], label: &str) -> Vec<String> {
    uv_coord_diffs_with_limit(actual, expected, UV_GOLDEN_MAX_ULP, label)
}

#[cfg(feature = "xatlas")]
fn float_rows_bitwise_eq<const N: usize>(left: &[[f32; N]], right: &[[f32; N]]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            left.iter()
                .zip(right)
                .all(|(left, right)| left.to_bits() == right.to_bits())
        })
}

#[cfg(feature = "xatlas")]
fn gpu_cpu_parity_diffs(gpu: &UvUnwrapResult, cpu: &UvUnwrapResult, label: &str) -> Vec<String> {
    if float_rows_bitwise_eq(gpu.vertices(), cpu.vertices())
        && gpu.faces() == cpu.faces()
        && float_rows_bitwise_eq(gpu.uvs(), cpu.uvs())
        && gpu.vmapping() == cpu.vmapping()
    {
        Vec::new()
    } else {
        vec![format!(
            "{label}: GPU output differs from CPU (GPU v/f={}/{}, CPU v/f={}/{})",
            gpu.vertices().len(),
            gpu.faces().len(),
            cpu.vertices().len(),
            cpu.faces().len()
        )]
    }
}

fn face_diffs(actual: &[[u32; 3]], expected: &[[u32; 3]], label: &str) -> Vec<String> {
    let mut diffs = Vec::new();
    if actual.len() != expected.len() {
        diffs.push(format!(
            "{label}: face count {} != golden {}",
            actual.len(),
            expected.len()
        ));
    }
    if actual != expected {
        let first = actual
            .iter()
            .zip(expected.iter())
            .enumerate()
            .find(|(_, (a, b))| a != b)
            .map(|(index, (a, b))| format!("first face[{index}] wg={a:?} cu={b:?}"))
            .unwrap_or_else(|| "length mismatch".to_string());
        diffs.push(format!(
            "{label}: face arrays differ ({first}); wg first {:?} cu first {:?}",
            &actual[..actual.len().min(4)],
            &expected[..expected.len().min(4)]
        ));
    }
    diffs
}

fn u32_slice_diffs(actual: &[u32], expected: &[u32], label: &str) -> Vec<String> {
    let mut diffs = Vec::new();
    if actual.len() != expected.len() {
        diffs.push(format!(
            "{label}: length {} != golden {}",
            actual.len(),
            expected.len()
        ));
    }
    let common = actual.len().min(expected.len());
    let differing = (0..common).filter(|&i| actual[i] != expected[i]).count();
    if differing > 0 {
        let first = (0..common).find(|&i| actual[i] != expected[i]).unwrap();
        diffs.push(format!(
            "{label}: {differing}/{common} values differ; first [{first}] wg={} cu={}",
            actual[first], expected[first]
        ));
    }
    diffs
}

fn chart_diffs(charts: &ChartData, entry: &Value, label: &str) -> Vec<String> {
    let mut diffs = Vec::new();
    let expected_count = entry["num_charts"].as_u64().expect("num_charts") as u32;
    if charts.chart_count() != expected_count {
        diffs.push(format!(
            "{label}: chart_count {} != golden {expected_count}",
            charts.chart_count()
        ));
    }
    diffs.extend(u32_slice_diffs(
        charts.chart_ids(),
        &parse_u32s(&entry["chart_ids"]),
        &format!("{label}: chart_ids"),
    ));
    diffs.extend(u32_slice_diffs(
        charts.vertex_map(),
        &parse_u32s(&entry["chart_vmap"]),
        &format!("{label}: chart_vmap/vertex_map"),
    ));
    diffs.extend(u32_slice_diffs(
        charts.chart_faces(),
        &parse_chart_faces(&entry["chart_faces"]),
        &format!("{label}: chart_faces"),
    ));
    diffs.extend(u32_slice_diffs(
        charts.chart_vertex_offset(),
        &parse_u32s(&entry["chart_vertex_offset"]),
        &format!("{label}: chart_vertex_offset"),
    ));
    diffs.extend(u32_slice_diffs(
        charts.chart_face_offset(),
        &parse_u32s(&entry["chart_face_offset"]),
        &format!("{label}: chart_face_offset"),
    ));
    diffs
}

fn assert_chart_structure(charts: &ChartData, expected_faces: usize, label: &str) {
    let chart_count = charts.chart_count() as usize;
    assert_eq!(
        charts.chart_ids().len(),
        expected_faces,
        "{label}: chart ids"
    );
    assert_eq!(charts.num_faces(), expected_faces, "{label}: num faces");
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
        charts.chart_vertex_offset().first(),
        Some(&0),
        "{label}: voff start"
    );
    assert_eq!(
        charts.chart_face_offset().first(),
        Some(&0),
        "{label}: foff start"
    );
    assert_eq!(
        charts.chart_vertex_offset().last(),
        Some(&(charts.vertex_map().len() as u32)),
        "{label}: voff end"
    );
    assert_eq!(
        charts.chart_face_offset().last(),
        Some(&(expected_faces as u32)),
        "{label}: foff end"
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
        let assigned = charts
            .chart_ids()
            .iter()
            .filter(|&&id| id as usize == chart)
            .count();
        assert_eq!(
            face_end - face_start,
            assigned,
            "{label}: chart {chart} face count"
        );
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

#[cfg(feature = "xatlas")]
fn assert_cpu_uv_stats(stats: &OpStats, label: &str) {
    assert_eq!(stats.backend(), Backend::Cpu, "{label}: backend");
    assert_eq!(stats.adapter_name(), None, "{label}: adapter");
    assert_eq!(stats.stages(), 3, "{label}: stages");
    assert_eq!(stats.dispatches(), 0, "{label}: dispatches");
}

#[cfg(feature = "xatlas")]
fn assert_uv_result_valid(result: &UvUnwrapResult, label: &str) {
    let vertices = result.vertices();
    let faces = result.faces();
    let uvs = result.uvs();
    assert_eq!(vertices.len(), uvs.len(), "{label}: vertices/uvs length");
    if let Some(mapping) = result.vmapping() {
        assert_eq!(mapping.len(), vertices.len(), "{label}: vmapping length");
    }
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
    if result.is_empty() {
        assert!(faces.is_empty(), "{label}: empty result has faces");
        assert!(uvs.is_empty(), "{label}: empty result has uvs");
    } else {
        assert!(result.atlas_width() > 0, "{label}: atlas width");
        assert!(result.atlas_height() > 0, "{label}: atlas height");
    }
}

#[cfg(feature = "xatlas")]
fn uv_result_diffs(result: &UvUnwrapResult, entry: &Value, label: &str) -> Vec<String> {
    let mut diffs = Vec::new();
    diffs.extend(position_diffs(
        result.vertices(),
        &parse_vertices(&entry["vertices"]),
        &format!("{label}: vertices"),
    ));
    diffs.extend(face_diffs(
        result.faces(),
        &parse_faces(&entry["faces"]),
        &format!("{label}: faces"),
    ));
    diffs.extend(uv_coord_diffs(
        result.uvs(),
        &parse_uvs(&entry["uvs"]),
        &format!("{label}: uvs"),
    ));
    let expected_mapping = parse_u32s(&entry["vmaps"]);
    match result.vmapping() {
        Some(mapping) => diffs.extend(u32_slice_diffs(
            mapping,
            &expected_mapping,
            &format!("{label}: vmaps"),
        )),
        None => diffs.push(format!("{label}: vmapping missing")),
    }
    diffs
}

fn cleanup_diffs(
    data: &wgmesh::MeshData,
    entry: &Value,
    fixture: &str,
    op: &str,
    label: &str,
) -> Vec<String> {
    let mut diffs = Vec::new();
    let expected_vertices = parse_vertices(&entry["vertices"]);
    let expected_faces = parse_faces(&entry["faces"]);

    if fixture == "xatlas/degenerate_edge.obj" && op == "fill_holes" {
        // The reference keeps the repeated-index input face [0,0,3] (4V/2F); WgMesh's
        // documented robust extension filters repeated-index faces (4V/1F).
        if expected_faces != vec![[0, 3, 2], [0, 0, 3]] {
            diffs.push(format!(
                "{label}: CuMesh golden repeated-index faces changed: {expected_faces:?}"
            ));
        }
        diffs.extend(position_diffs(
            data.positions(),
            &expected_vertices,
            &format!("{label}: vertices"),
        ));
        if data.faces() != [[0, 3, 2]] {
            diffs.push(format!(
                "{label}: WgMesh extension faces {:?} != [[0, 3, 2]]",
                data.faces()
            ));
        }
        return diffs;
    }

    if fixture == "square_with_hole.obj" && op == "fill_holes" {
        // The reference centroid has an uninitialized/allocator-dependent z;
        // compare topology, vertex count and x/y exactly and require WgMesh
        // finite coordinates instead of asserting reference z.
        if expected_vertices.len() != 9 {
            diffs.push(format!(
                "{label}: expected 9 golden vertices, got {}",
                expected_vertices.len()
            ));
        }
        if data.positions().len() != expected_vertices.len() {
            diffs.push(format!(
                "{label}: vertex count {} != golden {}",
                data.positions().len(),
                expected_vertices.len()
            ));
        }
        for (index, positions) in data.positions().iter().enumerate() {
            if !positions.iter().all(|value| value.is_finite()) {
                diffs.push(format!(
                    "{label}: WgMesh vertex {index} not finite: {positions:?}"
                ));
            }
        }
        for (index, (actual, expected)) in data
            .positions()
            .iter()
            .zip(expected_vertices.iter())
            .enumerate()
        {
            if actual[0].to_bits() != expected[0].to_bits()
                || actual[1].to_bits() != expected[1].to_bits()
            {
                diffs.push(format!(
                    "{label}: vertex {index} x/y bits differ: wg={actual:?} cu={expected:?}"
                ));
                break;
            }
        }
        diffs.extend(face_diffs(
            data.faces(),
            &expected_faces,
            &format!("{label}: faces"),
        ));
        return diffs;
    }

    diffs.extend(position_diffs(
        data.positions(),
        &expected_vertices,
        &format!("{label}: vertices"),
    ));
    diffs.extend(face_diffs(
        data.faces(),
        &expected_faces,
        &format!("{label}: faces"),
    ));
    diffs
}

fn assert_oracle_error(entry: &Value, expected_location: &str, label: &str) {
    assert_eq!(entry["status"], "error", "{label}: status");
    assert_eq!(entry["error_type"], "RuntimeError", "{label}: error_type");
    assert_eq!(
        entry["error_message"], "[CuMesh] CUDA error:",
        "{label}: error_message"
    );
    assert_eq!(
        entry["error_location"], expected_location,
        "{label}: error_location"
    );
    assert_eq!(entry["error_code"], 9, "{label}: error_code");
    assert_eq!(
        entry["error_text"], "invalid configuration argument",
        "{label}: error_text"
    );
    let (file, line) = expected_location
        .split_once(':')
        .expect("location file:line");
    assert_eq!(entry["error_file"], file, "{label}: error_file");
    assert_eq!(
        entry["error_line"].as_u64(),
        line.parse::<u64>().ok(),
        "{label}: error_line"
    );
    let detail = entry["error_detail"].as_str().expect("error_detail");
    assert!(detail.contains(file), "{label}: detail missing {file}");
    assert!(
        detail.contains("Error code: 9"),
        "{label}: detail missing error code"
    );
    assert!(
        detail.contains("Error text: invalid configuration argument"),
        "{label}: detail missing error text"
    );
}

fn find_exception(fixture: &str, section: &str) -> &'static Value {
    goldens()["exceptions"]
        .as_array()
        .expect("exceptions array")
        .iter()
        .find(|entry| {
            entry["fixture"].as_str() == Some(fixture) && entry["section"].as_str() == Some(section)
        })
        .unwrap_or_else(|| panic!("missing exception record for {fixture}/{section}"))
}

fn is_hex_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn contains_local_path(text: &str) -> bool {
    if text.contains(concat!("/", "Users", "/"))
        || text.contains(concat!("/", "home", "/"))
        || text.contains("\\\\")
    {
        return true;
    }
    let bytes = text.as_bytes();
    for index in 0..bytes.len() {
        if bytes[index].is_ascii_alphabetic()
            && index + 2 < bytes.len()
            && bytes[index + 1] == b':'
            && matches!(bytes[index + 2], b'/' | b'\\')
            && (index == 0 || !bytes[index - 1].is_ascii_alphabetic())
        {
            return true;
        }
    }
    false
}

fn collect_local_path_hits(value: &Value, path: &str, hits: &mut Vec<String>) {
    match value {
        Value::String(text) => {
            if contains_local_path(text) {
                hits.push(format!("{path}: {text}"));
            }
        }
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                collect_local_path_hits(item, &format!("{path}[{index}]"), hits);
            }
        }
        Value::Object(entries) => {
            for (key, item) in entries {
                if key == "absolute_path" {
                    hits.push(format!("{path}.{key}: forbidden key"));
                }
                if contains_local_path(key) {
                    hits.push(format!("{path}.{key}: local path in key"));
                }
                collect_local_path_hits(item, &format!("{path}.{key}"), hits);
            }
        }
        _ => {}
    }
}

fn valid_fixture_names() -> Vec<&'static str> {
    let mut names = FIXTURE_NAMES.to_vec();
    names.sort_unstable();
    names
}

fn charts_default_fixtures() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = FIXTURE_NAMES
        .iter()
        .copied()
        .filter(|name| fixture_chart(name)["status"] == "ok")
        .collect();
    names.sort_unstable();
    names
}

fn uv_ok_fixtures() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = FIXTURE_NAMES
        .iter()
        .copied()
        .filter(|name| fixture_uv(name)["status"] == "ok")
        .collect();
    names.sort_unstable();
    names
}

// ---------------------------------------------------------------------------
// Fixture provenance, schema and sanitization
// ---------------------------------------------------------------------------

#[test]
fn fixture_schema_provenance_and_sanitization_are_pinned() {
    let raw = std::fs::read_to_string(M4_GOLDENS_PATH).expect("read goldens raw");
    let forbidden = [
        ["E:", "/WgMesh"].concat(),
        ["E:", "\\WgMesh"].concat(),
        ["C:", "/Users"].concat(),
        ["G:", "/jobs"].concat(),
    ];
    assert!(
        !forbidden.iter().any(|path| raw.contains(path)),
        "golden fixture must not contain machine-local paths"
    );
    let g = goldens();
    assert_eq!(g["schema_version"], 1);
    assert_eq!(g["artifact"], "cumesh_m4_goldens");
    let provenance = &g["provenance"];
    assert_eq!(provenance["reference"], "CuMesh");
    assert_eq!(
        provenance["repository"],
        "https://github.com/JeffreyXiang/CuMesh.git"
    );
    assert_eq!(provenance["commit"], CUMESH_COMMIT);
    assert_eq!(
        provenance["commit_subject"],
        "12289e1 Merge pull request #29 from cuzelac/fix/blackwell-stream-sync-upstream"
    );
    assert_eq!(provenance["build_source_from_pinned_ref"], true);
    assert_eq!(
        provenance["cubvh"]["gitlink_commit_in_cumesh"],
        CUBVH_GITLINK
    );
    assert_eq!(provenance["cubvh"]["mirror_head"], CUBVH_GITLINK);
    assert_eq!(provenance["cubvh"]["mirror_commit_matches_gitlink"], true);
    let xatlas = &provenance["xatlas"];
    assert_eq!(xatlas["repository"], "https://github.com/jpcy/xatlas.git");
    assert_eq!(xatlas["vendored_upstream_commit"], Value::Null);
    assert_eq!(xatlas["upstream_commit_verified"], false);
    assert_eq!(
        xatlas["upstream_commit_claimed_by_existing_wgmesh_goldens"],
        XATLAS_CLAIMED_COMMIT
    );
    assert_eq!(xatlas["temp_copy_matches_refs"], true);
    assert_eq!(
        xatlas["files_sha256"]["LICENSE"],
        "e5a169df33973d376510bbf384cd9eb3cf44278bd6f4bedfc2fff5403f03dde2"
    );
    assert_eq!(
        xatlas["files_sha256"]["binding.cpp"],
        "ded6ce86a11daaf44d32aa2936dcfe85e8a0d29b5ec1860b504d8de6c2fcd658"
    );
    assert_eq!(
        xatlas["files_sha256"]["xatlas.cpp"],
        "ba8a19225f19003ebf19f82f6f0fb5daad1d401ad2f9c8efa4bc00203c22f198"
    );
    assert_eq!(
        xatlas["files_sha256"]["xatlas.h"],
        "ad5429d9781f77b8efa27df8835ab4e153093a6c531f6d1a80b6f92fdf4dc8e4"
    );
    let python = &provenance["python_environment"];
    assert_eq!(python["torch_version"], "2.5.1+cu124");
    assert_eq!(python["torch_cuda_version"], "12.4");
    assert!(python["torch_cuda_available"].as_bool().unwrap());
    assert_eq!(python["gpu"]["name"], "NVIDIA GeForce RTX 3060");
    assert_eq!(python["gpu"]["sm"], "sm_86");
    assert!(
        python["nvcc"]["output"]
            .as_str()
            .unwrap()
            .contains("release 12.8, V12.8.61")
    );
    assert!(
        python["nvidia_smi"]["output"]
            .as_str()
            .unwrap()
            .contains("NVIDIA GeForce RTX 3060, 621.24, 12288 MiB, 8.6")
    );
    assert!(
        python["python_version"]
            .as_str()
            .unwrap()
            .starts_with("3.11.9")
    );
    let build = &provenance["build"];
    assert_eq!(
        build["extensions_built"],
        serde_json::json!(["cumesh._C", "cumesh._cubvh", "cumesh._cumesh_xatlas"])
    );
    assert_eq!(build["extensions_skipped"], serde_json::json!([]));
    let generation_note = provenance["generation_note"].as_str().expect("note");
    assert!(generation_note.contains("offline"));
    assert!(generation_note.contains("no Python/CUDA"));
    let sanitization_note = provenance["sanitization_note"].as_str().expect("note");
    assert!(sanitization_note.contains("Machine-local absolute paths removed"));
    assert_eq!(
        provenance["fixture_set"]["fixtures_dir"],
        "crates/wgmesh/tests/fixtures/cumesh"
    );

    let mut hits = Vec::new();
    collect_local_path_hits(g, "$", &mut hits);
    assert!(hits.is_empty(), "local path/absolute_path hits: {hits:#?}");
}

#[test]
fn fixture_manifest_inputs_and_paths_match_committed_fixtures() {
    let g = goldens();
    let actual_names: Vec<&str> = g["fixtures"]
        .as_object()
        .expect("fixtures object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(actual_names, valid_fixture_names(), "fixture key set");
    let mut golden_sha = Vec::new();
    for name in FIXTURE_NAMES {
        let fixture = fixture_golden(name);
        assert_eq!(fixture["key"], name, "{name}: key");
        let expected_path = format!("crates/wgmesh/tests/fixtures/cumesh/{name}");
        assert_eq!(fixture["path"], expected_path, "{name}: relative path");
        assert!(
            fixture_path(name).is_file(),
            "{name}: committed fixture missing"
        );
        assert!(
            fixture.get("absolute_path").is_none(),
            "{name}: absolute_path must be removed"
        );
        let sha = fixture["sha256"].as_str().expect("fixture sha256");
        assert!(is_hex_sha256(sha), "{name}: bad sha256 {sha}");
        golden_sha.push((name, sha));
        assert!(
            !fixture["description"]
                .as_str()
                .expect("description")
                .is_empty()
        );
        let input = &fixture["input"];
        let loaded = load_fixture(name);
        assert_eq!(
            input["vertex_count"].as_u64().unwrap() as usize,
            loaded.num_vertices(),
            "{name}: input vertex count"
        );
        assert_eq!(
            input["face_count"].as_u64().unwrap() as usize,
            loaded.num_faces(),
            "{name}: input face count"
        );
        assert!(
            input["vertex_dtype"]
                .as_str()
                .expect("vertex dtype")
                .contains("float32"),
            "{name}: vertex dtype"
        );
        assert!(
            input["face_dtype"]
                .as_str()
                .expect("face dtype")
                .contains("int32"),
            "{name}: face dtype"
        );
        let diffs = position_diffs(
            loaded.positions(),
            &parse_vertices(&input["vertices"]),
            &format!("{name}: input vertices"),
        );
        assert!(diffs.is_empty(), "{diffs:#?}");
        let diffs = face_diffs(
            loaded.faces(),
            &parse_faces(&input["faces"]),
            &format!("{name}: input faces"),
        );
        assert!(diffs.is_empty(), "{diffs:#?}");
        assert_eq!(
            fixture["input_tensors_unchanged_after_all_runs"], true,
            "{name}: input tensor mutation flag"
        );
        assert!(
            matches!(fixture["repeat_policy"].as_u64(), Some(2 | 3)),
            "{name}: repeat policy"
        );
    }
    let fixture_set = &g["provenance"]["fixture_set"];
    assert_eq!(
        fixture_set["count"].as_u64().unwrap() as usize,
        FIXTURE_NAMES.len()
    );
    let set_keys: Vec<&str> = fixture_set["keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap())
        .collect();
    let mut sorted_set_keys = set_keys.clone();
    sorted_set_keys.sort_unstable();
    assert_eq!(sorted_set_keys, valid_fixture_names(), "fixture_set keys");
    for (name, sha) in golden_sha {
        assert_eq!(
            fixture_set["sha256"][name], sha,
            "{name}: provenance sha256"
        );
    }
    let comparison = &g["cleanup_comparison"];
    assert_eq!(comparison["existing_artifact"], LEGACY_ARTIFACT);
    assert_eq!(comparison["existing_present"], true);
    let legacy_sha = comparison["existing_sha256"].as_str().expect("legacy sha");
    assert!(is_hex_sha256(legacy_sha));
    assert!(
        comparison.get("fixtures").is_none(),
        "large comparison detail dropped"
    );
    let summary = &comparison["summary"];
    assert_eq!(summary["total_ops"], 65);
    assert_eq!(summary["cumesh_ok_entries"], 59);
    assert_eq!(summary["cumesh_error_entries"], 6);
    assert_eq!(summary["vertex_count_matches"], 59);
    assert_eq!(summary["face_count_matches"], 58);
    assert_eq!(summary["faces_compared"], 54);
    assert_eq!(summary["faces_match"], 53);
    assert_eq!(summary["faces_mismatch"], 1);
    assert_eq!(summary["fully_matching_entries"], 58);
    assert_eq!(summary["mismatched_entry_count"], 7);
}

#[test]
fn fixture_options_determinism_and_exception_metadata_match_defaults() {
    let g = goldens();
    let defaults = ComputeChartsOptions::default();
    let default_entry = &g["options"]["compute_charts_default"];
    assert_f32_bits(
        default_entry["threshold_cone_half_angle_rad"].clone(),
        defaults.threshold_cone_half_angle_rad(),
        "threshold default",
    );
    assert_eq!(
        default_entry["refine_iterations"].as_u64().unwrap() as u32,
        defaults.refine_iterations()
    );
    assert_eq!(
        default_entry["global_iterations"].as_u64().unwrap() as u32,
        defaults.global_iterations()
    );
    assert_f32_bits(
        default_entry["smooth_strength"].clone(),
        defaults.smooth_strength(),
        "smooth default",
    );
    assert_f32_bits(
        default_entry["area_penalty_weight"].clone(),
        defaults.area_penalty_weight(),
        "area default",
    );
    assert_f32_bits(
        default_entry["perimeter_area_ratio_weight"].clone(),
        defaults.perimeter_area_ratio_weight(),
        "perimeter ratio default",
    );
    let cleanup = &g["options"]["cleanup"];
    let degenerate = RemoveDegenerateOptions::default();
    assert_f32_bits(
        cleanup["remove_degenerate_faces"]["abs_thresh"].clone(),
        degenerate.abs_thresh(),
        "degenerate abs",
    );
    assert_f32_bits(
        cleanup["remove_degenerate_faces"]["rel_thresh"].clone(),
        degenerate.rel_thresh(),
        "degenerate rel",
    );
    assert_f32_bits(
        cleanup["fill_holes"]["max_hole_perimeter"].clone(),
        0.1_f32,
        "fill_holes perimeter",
    );
    assert_eq!(cleanup["remove_duplicate_faces"], serde_json::json!({}));
    assert_eq!(cleanup["remove_non_manifold_faces"], serde_json::json!({}));
    assert_eq!(cleanup["unify_face_orientations"], serde_json::json!({}));

    let global0 = &g["options"]["compute_charts_variants"]["global_iterations_0"];
    assert_eq!(global0["global_iterations"], 0);
    assert_eq!(options_from(global0), defaults.with_global_iterations(0));
    let threshold60 = &g["options"]["compute_charts_variants"]["threshold_cone_60deg"];
    assert_f32_bits(
        threshold60["threshold_cone_half_angle_rad"].clone(),
        std::f32::consts::FRAC_PI_3,
        "60 degree threshold",
    );
    assert_eq!(
        options_from(threshold60),
        defaults.with_threshold_cone_half_angle_rad(std::f32::consts::FRAC_PI_3)
    );
    let uv_meta = &g["options"]["uv_unwrap"];
    assert_eq!(options_from(&uv_meta["compute_charts_kwargs"]), defaults);
    assert_eq!(
        uv_meta["xatlas_compute_charts_kwargs"],
        serde_json::json!({})
    );
    assert_eq!(uv_meta["xatlas_pack_charts_kwargs"], serde_json::json!({}));
    assert_eq!(uv_meta["return_vmaps"], true);

    let chart_defaults = ChartOptions::default();
    let chart_meta = &g["options"]["xatlas_effective_compute_charts_defaults"];
    assert_f32_bits(
        chart_meta["max_chart_area"].clone(),
        chart_defaults.max_chart_area(),
        "chart max area",
    );
    assert_f32_bits(
        chart_meta["max_boundary_length"].clone(),
        chart_defaults.max_boundary_length(),
        "chart max boundary",
    );
    assert_f32_bits(
        chart_meta["normal_deviation_weight"].clone(),
        chart_defaults.normal_deviation_weight(),
        "chart normal deviation",
    );
    assert_f32_bits(
        chart_meta["roundness_weight"].clone(),
        chart_defaults.roundness_weight(),
        "chart roundness",
    );
    assert_f32_bits(
        chart_meta["straightness_weight"].clone(),
        chart_defaults.straightness_weight(),
        "chart straightness",
    );
    assert_f32_bits(
        chart_meta["normal_seam_weight"].clone(),
        chart_defaults.normal_seam_weight(),
        "chart normal seam",
    );
    assert_f32_bits(
        chart_meta["texture_seam_weight"].clone(),
        chart_defaults.texture_seam_weight(),
        "chart texture seam",
    );
    assert_f32_bits(
        chart_meta["max_cost"].clone(),
        chart_defaults.max_cost(),
        "chart max cost",
    );
    assert_eq!(
        chart_meta["max_iterations"].as_u64().unwrap() as u32,
        chart_defaults.max_iterations()
    );
    assert_eq!(
        chart_meta["use_input_mesh_uvs"].as_bool().unwrap(),
        chart_defaults.use_input_mesh_uvs()
    );
    assert_eq!(
        chart_meta["fix_winding"].as_bool().unwrap(),
        chart_defaults.fix_winding()
    );
    assert_eq!(chart_meta["verbose"], false);

    let pack_defaults = PackOptions::default();
    let pack_meta = &g["options"]["xatlas_effective_pack_charts_defaults"];
    assert_eq!(
        pack_meta["max_chart_size"].as_u64().unwrap() as u32,
        pack_defaults.max_chart_size()
    );
    assert_eq!(
        pack_meta["padding"].as_u64().unwrap() as u32,
        pack_defaults.padding()
    );
    assert_f32_bits(
        pack_meta["texels_per_unit"].clone(),
        pack_defaults.texels_per_unit(),
        "pack texels per unit",
    );
    assert_eq!(
        pack_meta["resolution"].as_u64().unwrap() as u32,
        pack_defaults.resolution()
    );
    assert_eq!(
        pack_meta["bilinear"].as_bool().unwrap(),
        pack_defaults.bilinear()
    );
    assert_eq!(
        pack_meta["block_align"].as_bool().unwrap(),
        pack_defaults.block_align()
    );
    assert_eq!(
        pack_meta["brute_force"].as_bool().unwrap(),
        pack_defaults.brute_force()
    );
    assert_eq!(
        pack_meta["rotate_charts"].as_bool().unwrap(),
        pack_defaults.rotate_charts()
    );
    assert_eq!(
        pack_meta["rotate_charts_to_axis"].as_bool().unwrap(),
        pack_defaults.rotate_charts_to_axis()
    );
    assert_eq!(pack_meta["verbose"], false);

    let determinism = &g["determinism"];
    assert_eq!(determinism["repeated_entries_checked"], 108);
    assert_eq!(determinism["repeatable_entries"], 107);
    assert_eq!(determinism["bit_exact_entries"], 107);
    assert_eq!(determinism["all_repeatable"], false);
    let nonrepeatable = determinism["nonrepeatable_entries"].as_array().unwrap();
    assert_eq!(nonrepeatable.len(), 1);
    assert_eq!(nonrepeatable[0]["fixture"], "square_with_hole.obj");
    assert_eq!(nonrepeatable[0]["entry"], "cleanup.fill_holes");
    assert_eq!(
        nonrepeatable[0]["mismatch_fields"],
        serde_json::json!(["vertices"])
    );
    assert_eq!(
        determinism["fixture_repeat_policy"]["3_repeats"],
        serde_json::json!(["cube.obj", "tetra.obj", "torus.obj"])
    );

    let instabilities = g["known_instabilities"].as_array().unwrap();
    assert_eq!(instabilities.len(), 1);
    let instability = &instabilities[0];
    assert_eq!(instability["id"], "fill_holes_centroid_z_uninitialized");
    assert_eq!(instability["fixture"], "square_with_hole.obj");
    assert_eq!(instability["section"], "cleanup.fill_holes");
    assert!(
        instability["summary"]
            .as_str()
            .unwrap()
            .contains("uninitialized")
    );
    assert!(
        instability["impact"]
            .as_str()
            .unwrap()
            .contains("Do not assert")
    );
    assert_eq!(
        instability["probe"]["expected_mathematical_centroid"],
        serde_json::json!([0.5, 0.5, 0.0])
    );
    assert!(
        instability["probe"]["z0_distinct_z_bit_count"]
            .as_u64()
            .unwrap()
            >= 1
    );
    let fill_det = &fixture_cleanup("square_with_hole.obj", "fill_holes")["determinism"];
    assert_eq!(fill_det["repeatable"], false);
    assert_eq!(fill_det["bit_exact"], false);
    assert_eq!(
        fill_det["known_instability_id"],
        "fill_holes_centroid_z_uninitialized"
    );

    let exceptions = g["exceptions"].as_array().unwrap();
    assert_eq!(exceptions.len(), 23);
    let summary = &g["exceptions_summary"];
    assert_eq!(summary["count"], 23);
    assert_eq!(summary["by_location"]["src/connectivity.cu:721"], 20);
    assert_eq!(summary["by_location"]["src/clean_up.cu:157"], 3);
    assert_eq!(summary["by_section"]["cleanup.unify_face_orientations"], 5);
    assert_eq!(summary["by_section"]["cleanup.remove_degenerate_faces"], 1);
    assert_eq!(summary["by_section"]["charts.default"], 5);
    assert_eq!(summary["by_section"]["uv"], 6);
    assert_eq!(summary["by_section"]["uv.internal_charts"], 6);
    for entry in exceptions {
        assert_eq!(entry["error_type"], "RuntimeError");
        assert_eq!(entry["error_message"], "[CuMesh] CUDA error:");
        assert_eq!(entry["error_code"], 9);
        assert_eq!(entry["error_text"], "invalid configuration argument");
        assert!(
            matches!(
                entry["error_location"].as_str(),
                Some("src/connectivity.cu:721" | "src/clean_up.cu:157")
            ),
            "unexpected exception location {:?}",
            entry["error_location"]
        );
    }

    // Coverage counts in the golden fixture.
    let (mut cleanup_ok, mut cleanup_err) = (0usize, 0usize);
    let (mut charts_ok, mut charts_err) = (0usize, 0usize);
    let (mut variant_ok, mut uv_ok, mut uv_err, mut ic_ok, mut ic_err) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    for name in FIXTURE_NAMES {
        for op in CLEANUP_OPS {
            if fixture_cleanup(name, op)["status"] == "ok" {
                cleanup_ok += 1;
            } else {
                cleanup_err += 1;
            }
        }
        if fixture_chart(name)["status"] == "ok" {
            charts_ok += 1;
        } else {
            charts_err += 1;
        }
        variant_ok += fixture_golden(name)["charts"]["variants"]
            .as_object()
            .unwrap()
            .values()
            .filter(|entry| entry["status"] == "ok")
            .count();
        if fixture_uv(name)["status"] == "ok" {
            uv_ok += 1;
        } else {
            uv_err += 1;
        }
        if fixture_uv(name)["internal_charts"]["status"] == "ok" {
            ic_ok += 1;
        } else {
            ic_err += 1;
        }
    }
    assert_eq!((cleanup_ok, cleanup_err), (59, 6));
    assert_eq!((charts_ok, charts_err), (8, 5));
    assert_eq!(variant_ok, 4);
    assert_eq!((uv_ok, uv_err), (7, 6));
    assert_eq!((ic_ok, ic_err), (7, 6));
}

// ---------------------------------------------------------------------------
// Cleanup goldens
// ---------------------------------------------------------------------------

fn cleanup_op_cpu(op: &str) {
    let ctx = cpu_context();
    let mut diffs = Vec::new();
    for name in FIXTURE_NAMES {
        let entry = fixture_cleanup(name, op);
        if entry["status"] != "ok" {
            // Reference runtime launch errors on malformed meshes are covered
            // by the cleanup extension behavior test below.
            continue;
        }
        let label = format!("{name}/{op}");
        let mut mesh = load_fixture_mesh(&ctx, name);
        let stats = run_cleanup(&mut mesh, op, &entry["params"])
            .unwrap_or_else(|err| panic!("{label}: WgMesh cleanup failed: {err}"));
        assert_cpu_stats(&stats, &label);
        let data = assert_valid_mesh(&mut mesh);
        diffs.extend(cleanup_diffs(&data, entry, name, op, &label));
    }
    assert!(
        diffs.is_empty(),
        "cleanup {op} mismatches:\n{}",
        diffs.join("\n")
    );
}

#[test]
fn cleanup_remove_duplicate_faces_exact_cpu() {
    cleanup_op_cpu("remove_duplicate_faces");
}

#[test]
fn cleanup_remove_degenerate_faces_exact_cpu() {
    cleanup_op_cpu("remove_degenerate_faces");
}

#[test]
fn cleanup_fill_holes_exact_cpu_and_documented_exceptions() {
    cleanup_op_cpu("fill_holes");
}

#[test]
fn cleanup_remove_non_manifold_faces_exact_cpu() {
    cleanup_op_cpu("remove_non_manifold_faces");
}

#[test]
fn cleanup_unify_face_orientations_exact_cpu() {
    cleanup_op_cpu("unify_face_orientations");
}

#[test]
fn cleanup_exact_gpu_all_ops() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut diffs = Vec::new();
    for name in FIXTURE_NAMES {
        for op in CLEANUP_OPS {
            let entry = fixture_cleanup(name, op);
            if entry["status"] != "ok" {
                continue;
            }
            let label = format!("GPU {name}/{op}");
            let mut mesh = load_fixture_mesh(&ctx, name);
            let stats = run_cleanup(&mut mesh, op, &entry["params"])
                .unwrap_or_else(|err| panic!("{label}: WgMesh cleanup failed: {err}"));
            assert_gpu_stats(&ctx, &stats, &label, true);
            let data = assert_valid_mesh(&mut mesh);
            diffs.extend(cleanup_diffs(&data, entry, name, op, &label));
        }
    }
    assert!(
        diffs.is_empty(),
        "GPU cleanup mismatches:\n{}",
        diffs.join("\n")
    );
}

#[test]
fn cleanup_square_with_hole_fill_holes_centroid_z_exception() {
    let entry = fixture_cleanup("square_with_hole.obj", "fill_holes");
    assert_eq!(entry["status"], "ok");
    let golden_vertices = parse_vertices(&entry["vertices"]);
    let golden_faces = parse_faces(&entry["faces"]);
    assert_eq!(golden_vertices.len(), 9);
    assert_eq!(golden_faces.len(), 12);
    // The reference x/y values are authoritative; stored z is the
    // fresh-allocator 0.0,
    // explicitly marked nonrepeatable by `known_instabilities`.
    assert_eq!(golden_vertices[8][0], 0.5);
    assert_eq!(golden_vertices[8][1], 0.5);
    assert_eq!(entry["determinism"]["repeatable"], false);
    assert_eq!(
        goldens()["known_instabilities"][0]["id"],
        "fill_holes_centroid_z_uninitialized"
    );

    let ctx = cpu_context();
    let run_cpu = || {
        let mut mesh = load_fixture_mesh(&ctx, "square_with_hole.obj");
        let stats = run_cleanup(&mut mesh, "fill_holes", &entry["params"]).expect("CPU fill_holes");
        assert_cpu_stats(&stats, "CPU square_with_hole fill_holes");
        assert_valid_mesh(&mut mesh)
    };
    let cpu_first = run_cpu();
    let cpu_second = run_cpu();
    assert_eq!(cpu_first.num_vertices(), 9);
    assert_eq!(cpu_first.num_faces(), 12);
    assert_eq!(cpu_first.faces(), golden_faces.as_slice());
    assert!(
        cpu_first
            .positions()
            .iter()
            .all(|position| position.iter().all(|value| value.is_finite()))
    );
    // WgMesh computes a real centroid: x/y match the reference and z is finite.
    assert_eq!(cpu_first.positions()[8][0].to_bits(), 0.5_f32.to_bits());
    assert_eq!(cpu_first.positions()[8][1].to_bits(), 0.5_f32.to_bits());
    assert!(cpu_first.positions()[8][2].is_finite());
    assert_eq!(
        position_diffs(
            cpu_first.positions(),
            cpu_second.positions(),
            "WgMesh repeat"
        ),
        Vec::<String>::new()
    );

    let Some(gpu) = gpu_context() else {
        return;
    };
    let mut mesh = load_fixture_mesh(&gpu, "square_with_hole.obj");
    let stats = run_cleanup(&mut mesh, "fill_holes", &entry["params"]).expect("GPU fill_holes");
    assert_gpu_stats(&gpu, &stats, "GPU square_with_hole fill_holes", true);
    let data = assert_valid_mesh(&mut mesh);
    assert!(
        data.positions()
            .iter()
            .all(|position| position.iter().all(|value| value.is_finite()))
    );
    assert_eq!(data.faces(), golden_faces.as_slice());
    assert_eq!(data.positions()[8][0].to_bits(), 0.5_f32.to_bits());
    assert_eq!(data.positions()[8][1].to_bits(), 0.5_f32.to_bits());
    assert!(data.positions()[8][2].is_finite());
}

#[test]
fn cleanup_degenerate_edge_fill_holes_repeated_index_extension() {
    let entry = fixture_cleanup("xatlas/degenerate_edge.obj", "fill_holes");
    assert_eq!(entry["status"], "ok");
    let golden_vertices = parse_vertices(&entry["vertices"]);
    let golden_faces = parse_faces(&entry["faces"]);
    assert_eq!(golden_vertices.len(), 4);
    // The reference keeps both the input repeated-index face [0,0,3] and the valid
    // face; WgMesh's documented robust extension filters repeated-index faces.
    assert_eq!(golden_faces, vec![[0, 3, 2], [0, 0, 3]]);

    let ctx = cpu_context();
    let mut mesh = load_fixture_mesh(&ctx, "xatlas/degenerate_edge.obj");
    let stats = run_cleanup(&mut mesh, "fill_holes", &entry["params"]).expect("CPU fill_holes");
    assert_cpu_stats(&stats, "CPU degenerate_edge fill_holes");
    let data = assert_valid_mesh(&mut mesh);
    assert_eq!(
        position_diffs(
            data.positions(),
            &golden_vertices,
            "degenerate_edge vertices"
        ),
        Vec::<String>::new()
    );
    assert_eq!(data.faces(), &[[0, 3, 2]]);
    assert_eq!(data.num_faces(), 1);
    assert_eq!(data.num_vertices(), 4);

    let Some(gpu) = gpu_context() else {
        return;
    };
    let mut mesh = load_fixture_mesh(&gpu, "xatlas/degenerate_edge.obj");
    let stats = run_cleanup(&mut mesh, "fill_holes", &entry["params"]).expect("GPU fill_holes");
    assert_gpu_stats(&gpu, &stats, "GPU degenerate_edge fill_holes", true);
    let data = assert_valid_mesh(&mut mesh);
    assert_eq!(
        position_diffs(
            data.positions(),
            &golden_vertices,
            "GPU degenerate_edge vertices"
        ),
        Vec::<String>::new()
    );
    assert_eq!(data.faces(), &[[0, 3, 2]]);
}

#[test]
fn cleanup_cuda_launch_error_entries_extension_behavior() {
    let ctx = cpu_context();
    let mut checked = 0usize;
    for name in FIXTURE_NAMES {
        for op in CLEANUP_OPS {
            let entry = fixture_cleanup(name, op);
            if entry["status"] != "error" {
                continue;
            }
            checked += 1;
            let label = format!("{name}/{op}");
            let expected_location =
                if name == "xatlas/zero_area_face.obj" && op == "remove_degenerate_faces" {
                    "src/clean_up.cu:157"
                } else {
                    "src/connectivity.cu:721"
                };
            assert_oracle_error(entry, expected_location, &label);
            let exception = find_exception(name, &format!("cleanup.{op}"));
            assert_eq!(
                exception["error_location"], expected_location,
                "{label}: exception location"
            );
            assert_eq!(exception["error_code"], 9, "{label}: exception code");

            // the reference rejects the malformed zero-manifold-edge / zero-face input
            // with a runtime launch error; WgMesh's robust extension handles it
            // deterministically and returns a valid mesh.
            let run = || {
                let mut mesh = load_fixture_mesh(&ctx, name);
                let stats = run_cleanup(&mut mesh, op, &entry["params"])
                    .unwrap_or_else(|err| panic!("{label}: WgMesh extension failed: {err}"));
                assert_cpu_stats(&stats, &label);
                assert_valid_mesh(&mut mesh)
            };
            let first = run();
            let second = run();
            assert_eq!(
                position_diffs(
                    first.positions(),
                    second.positions(),
                    &format!("{label}: repeat vertices")
                ),
                Vec::<String>::new()
            );
            assert_eq!(
                face_diffs(
                    first.faces(),
                    second.faces(),
                    &format!("{label}: repeat faces")
                ),
                Vec::<String>::new()
            );
            let expected_counts = match (name, op) {
                ("duplicate_faces.obj", "unify_face_orientations") => (4, 6),
                ("non_manifold.obj", "unify_face_orientations") => (5, 3),
                ("xatlas/degenerate_edge.obj", "unify_face_orientations") => (4, 1),
                ("xatlas/duplicate_edge.obj", "unify_face_orientations") => (6, 2),
                ("xatlas/zero_area_face.obj", "remove_degenerate_faces") => (0, 0),
                ("xatlas/zero_area_face.obj", "unify_face_orientations") => (3, 1),
                other => panic!("unexpected error cleanup entry {other:?}"),
            };
            assert_eq!(
                (first.num_vertices(), first.num_faces()),
                expected_counts,
                "{label}: extension counts"
            );
        }
    }
    assert_eq!(checked, 6, "cleanup error entry count");
}

// ---------------------------------------------------------------------------
// Chart goldens
// ---------------------------------------------------------------------------

#[test]
fn charts_default_exact_cpu_and_gpu() {
    let cpu = cpu_context();
    let gpu = gpu_context();
    let mut diffs = Vec::new();
    for name in charts_default_fixtures() {
        if name == "xatlas/zero_length_edge.obj" {
            // Zero-area face normal handling is a documented WgMesh robust
            // extension covered by `charts_zero_length_edge_zero_normal_extension`.
            continue;
        }
        let entry = fixture_chart(name);
        let options = options_from(&entry["kwargs"]);
        assert_eq!(
            options,
            ComputeChartsOptions::default(),
            "{name}: chart default options"
        );

        let label = format!("CPU {name}/charts.default");
        let mut mesh = load_fixture_mesh(&cpu, name);
        let stats = mesh
            .compute_charts(options)
            .unwrap_or_else(|err| panic!("{label}: WgMesh compute_charts failed: {err}"));
        assert_cpu_stats(&stats, &label);
        let data = mesh.to_cpu().expect("post-chart to_cpu");
        diffs.extend(position_diffs(
            data.positions(),
            &parse_vertices(&entry["mesh_vertices"]),
            &format!("{label}: mesh_vertices"),
        ));
        diffs.extend(face_diffs(
            data.faces(),
            &parse_faces(&entry["mesh_faces"]),
            &format!("{label}: mesh_faces"),
        ));
        let cpu_charts = mesh.charts().expect("chart cache").clone();
        diffs.extend(chart_diffs(&cpu_charts, entry, &label));

        if let Some(ctx) = &gpu {
            let label = format!("GPU {name}/charts.default");
            let mut gpu_mesh = load_fixture_mesh(ctx, name);
            let stats = gpu_mesh
                .compute_charts(options)
                .unwrap_or_else(|err| panic!("{label}: WgMesh compute_charts failed: {err}"));
            assert_gpu_stats(ctx, &stats, &label, true);
            let gpu_charts = gpu_mesh.charts().expect("GPU chart cache").clone();
            diffs.extend(chart_diffs(&gpu_charts, entry, &label));
            if gpu_charts != cpu_charts {
                diffs.push(format!(
                    "{label}: GPU chart partition differs from CPU (GPU charts {}, CPU charts {})",
                    gpu_charts.chart_count(),
                    cpu_charts.chart_count()
                ));
            }
        }
    }
    assert!(
        diffs.is_empty(),
        "default chart exact mismatches:\n{}",
        diffs.join("\n")
    );
}

#[test]
fn charts_variants_exact_cpu_and_gpu() {
    let cpu = cpu_context();
    let gpu = gpu_context();
    let defaults = ComputeChartsOptions::default();
    let mut diffs = Vec::new();
    for name in FIXTURE_NAMES {
        let variants = fixture_golden(name)["charts"]["variants"]
            .as_object()
            .expect("variants object");
        for (variant, entry) in variants {
            assert_eq!(entry["status"], "ok", "{name}/{variant}: variant status");
            let options = options_from(&entry["kwargs"]);
            match variant.as_str() {
                "global_iterations_0" => {
                    assert_eq!(
                        options,
                        defaults.with_global_iterations(0),
                        "{name}/{variant}: options"
                    );
                }
                "threshold_cone_60deg" => {
                    assert_eq!(
                        options,
                        defaults.with_threshold_cone_half_angle_rad(std::f32::consts::FRAC_PI_3),
                        "{name}/{variant}: options"
                    );
                }
                other => panic!("unexpected chart variant {other}"),
            }

            let label = format!("CPU {name}/charts.variants.{variant}");
            let mut mesh = load_fixture_mesh(&cpu, name);
            let stats = mesh
                .compute_charts(options)
                .unwrap_or_else(|err| panic!("{label}: WgMesh compute_charts failed: {err}"));
            assert_cpu_stats(&stats, &label);
            let cpu_charts = mesh.charts().expect("chart cache").clone();
            diffs.extend(chart_diffs(&cpu_charts, entry, &label));

            if let Some(ctx) = &gpu {
                let label = format!("GPU {name}/charts.variants.{variant}");
                let mut gpu_mesh = load_fixture_mesh(ctx, name);
                let stats = gpu_mesh
                    .compute_charts(options)
                    .unwrap_or_else(|err| panic!("{label}: WgMesh compute_charts failed: {err}"));
                assert_gpu_stats(ctx, &stats, &label, true);
                let gpu_charts = gpu_mesh.charts().expect("GPU chart cache").clone();
                diffs.extend(chart_diffs(&gpu_charts, entry, &label));
                if gpu_charts != cpu_charts {
                    diffs.push(format!(
                        "{label}: GPU chart partition differs from CPU (GPU charts {}, CPU charts {})",
                        gpu_charts.chart_count(),
                        cpu_charts.chart_count()
                    ));
                }
            }
        }
    }
    assert!(
        diffs.is_empty(),
        "chart variant exact mismatches:\n{}",
        diffs.join("\n")
    );
}

#[test]
fn charts_zero_length_edge_zero_normal_extension() {
    let entry = fixture_chart("xatlas/zero_length_edge.obj");
    assert_eq!(entry["status"], "ok");
    // The reference run merges both faces into one chart: its face
    // normal `rsqrtf(0)` produces NaN, which propagates through the clamp to an
    // angle of 0. WgMesh documents a robust extension that normalizes zero or
    // non-finite cross products to the zero vector, yielding two charts.
    assert_eq!(entry["num_charts"], 1);
    assert_eq!(entry["chart_ids"], serde_json::json!([0, 0]));

    let expected_vertex_map = vec![0, 2, 3, 0, 1, 3];
    let expected_chart_faces = vec![0, 2, 1, 3, 4, 5];

    let cpu = cpu_context();
    let run = |ctx: &GpuContext, label: &str| -> ChartData {
        let mut mesh = load_fixture_mesh(ctx, "xatlas/zero_length_edge.obj");
        let stats = mesh
            .compute_charts(ComputeChartsOptions::default())
            .unwrap_or_else(|err| panic!("{label}: compute_charts failed: {err}"));
        assert_stats_for_backend(ctx, &stats, label, true);
        let charts = mesh.charts().expect("chart cache").clone();
        assert_chart_structure(&charts, 2, label);
        assert_eq!(
            charts.chart_count(),
            2,
            "{label}: WgMesh extension chart count"
        );
        assert_eq!(
            charts.chart_ids(),
            &[0, 1],
            "{label}: WgMesh extension chart ids"
        );
        assert_eq!(
            charts.chart_vertex_offset(),
            &[0, 3, 6],
            "{label}: WgMesh extension vertex offsets"
        );
        assert_eq!(
            charts.chart_face_offset(),
            &[0, 1, 2],
            "{label}: WgMesh extension face offsets"
        );
        assert_eq!(
            charts.vertex_map(),
            expected_vertex_map.as_slice(),
            "{label}: WgMesh extension vertex map"
        );
        assert_eq!(
            charts.chart_faces(),
            expected_chart_faces.as_slice(),
            "{label}: WgMesh extension chart faces"
        );
        charts
    };
    let cpu_charts = run(&cpu, "CPU zero_length_edge charts");
    let cpu_again = run(&cpu, "CPU zero_length_edge charts repeat");
    assert_eq!(cpu_charts, cpu_again, "WgMesh chart determinism");
    if let Some(gpu) = gpu_context() {
        let gpu_charts = run(&gpu, "GPU zero_length_edge charts");
        assert_eq!(gpu_charts, cpu_charts, "CPU/GPU zero_length_edge extension");
    }
}

#[test]
fn charts_cuda_launch_error_entries_extension_behavior() {
    let ctx = cpu_context();
    let mut checked = 0usize;
    for name in FIXTURE_NAMES {
        let entry = fixture_chart(name);
        if entry["status"] != "error" {
            continue;
        }
        checked += 1;
        let label = format!("{name}/charts.default");
        assert_oracle_error(entry, "src/connectivity.cu:721", &label);
        let exception = find_exception(name, "charts.default");
        assert_eq!(exception["error_location"], "src/connectivity.cu:721");
        assert_eq!(exception["error_code"], 9);

        let face_count = fixture_golden(name)["input"]["face_count"]
            .as_u64()
            .unwrap() as usize;
        let run = || -> (ChartData, wgmesh::MeshData) {
            let mut mesh = load_fixture_mesh(&ctx, name);
            let stats = mesh
                .compute_charts(ComputeChartsOptions::default())
                .unwrap_or_else(|err| panic!("{label}: WgMesh extension failed: {err}"));
            assert_cpu_stats(&stats, &label);
            let charts = mesh.charts().expect("chart cache").clone();
            let data = assert_valid_mesh(&mut mesh);
            (charts, data)
        };
        let (charts, _) = run();
        assert_chart_structure(&charts, face_count, &label);
        // No manifold face pairs -> face-per-chart shortcut.
        assert_eq!(
            charts.chart_count() as usize,
            face_count,
            "{label}: extension chart count"
        );
        let expected_ids: Vec<u32> = (0..face_count as u32).collect();
        assert_eq!(
            charts.chart_ids(),
            expected_ids.as_slice(),
            "{label}: extension chart ids"
        );
        let (again, _) = run();
        assert_eq!(charts, again, "{label}: WgMesh deterministic extension");
    }
    assert_eq!(checked, 5, "charts error entry count");
}

// ---------------------------------------------------------------------------
// UV goldens
// ---------------------------------------------------------------------------

fn run_uv_internal_charts(ctx: &GpuContext, name: &str) -> (wgmesh::MeshData, ChartData) {
    let internal = &fixture_uv(name)["internal_charts"];
    let mesh_input = load_fixture_mesh(ctx, name);
    let mut mesh = mesh_input;
    let cleanup_stats = mesh
        .remove_degenerate_faces(RemoveDegenerateOptions::default())
        .unwrap_or_else(|err| panic!("{name}: remove_degenerate_faces failed: {err}"));
    assert_stats_for_backend(ctx, &cleanup_stats, &format!("{name}/uv pre_clean"), true);
    let cleaned = mesh.to_cpu().expect("cleaned to_cpu");
    let diffs = position_diffs(
        cleaned.positions(),
        &parse_vertices(&internal["pre_clean"]["vertices"]),
        &format!("{name}: pre_clean vertices"),
    );
    assert!(
        diffs.is_empty(),
        "pre_clean mismatches:\n{}",
        diffs.join("\n")
    );
    let diffs = face_diffs(
        cleaned.faces(),
        &parse_faces(&internal["pre_clean"]["faces"]),
        &format!("{name}: pre_clean faces"),
    );
    assert!(
        diffs.is_empty(),
        "pre_clean mismatches:\n{}",
        diffs.join("\n")
    );

    let options = options_from(&internal["params"]["compute_charts_kwargs"]);
    let stats = mesh
        .compute_charts(options)
        .unwrap_or_else(|err| panic!("{name}: compute_charts failed: {err}"));
    assert_stats_for_backend(ctx, &stats, &format!("{name}/uv internal charts"), true);
    let charts = mesh.charts().expect("chart cache").clone();
    (cleaned, charts)
}

#[test]
fn uv_internal_chart_partition_exact_cpu_and_gpu() {
    let cpu = cpu_context();
    let gpu = gpu_context();
    let mut diffs = Vec::new();
    for name in uv_ok_fixtures() {
        let internal = &fixture_uv(name)["internal_charts"];
        assert_eq!(internal["status"], "ok", "{name}: internal charts status");
        assert_eq!(
            options_from(&internal["params"]["compute_charts_kwargs"]),
            ComputeChartsOptions::default(),
            "{name}: internal chart options"
        );
        let (_, cpu_charts) = run_uv_internal_charts(&cpu, name);
        let label = format!("CPU {name}/uv.internal_charts");
        assert_chart_structure(
            &cpu_charts,
            fixture_golden(name)["input"]["face_count"]
                .as_u64()
                .unwrap() as usize,
            &label,
        );
        diffs.extend(chart_diffs(&cpu_charts, internal, &label));

        if let Some(ctx) = &gpu {
            let (_, gpu_charts) = run_uv_internal_charts(ctx, name);
            let label = format!("GPU {name}/uv.internal_charts");
            diffs.extend(chart_diffs(&gpu_charts, internal, &label));
            if gpu_charts != cpu_charts {
                diffs.push(format!(
                    "{label}: GPU chart partition differs from CPU (GPU charts {}, CPU charts {})",
                    gpu_charts.chart_count(),
                    cpu_charts.chart_count()
                ));
            }
        }
    }
    assert!(
        diffs.is_empty(),
        "UV internal chart exact mismatches:\n{}",
        diffs.join("\n")
    );
}

#[cfg(feature = "xatlas")]
fn uv_options_for(entry: &Value) -> UvUnwrapOptions {
    let kwargs = &entry["kwargs"];
    assert_eq!(kwargs["return_vmaps"], true);
    assert_eq!(
        kwargs["xatlas_compute_charts_kwargs"],
        serde_json::json!({})
    );
    assert_eq!(kwargs["xatlas_pack_charts_kwargs"], serde_json::json!({}));
    let charts = options_from(&kwargs["compute_charts_kwargs"]);
    assert_eq!(charts, ComputeChartsOptions::default());
    UvUnwrapOptions::default()
        .with_compute_charts(charts)
        .with_return_vmaps(true)
}

#[cfg(feature = "xatlas")]
#[test]
fn uv_output_exact_cpu_and_gpu() {
    let cpu = cpu_context();
    let gpu = gpu_context();
    let mut diffs = Vec::new();
    for name in uv_ok_fixtures() {
        let entry = fixture_uv(name);
        let options = uv_options_for(entry);

        let label = format!("CPU {name}/uv");
        let mut cpu_mesh = load_fixture_mesh(&cpu, name);
        let cpu_result = cpu_mesh
            .uv_unwrap(options)
            .unwrap_or_else(|err| panic!("{label}: WgMesh uv_unwrap failed: {err}"));
        assert_cpu_uv_stats(cpu_result.stats(), &label);
        assert_uv_result_valid(&cpu_result, &label);
        assert_eq!(
            cpu_result.chart_count(),
            cpu_mesh.charts().expect("cached charts").chart_count(),
            "{label}: chart count matches cache"
        );
        diffs.extend(uv_result_diffs(&cpu_result, entry, &label));

        if let Some(ctx) = &gpu {
            let label = format!("GPU {name}/uv");
            let mut gpu_mesh = load_fixture_mesh(ctx, name);
            let gpu_result = gpu_mesh
                .uv_unwrap(options)
                .unwrap_or_else(|err| panic!("{label}: WgMesh uv_unwrap failed: {err}"));
            assert_gpu_stats(ctx, gpu_result.stats(), &label, !gpu_result.is_empty());
            assert_uv_result_valid(&gpu_result, &label);
            assert_eq!(
                gpu_result.chart_count(),
                gpu_mesh.charts().expect("cached charts").chart_count(),
                "{label}: chart count matches cache"
            );
            diffs.extend(uv_result_diffs(&gpu_result, entry, &label));
            diffs.extend(gpu_cpu_parity_diffs(&gpu_result, &cpu_result, &label));
        }
    }
    assert!(
        diffs.is_empty(),
        "UV output mismatches:\n{}",
        diffs.join("\n")
    );
}

#[cfg(feature = "xatlas")]
fn result_with_uvs(uvs: Vec<[f32; 2]>) -> UvUnwrapResult {
    let vertices = vec![[0.0_f32, 0.0, 0.0]; uvs.len()];
    let vmapping = Some((0..uvs.len() as u32).collect());
    let data = UvUnwrapData::new(vertices, Vec::new(), uvs, vmapping, 0, 64, 64)
        .expect("valid synthetic uv data");
    let stats = OpStats::new(Backend::Cpu, None, 1, 0, std::time::Duration::ZERO);
    UvUnwrapResult::new(data, stats)
}

#[cfg(feature = "xatlas")]
fn next_float_up(value: f32, steps: u32) -> f32 {
    assert!(
        value.is_finite() && value > 0.0,
        "test helper expects positive finite values"
    );
    f32::from_bits(value.to_bits() + steps)
}

#[cfg(feature = "xatlas")]
#[test]
fn uv_golden_tolerance_bound_and_gpu_cpu_exactness() {
    let golden = [[0.5_f32, 0.7331613_f32]];
    let one_ulp = [[
        next_float_up(golden[0][0], 1),
        next_float_up(golden[0][1], 1),
    ]];
    let two_ulp = [[next_float_up(golden[0][0], 2), golden[0][1]]];

    assert!(uv_coord_diffs_with_limit(&one_ulp, &golden, 1, "one-ulp").is_empty());
    let too_large = uv_coord_diffs_with_limit(&two_ulp, &golden, 1, "two-ulp");
    assert_eq!(too_large.len(), 1, "{too_large:?}");
    assert!(
        too_large[0].contains("outside golden bound"),
        "{too_large:?}"
    );
    assert!(too_large[0].contains("max 2 ULP"), "{too_large:?}");

    // The exact MSVC path still rejects even a one-ULP change.
    assert!(uv_coord_diffs_with_limit(&golden, &golden, 0, "exact").is_empty());
    let strict = uv_coord_diffs_with_limit(&one_ulp, &golden, 0, "strict");
    assert_eq!(strict.len(), 1, "{strict:?}");

    let four_ulp = [[next_float_up(golden[0][0], 4), golden[0][1]]];
    let five_ulp = [[next_float_up(golden[0][0], 5), golden[0][1]]];
    assert!(uv_coord_diffs_with_limit(&four_ulp, &golden, 4, "four-ulp").is_empty());
    let over_margin = uv_coord_diffs_with_limit(&five_ulp, &golden, 4, "five-ulp");
    assert_eq!(over_margin.len(), 1, "{over_margin:?}");
    assert!(over_margin[0].contains("within 4 ULP"), "{over_margin:?}");

    #[cfg(all(target_os = "windows", target_env = "msvc"))]
    assert_eq!(UV_GOLDEN_MAX_ULP, 0);
    #[cfg(not(all(target_os = "windows", target_env = "msvc")))]
    assert_eq!(UV_GOLDEN_MAX_ULP, 4);

    // GPU-vs-CPU parity remains exact even where the golden allows four ULP.
    let cpu = result_with_uvs(vec![golden[0]]);
    let gpu = result_with_uvs(vec![golden[0]]);
    assert!(gpu_cpu_parity_diffs(&gpu, &cpu, "exact gpu/cpu").is_empty());
    let perturbed_cpu = result_with_uvs(vec![one_ulp[0]]);
    let parity = gpu_cpu_parity_diffs(&gpu, &perturbed_cpu, "perturbed gpu/cpu");
    assert_eq!(parity.len(), 1, "{parity:?}");

    // Float equality treats -0.0 and +0.0 as equal; bit parity must not.
    let signed_zero = result_with_uvs(vec![[0.0, 0.0]]);
    let signed_zero_cpu = result_with_uvs(vec![[-0.0, 0.0]]);
    let parity = gpu_cpu_parity_diffs(&signed_zero, &signed_zero_cpu, "signed zero gpu/cpu");
    assert_eq!(parity.len(), 1, "{parity:?}");
}

#[cfg(feature = "xatlas")]
#[test]
fn uv_error_entries_extension_behavior() {
    let ctx = cpu_context();
    let mut checked = 0usize;
    for name in FIXTURE_NAMES {
        let uv = fixture_uv(name);
        if uv["status"] != "error" {
            continue;
        }
        checked += 1;
        let label = format!("{name}/uv");
        let expected_location = if name == "xatlas/zero_area_face.obj" {
            "src/clean_up.cu:157"
        } else {
            "src/connectivity.cu:721"
        };
        assert_oracle_error(uv, expected_location, &label);
        let internal = &uv["internal_charts"];
        assert_eq!(
            internal["status"], "error",
            "{label}: internal charts status"
        );
        let expected_internal_location = if name == "xatlas/zero_area_face.obj" {
            "src/clean_up.cu:157"
        } else {
            "src/connectivity.cu:721"
        };
        assert_oracle_error(
            internal,
            expected_internal_location,
            &format!("{label}.internal_charts"),
        );
        let uv_exception = find_exception(name, "uv");
        assert_eq!(uv_exception["error_location"], expected_location);
        let internal_exception = find_exception(name, "uv.internal_charts");
        assert_eq!(
            internal_exception["error_location"],
            expected_internal_location
        );

        let options = UvUnwrapOptions::default().with_return_vmaps(true);
        let run = || {
            let mut mesh = load_fixture_mesh(&ctx, name);
            let result = mesh
                .uv_unwrap(options)
                .unwrap_or_else(|err| panic!("{label}: WgMesh extension failed: {err}"));
            assert_cpu_uv_stats(result.stats(), &label);
            assert_uv_result_valid(&result, &label);
            let cached = mesh.charts().expect("cached charts").clone();
            assert_eq!(
                result.chart_count(),
                cached.chart_count(),
                "{label}: chart cache count"
            );
            result
        };
        let first = run();
        let second = run();
        assert_eq!(
            first.vertices(),
            second.vertices(),
            "{label}: repeat vertices"
        );
        assert_eq!(first.faces(), second.faces(), "{label}: repeat faces");
        assert_eq!(first.uvs(), second.uvs(), "{label}: repeat uvs");
        assert_eq!(first.vmapping(), second.vmapping(), "{label}: repeat vmaps");
        let expected_counts = match name {
            "duplicate_faces.obj" => (18usize, 6usize, 6u32),
            "non_manifold.obj" => (9, 3, 3),
            "xatlas/degenerate_edge.obj" => (3, 1, 1),
            "xatlas/duplicate_edge.obj" => (6, 2, 2),
            "xatlas/zero_area_face.obj" => (0, 0, 0),
            "xatlas/zero_length_edge.obj" => (3, 1, 1),
            other => panic!("unexpected UV error fixture {other}"),
        };
        assert_eq!(
            (
                first.vertices().len(),
                first.faces().len(),
                first.chart_count()
            ),
            expected_counts,
            "{label}: extension output"
        );
        if name == "xatlas/zero_area_face.obj" {
            assert!(first.is_empty(), "{label}: zero area extension is empty");
        }
    }
    assert_eq!(checked, 6, "UV error entry count");
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

#[test]
fn determinism_repeatable_entries_and_centroid_exception() {
    let g = goldens();
    let mut nonrepeatable = Vec::new();
    for name in FIXTURE_NAMES {
        let fixture = fixture_golden(name);
        for op in CLEANUP_OPS {
            let entry = &fixture["cleanup"][op];
            let determinism = &entry["determinism"];
            if !determinism["repeatable"].as_bool().unwrap() {
                nonrepeatable.push((name, format!("cleanup.{op}")));
            }
            if determinism["repeatable"].as_bool().unwrap() {
                assert_eq!(
                    determinism["bit_exact"], true,
                    "{name}/{op}: repeatable golden must be bit exact"
                );
            }
        }
        for (variant, entry) in fixture["charts"]["variants"].as_object().unwrap() {
            assert_eq!(
                entry["determinism"]["repeatable"], true,
                "{name}/charts.variants.{variant}"
            );
            assert_eq!(
                entry["determinism"]["bit_exact"], true,
                "{name}/charts.variants.{variant}"
            );
        }
        assert_eq!(
            fixture["charts"]["default"]["determinism"]["repeatable"], true,
            "{name}/charts.default"
        );
        assert_eq!(
            fixture["uv"]["determinism"]["repeatable"], true,
            "{name}/uv"
        );
        assert_eq!(
            fixture["uv"]["internal_charts"]["determinism"]["repeatable"], true,
            "{name}/uv.internal_charts"
        );
    }
    assert_eq!(
        nonrepeatable,
        vec![("square_with_hole.obj", "cleanup.fill_holes".to_string())],
        "single documented nonrepeatable CuMesh entry"
    );
    assert_eq!(
        g["determinism"]["nonrepeatable_entries"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // WgMesh itself must repeat bit-exactly for every cleanup ok entry,
    // including the reference-unstable square_with_hole fill_holes.
    let ctx = cpu_context();
    for name in FIXTURE_NAMES {
        for op in CLEANUP_OPS {
            let entry = fixture_cleanup(name, op);
            if entry["status"] != "ok" {
                continue;
            }
            let run = || {
                let mut mesh = load_fixture_mesh(&ctx, name);
                let stats = run_cleanup(&mut mesh, op, &entry["params"]).expect("cleanup repeat");
                assert_cpu_stats(&stats, &format!("{name}/{op} repeat"));
                assert_valid_mesh(&mut mesh)
            };
            let first = run();
            let second = run();
            assert_eq!(
                position_diffs(
                    first.positions(),
                    second.positions(),
                    &format!("{name}/{op}: repeat vertices")
                ),
                Vec::<String>::new()
            );
            assert_eq!(
                face_diffs(
                    first.faces(),
                    second.faces(),
                    &format!("{name}/{op}: repeat faces")
                ),
                Vec::<String>::new()
            );
        }
    }

    // Charts and variants are deterministic on WgMesh; exact comparison with
    // the committed reference goldens is covered by
    // `charts_default_exact_cpu_and_gpu` and `charts_variants_exact_cpu_and_gpu`.
    for name in charts_default_fixtures() {
        let entry = fixture_chart(name);
        let options = options_from(&entry["kwargs"]);
        let run = || {
            let mut mesh = load_fixture_mesh(&ctx, name);
            mesh.compute_charts(options).expect("charts repeat");
            mesh.charts().expect("charts cache").clone()
        };
        assert_eq!(run(), run(), "{name}: charts.default determinism");
        for (variant, variant_entry) in fixture_golden(name)["charts"]["variants"]
            .as_object()
            .unwrap()
        {
            let variant_options = options_from(&variant_entry["kwargs"]);
            let run_variant = || {
                let mut mesh = load_fixture_mesh(&ctx, name);
                mesh.compute_charts(variant_options)
                    .expect("chart variant repeat");
                mesh.charts().expect("charts cache").clone()
            };
            assert_eq!(
                run_variant(),
                run_variant(),
                "{name}/{variant}: chart variant determinism"
            );
        }
    }

    #[cfg(feature = "xatlas")]
    {
        for name in uv_ok_fixtures() {
            let entry = fixture_uv(name);
            let options = uv_options_for(entry);
            let run = || {
                let mut mesh = load_fixture_mesh(&ctx, name);
                mesh.uv_unwrap(options).expect("uv repeat")
            };
            let first = run();
            let second = run();
            assert_eq!(
                first.vertices(),
                second.vertices(),
                "{name}: uv repeat vertices"
            );
            assert_eq!(first.faces(), second.faces(), "{name}: uv repeat faces");
            assert_eq!(first.uvs(), second.uvs(), "{name}: uv repeat uvs");
            assert_eq!(
                first.vmapping(),
                second.vmapping(),
                "{name}: uv repeat vmaps"
            );
        }
    }
}
