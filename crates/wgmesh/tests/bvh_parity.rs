#![forbid(unsafe_code)]

mod parity_common;

use std::fs;

use parity_common::{
    assert_cpu_stats, assert_gpu_stats, cpu_context, gpu_context, load_fixture,
    load_m3_bvh_queries, m3_fixture_path,
};
use serde_json::Value;
use wgmesh::{
    DistanceOptions, DistanceResult, GpuContext, Mesh, MeshData, RayTraceResult,
    SignedDistanceMode, SignedDistanceOptions, WgMeshError,
};

const MESHES: [&str; 4] = ["cube.obj", "tetra.obj", "torus.obj", "square_with_hole.obj"];

type RayDataset = (&'static str, Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<bool>);
type BadRayInput = (&'static str, Vec<[f32; 3]>, Vec<[f32; 3]>);

#[derive(Debug, Clone)]
struct DistanceCase {
    id: String,
    mesh: String,
    point: [f32; 3],
    distance: f32,
    face_id: u32,
    uvw: [f32; 3],
}

#[derive(Debug, Clone)]
struct RayCase {
    id: String,
    mesh: String,
    origin: [f32; 3],
    direction: [f32; 3],
    hit: bool,
    face_id: Option<u32>,
    depth: f32,
    position: [f32; 3],
}

struct Goldens {
    unsigned: Vec<DistanceCase>,
    watertight: Vec<DistanceCase>,
    raystab: Vec<DistanceCase>,
    rays: Vec<RayCase>,
}

fn json_vec3(value: &Value, label: &str) -> [f32; 3] {
    let entries = value
        .as_array()
        .unwrap_or_else(|| panic!("{label}: expected array, got {value}"));
    assert_eq!(entries.len(), 3, "{label}: expected 3 components");
    [
        entries[0]
            .as_f64()
            .unwrap_or_else(|| panic!("{label}[0]: expected number")) as f32,
        entries[1]
            .as_f64()
            .unwrap_or_else(|| panic!("{label}[1]: expected number")) as f32,
        entries[2]
            .as_f64()
            .unwrap_or_else(|| panic!("{label}[2]: expected number")) as f32,
    ]
}

fn json_f32(value: &Value, key: &str, label: &str) -> f32 {
    value
        .get(key)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("{label}: missing numeric field {key}")) as f32
}

fn json_string(value: &Value, key: &str, label: &str) -> String {
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{label}: missing string field {key}"))
        .to_owned()
}

fn parse_distance_cases(root: &Value, section: &str) -> Vec<DistanceCase> {
    let entries = root["cases"][section]
        .as_array()
        .unwrap_or_else(|| panic!("golden missing cases.{section}"));
    assert!(!entries.is_empty(), "golden cases.{section} is empty");
    entries
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let label = format!("{section}[{index}]");
            let id = json_string(entry, "id", &label);
            let label = format!("{section}/{id}");
            DistanceCase {
                id,
                mesh: json_string(entry, "mesh", &label),
                point: json_vec3(&entry["point"], &format!("{label}.point")),
                distance: json_f32(entry, "distance", &label),
                face_id: entry["face_id"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("{label}: face_id must be an integer"))
                    as u32,
                uvw: json_vec3(&entry["uvw"], &format!("{label}.uvw")),
            }
        })
        .collect()
}

fn parse_ray_cases(root: &Value) -> Vec<RayCase> {
    let entries = root["cases"]["ray_trace"]
        .as_array()
        .unwrap_or_else(|| panic!("golden missing cases.ray_trace"));
    assert!(!entries.is_empty(), "golden cases.ray_trace is empty");
    entries
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let label = format!("ray_trace[{index}]");
            let id = json_string(entry, "id", &label);
            let label = format!("ray_trace/{id}");
            let hit = entry["hit"]
                .as_bool()
                .unwrap_or_else(|| panic!("{label}: missing bool hit"));
            let face_id = if entry["face_id"].is_null() {
                None
            } else {
                Some(
                    entry["face_id"]
                        .as_u64()
                        .unwrap_or_else(|| panic!("{label}: face_id must be null or integer"))
                        as u32,
                )
            };
            assert_eq!(
                hit,
                face_id.is_some(),
                "{label}: hit flag and face_id disagree"
            );
            RayCase {
                id,
                mesh: json_string(entry, "mesh", &label),
                origin: json_vec3(&entry["origin"], &format!("{label}.origin")),
                direction: json_vec3(&entry["direction"], &format!("{label}.direction")),
                hit,
                face_id,
                depth: json_f32(entry, "depth", &label),
                position: json_vec3(&entry["position"], &format!("{label}.position")),
            }
        })
        .collect()
}

fn load_goldens() -> Goldens {
    let root = load_m3_bvh_queries();
    Goldens {
        unsigned: parse_distance_cases(&root, "unsigned_distance"),
        watertight: parse_distance_cases(&root, "signed_watertight"),
        raystab: parse_distance_cases(&root, "signed_raystab"),
        rays: parse_ray_cases(&root),
    }
}

fn assert_close(got: f32, want: f32, label: &str) {
    assert!(got.is_finite(), "{label}: non-finite got {got}");
    let tolerance = 1e-4 + want.abs() * 1e-4;
    assert!(
        (got - want).abs() <= tolerance,
        "{label}: got {got} want {want} (tolerance {tolerance})"
    );
}

fn assert_uvw_close(got: [f32; 3], want: [f32; 3], label: &str) {
    for axis in 0..3 {
        assert!(
            (got[axis] - want[axis]).abs() <= 1e-4,
            "{label}: uvw axis {axis} got {} want {}",
            got[axis],
            want[axis]
        );
    }
    let sum: f32 = got.iter().sum();
    assert!(
        (sum - 1.0).abs() <= 1e-4,
        "{label}: uvw sum {sum} not within 1e-4 of 1"
    );
}

fn reconstructed_distance(data: &MeshData, face_id: u32, uvw: [f32; 3], point: [f32; 3]) -> f32 {
    let face = data.faces()[face_id as usize];
    let mut closest = [0.0f32; 3];
    for corner in 0..3 {
        let vertex = data.positions()[face[corner] as usize];
        for axis in 0..3 {
            closest[axis] += uvw[corner] * vertex[axis];
        }
    }
    ((0..3)
        .map(|axis| (point[axis] - closest[axis]).powi(2))
        .sum::<f32>())
    .sqrt()
}

fn assert_signed_close(got: f32, want: f32, label: &str) {
    assert_close(got, want, label);
    if want.abs() > 1e-3 {
        assert_eq!(
            got.is_sign_negative(),
            want.is_sign_negative(),
            "{label}: sign mismatch got {got} want {want}"
        );
    }
}

fn make_mesh(ctx: &GpuContext, fixture: &str) -> Mesh {
    Mesh::from_mesh_data(ctx, load_fixture(fixture))
        .unwrap_or_else(|err| panic!("failed to build mesh for {fixture}: {err}"))
}

fn assert_ray_rejected(result: wgmesh::Result<RayTraceResult>, label: &str) {
    match result {
        Err(WgMeshError::InvalidInput(_)) => {}
        Err(other) => panic!("{label}: expected InvalidInput, got {other:?}"),
        Ok(_) => panic!("{label}: expected InvalidInput, got Ok"),
    }
}

fn assert_distance_rejected(result: wgmesh::Result<DistanceResult>, label: &str) {
    match result {
        Err(WgMeshError::InvalidInput(_)) => {}
        Err(other) => panic!("{label}: expected InvalidInput, got {other:?}"),
        Ok(_) => panic!("{label}: expected InvalidInput, got Ok"),
    }
}

fn assert_distance_bitwise_equal(first: &DistanceResult, second: &DistanceResult, label: &str) {
    assert_eq!(first.len(), second.len(), "{label}: length");
    assert_eq!(first.face_ids(), second.face_ids(), "{label}: face ids");
    assert_eq!(
        first.uvw().is_some(),
        second.uvw().is_some(),
        "{label}: uvw presence"
    );
    for index in 0..first.len() {
        assert_eq!(
            first.distances()[index].to_bits(),
            second.distances()[index].to_bits(),
            "{label}: distance {index}"
        );
        if let (Some(a), Some(b)) = (first.uvw(), second.uvw()) {
            for axis in 0..3 {
                assert_eq!(
                    a[index][axis].to_bits(),
                    b[index][axis].to_bits(),
                    "{label}: uvw {index} axis {axis}"
                );
            }
        }
    }
}

fn assert_ray_bitwise_equal(first: &RayTraceResult, second: &RayTraceResult, label: &str) {
    assert_eq!(first.len(), second.len(), "{label}: length");
    assert_eq!(first.face_ids(), second.face_ids(), "{label}: face ids");
    for index in 0..first.len() {
        assert_eq!(
            first.depths()[index].to_bits(),
            second.depths()[index].to_bits(),
            "{label}: depth {index}"
        );
        for axis in 0..3 {
            assert_eq!(
                first.positions()[index][axis].to_bits(),
                second.positions()[index][axis].to_bits(),
                "{label}: position {index} axis {axis}"
            );
        }
    }
}

fn assert_distance_results_parity(
    cpu: &DistanceResult,
    gpu: &DistanceResult,
    label: &str,
    signed: bool,
) {
    assert_eq!(cpu.len(), gpu.len(), "{label}: length");
    assert_eq!(cpu.face_ids(), gpu.face_ids(), "{label}: face ids");
    assert_eq!(
        cpu.uvw().is_some(),
        gpu.uvw().is_some(),
        "{label}: uvw presence"
    );
    for index in 0..cpu.len() {
        let label = format!("{label} point {index}");
        let cpu_distance = cpu.distances()[index];
        let gpu_distance = gpu.distances()[index];
        assert_close(gpu_distance, cpu_distance, &format!("{label} distance"));
        if signed && cpu_distance.abs() > 1e-3 {
            assert_eq!(
                gpu_distance.is_sign_negative(),
                cpu_distance.is_sign_negative(),
                "{label}: sign ({gpu_distance} vs {cpu_distance})"
            );
        }
        if let (Some(cpu_uvw), Some(gpu_uvw)) = (cpu.uvw(), gpu.uvw()) {
            assert_uvw_close(gpu_uvw[index], cpu_uvw[index], &format!("{label} uvw"));
        }
    }
}

fn assert_ray_results_parity(cpu: &RayTraceResult, gpu: &RayTraceResult, label: &str) {
    assert_eq!(cpu.len(), gpu.len(), "{label}: length");
    for index in 0..cpu.len() {
        let label = format!("{label} ray {index}");
        assert_eq!(
            cpu.face_ids()[index],
            gpu.face_ids()[index],
            "{label}: face id"
        );
        match cpu.face_ids()[index] {
            None => {
                assert_eq!(cpu.depths()[index], 1000.0, "{label}: CPU miss depth");
                assert_eq!(gpu.depths()[index], 1000.0, "{label}: GPU miss depth");
                assert_eq!(
                    cpu.positions()[index],
                    gpu.positions()[index],
                    "{label}: miss position"
                );
            }
            Some(_) => {
                assert_close(
                    gpu.depths()[index],
                    cpu.depths()[index],
                    &format!("{label} depth"),
                );
                for axis in 0..3 {
                    assert_close(
                        gpu.positions()[index][axis],
                        cpu.positions()[index][axis],
                        &format!("{label} position axis {axis}"),
                    );
                }
            }
        }
    }
}

fn origin_plus_miss(origin: [f32; 3], direction: [f32; 3]) -> [f32; 3] {
    [
        origin[0] + 1000.0 * direction[0],
        origin[1] + 1000.0 * direction[1],
        origin[2] + 1000.0 * direction[2],
    ]
}

// ---------------------------------------------------------------------------
// Brute-force reference used to cross-check the committed offline goldens.
// ---------------------------------------------------------------------------

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn f64_point(point: [f32; 3]) -> [f64; 3] {
    [
        f64::from(point[0]),
        f64::from(point[1]),
        f64::from(point[2]),
    ]
}

/// Closest point on triangle using the standard Ericson region algorithm in
/// `f64`, independent of the BVH and of the CPU query implementation.
fn brute_closest_point(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (add(a, scale(ab, v)), [1.0 - v, v, 0.0]);
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (add(a, scale(ac, w)), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (add(b, scale(sub(c, b), w)), [0.0, 1.0 - w, w]);
    }
    let denominator = va + vb + vc;
    let v = vb / denominator;
    let w = vc / denominator;
    (add(add(a, scale(ab, v)), scale(ac, w)), [1.0 - v - w, v, w])
}

fn brute_unsigned(mesh: &MeshData, point: [f32; 3]) -> (f64, u32, [f64; 3]) {
    let p = f64_point(point);
    let mut best_distance = f64::INFINITY;
    let mut best_face = u32::MAX;
    let mut best_uvw = [0.0; 3];
    for (face_id, face) in mesh.faces().iter().enumerate() {
        let a = f64_point(mesh.positions()[face[0] as usize]);
        let b = f64_point(mesh.positions()[face[1] as usize]);
        let c = f64_point(mesh.positions()[face[2] as usize]);
        let (closest, uvw) = brute_closest_point(p, a, b, c);
        let distance = dot(sub(p, closest), sub(p, closest)).sqrt();
        let face_id = face_id as u32;
        if distance < best_distance || (distance == best_distance && face_id < best_face) {
            best_distance = distance;
            best_face = face_id;
            best_uvw = uvw;
        }
    }
    (best_distance, best_face, best_uvw)
}

/// Distance and id of the closest face other than `skip_face`, used to prove
/// golden queries are not sitting on a tie or near-tie bisector.
fn brute_unsigned_second(mesh: &MeshData, point: [f32; 3], skip_face: u32) -> (f64, u32) {
    let p = f64_point(point);
    let mut best_distance = f64::INFINITY;
    let mut best_face = u32::MAX;
    for (face_id, face) in mesh.faces().iter().enumerate() {
        let face_id = face_id as u32;
        if face_id == skip_face {
            continue;
        }
        let a = f64_point(mesh.positions()[face[0] as usize]);
        let b = f64_point(mesh.positions()[face[1] as usize]);
        let c = f64_point(mesh.positions()[face[2] as usize]);
        let (closest, _) = brute_closest_point(p, a, b, c);
        let distance = dot(sub(p, closest), sub(p, closest)).sqrt();
        if distance < best_distance || (distance == best_distance && face_id < best_face) {
            best_distance = distance;
            best_face = face_id;
        }
    }
    (best_distance, best_face)
}

/// Independent analytic inside/outside reference for the closed golden meshes.
///
/// Cube is `[0, 1]^3`, tetra is `x, y, z >= 0, x + y + z <= 1`, and the torus
/// is the tube of radius `0.5` around the circle of radius `2.0` in `z = 0`.
fn analytic_inside_closed_mesh(mesh: &str, point: [f32; 3]) -> Option<bool> {
    let p = f64_point(point);
    match mesh {
        "cube.obj" => Some(p.iter().all(|&value| (0.0..=1.0).contains(&value))),
        "tetra.obj" => Some(p.iter().all(|&value| value >= 0.0) && p[0] + p[1] + p[2] <= 1.0),
        "torus.obj" => {
            let radial = p[0].hypot(p[1]);
            Some((radial - 2.0).powi(2) + p[2].powi(2) <= 0.25)
        }
        _ => None,
    }
}

/// Independent expected sign for signed golden cases: closed-mesh signs come
/// from the analytic inside test; the open square_with_hole sheet is expected
/// positive for the above-sheet Watertight case and both RayStab sides since
/// at least one of the 32 Fibonacci rays always misses.
fn expected_signed_negative(section: &str, mesh: &str, point: [f32; 3]) -> Option<bool> {
    if let Some(inside) = analytic_inside_closed_mesh(mesh, point) {
        return Some(inside);
    }
    match mesh {
        "square_with_hole.obj" if section == "raystab" => Some(false),
        "square_with_hole.obj" if point[2] > 0.0 => Some(false),
        _ => None,
    }
}

fn brute_ray(mesh: &MeshData, origin: [f32; 3], direction: [f32; 3]) -> (Option<u32>, f64) {
    let ro = f64_point(origin);
    let rd = f64_point(direction);
    let mut best_t = 1000.0f64;
    let mut best_face = None;
    for (face_id, face) in mesh.faces().iter().enumerate() {
        let a = f64_point(mesh.positions()[face[0] as usize]);
        let b = f64_point(mesh.positions()[face[1] as usize]);
        let c = f64_point(mesh.positions()[face[2] as usize]);
        let e1 = sub(b, a);
        let e2 = sub(c, a);
        let pvec = cross(rd, e2);
        let det = dot(e1, pvec);
        if det.abs() < 1e-12 {
            continue;
        }
        let inv = 1.0 / det;
        let tvec = sub(ro, a);
        let u = dot(tvec, pvec) * inv;
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let qvec = cross(tvec, e1);
        let v = dot(rd, qvec) * inv;
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = dot(e2, qvec) * inv;
        if t < 0.0 || t >= 1000.0 {
            continue;
        }
        let face_id = face_id as u32;
        if t < best_t || (t == best_t && best_face.is_none_or(|current: u32| face_id < current)) {
            best_t = t;
            best_face = Some(face_id);
        }
    }
    (best_face, best_t)
}

// ---------------------------------------------------------------------------
// Golden fixture and CPU parity
// ---------------------------------------------------------------------------

#[test]
fn golden_provenance_and_schema_are_pinned() {
    let path = m3_fixture_path("bvh_queries.json");
    let text =
        fs::read_to_string(&path).unwrap_or_else(|err| panic!("failed to read M3 fixture: {err}"));
    for token in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | ',' | '{' | '}' | '[' | ']' | '(' | ')' | ';' | '=' | '<' | '>'
            )
    }) {
        assert!(
            !token.starts_with('/'),
            "committed fixture must not contain an absolute POSIX path token: {token}"
        );
    }
    let bytes = text.as_bytes();
    for (index, window) in bytes.windows(3).enumerate() {
        let drive_absolute = window[0].is_ascii_alphabetic()
            && window[1] == b':'
            && matches!(window[2], b'/' | b'\\')
            && (index == 0 || !bytes[index - 1].is_ascii_alphanumeric());
        assert!(
            !drive_absolute,
            "committed fixture must not contain a Windows drive-absolute path"
        );
    }
    let root = load_m3_bvh_queries();
    assert_eq!(
        root["schema_version"].as_u64(),
        Some(1),
        "fixture schema_version"
    );
    let provenance = &root["provenance"];
    assert_eq!(
        provenance["cumesh_commit"].as_str(),
        Some("12289e1062f0603f2f0d0771b02e1395d247f26f"),
        "cumesh_commit"
    );
    assert_eq!(
        provenance["cubvh_commit"].as_str(),
        Some("ce92267a24ef6ad7d2c8ccbc2ae2c021a6597e70"),
        "cubvh_commit"
    );
    assert_eq!(
        provenance["cubvh_submodule_path"].as_str(),
        Some("WgMesh_refs/CuMesh/third_party/cubvh"),
        "cubvh_submodule_path"
    );
    let sources = provenance["source_files"]
        .as_array()
        .expect("provenance source_files");
    for required in [
        "cumesh/bvh.py",
        "third_party/cubvh/include/gpu/triangle.cuh",
        "third_party/cubvh/include/gpu/bounding_box.cuh",
        "third_party/cubvh/include/gpu/common.h",
        "third_party/cubvh/include/gpu/pcg32.h",
        "third_party/cubvh/src/bvh.cu",
    ] {
        assert!(
            sources.iter().any(|entry| entry.as_str() == Some(required)),
            "source_files missing {required}"
        );
    }
    let derivation = provenance["derivation"]
        .as_str()
        .expect("provenance derivation");
    assert!(
        derivation.contains("offline") && derivation.contains("No CUDA"),
        "derivation must document offline/no-CUDA provenance"
    );
    let notes = provenance["extension_notes"]
        .as_array()
        .expect("provenance extension_notes");
    let joined = notes
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join("\n");
    for needle in [
        "Lower original face id",
        "unbounded",
        "RayStab",
        "Watertight",
        "Morton heap",
        "padded leaves",
    ] {
        assert!(
            joined
                .to_ascii_lowercase()
                .contains(&needle.to_ascii_lowercase()),
            "extension_notes missing topic {needle}"
        );
    }
    assert!(
        root["face_id_convention"]
            .as_str()
            .is_some_and(|value| value.contains("0-based") && value.contains("null")),
        "face_id_convention"
    );
    for fixture in MESHES {
        let fixture_path = parity_common::fixture_path(fixture);
        assert!(
            fixture_path.is_file(),
            "golden references missing fixture {fixture}"
        );
    }
    let goldens = load_goldens();
    assert_eq!(goldens.unsigned.len(), 10, "unsigned case count");
    assert_eq!(goldens.watertight.len(), 10, "watertight case count");
    assert_eq!(goldens.raystab.len(), 8, "raystab case count");
    assert_eq!(goldens.rays.len(), 12, "ray case count");
    assert!(
        goldens.rays.iter().any(|case| case.hit) && goldens.rays.iter().any(|case| !case.hit),
        "ray cases need both hits and misses"
    );
    assert!(
        goldens
            .rays
            .iter()
            .filter(|case| !case.hit)
            .all(|case| case.face_id.is_none()
                && case.depth == 1000.0
                && case.position == origin_plus_miss(case.origin, case.direction)),
        "miss sentinels must be origin + 1000 * direction"
    );
    for case in goldens
        .unsigned
        .iter()
        .chain(goldens.watertight.iter())
        .chain(goldens.raystab.iter())
    {
        assert!(
            MESHES.contains(&case.mesh.as_str()),
            "{}: unknown fixture {}",
            case.id,
            case.mesh
        );
        assert!(case.point.iter().all(|value| value.is_finite()));
        assert!(case.distance.is_finite());
        assert!(case.uvw.iter().all(|value| value.is_finite()));
        let sum: f32 = case.uvw.iter().sum();
        assert!(
            (sum - 1.0).abs() <= 1e-4,
            "{}: golden uvw sum {sum}",
            case.id
        );
    }
    assert!(
        goldens
            .raystab
            .iter()
            .any(|case| case.mesh == "square_with_hole.obj" && case.distance > 0.0)
            && goldens
                .raystab
                .iter()
                .any(|case| case.mesh == "square_with_hole.obj" && case.point[2] < 0.0),
        "RayStab open-mesh positive cases must cover both sides"
    );
}

#[test]
fn golden_values_match_bruteforce_reference() {
    let goldens = load_goldens();
    for fixture in MESHES {
        let mesh = load_fixture(fixture);
        for (section, cases) in [
            ("unsigned", &goldens.unsigned),
            ("watertight", &goldens.watertight),
            ("raystab", &goldens.raystab),
        ] {
            for case in cases.iter().filter(|case| case.mesh == fixture) {
                let (distance, face_id, brute_uvw) = brute_unsigned(&mesh, case.point);
                let label = format!("{section}/{}", case.id);
                assert_eq!(
                    face_id, case.face_id,
                    "{label}: brute-force face_id mismatch"
                );
                let (second_distance, second_face) =
                    brute_unsigned_second(&mesh, case.point, face_id);
                assert_ne!(
                    second_face, face_id,
                    "{label}: second-best brute-force face must differ"
                );
                let best_sq = distance * distance;
                let gap_sq = second_distance * second_distance - best_sq;
                assert!(
                    gap_sq > 1e-5 && gap_sq > 1e-6 * best_sq.max(1.0),
                    "{label}: closest face {face_id} at {distance} lacks clear margin over second face {second_face} at {second_distance} (squared gap {gap_sq})"
                );
                assert!(
                    brute_uvw.iter().all(|&weight| weight > 1e-3),
                    "{label}: closest-point UVW {brute_uvw:?} must lie strictly inside the triangle"
                );
                assert!(
                    (distance - f64::from(case.distance.abs())).abs() <= 1e-4,
                    "{label}: brute-force distance {distance} vs golden {}",
                    case.distance.abs()
                );
                for axis in 0..3 {
                    assert!(
                        (brute_uvw[axis] - f64::from(case.uvw[axis])).abs() <= 1e-4,
                        "{label}: brute-force uvw axis {axis} {} vs golden {}",
                        brute_uvw[axis],
                        case.uvw[axis]
                    );
                }
                if section != "unsigned" {
                    let expected_negative = expected_signed_negative(section, fixture, case.point)
                        .unwrap_or_else(|| panic!("{label}: missing analytic sign oracle"));
                    assert_eq!(
                        case.distance.is_sign_negative(),
                        expected_negative,
                        "{label}: golden sign disagrees with analytic inside/outside expectation"
                    );
                }
                let face = mesh.faces()[face_id as usize];
                let mut reconstructed = [0.0f64; 3];
                for corner in 0..3 {
                    let vertex = f64_point(mesh.positions()[face[corner] as usize]);
                    for axis in 0..3 {
                        reconstructed[axis] += f64::from(case.uvw[corner]) * vertex[axis];
                    }
                }
                assert!(
                    reconstructed.iter().all(|value| value.is_finite()),
                    "{label}: reconstructed vertex must be finite"
                );
                let p = f64_point(case.point);
                let reconstruct_distance = dot(sub(p, reconstructed), sub(p, reconstructed)).sqrt();
                assert!(
                    (reconstruct_distance - f64::from(case.distance.abs())).abs() <= 1e-4,
                    "{label}: golden uvw implies distance {reconstruct_distance}, golden {}",
                    case.distance.abs()
                );
            }
        }
        for case in goldens.rays.iter().filter(|case| case.mesh == fixture) {
            let (face_id, depth) = brute_ray(&mesh, case.origin, case.direction);
            let label = format!("ray/{}", case.id);
            assert_eq!(face_id, case.face_id, "{label}: brute-force face_id");
            assert!(
                (depth - f64::from(case.depth)).abs() <= 1e-4,
                "{label}: brute-force depth {depth} vs golden {}",
                case.depth
            );
            let position = origin_plus_miss(case.origin, case.direction);
            let expected_position = if case.hit {
                [
                    case.origin[0] + case.depth * case.direction[0],
                    case.origin[1] + case.depth * case.direction[1],
                    case.origin[2] + case.depth * case.direction[2],
                ]
            } else {
                position
            };
            for axis in 0..3 {
                assert!(
                    (case.position[axis] - expected_position[axis]).abs() <= 1e-4,
                    "{label}: golden hit position inconsistent at axis {axis}"
                );
            }
        }
    }
}

#[test]
fn cpu_unsigned_golden_and_uvw_parity() {
    let goldens = load_goldens();
    let ctx = cpu_context();
    for fixture in MESHES {
        let data = load_fixture(fixture);
        let mut mesh = make_mesh(&ctx, fixture);
        for case in goldens.unsigned.iter().filter(|case| case.mesh == fixture) {
            let label = format!("cpu unsigned {}", case.id);
            let with_uvw = mesh
                .unsigned_distance(&[case.point], DistanceOptions::default().with_uvw(true))
                .unwrap_or_else(|err| panic!("{label}: query failed: {err}"));
            assert_cpu_stats(with_uvw.stats(), &label);
            assert_eq!(with_uvw.len(), 1, "{label}: length");
            assert_eq!(with_uvw.face_ids(), &[case.face_id], "{label}: face");
            assert_close(with_uvw.distances()[0], case.distance, &label);
            let uvw = with_uvw.uvw().expect("uvw requested");
            assert_uvw_close(uvw[0], case.uvw, &format!("{label} uvw"));
            assert_close(
                reconstructed_distance(&data, case.face_id, uvw[0], case.point),
                case.distance,
                &format!("{label} uvw reconstruction"),
            );

            let without_uvw = mesh
                .unsigned_distance(&[case.point], DistanceOptions::default())
                .unwrap_or_else(|err| panic!("{label} no-uvw: query failed: {err}"));
            assert_cpu_stats(without_uvw.stats(), &format!("{label} no-uvw"));
            assert_eq!(without_uvw.len(), 1);
            assert_eq!(without_uvw.face_ids(), &[case.face_id]);
            assert_close(without_uvw.distances()[0], case.distance, &label);
            assert!(
                without_uvw.uvw().is_none(),
                "{label}: uvw must be omitted when not requested"
            );
        }
    }
}

#[test]
fn cpu_signed_watertight_golden_parity() {
    let goldens = load_goldens();
    let ctx = cpu_context();
    for fixture in MESHES {
        let mut mesh = make_mesh(&ctx, fixture);
        for case in goldens
            .watertight
            .iter()
            .filter(|case| case.mesh == fixture)
        {
            let label = format!("cpu watertight {}", case.id);
            let result = mesh
                .signed_distance(
                    &[case.point],
                    SignedDistanceOptions::default().with_uvw(true),
                )
                .unwrap_or_else(|err| panic!("{label}: query failed: {err}"));
            assert_cpu_stats(result.stats(), &label);
            assert_eq!(result.len(), 1);
            assert_eq!(result.face_ids(), &[case.face_id], "{label}: face");
            assert_signed_close(result.distances()[0], case.distance, &label);
            let uvw = result.uvw().expect("uvw requested");
            assert_uvw_close(uvw[0], case.uvw, &format!("{label} uvw"));
        }
    }
}

#[test]
fn cpu_signed_raystab_golden_parity() {
    let goldens = load_goldens();
    let ctx = cpu_context();
    for fixture in MESHES {
        let mut mesh = make_mesh(&ctx, fixture);
        for case in goldens.raystab.iter().filter(|case| case.mesh == fixture) {
            let label = format!("cpu raystab {}", case.id);
            let result = mesh
                .signed_distance(
                    &[case.point],
                    SignedDistanceOptions::default()
                        .with_mode(SignedDistanceMode::RayStab)
                        .with_uvw(true),
                )
                .unwrap_or_else(|err| panic!("{label}: query failed: {err}"));
            assert_cpu_stats(result.stats(), &label);
            assert_eq!(result.len(), 1);
            assert_eq!(result.face_ids(), &[case.face_id], "{label}: face");
            assert_signed_close(result.distances()[0], case.distance, &label);
            let uvw = result.uvw().expect("uvw requested");
            assert_uvw_close(uvw[0], case.uvw, &format!("{label} uvw"));
        }
    }
}

#[test]
fn cpu_ray_golden_hits_misses_two_sided_and_axis_parallel() {
    let goldens = load_goldens();
    let ctx = cpu_context();
    let mut saw_two_sided = false;
    let mut saw_axis_parallel = false;
    let mut saw_open_hit = false;
    let mut saw_open_miss = false;
    for fixture in MESHES {
        let mut mesh = make_mesh(&ctx, fixture);
        for case in goldens.rays.iter().filter(|case| case.mesh == fixture) {
            let label = format!("cpu ray {}", case.id);
            let result = mesh
                .ray_trace(&[case.origin], &[case.direction])
                .unwrap_or_else(|err| panic!("{label}: query failed: {err}"));
            assert_cpu_stats(result.stats(), &label);
            assert_eq!(result.len(), 1);
            assert_eq!(result.face_ids()[0], case.face_id, "{label}: face");
            if let Some(face_id) = case.face_id {
                assert_eq!(result.face_ids()[0], Some(face_id));
                assert_close(result.depths()[0], case.depth, &format!("{label} depth"));
                for (axis, (got, want)) in result.positions()[0]
                    .iter()
                    .zip(case.position.iter())
                    .enumerate()
                {
                    assert_close(*got, *want, &format!("{label} position axis {axis}"));
                }
                if case.id.contains("back_side") {
                    saw_two_sided = true;
                }
                if case.id.contains("axis_parallel") {
                    saw_axis_parallel = true;
                }
                if fixture == "square_with_hole.obj" {
                    saw_open_hit = true;
                }
            } else {
                assert_eq!(result.face_ids()[0], None, "{label}: miss face");
                assert_eq!(result.depths()[0], 1000.0, "{label}: miss depth");
                assert_eq!(
                    result.positions()[0],
                    origin_plus_miss(case.origin, case.direction),
                    "{label}: miss position"
                );
                if fixture == "square_with_hole.obj" {
                    saw_open_miss = true;
                }
            }
        }
    }
    assert!(saw_two_sided, "golden needs a back-side (two-sided) hit");
    assert!(saw_axis_parallel, "golden needs axis-parallel rays");
    assert!(
        saw_open_hit && saw_open_miss,
        "golden needs open-sheet hit/miss"
    );
}

// ---------------------------------------------------------------------------
// GPU golden parity and CPU/GPU differential
// ---------------------------------------------------------------------------

#[test]
fn gpu_golden_distance_parity_covers_unsigned_and_signed_modes() {
    let goldens = load_goldens();
    let Some(ctx) = gpu_context() else {
        return;
    };
    for fixture in MESHES {
        let unsigned_cases: Vec<&DistanceCase> = goldens
            .unsigned
            .iter()
            .filter(|case| case.mesh == fixture)
            .collect();
        let watertight_cases: Vec<&DistanceCase> = goldens
            .watertight
            .iter()
            .filter(|case| case.mesh == fixture)
            .collect();
        let raystab_cases: Vec<&DistanceCase> = goldens
            .raystab
            .iter()
            .filter(|case| case.mesh == fixture)
            .collect();
        let data = load_fixture(fixture);
        let mut mesh = make_mesh(&ctx, fixture);

        let points: Vec<[f32; 3]> = unsigned_cases.iter().map(|case| case.point).collect();
        let unsigned = mesh
            .unsigned_distance(&points, DistanceOptions::default().with_uvw(true))
            .unwrap_or_else(|err| panic!("gpu unsigned {fixture}: failed: {err}"));
        assert_gpu_stats(
            &ctx,
            unsigned.stats(),
            &format!("gpu unsigned golden {fixture}"),
            true,
        );
        assert!(
            unsigned.stats().stages() > 1 && unsigned.stats().dispatches() > 1,
            "gpu unsigned {fixture}: first query must include lazy BVH build stats"
        );
        for (index, case) in unsigned_cases.iter().enumerate() {
            let label = format!("gpu unsigned golden {} / {fixture}", case.id);
            assert_eq!(unsigned.face_ids()[index], case.face_id, "{label}: face");
            assert_close(unsigned.distances()[index], case.distance, &label);
            let uvw = unsigned.uvw().expect("uvw requested");
            assert_uvw_close(uvw[index], case.uvw, &format!("{label} uvw"));
            assert_close(
                reconstructed_distance(&data, case.face_id, uvw[index], case.point),
                case.distance,
                &format!("{label} uvw reconstruction"),
            );
        }
        let no_uvw = mesh
            .unsigned_distance(&points, DistanceOptions::default())
            .unwrap_or_else(|err| panic!("gpu unsigned no-uvw {fixture}: failed: {err}"));
        assert_gpu_stats(
            &ctx,
            no_uvw.stats(),
            &format!("gpu unsigned golden no-uvw {fixture}"),
            true,
        );
        assert!(
            no_uvw.uvw().is_none(),
            "uvw must be absent when not requested"
        );
        for (index, case) in unsigned_cases.iter().enumerate() {
            assert_eq!(no_uvw.face_ids()[index], case.face_id);
            assert_close(no_uvw.distances()[index], case.distance, &case.id);
        }

        let points: Vec<[f32; 3]> = watertight_cases.iter().map(|case| case.point).collect();
        let watertight = mesh
            .signed_distance(&points, SignedDistanceOptions::default().with_uvw(true))
            .unwrap_or_else(|err| panic!("gpu watertight {fixture}: failed: {err}"));
        assert_gpu_stats(
            &ctx,
            watertight.stats(),
            &format!("gpu watertight golden {fixture}"),
            true,
        );
        for (index, case) in watertight_cases.iter().enumerate() {
            let label = format!("gpu watertight golden {} / {fixture}", case.id);
            assert_eq!(watertight.face_ids()[index], case.face_id, "{label}: face");
            assert_signed_close(watertight.distances()[index], case.distance, &label);
            let uvw = watertight.uvw().expect("uvw requested");
            assert_uvw_close(uvw[index], case.uvw, &format!("{label} uvw"));
        }

        let points: Vec<[f32; 3]> = raystab_cases.iter().map(|case| case.point).collect();
        let raystab = mesh
            .signed_distance(
                &points,
                SignedDistanceOptions::default()
                    .with_mode(SignedDistanceMode::RayStab)
                    .with_uvw(true),
            )
            .unwrap_or_else(|err| panic!("gpu raystab {fixture}: failed: {err}"));
        assert_gpu_stats(
            &ctx,
            raystab.stats(),
            &format!("gpu raystab golden {fixture}"),
            true,
        );
        for (index, case) in raystab_cases.iter().enumerate() {
            let label = format!("gpu raystab golden {} / {fixture}", case.id);
            assert_eq!(raystab.face_ids()[index], case.face_id, "{label}: face");
            assert_signed_close(raystab.distances()[index], case.distance, &label);
            let uvw = raystab.uvw().expect("uvw requested");
            assert_uvw_close(uvw[index], case.uvw, &format!("{label} uvw"));
        }
    }
}

#[test]
fn gpu_golden_ray_parity_includes_two_sided_hits_and_misses() {
    let goldens = load_goldens();
    let Some(ctx) = gpu_context() else {
        return;
    };
    for fixture in MESHES {
        let cases: Vec<&RayCase> = goldens
            .rays
            .iter()
            .filter(|case| case.mesh == fixture)
            .collect();
        let origins: Vec<[f32; 3]> = cases.iter().map(|case| case.origin).collect();
        let directions: Vec<[f32; 3]> = cases.iter().map(|case| case.direction).collect();
        let mut mesh = make_mesh(&ctx, fixture);
        let result = mesh
            .ray_trace(&origins, &directions)
            .unwrap_or_else(|err| panic!("gpu ray golden {fixture}: failed: {err}"));
        assert_gpu_stats(
            &ctx,
            result.stats(),
            &format!("gpu ray golden {fixture}"),
            true,
        );
        assert!(
            result.stats().stages() > 1 && result.stats().dispatches() > 1,
            "gpu ray {fixture}: first query must include lazy BVH build stats"
        );
        for (index, case) in cases.iter().enumerate() {
            let label = format!("gpu ray golden {} / {fixture}", case.id);
            assert_eq!(result.face_ids()[index], case.face_id, "{label}: face");
            if case.hit {
                assert_close(
                    result.depths()[index],
                    case.depth,
                    &format!("{label} depth"),
                );
                for (axis, (got, want)) in result.positions()[index]
                    .iter()
                    .zip(case.position.iter())
                    .enumerate()
                {
                    assert_close(*got, *want, &format!("{label} position axis {axis}"));
                }
            } else {
                assert_eq!(result.face_ids()[index], None, "{label}: miss face");
                assert_eq!(result.depths()[index], 1000.0, "{label}: miss depth");
                assert_eq!(
                    result.positions()[index],
                    origin_plus_miss(case.origin, case.direction),
                    "{label}: miss position"
                );
            }
        }
    }
}

#[test]
fn cpu_gpu_differential_extra_queries_on_cube_tetra_torus() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cpu_ctx = cpu_context();
    let distance_cases: [(&str, Vec<[f32; 3]>); 3] = [
        (
            "cube.obj",
            vec![
                [0.2, 0.6, 0.7],
                [0.15, 0.3, 0.85],
                [2.0, 2.0, 2.0],
                [1.5, 0.3, 0.7],
                [-0.3, 0.4, 0.5],
            ],
        ),
        (
            "tetra.obj",
            vec![
                [0.05, 0.1, 0.12],
                [0.08, 0.15, 0.2],
                [0.5, 0.2, 0.1],
                [2.0, 2.0, 2.0],
                [-0.4, 0.2, 0.2],
            ],
        ),
        (
            "torus.obj",
            vec![
                [1.8, 0.4, 0.15],
                [0.3, 0.2, 0.4],
                [2.1, 0.3, 0.1],
                [2.3, 0.05, 0.45],
                [0.1, 0.1, 0.1],
            ],
        ),
    ];
    let ray_cases: [RayDataset; 3] = [
        (
            "cube.obj",
            vec![
                [0.25, 0.6, 2.0],
                [0.5, 0.5, 0.5],
                [2.0, 2.0, 2.0],
                [-1.0, 0.25, 0.6],
                [0.25, -1.0, 0.6],
                [0.25, 0.6, -1.0],
                [2.5, 2.2, 2.1],
            ],
            vec![
                [0.0, 0.0, -1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [-1.0, -1.05, -0.95],
            ],
            vec![true, true, false, true, true, true, true],
        ),
        (
            "tetra.obj",
            vec![
                [0.1, 0.1, 2.0],
                [2.0, 0.2, 0.2],
                [0.2, 2.0, 0.2],
                [0.2, 0.2, 2.0],
                [0.1, 0.1, 0.1],
                [2.0, 2.0, 2.0],
            ],
            vec![
                [0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            vec![true, true, true, true, true, false],
        ),
        (
            "torus.obj",
            vec![
                [2.1, 0.1, 3.0],
                [0.0, 0.1, 0.0],
                [2.2, 0.1, 2.0],
                [0.0, 0.0, 2.0],
                [10.0, 10.0, 10.0],
            ],
            vec![
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
            ],
            vec![true, true, true, false, false],
        ),
    ];

    for (fixture, points) in &distance_cases {
        let mut cpu_mesh = make_mesh(&cpu_ctx, fixture);
        let mut gpu_mesh = make_mesh(&ctx, fixture);
        for options in [
            DistanceOptions::default(),
            DistanceOptions::default().with_uvw(true),
        ] {
            let cpu = cpu_mesh
                .unsigned_distance(points, options)
                .unwrap_or_else(|err| panic!("cpu unsigned {fixture}: failed: {err}"));
            let gpu = gpu_mesh
                .unsigned_distance(points, options)
                .unwrap_or_else(|err| panic!("gpu unsigned {fixture}: failed: {err}"));
            assert_cpu_stats(cpu.stats(), &format!("cpu unsigned {fixture}"));
            assert_gpu_stats(&ctx, gpu.stats(), &format!("gpu unsigned {fixture}"), true);
            assert_distance_results_parity(
                &cpu,
                &gpu,
                &format!("unsigned {fixture} {options:?}"),
                false,
            );
        }
        for options in [
            SignedDistanceOptions::default(),
            SignedDistanceOptions::default().with_uvw(true),
            SignedDistanceOptions::default()
                .with_mode(SignedDistanceMode::RayStab)
                .with_uvw(true),
        ] {
            let cpu = cpu_mesh
                .signed_distance(points, options)
                .unwrap_or_else(|err| panic!("cpu signed {fixture}: failed: {err}"));
            let gpu = gpu_mesh
                .signed_distance(points, options)
                .unwrap_or_else(|err| panic!("gpu signed {fixture}: failed: {err}"));
            assert_cpu_stats(cpu.stats(), &format!("cpu signed {fixture}"));
            assert_gpu_stats(&ctx, gpu.stats(), &format!("gpu signed {fixture}"), true);
            assert_distance_results_parity(
                &cpu,
                &gpu,
                &format!("signed {fixture} {options:?}"),
                true,
            );
        }
    }

    for (fixture, origins, directions, expected_hits) in &ray_cases {
        let mut cpu_mesh = make_mesh(&cpu_ctx, fixture);
        let mut gpu_mesh = make_mesh(&ctx, fixture);
        let cpu = cpu_mesh
            .ray_trace(origins, directions)
            .unwrap_or_else(|err| panic!("cpu ray {fixture}: failed: {err}"));
        let gpu = gpu_mesh
            .ray_trace(origins, directions)
            .unwrap_or_else(|err| panic!("gpu ray {fixture}: failed: {err}"));
        assert_cpu_stats(cpu.stats(), &format!("cpu ray {fixture}"));
        assert_gpu_stats(&ctx, gpu.stats(), &format!("gpu ray {fixture}"), true);
        for (index, expected) in expected_hits.iter().enumerate() {
            assert_eq!(
                cpu.face_ids()[index].is_some(),
                *expected,
                "{fixture}: cpu ray {index} hit expectation"
            );
        }
        assert_ray_results_parity(&cpu, &gpu, &format!("ray {fixture}"));
    }
}

// ---------------------------------------------------------------------------
// Deterministic tie, signed-zero, degenerate, padded-leaf and hostile cases
// ---------------------------------------------------------------------------

fn cross_leaf_tie_mesh() -> MeshData {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<[u32; 3]> = Vec::new();
    let mut push = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        let base = positions.len() as u32;
        positions.extend([a, b, c]);
        faces.push([base, base + 1, base + 2]);
    };
    // Face 0 sits on the +x side (higher Morton code), face 1 on -x (lower).
    push([1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]);
    push([-1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]);
    // Seven fillers at y = -10 mirror crates/wgmesh-gpu/tests/bvh_distance.rs
    // cross_leaf_equal_distance_tie_keeps_lower_face_id: 9 faces give
    // P = next_power_of_two(ceil(9 / 4)) = 4 leaves of 4 slots. The seven
    // fillers sort ranks 0..6, face 1 (x = -1) sorts rank 7 in leaf 1
    // (slots 4..7), and face 0 (x = +1) sorts rank 8 in leaf 2 (slots 8..11).
    // The tied faces are therefore in different leaves; the lower-level test
    // asserts pos1 < pos0 and pos1 / 4 != pos0 / 4 for this exact layout.
    for index in 0..7u32 {
        let center_x = -1.0 + index as f32 * 0.25;
        push(
            [center_x, -10.0, 0.2],
            [center_x + 0.15, -10.0, 0.2],
            [center_x, -10.0, 0.35],
        );
    }
    MeshData::new(positions, faces).expect("cross-leaf tie mesh")
}

fn equal_t_mesh(include_fillers: bool) -> MeshData {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<[u32; 3]> = Vec::new();
    let mut push = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        let base = positions.len() as u32;
        positions.extend([a, b, c]);
        faces.push([base, base + 1, base + 2]);
    };
    // Face 0 has the larger centroid x (higher Morton code); face 1 is the
    // lower-id competitor with a smaller centroid x. Both contain the ray
    // intersection point (1.2, 0.4, 0.0) at t = 1.
    push([1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.0, 2.0, 0.0]);
    push([0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]);
    if include_fillers {
        for sign in [1.0f32, -1.0] {
            let z = 100.0 * sign;
            push([0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z]);
            push([2.0, 0.0, z], [3.0, 0.0, z], [2.0, 1.0, z]);
            push([4.0, 0.0, z], [5.0, 0.0, z], [4.0, 1.0, z]);
            push([6.0, 0.0, z], [7.0, 0.0, z], [6.0, 1.0, z]);
        }
    }
    MeshData::new(positions, faces).expect("equal-t tie mesh")
}

#[test]
fn facade_cross_leaf_equal_distance_tie_selects_lower_face_id() {
    let data = cross_leaf_tie_mesh();
    assert_eq!(data.num_faces(), 9, "cross-leaf tie mesh face count");
    let point = [0.0, 0.25, 0.25];
    let cpu_ctx = cpu_context();
    let mut cpu_mesh = Mesh::from_mesh_data(&cpu_ctx, data.clone()).expect("cpu tie mesh");
    let cpu = cpu_mesh
        .unsigned_distance(&[point], DistanceOptions::default().with_uvw(true))
        .expect("cpu tie query");
    assert_cpu_stats(cpu.stats(), "cpu cross-leaf tie");
    assert_eq!(cpu.face_ids(), &[0], "cpu cross-leaf tie face");
    assert_close(cpu.distances()[0], 1.0, "cpu cross-leaf tie distance");
    let (brute_distance, brute_face, _) = brute_unsigned(&data, point);
    assert_eq!(brute_face, 0, "brute-force tie lower face id");
    assert!((brute_distance - 1.0).abs() <= 1e-6);

    if let Some(ctx) = gpu_context() {
        let mut gpu_mesh = Mesh::from_mesh_data(&ctx, data).expect("gpu tie mesh");
        let gpu = gpu_mesh
            .unsigned_distance(&[point], DistanceOptions::default().with_uvw(true))
            .expect("gpu tie query");
        assert_gpu_stats(&ctx, gpu.stats(), "gpu cross-leaf tie", true);
        assert_eq!(gpu.face_ids(), &[0], "gpu cross-leaf tie face");
        assert_close(gpu.distances()[0], 1.0, "gpu cross-leaf tie distance");
        let repeat = gpu_mesh
            .unsigned_distance(&[point], DistanceOptions::default().with_uvw(true))
            .expect("gpu cross-leaf tie repeat");
        assert_distance_bitwise_equal(&gpu, &repeat, "gpu cross-leaf tie repeat");
    }
}

#[test]
fn facade_equal_t_ray_tie_selects_lower_face_id() {
    let origin = [1.2, 0.4, 1.0];
    let direction = [0.0, 0.0, -1.0];
    let cpu_ctx = cpu_context();

    // Each triangle alone hits the ray at t = 1, so the tie is genuine.
    let single_face0 = MeshData::new(
        vec![[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.0, 2.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .expect("single face0");
    let single_face1 = MeshData::new(
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .expect("single face1");
    for (label, data) in [("alone face0", single_face0), ("alone face1", single_face1)] {
        let mut mesh = Mesh::from_mesh_data(&cpu_ctx, data).expect("single mesh");
        let result = mesh
            .ray_trace(&[origin], &[direction])
            .unwrap_or_else(|err| panic!("{label}: failed: {err}"));
        assert_eq!(result.face_ids(), &[Some(0)], "{label}: hit face");
        assert_close(result.depths()[0], 1.0, &format!("{label}: depth"));
    }
    let data = equal_t_mesh(true);

    let mut cpu_mesh = Mesh::from_mesh_data(&cpu_ctx, data.clone()).expect("cpu equal-t mesh");
    let cpu = cpu_mesh
        .ray_trace(&[origin], &[direction])
        .expect("cpu equal-t ray");
    assert_cpu_stats(cpu.stats(), "cpu equal-t tie");
    assert_eq!(cpu.face_ids(), &[Some(0)], "cpu equal-t tie face");
    assert_close(cpu.depths()[0], 1.0, "cpu equal-t tie depth");
    for axis in 0..3 {
        assert_close(
            cpu.positions()[0][axis],
            [1.2, 0.4, 0.0][axis],
            &format!("cpu equal-t position axis {axis}"),
        );
    }
    let (brute_face, brute_depth) = brute_ray(&data, origin, direction);
    assert_eq!(brute_face, Some(0), "brute equal-t lower face id");
    assert!((brute_depth - 1.0).abs() <= 1e-6);

    if let Some(ctx) = gpu_context() {
        let mut gpu_mesh = Mesh::from_mesh_data(&ctx, data).expect("gpu equal-t mesh");
        let gpu = gpu_mesh
            .ray_trace(&[origin], &[direction])
            .expect("gpu equal-t ray");
        assert_gpu_stats(&ctx, gpu.stats(), "gpu equal-t tie", true);
        assert_eq!(gpu.face_ids(), &[Some(0)], "gpu equal-t tie face");
        assert_close(gpu.depths()[0], 1.0, "gpu equal-t tie depth");
        let repeat = gpu_mesh
            .ray_trace(&[origin], &[direction])
            .expect("gpu equal-t repeat");
        assert_ray_bitwise_equal(&gpu, &repeat, "gpu equal-t repeat");
    }
}

#[test]
fn signed_zero_sign_bits_and_degenerate_no_normal_fallback() {
    let cpu_ctx = cpu_context();
    let triangle = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let zero_points = [[0.25, 0.25, 0.0], [-0.0, -0.0, -0.0]];

    let mut cpu_triangle = parity_common::mesh_from(&cpu_ctx, &triangle, &[0, 1, 2]);
    let cpu_zero = cpu_triangle
        .signed_distance(&zero_points, SignedDistanceOptions::default())
        .expect("cpu signed zero");
    assert_cpu_stats(cpu_zero.stats(), "cpu signed zero");
    assert_eq!(cpu_zero.distances()[0].to_bits(), 0x0000_0000);
    assert_eq!(cpu_zero.distances()[1].to_bits(), 0x8000_0000);
    assert_eq!(cpu_zero.distances()[0].abs(), 0.0);
    assert_eq!(cpu_zero.distances()[1].abs(), 0.0);

    if let Some(ctx) = gpu_context() {
        let mut gpu_triangle = parity_common::mesh_from(&ctx, &triangle, &[0, 1, 2]);
        let gpu_zero = gpu_triangle
            .signed_distance(&zero_points, SignedDistanceOptions::default())
            .expect("gpu signed zero");
        assert_gpu_stats(&ctx, gpu_zero.stats(), "gpu signed zero", true);
        assert_eq!(gpu_zero.face_ids(), cpu_zero.face_ids());
        for index in 0..zero_points.len() {
            assert_eq!(
                gpu_zero.distances()[index].to_bits(),
                cpu_zero.distances()[index].to_bits(),
                "signed-zero bits point {index}"
            );
        }
    }

    let degenerate_meshes: [(&str, [f32; 9], f32); 2] = [
        (
            "collinear",
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            3.0f32.sqrt(),
        ),
        (
            "repeated",
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            0.03f32.sqrt(),
        ),
    ];
    for (name, vertices, expected_distance) in degenerate_meshes {
        let point = [-1.0, -1.0, -1.0];
        let point = if name == "repeated" {
            [0.4, 0.4, 0.4]
        } else {
            point
        };
        for options in [
            SignedDistanceOptions::default(),
            SignedDistanceOptions::default().with_mode(SignedDistanceMode::RayStab),
        ] {
            let mut cpu_mesh = parity_common::mesh_from(&cpu_ctx, &vertices, &[0, 1, 2]);
            let cpu = cpu_mesh
                .signed_distance(&[point], options)
                .unwrap_or_else(|err| panic!("cpu degenerate {name}: failed: {err}"));
            assert_cpu_stats(cpu.stats(), &format!("cpu degenerate {name}"));
            assert_eq!(cpu.face_ids(), &[0], "{name}: face");
            assert_eq!(
                cpu.distances()[0].to_bits() & 0x8000_0000,
                0,
                "{name}: degenerate fallback must be positive"
            );
            assert_close(cpu.distances()[0], expected_distance, name);

            if let Some(ctx) = gpu_context() {
                let mut gpu_mesh = parity_common::mesh_from(&ctx, &vertices, &[0, 1, 2]);
                let gpu = gpu_mesh
                    .signed_distance(&[point], options)
                    .unwrap_or_else(|err| panic!("gpu degenerate {name}: failed: {err}"));
                assert_gpu_stats(&ctx, gpu.stats(), &format!("gpu degenerate {name}"), true);
                assert_eq!(gpu.face_ids(), &[0], "gpu {name}: face");
                assert_eq!(
                    gpu.distances()[0].to_bits() & 0x8000_0000,
                    0,
                    "gpu {name}: degenerate fallback must be positive"
                );
                assert_close(
                    gpu.distances()[0],
                    cpu.distances()[0],
                    &format!("gpu {name}"),
                );
            }
        }
    }
}

fn strip_mesh(face_count: u32) -> MeshData {
    let mut positions = Vec::with_capacity(face_count as usize * 3);
    let mut faces = Vec::with_capacity(face_count as usize);
    for index in 0..face_count {
        let x = index as f32;
        let base = positions.len() as u32;
        positions.push([x, 0.0, 0.0]);
        positions.push([x + 1.0, 0.0, 0.0]);
        positions.push([x, 1.0, 0.0]);
        faces.push([base, base + 1, base + 2]);
    }
    MeshData::new(positions, faces).expect("strip mesh")
}

fn run_padded_leaf_case(face_count: u32, indices: &[u32]) {
    let data = strip_mesh(face_count);
    let points: Vec<[f32; 3]> = indices
        .iter()
        .map(|&index| [index as f32 + 0.2, 0.2, 0.5])
        .collect();
    let below_points: Vec<[f32; 3]> = indices
        .iter()
        .map(|&index| [index as f32 + 0.2, 0.2, -0.5])
        .collect();
    let far_points = [[face_count as f32 + 10.0, 0.5, 0.5]];
    let origins: Vec<[f32; 3]> = indices
        .iter()
        .map(|&index| [index as f32 + 0.2, 0.2, 1.0])
        .collect();
    let directions = vec![[0.0, 0.0, -1.0]; origins.len()];
    let miss_origin = [[face_count as f32 + 10.0, 0.2, 1.0]];

    let cpu_ctx = cpu_context();
    let mut cpu_mesh = Mesh::from_mesh_data(&cpu_ctx, data.clone()).expect("cpu strip mesh");
    let cpu_unsigned = cpu_mesh
        .unsigned_distance(&points, DistanceOptions::default().with_uvw(true))
        .expect("cpu strip unsigned");
    let cpu_far = cpu_mesh
        .unsigned_distance(&far_points, DistanceOptions::default())
        .expect("cpu strip far");
    let cpu_watertight = cpu_mesh
        .signed_distance(&points, SignedDistanceOptions::default())
        .expect("cpu strip watertight above");
    let cpu_below = cpu_mesh
        .signed_distance(&below_points, SignedDistanceOptions::default())
        .expect("cpu strip watertight below");
    let cpu_ray = cpu_mesh
        .ray_trace(&origins, &directions)
        .expect("cpu strip ray");
    let cpu_miss = cpu_mesh
        .ray_trace(&miss_origin, &[[0.0, 0.0, -1.0]])
        .expect("cpu strip miss ray");
    assert_cpu_stats(cpu_unsigned.stats(), "cpu strip unsigned");

    let expected_faces: Vec<u32> = indices.to_vec();
    assert_eq!(cpu_unsigned.face_ids(), expected_faces.as_slice());
    assert_eq!(cpu_far.face_ids(), &[face_count - 1]);
    assert_eq!(cpu_watertight.face_ids(), expected_faces.as_slice());
    assert_eq!(cpu_below.face_ids(), expected_faces.as_slice());
    assert_eq!(
        cpu_ray.face_ids(),
        expected_faces
            .iter()
            .copied()
            .map(Some)
            .collect::<Vec<_>>()
            .as_slice()
    );
    assert_eq!(cpu_miss.face_ids(), &[None]);
    assert_eq!(cpu_miss.depths(), &[1000.0]);
    for (index, face_id) in expected_faces.iter().enumerate() {
        assert_eq!(cpu_unsigned.face_ids()[index], *face_id);
        assert_close(cpu_unsigned.distances()[index], 0.5, "strip unsigned");
        assert_signed_close(
            cpu_watertight.distances()[index],
            0.5,
            "strip watertight above",
        );
        assert_signed_close(cpu_below.distances()[index], -0.5, "strip watertight below");
        assert_close(cpu_ray.depths()[index], 1.0, "strip ray depth");
    }
    for &face_id in cpu_unsigned.face_ids() {
        assert!(face_id < face_count, "padded sentinel face id leaked");
    }

    if let Some(ctx) = gpu_context() {
        let mut gpu_mesh = Mesh::from_mesh_data(&ctx, data).expect("gpu strip mesh");
        let gpu_unsigned = gpu_mesh
            .unsigned_distance(&points, DistanceOptions::default().with_uvw(true))
            .expect("gpu strip unsigned");
        assert_gpu_stats(&ctx, gpu_unsigned.stats(), "gpu strip unsigned", true);
        let gpu_far = gpu_mesh
            .unsigned_distance(&far_points, DistanceOptions::default())
            .expect("gpu strip far");
        let gpu_watertight = gpu_mesh
            .signed_distance(&points, SignedDistanceOptions::default())
            .expect("gpu strip watertight above");
        let gpu_below = gpu_mesh
            .signed_distance(&below_points, SignedDistanceOptions::default())
            .expect("gpu strip watertight below");
        let gpu_ray = gpu_mesh
            .ray_trace(&origins, &directions)
            .expect("gpu strip ray");
        let gpu_miss = gpu_mesh
            .ray_trace(&miss_origin, &[[0.0, 0.0, -1.0]])
            .expect("gpu strip miss ray");
        assert_distance_results_parity(&cpu_unsigned, &gpu_unsigned, "strip unsigned", false);
        assert_distance_results_parity(&cpu_far, &gpu_far, "strip far", false);
        assert_distance_results_parity(
            &cpu_watertight,
            &gpu_watertight,
            "strip watertight above",
            true,
        );
        assert_distance_results_parity(&cpu_below, &gpu_below, "strip watertight below", true);
        assert_ray_results_parity(&cpu_ray, &gpu_ray, "strip ray");
        assert_ray_results_parity(&cpu_miss, &gpu_miss, "strip miss");
        for &face_id in gpu_unsigned.face_ids() {
            assert!(face_id < face_count, "gpu padded sentinel face id leaked");
        }
    }
}

#[test]
fn padded_leaf_f9_only_returns_real_face_ids() {
    run_padded_leaf_case(9, &[0, 4, 8]);
}

#[test]
fn padded_leaf_f65_only_returns_real_face_ids() {
    run_padded_leaf_case(65, &[0, 4, 8, 12, 63, 64]);
}

#[test]
fn hostile_ray_inputs_rejected_and_finite_boundary_accepted() {
    let cpu_ctx = cpu_context();
    let bad_inputs: [BadRayInput; 10] = [
        ("length mismatch", vec![[0.0; 3]], vec![]),
        (
            "nan origin",
            vec![[f32::NAN, 0.0, 0.0]],
            vec![[1.0, 0.0, 0.0]],
        ),
        (
            "inf origin",
            vec![[0.0, f32::INFINITY, 0.0]],
            vec![[1.0, 0.0, 0.0]],
        ),
        ("nan direction", vec![[0.0; 3]], vec![[f32::NAN, 0.0, 0.0]]),
        ("zero direction", vec![[0.0; 3]], vec![[0.0; 3]]),
        (
            "max origin",
            vec![[f32::MAX, 0.0, 0.0]],
            vec![[1.0, 0.0, 0.0]],
        ),
        (
            "negative max origin",
            vec![[-f32::MAX, 0.0, 0.0]],
            vec![[-1.0, 0.0, 0.0]],
        ),
        ("max direction", vec![[0.0; 3]], vec![[0.0, f32::MAX, 0.0]]),
        ("huge both", vec![[1e38, 0.0, 0.0]], vec![[1e38, 0.0, 0.0]]),
        (
            "large perpendicular direction",
            vec![[1e30, 0.0, 0.0]],
            vec![[0.0, 0.0, f32::MAX]],
        ),
    ];
    let accepted_origins = [[1e38, 0.3, 0.7], [1e38, 0.0, 0.0], [1e30, 0.3, 0.7]];
    let accepted_directions = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]];

    let (vertices, faces) = parity_common::cube();
    let mut cpu_mesh = parity_common::mesh_from(&cpu_ctx, &vertices, &faces);
    for (label, origins, directions) in &bad_inputs {
        assert_ray_rejected(
            cpu_mesh.ray_trace(origins, directions),
            &format!("cpu ray {label}"),
        );
    }
    let cpu_ok = cpu_mesh
        .ray_trace(&accepted_origins, &accepted_directions)
        .expect("cpu accepted finite boundary rays");
    assert_cpu_stats(cpu_ok.stats(), "cpu accepted boundary");
    for index in 0..accepted_origins.len() {
        assert_eq!(
            cpu_ok.face_ids()[index],
            None,
            "boundary ray {index} misses"
        );
        assert_eq!(cpu_ok.depths()[index], 1000.0, "boundary ray {index} depth");
        let expected = origin_plus_miss(accepted_origins[index], accepted_directions[index]);
        assert_eq!(
            cpu_ok.positions()[index],
            expected,
            "boundary ray {index} sentinel position"
        );
        assert!(
            cpu_ok.positions()[index]
                .iter()
                .all(|value| value.is_finite())
        );
    }
    // Near-boundary finite ray on the cube edge plane is accepted and finite.
    let grazing = cpu_mesh
        .ray_trace(&[[1e38, 0.0, 0.0]], &[[1.0, 0.0, 0.0]])
        .expect("cpu near-boundary grazing ray");
    assert!(grazing.depths()[0].is_finite());
    assert!((0.0..=1000.0).contains(&grazing.depths()[0]));
    assert!(grazing.positions()[0].iter().all(|value| value.is_finite()));

    if let Some(ctx) = gpu_context() {
        let (vertices, faces) = parity_common::cube();
        let mut gpu_mesh = parity_common::mesh_from(&ctx, &vertices, &faces);
        for (label, origins, directions) in &bad_inputs {
            assert_ray_rejected(
                gpu_mesh.ray_trace(origins, directions),
                &format!("gpu ray {label}"),
            );
        }
        let gpu_ok = gpu_mesh
            .ray_trace(&accepted_origins, &accepted_directions)
            .expect("gpu accepted finite boundary rays");
        assert_gpu_stats(&ctx, gpu_ok.stats(), "gpu accepted boundary", true);
        assert_ray_results_parity(&cpu_ok, &gpu_ok, "accepted finite boundary");
        for index in 0..gpu_ok.len() {
            assert_eq!(gpu_ok.face_ids()[index], None);
            assert_eq!(gpu_ok.depths()[index], 1000.0);
            assert_eq!(
                gpu_ok.positions()[index],
                origin_plus_miss(accepted_origins[index], accepted_directions[index])
            );
        }
        let gpu_grazing = gpu_mesh
            .ray_trace(&[[1e38, 0.0, 0.0]], &[[1.0, 0.0, 0.0]])
            .expect("gpu near-boundary grazing ray");
        assert!(gpu_grazing.depths()[0].is_finite());
        assert!((0.0..=1000.0).contains(&gpu_grazing.depths()[0]));
        assert!(
            gpu_grazing.positions()[0]
                .iter()
                .all(|value| value.is_finite())
        );
    }
}

#[test]
fn hostile_distance_and_empty_mesh_inputs_rejected() {
    let cpu_ctx = cpu_context();
    let bad_points: [[f32; 3]; 4] = [
        [f32::NAN, 0.0, 0.0],
        [0.0, f32::INFINITY, 0.0],
        [0.0, 0.0, f32::NEG_INFINITY],
        [f32::NAN, f32::NAN, f32::NAN],
    ];
    let (vertices, faces) = parity_common::cube();
    let mut cpu_mesh = parity_common::mesh_from(&cpu_ctx, &vertices, &faces);
    for (index, point) in bad_points.iter().enumerate() {
        assert_distance_rejected(
            cpu_mesh.unsigned_distance(&[*point], DistanceOptions::default()),
            &format!("cpu unsigned non-finite {index}"),
        );
        assert_distance_rejected(
            cpu_mesh.signed_distance(&[*point], SignedDistanceOptions::default()),
            &format!("cpu watertight non-finite {index}"),
        );
        assert_distance_rejected(
            cpu_mesh.signed_distance(
                &[*point],
                SignedDistanceOptions::default().with_mode(SignedDistanceMode::RayStab),
            ),
            &format!("cpu raystab non-finite {index}"),
        );
    }

    let empty_meshes = [
        ("empty", Vec::new(), Vec::new()),
        ("vertex-only", vec![0.0f32; 9], Vec::new()),
    ];
    for (label, vertices, faces) in &empty_meshes {
        let mut cpu_empty = parity_common::mesh_from(&cpu_ctx, vertices, faces);
        assert_ray_rejected(
            cpu_empty.ray_trace(&[[0.5, 0.5, 0.5]], &[[1.0, 0.0, 0.0]]),
            &format!("cpu {label} ray"),
        );
        assert_distance_rejected(
            cpu_empty.unsigned_distance(&[[0.5, 0.5, 0.5]], DistanceOptions::default()),
            &format!("cpu {label} unsigned"),
        );
        assert_distance_rejected(
            cpu_empty.signed_distance(&[[0.5, 0.5, 0.5]], SignedDistanceOptions::default()),
            &format!("cpu {label} watertight"),
        );
        assert_distance_rejected(
            cpu_empty.signed_distance(
                &[[0.5, 0.5, 0.5]],
                SignedDistanceOptions::default().with_mode(SignedDistanceMode::RayStab),
            ),
            &format!("cpu {label} raystab"),
        );
    }

    if let Some(ctx) = gpu_context() {
        let mut gpu_mesh = parity_common::mesh_from(&ctx, &vertices, &faces);
        for (index, point) in bad_points.iter().enumerate() {
            assert_distance_rejected(
                gpu_mesh.unsigned_distance(&[*point], DistanceOptions::default()),
                &format!("gpu unsigned non-finite {index}"),
            );
            assert_distance_rejected(
                gpu_mesh.signed_distance(&[*point], SignedDistanceOptions::default()),
                &format!("gpu watertight non-finite {index}"),
            );
            assert_distance_rejected(
                gpu_mesh.signed_distance(
                    &[*point],
                    SignedDistanceOptions::default().with_mode(SignedDistanceMode::RayStab),
                ),
                &format!("gpu raystab non-finite {index}"),
            );
        }
        for (label, vertices, faces) in &empty_meshes {
            let mut gpu_empty = parity_common::mesh_from(&ctx, vertices, faces);
            assert_ray_rejected(
                gpu_empty.ray_trace(&[[0.5, 0.5, 0.5]], &[[1.0, 0.0, 0.0]]),
                &format!("gpu {label} ray"),
            );
            assert_distance_rejected(
                gpu_empty.unsigned_distance(&[[0.5, 0.5, 0.5]], DistanceOptions::default()),
                &format!("gpu {label} unsigned"),
            );
            assert_distance_rejected(
                gpu_empty.signed_distance(&[[0.5, 0.5, 0.5]], SignedDistanceOptions::default()),
                &format!("gpu {label} watertight"),
            );
            assert_distance_rejected(
                gpu_empty.signed_distance(
                    &[[0.5, 0.5, 0.5]],
                    SignedDistanceOptions::default().with_mode(SignedDistanceMode::RayStab),
                ),
                &format!("gpu {label} raystab"),
            );
        }
    }
}

#[test]
fn empty_query_results_are_empty_with_cpu_and_gpu_stats() {
    let cpu_ctx = cpu_context();
    let (vertices, faces) = parity_common::cube();
    let mut cpu_mesh = parity_common::mesh_from(&cpu_ctx, &vertices, &faces);
    let cpu_ray = cpu_mesh.ray_trace(&[], &[]).expect("cpu empty ray");
    assert!(cpu_ray.is_empty());
    assert_cpu_stats(cpu_ray.stats(), "cpu empty ray");
    let cpu_unsigned = cpu_mesh
        .unsigned_distance(&[], DistanceOptions::default().with_uvw(true))
        .expect("cpu empty unsigned");
    assert!(cpu_unsigned.is_empty());
    assert_eq!(cpu_unsigned.uvw(), Some([].as_slice()));
    assert_cpu_stats(cpu_unsigned.stats(), "cpu empty unsigned");
    let cpu_signed = cpu_mesh
        .signed_distance(&[], SignedDistanceOptions::default())
        .expect("cpu empty signed");
    assert!(cpu_signed.is_empty());
    assert_eq!(cpu_signed.uvw(), None);
    assert_cpu_stats(cpu_signed.stats(), "cpu empty signed");

    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut gpu_mesh = parity_common::mesh_from(&ctx, &vertices, &faces);
    let gpu_ray = gpu_mesh.ray_trace(&[], &[]).expect("gpu empty ray");
    assert!(gpu_ray.is_empty());
    assert_gpu_stats(&ctx, gpu_ray.stats(), "gpu empty ray", false);
    assert_eq!(gpu_ray.stats().stages(), 0);
    assert_eq!(gpu_ray.stats().dispatches(), 0);
    let gpu_unsigned = gpu_mesh
        .unsigned_distance(&[], DistanceOptions::default().with_uvw(true))
        .expect("gpu empty unsigned");
    assert!(gpu_unsigned.is_empty());
    assert_eq!(gpu_unsigned.uvw(), Some([].as_slice()));
    assert_gpu_stats(&ctx, gpu_unsigned.stats(), "gpu empty unsigned", false);
    assert_eq!(gpu_unsigned.stats().stages(), 0);
    assert_eq!(gpu_unsigned.stats().dispatches(), 0);
    let gpu_signed = gpu_mesh
        .signed_distance(&[], SignedDistanceOptions::default())
        .expect("gpu empty signed");
    assert!(gpu_signed.is_empty());
    assert_eq!(gpu_signed.uvw(), None);
    assert_gpu_stats(&ctx, gpu_signed.stats(), "gpu empty signed", false);
    assert_eq!(gpu_signed.stats().stages(), 0);
    assert_eq!(gpu_signed.stats().dispatches(), 0);

    // The first real query still builds the lazy BVH and reports real stats.
    let gpu_real = gpu_mesh
        .ray_trace(&[[0.3, 0.6, 2.0]], &[[0.0, 0.0, -1.0]])
        .expect("gpu real ray after empty queries");
    assert_gpu_stats(&ctx, gpu_real.stats(), "gpu real ray", true);
    assert!(
        gpu_real.stats().stages() > 1 && gpu_real.stats().dispatches() > 1,
        "empty queries must not have built or dispatched the BVH"
    );
    let gpu_empty_after = gpu_mesh.ray_trace(&[], &[]).expect("gpu empty ray cached");
    assert_eq!(gpu_empty_after.stats().stages(), 0);
    assert_eq!(gpu_empty_after.stats().dispatches(), 0);
}

#[test]
fn gpu_query_repeats_are_bitwise_identical_with_real_stats() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut mesh = make_mesh(&ctx, "cube.obj");
    let origins = [[0.3, 0.6, 2.0], [0.3, 0.6, 0.25], [5.0, 5.0, 5.0]];
    let directions = [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]];
    let points = [[0.2, 0.6, 0.7], [2.0, 2.0, 2.0], [1.5, 0.3, 0.7]];

    let ray_first = mesh
        .ray_trace(&origins, &directions)
        .expect("gpu ray first");
    assert_gpu_stats(&ctx, ray_first.stats(), "gpu ray first", true);
    assert!(
        ray_first.stats().stages() > 1 && ray_first.stats().dispatches() > 1,
        "first gpu ray must merge build stats"
    );
    let ray_second = mesh
        .ray_trace(&origins, &directions)
        .expect("gpu ray second");
    assert_eq!(ray_second.stats().stages(), 1);
    assert_eq!(ray_second.stats().dispatches(), 1);
    assert_ray_bitwise_equal(&ray_first, &ray_second, "gpu ray repeat");

    let unsigned_options = DistanceOptions::default().with_uvw(true);
    let unsigned_first = mesh
        .unsigned_distance(&points, unsigned_options)
        .expect("gpu unsigned first");
    let unsigned_second = mesh
        .unsigned_distance(&points, unsigned_options)
        .expect("gpu unsigned second");
    assert_gpu_stats(&ctx, unsigned_first.stats(), "gpu unsigned first", true);
    assert_distance_bitwise_equal(&unsigned_first, &unsigned_second, "gpu unsigned repeat");

    let signed_options = SignedDistanceOptions::default().with_uvw(true);
    let signed_first = mesh
        .signed_distance(&points, signed_options)
        .expect("gpu signed first");
    let signed_second = mesh
        .signed_distance(&points, signed_options)
        .expect("gpu signed second");
    assert_gpu_stats(&ctx, signed_first.stats(), "gpu signed first", true);
    assert_distance_bitwise_equal(&signed_first, &signed_second, "gpu signed repeat");

    let stab_options = SignedDistanceOptions::default()
        .with_mode(SignedDistanceMode::RayStab)
        .with_uvw(true);
    let stab_first = mesh
        .signed_distance(&points, stab_options)
        .expect("gpu raystab first");
    let stab_second = mesh
        .signed_distance(&points, stab_options)
        .expect("gpu raystab second");
    assert_gpu_stats(&ctx, stab_first.stats(), "gpu raystab first", true);
    assert_distance_bitwise_equal(&stab_first, &stab_second, "gpu raystab repeat");

    mesh.clear_cache();
    let rebuilt = mesh
        .ray_trace(&origins, &directions)
        .expect("gpu ray rebuilt");
    assert!(
        rebuilt.stats().stages() > 1 && rebuilt.stats().dispatches() > 1,
        "clear_cache must invalidate the BVH"
    );
    assert_ray_bitwise_equal(&ray_first, &rebuilt, "gpu ray rebuilt bitwise");
}

#[test]
fn cached_cpu_queries_match_fresh_and_gpu() {
    let ctx = cpu_context();
    let mut mesh = make_mesh(&ctx, "torus.obj");
    let origins = [[0.3, 0.6, 2.0], [0.3, 0.6, 0.25], [5.0, 5.0, 5.0]];
    let directions = [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]];
    let points = [[0.2, 0.6, 0.7], [2.0, 2.0, 2.0], [1.5, 0.3, 0.7]];

    let ray_first = mesh
        .ray_trace(&origins, &directions)
        .expect("cpu ray first");
    let ray_second = mesh
        .ray_trace(&origins, &directions)
        .expect("cpu ray second");
    assert_ray_bitwise_equal(&ray_first, &ray_second, "cpu cached ray repeat");

    let unsigned_options = DistanceOptions::default().with_uvw(true);
    let unsigned_first = mesh
        .unsigned_distance(&points, unsigned_options)
        .expect("cpu unsigned first");
    let unsigned_second = mesh
        .unsigned_distance(&points, unsigned_options)
        .expect("cpu unsigned second");
    assert_distance_bitwise_equal(
        &unsigned_first,
        &unsigned_second,
        "cpu cached unsigned repeat",
    );

    let signed_options = SignedDistanceOptions::default().with_uvw(true);
    let signed_first = mesh
        .signed_distance(&points, signed_options)
        .expect("cpu signed first");
    let signed_second = mesh
        .signed_distance(&points, signed_options)
        .expect("cpu signed second");
    assert_distance_bitwise_equal(&signed_first, &signed_second, "cpu cached signed repeat");

    let mut fresh = make_mesh(&ctx, "torus.obj");
    assert_ray_bitwise_equal(
        &ray_first,
        &fresh
            .ray_trace(&origins, &directions)
            .expect("cpu fresh ray"),
        "cpu cached vs fresh ray",
    );
    assert_distance_bitwise_equal(
        &unsigned_first,
        &fresh
            .unsigned_distance(&points, unsigned_options)
            .expect("cpu fresh unsigned"),
        "cpu cached vs fresh unsigned",
    );
    assert_distance_bitwise_equal(
        &signed_first,
        &fresh
            .signed_distance(&points, signed_options)
            .expect("cpu fresh signed"),
        "cpu cached vs fresh signed",
    );

    if let Some(gpu_ctx) = gpu_context() {
        let mut gpu = make_mesh(&gpu_ctx, "torus.obj");
        let gpu_ray = gpu.ray_trace(&origins, &directions).expect("gpu ray");
        assert_ray_results_parity(&ray_second, &gpu_ray, "cpu cached vs gpu ray");
        let gpu_unsigned = gpu
            .unsigned_distance(&points, unsigned_options)
            .expect("gpu unsigned");
        assert_distance_results_parity(
            &unsigned_second,
            &gpu_unsigned,
            "cpu cached vs gpu unsigned",
            false,
        );
        let gpu_signed = gpu
            .signed_distance(&points, signed_options)
            .expect("gpu signed");
        assert_distance_results_parity(
            &signed_second,
            &gpu_signed,
            "cpu cached vs gpu signed",
            true,
        );
    }
}
