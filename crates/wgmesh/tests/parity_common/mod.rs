//! Shared helpers for reference parity, GPU differential and hostile tests.
//!
//! Helpers cover committed fixture/golden loading (with a tiny dependency-free
//! JSON reader), backend probing with explicit skip/require environment
//! semantics, mesh/golden assertions, and `wgmesh` CLI binary discovery.
#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use wgmesh::{
    AdapterPreference, Backend, Connectivity, FillHolesOptions, Geometry, GpuContext, Mesh,
    MeshData, OpStats, RemoveDegenerateOptions, RemoveSmallComponentsOptions, SimplifyOptions,
    WgMeshError,
};

#[path = "../common/mod.rs"]
mod common;

#[allow(unused_imports)]
pub use common::{
    assert_caches, assert_valid_mesh, cpu_ctx, create_selected_gpu_context, cube,
    gpu_context_with_max_workgroups, grid, mesh_from, populate_caches, square, tetra, torus,
};

/// Returns `true` when the test matrix selector explicitly disables adapters.
pub fn test_backend_disabled() -> bool {
    matches!(common::test_selection(), Ok((backends, _)) if backends.is_empty())
}

/// Directory containing the committed reference fixtures and goldens.
pub const FIXTURES_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cumesh");

/// Reference revision recorded in the golden fixture.
pub const CUMESH_COMMIT: &str = "12289e1062f0603f2f0d0771b02e1395d247f26f";

/// All committed reference fixtures.
pub const FIXTURE_NAMES: [&str; 13] = [
    "cube.obj",
    "tetra.obj",
    "square_with_hole.obj",
    "duplicate_faces.obj",
    "flipped_orientation.obj",
    "non_manifold.obj",
    "torus.obj",
    "xatlas/cube.obj",
    "xatlas/degenerate_edge.obj",
    "xatlas/zero_area_face.obj",
    "xatlas/double_sided.obj",
    "xatlas/duplicate_edge.obj",
    "xatlas/zero_length_edge.obj",
];

/// Cleanup operations covered by the golden fixture.
pub const CLEANUP_OPS: [&str; 5] = [
    "remove_duplicate_faces",
    "remove_degenerate_faces",
    "fill_holes",
    "remove_non_manifold_faces",
    "unify_face_orientations",
];

// ---------------------------------------------------------------------------
// Minimal JSON reader
// ---------------------------------------------------------------------------

/// Dependency-free JSON value used by tests to read goldens and CLI output.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    /// Parses a complete JSON document, panicking on malformed input or trailing text.
    pub fn parse(text: &str) -> Self {
        let mut parser = JsonParser {
            chars: text.chars().collect(),
            pos: 0,
        };
        parser.skip_ws();
        let value = parser.parse_value();
        parser.skip_ws();
        assert!(
            parser.pos == parser.chars.len(),
            "trailing JSON content at character {}",
            parser.pos
        );
        value
    }

    /// Returns the value for object key `key`.
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(entries) => entries
                .iter()
                .find(|(entry_key, _)| entry_key == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }

    /// Returns the string payload.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// Returns the boolean payload.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// Returns the numeric payload as `f64`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            _ => None,
        }
    }

    /// Returns the array payload.
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(values) => Some(values),
            _ => None,
        }
    }

    /// Returns the object entries.
    pub fn as_object(&self) -> Option<&[(String, Self)]> {
        match self {
            Self::Object(entries) => Some(entries),
            _ => None,
        }
    }

    /// Returns a non-negative integer payload.
    pub fn as_usize(&self) -> Option<usize> {
        let value = self.as_f64()?;
        if value >= 0.0 && value.fract() == 0.0 && value <= 4_294_967_295.0 {
            Some(value as usize)
        } else {
            None
        }
    }

    /// Returns an integer payload as `i64`.
    pub fn as_i64(&self) -> Option<i64> {
        let value = self.as_f64()?;
        if value.fract() == 0.0 && value.abs() <= 9_007_199_254_740_992.0 {
            Some(value as i64)
        } else {
            None
        }
    }

    /// Returns a `u32` index payload.
    pub fn as_u32(&self) -> Option<u32> {
        self.as_usize().and_then(|value| u32::try_from(value).ok())
    }

    /// Returns whether this is JSON `null`.
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }
}

struct JsonParser {
    chars: Vec<char>,
    pos: usize,
}

impl JsonParser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\n' | '\r' | '\t')) {
            self.pos += 1;
        }
    }

    fn expect_char(&mut self, expected: char) {
        let actual = self.peek();
        assert_eq!(
            actual,
            Some(expected),
            "expected JSON '{expected}' at character {}",
            self.pos
        );
        self.pos += 1;
    }

    fn expect_literal(&mut self, literal: &str) {
        for expected in literal.chars() {
            self.expect_char(expected);
        }
    }

    fn parse_value(&mut self) -> Json {
        self.skip_ws();
        match self.peek() {
            Some('{') => self.parse_object(),
            Some('[') => self.parse_array(),
            Some('"') => Json::String(self.parse_string()),
            Some('t') => {
                self.expect_literal("true");
                Json::Bool(true)
            }
            Some('f') => {
                self.expect_literal("false");
                Json::Bool(false)
            }
            Some('n') => {
                self.expect_literal("null");
                Json::Null
            }
            Some(character) if character == '-' || character.is_ascii_digit() => {
                Json::Number(self.parse_number())
            }
            other => panic!(
                "unexpected JSON character {other:?} at position {}",
                self.pos
            ),
        }
    }

    fn parse_object(&mut self) -> Json {
        self.expect_char('{');
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.pos += 1;
            return Json::Object(entries);
        }
        loop {
            self.skip_ws();
            let key = self.parse_string();
            self.skip_ws();
            self.expect_char(':');
            let value = self.parse_value();
            entries.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(',') => self.pos += 1,
                Some('}') => {
                    self.pos += 1;
                    return Json::Object(entries);
                }
                other => panic!(
                    "expected ',' or '}}' at position {}, got {other:?}",
                    self.pos
                ),
            }
        }
    }

    fn parse_array(&mut self) -> Json {
        self.expect_char('[');
        let mut values = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.pos += 1;
            return Json::Array(values);
        }
        loop {
            let value = self.parse_value();
            values.push(value);
            self.skip_ws();
            match self.peek() {
                Some(',') => self.pos += 1,
                Some(']') => {
                    self.pos += 1;
                    return Json::Array(values);
                }
                other => panic!(
                    "expected ',' or ']' at position {}, got {other:?}",
                    self.pos
                ),
            }
        }
    }

    fn parse_string(&mut self) -> String {
        self.expect_char('"');
        let mut output = String::new();
        loop {
            let character = self
                .chars
                .get(self.pos)
                .copied()
                .unwrap_or_else(|| panic!("unterminated JSON string at position {}", self.pos));
            self.pos += 1;
            match character {
                '"' => return output,
                '\\' => {
                    let escaped = self.chars.get(self.pos).copied().unwrap_or_else(|| {
                        panic!("unterminated JSON escape at position {}", self.pos)
                    });
                    self.pos += 1;
                    match escaped {
                        '"' => output.push('"'),
                        '\\' => output.push('\\'),
                        '/' => output.push('/'),
                        'b' => output.push('\u{8}'),
                        'f' => output.push('\u{c}'),
                        'n' => output.push('\n'),
                        'r' => output.push('\r'),
                        't' => output.push('\t'),
                        'u' => {
                            let mut code = 0u32;
                            for _ in 0..4 {
                                let digit =
                                    self.chars.get(self.pos).copied().unwrap_or_else(|| {
                                        panic!("short JSON unicode escape at position {}", self.pos)
                                    });
                                self.pos += 1;
                                let value = digit.to_digit(16).unwrap_or_else(|| {
                                    panic!("invalid JSON unicode escape digit {digit:?}")
                                });
                                code = code * 16 + value;
                            }
                            let unescaped = char::from_u32(code).unwrap_or_else(|| {
                                panic!("invalid JSON unicode code point {code:#x}")
                            });
                            output.push(unescaped);
                        }
                        other => panic!("invalid JSON escape \\{other}"),
                    }
                }
                other => output.push(other),
            }
        }
    }

    fn parse_number(&mut self) -> f64 {
        let start = self.pos;
        while let Some(character) = self.peek() {
            if character.is_ascii_digit() || matches!(character, '-' | '+' | '.' | 'e' | 'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice: String = self.chars[start..self.pos].iter().collect();
        slice
            .parse::<f64>()
            .unwrap_or_else(|_| panic!("invalid JSON number {slice:?} at position {start}"))
    }
}

// ---------------------------------------------------------------------------
// Fixtures and goldens
// ---------------------------------------------------------------------------

/// Joins `relative` under the committed reference fixture directory.
pub fn fixture_path(relative: &str) -> PathBuf {
    Path::new(FIXTURES_DIR).join(relative)
}

/// Reads and parses the golden fixture.
pub fn load_goldens() -> Json {
    let path = fixture_path("cumesh_goldens.json");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    Json::parse(&text)
}

/// Loads a committed fixture through the public facade I/O re-export.
pub fn load_fixture(relative: &str) -> MeshData {
    let path = fixture_path(relative);
    wgmesh::io::load_mesh(&path)
        .unwrap_or_else(|err| panic!("failed to load fixture {relative}: {err}"))
}

/// Loads a committed fixture into a facade mesh using `ctx`.
pub fn load_fixture_mesh(ctx: &GpuContext, relative: &str) -> Mesh {
    let data = load_fixture(relative);
    Mesh::from_mesh_data(ctx, data)
        .unwrap_or_else(|err| panic!("failed to create mesh for {relative}: {err}"))
}

/// Returns the provenance object from the goldens file.
pub fn golden_provenance(goldens: &Json) -> &Json {
    goldens
        .get("provenance")
        .unwrap_or_else(|| panic!("goldens missing provenance"))
}

/// Returns the provenance parameter object.
pub fn golden_params(goldens: &Json) -> &Json {
    golden_provenance(goldens)
        .get("params")
        .unwrap_or_else(|| panic!("goldens missing provenance params"))
}

/// Validates schema version, reference revision and parameter values.
pub fn assert_golden_provenance(goldens: &Json) {
    assert_eq!(
        goldens.get("schema_version").and_then(Json::as_usize),
        Some(1),
        "schema_version"
    );
    let provenance = golden_provenance(goldens);
    assert_eq!(
        provenance.get("reference").and_then(Json::as_str),
        Some("CuMesh"),
        "provenance reference"
    );
    assert_eq!(
        provenance.get("commit").and_then(Json::as_str),
        Some(CUMESH_COMMIT),
        "provenance commit"
    );
    assert!(
        provenance
            .get("examples")
            .and_then(Json::as_array)
            .is_some_and(|examples| examples.len() >= 4),
        "provenance examples"
    );
    assert!(
        provenance
            .get("source_files")
            .and_then(Json::as_array)
            .is_some_and(|files| !files.is_empty()),
        "provenance source_files"
    );
    assert!(
        provenance
            .get("xatlas")
            .and_then(|xatlas| xatlas.get("commit"))
            .and_then(Json::as_str)
            .is_some(),
        "provenance xatlas commit"
    );
    assert!(
        provenance
            .get("derivation")
            .and_then(Json::as_str)
            .is_some_and(|derivation| !derivation.is_empty()),
        "provenance derivation method"
    );
    assert!(
        provenance
            .get("notes")
            .and_then(Json::as_array)
            .is_some_and(|notes| !notes.is_empty()),
        "provenance notes"
    );

    let params = golden_params(goldens);
    let fill_perimeter = params
        .get("fill_holes_max_hole_perimeter")
        .and_then(Json::as_f64)
        .unwrap_or_else(|| panic!("missing fill_holes_max_hole_perimeter"));
    assert!(
        (fill_perimeter - 0.1).abs() < 1e-9,
        "fill_holes_max_hole_perimeter {fill_perimeter}"
    );
    assert_eq!(
        params.get("simplify_target_faces").and_then(Json::as_usize),
        Some(10_000),
        "simplify_target_faces"
    );

    let simplify = SimplifyOptions::default();
    let assert_param_close = |name: &str, golden: Option<f64>, expected: f32| {
        let golden = golden.unwrap_or_else(|| panic!("missing provenance param {name}"));
        let expected = f64::from(expected);
        let tolerance = expected.abs() * 1e-5 + 1e-30;
        assert!(
            (golden - expected).abs() <= tolerance,
            "{name}: golden {golden} != default {expected} (tolerance {tolerance})"
        );
    };
    assert_param_close(
        "simplify_initial_thresh",
        params.get("simplify_initial_thresh").and_then(Json::as_f64),
        simplify.thresh(),
    );
    assert_param_close(
        "simplify_lambda_edge_length",
        params
            .get("simplify_lambda_edge_length")
            .and_then(Json::as_f64),
        simplify.lambda_edge_length(),
    );
    assert_param_close(
        "simplify_lambda_skinny",
        params.get("simplify_lambda_skinny").and_then(Json::as_f64),
        simplify.lambda_skinny(),
    );
    let degenerate = RemoveDegenerateOptions::default();
    assert_param_close(
        "remove_degenerate_abs_thresh",
        params
            .get("remove_degenerate_abs_thresh")
            .and_then(Json::as_f64),
        degenerate.abs_thresh(),
    );
    assert_param_close(
        "remove_degenerate_rel_thresh",
        params
            .get("remove_degenerate_rel_thresh")
            .and_then(Json::as_f64),
        degenerate.rel_thresh(),
    );
}

/// Returns the golden object for a fixture (for example `xatlas/cube.obj`).
pub fn golden_fixture<'a>(goldens: &'a Json, fixture: &str) -> &'a Json {
    goldens
        .get("fixtures")
        .and_then(|fixtures| fixtures.get(fixture))
        .unwrap_or_else(|| panic!("missing golden entry for fixture {fixture}"))
}

/// Returns the golden cleanup entry for a fixture and operation.
pub fn golden_cleanup<'a>(goldens: &'a Json, fixture: &str, op: &str) -> &'a Json {
    golden_fixture(goldens, fixture)
        .get("cleanup")
        .and_then(|cleanup| cleanup.get(op))
        .unwrap_or_else(|| panic!("missing golden cleanup {fixture}/{op}"))
}

/// Returns the golden simplify entry for a fixture and case name.
pub fn golden_simplify<'a>(goldens: &'a Json, fixture: &str, case: &str) -> &'a Json {
    golden_fixture(goldens, fixture)
        .get("simplify")
        .and_then(|simplify| simplify.get(case))
        .unwrap_or_else(|| panic!("missing golden simplify {fixture}/{case}"))
}

/// Applies a golden cleanup operation with the reference provenance parameters.
pub fn apply_cleanup(mesh: &mut Mesh, op: &str, goldens: &Json) -> OpStats {
    let params = golden_params(goldens);
    let result = match op {
        "remove_duplicate_faces" => mesh.remove_duplicate_faces(),
        "fill_holes" => {
            let perimeter = params
                .get("fill_holes_max_hole_perimeter")
                .and_then(Json::as_f64)
                .unwrap_or_else(|| panic!("missing fill hole perimeter"))
                as f32;
            mesh.fill_holes(FillHolesOptions::default().with_max_hole_perimeter(perimeter))
        }
        "unify_face_orientations" => mesh.unify_face_orientations(),
        "remove_non_manifold_faces" => mesh.remove_non_manifold_faces(),
        "remove_degenerate_faces" => {
            let abs = params
                .get("remove_degenerate_abs_thresh")
                .and_then(Json::as_f64)
                .unwrap_or_else(|| panic!("missing degenerate abs threshold"))
                as f32;
            let rel = params
                .get("remove_degenerate_rel_thresh")
                .and_then(Json::as_f64)
                .unwrap_or_else(|| panic!("missing degenerate rel threshold"))
                as f32;
            mesh.remove_degenerate_faces(
                RemoveDegenerateOptions::default()
                    .with_abs_thresh(abs)
                    .with_rel_thresh(rel),
            )
        }
        other => panic!("unsupported golden cleanup operation {other}"),
    };
    result.unwrap_or_else(|err| panic!("cleanup {op} failed: {err}"))
}

/// Applies the golden simplify no-op case (`target_faces = 10000`).
pub fn apply_simplify_noop(mesh: &mut Mesh, goldens: &Json) -> OpStats {
    let target = golden_params(goldens)
        .get("simplify_target_faces")
        .and_then(Json::as_usize)
        .unwrap_or_else(|| panic!("missing simplify target"));
    mesh.simplify(SimplifyOptions::default().with_target_faces(target))
        .unwrap_or_else(|err| panic!("simplify no-op failed: {err}"))
}

fn parse_positions(json: &Json) -> Vec<[f32; 3]> {
    json.as_array()
        .unwrap_or_else(|| panic!("expected position array, got {json:?}"))
        .iter()
        .map(|row| {
            let values = row
                .as_array()
                .unwrap_or_else(|| panic!("expected position triple, got {row:?}"));
            assert_eq!(values.len(), 3, "position must have three coordinates");
            [
                values[0].as_f64().unwrap_or_else(|| panic!("bad x")) as f32,
                values[1].as_f64().unwrap_or_else(|| panic!("bad y")) as f32,
                values[2].as_f64().unwrap_or_else(|| panic!("bad z")) as f32,
            ]
        })
        .collect()
}

fn parse_faces(json: &Json) -> Vec<[u32; 3]> {
    json.as_array()
        .unwrap_or_else(|| panic!("expected face array, got {json:?}"))
        .iter()
        .map(|row| {
            let values = row
                .as_array()
                .unwrap_or_else(|| panic!("expected face triple, got {row:?}"));
            assert_eq!(values.len(), 3, "face must have three indices");
            [
                values[0].as_u32().unwrap_or_else(|| panic!("bad face i")),
                values[1].as_u32().unwrap_or_else(|| panic!("bad face j")),
                values[2].as_u32().unwrap_or_else(|| panic!("bad face k")),
            ]
        })
        .collect()
}

/// Asserts mesh counts, exact face arrays and added vertices match a golden entry.
pub fn assert_cleanup_matches_golden(data: &MeshData, entry: &Json, label: &str) {
    let expected_vertices = entry
        .get("vertex_count")
        .and_then(Json::as_usize)
        .unwrap_or_else(|| panic!("{label}: golden missing vertex_count"));
    assert_eq!(
        data.num_vertices(),
        expected_vertices,
        "{label}: vertex_count"
    );
    let expected_faces = entry
        .get("face_count")
        .and_then(Json::as_usize)
        .unwrap_or_else(|| panic!("{label}: golden missing face_count"));
    assert_eq!(data.num_faces(), expected_faces, "{label}: face_count");
    if let Some(faces) = entry.get("faces") {
        let expected = parse_faces(faces);
        assert_eq!(
            data.faces(),
            expected.as_slice(),
            "{label}: exact face array mismatch"
        );
    }
    if let Some(added) = entry.get("added_vertices") {
        let expected = parse_positions(added);
        assert!(
            data.num_vertices() >= expected.len(),
            "{label}: mesh has fewer vertices than added_vertices"
        );
        let start = data.num_vertices() - expected.len();
        for (ordinal, want) in expected.iter().enumerate() {
            let got = data.positions()[start + ordinal];
            for axis in 0..3 {
                let tolerance = 1e-5 + want[axis].abs() * 1e-5;
                assert!(
                    (got[axis] - want[axis]).abs() <= tolerance,
                    "{label}: added vertex {ordinal} axis {axis} got {} expected {} (tolerance {tolerance})",
                    got[axis],
                    want[axis]
                );
            }
        }
    }
}

/// Asserts mesh topology metrics match the fixture's golden topology block.
pub fn assert_topology_matches_golden(mesh: &mut Mesh, fixture_golden: &Json, label: &str) {
    let topology = fixture_golden
        .get("topology")
        .unwrap_or_else(|| panic!("{label}: golden missing topology"));
    let data = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("{label}: to_cpu failed: {err}"),
    };
    if let Err(err) = data.validate() {
        panic!("{label}: mesh data invalid: {err}");
    }
    let connectivity = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("{label}: connectivity failed: {err}"),
    };
    let vertices = data.num_vertices();
    let faces = data.num_faces();
    let edges = connectivity.num_edges();
    let boundary_edges = connectivity.num_boundaries();
    let boundary_loops = connectivity.num_boundary_loops();
    let face_components = connectivity.num_face_components();
    let euler = vertices as i64 - edges as i64 + faces as i64;
    let non_manifold_edges = (0..edges)
        .filter(|&edge_id| {
            connectivity
                .edge2face()
                .row(edge_id)
                .is_some_and(|row| row.len() > 2)
        })
        .count();

    assert_eq!(
        topology.get("vertices").and_then(Json::as_usize),
        Some(vertices),
        "{label}: topology vertices"
    );
    assert_eq!(
        topology.get("faces").and_then(Json::as_usize),
        Some(faces),
        "{label}: topology faces"
    );
    assert_eq!(
        topology.get("edges").and_then(Json::as_usize),
        Some(edges),
        "{label}: topology edges"
    );
    assert_eq!(
        topology.get("boundary_edges").and_then(Json::as_usize),
        Some(boundary_edges),
        "{label}: topology boundary_edges"
    );
    assert_eq!(
        topology.get("boundary_loops").and_then(Json::as_usize),
        Some(boundary_loops),
        "{label}: topology boundary_loops"
    );
    assert_eq!(
        topology.get("face_components").and_then(Json::as_usize),
        Some(face_components),
        "{label}: topology face_components"
    );
    assert_eq!(
        topology.get("euler_characteristic").and_then(Json::as_i64),
        Some(euler),
        "{label}: topology euler_characteristic"
    );
    assert_eq!(
        topology.get("non_manifold_edges").and_then(Json::as_usize),
        Some(non_manifold_edges),
        "{label}: topology non_manifold_edges"
    );
}

/// Asserts vertex counts, face counts and face arrays match exactly while
/// comparing positions within `1e-4` absolute plus relative tolerance.
pub fn assert_mesh_parity(label: &str, actual: &MeshData, expected: &MeshData) {
    assert_eq!(
        actual.num_vertices(),
        expected.num_vertices(),
        "{label}: vertex count"
    );
    assert_eq!(
        actual.num_faces(),
        expected.num_faces(),
        "{label}: face count"
    );
    assert_eq!(actual.faces(), expected.faces(), "{label}: faces");
    assert_positions_close(label, actual.positions(), expected.positions());
}

/// Compares positions with `1e-4` absolute plus relative tolerance.
pub fn assert_positions_close(label: &str, actual: &[[f32; 3]], expected: &[[f32; 3]]) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: vertex count mismatch"
    );
    for (vertex, (got, want)) in actual.iter().zip(expected).enumerate() {
        for axis in 0..3 {
            let tolerance = 1e-4 + want[axis].abs() * 1e-4;
            assert!(
                (got[axis] - want[axis]).abs() <= tolerance,
                "{label}: vertex {vertex} axis {axis} got {} expected {} (tolerance {tolerance})",
                got[axis],
                want[axis]
            );
        }
    }
}

/// Compares GPU geometry with a CPU reference: exact lengths and `1e-4`
/// absolute-plus-relative tolerance for face areas, face normals and vertex
/// normals.
pub fn assert_geometry_parity(label: &str, actual: &Geometry, expected: &Geometry) {
    assert_eq!(
        actual.face_areas().len(),
        expected.face_areas().len(),
        "{label}: face area count"
    );
    assert_eq!(
        actual.face_normals().len(),
        expected.face_normals().len(),
        "{label}: face normal count"
    );
    assert_eq!(
        actual.vertex_normals().len(),
        expected.vertex_normals().len(),
        "{label}: vertex normal count"
    );
    for (index, (&got, &want)) in actual
        .face_areas()
        .iter()
        .zip(expected.face_areas())
        .enumerate()
    {
        assert!(got.is_finite(), "{label}: face area {index} is not finite");
        let tolerance = 1e-4 + want.abs() * 1e-4;
        assert!(
            (got - want).abs() <= tolerance,
            "{label}: face area {index} got {got} expected {want} (tolerance {tolerance})"
        );
    }
    for (index, (got, want)) in actual
        .face_normals()
        .iter()
        .zip(expected.face_normals())
        .enumerate()
    {
        for axis in 0..3 {
            assert!(
                got[axis].is_finite(),
                "{label}: face normal {index}.{axis} is not finite"
            );
            let tolerance = 1e-4 + want[axis].abs() * 1e-4;
            assert!(
                (got[axis] - want[axis]).abs() <= tolerance,
                "{label}: face normal {index}.{axis} got {} expected {} (tolerance {tolerance})",
                got[axis],
                want[axis]
            );
        }
    }
    for (index, (got, want)) in actual
        .vertex_normals()
        .iter()
        .zip(expected.vertex_normals())
        .enumerate()
    {
        for axis in 0..3 {
            assert!(
                got[axis].is_finite(),
                "{label}: vertex normal {index}.{axis} is not finite"
            );
            let tolerance = 1e-4 + want[axis].abs() * 1e-4;
            assert!(
                (got[axis] - want[axis]).abs() <= tolerance,
                "{label}: vertex normal {index}.{axis} got {} expected {} (tolerance {tolerance})",
                got[axis],
                want[axis]
            );
        }
    }
}

/// Compares GPU connectivity with a CPU reference: topology counts, edges,
/// boundaries and adjacency caches must match exactly.
pub fn assert_connectivity_parity(label: &str, actual: &Connectivity, expected: &Connectivity) {
    assert_eq!(
        actual.num_edges(),
        expected.num_edges(),
        "{label}: num_edges"
    );
    assert_eq!(
        actual.num_boundaries(),
        expected.num_boundaries(),
        "{label}: num_boundaries"
    );
    assert_eq!(
        actual.num_face_components(),
        expected.num_face_components(),
        "{label}: num_face_components"
    );
    assert_eq!(
        actual.num_boundary_loops(),
        expected.num_boundary_loops(),
        "{label}: num_boundary_loops"
    );
    assert_eq!(actual.edges(), expected.edges(), "{label}: edges");
    assert_eq!(
        actual.boundaries(),
        expected.boundaries(),
        "{label}: boundaries"
    );
    assert_eq!(
        actual.face2edge(),
        expected.face2edge(),
        "{label}: face2edge"
    );
    assert_eq!(
        actual.edge2face(),
        expected.edge2face(),
        "{label}: edge2face"
    );
    assert!(
        actual == expected,
        "{label}: connectivity caches differ from CPU reference"
    );
}

/// Counts two-face manifold edges whose incident faces wind the edge the same way.
pub fn orientation_conflicts(data: &MeshData, connectivity: &Connectivity) -> usize {
    let mut conflicts = 0;
    let edges = connectivity.edges();
    for (edge_id, &edge) in edges.iter().enumerate() {
        let Some(row) = connectivity.edge2face().row(edge_id) else {
            continue;
        };
        if row.len() != 2 {
            continue;
        }
        let first = row[0] as usize;
        let second = row[1] as usize;
        let first_direction = face_edge_direction(data.faces()[first], edge);
        let second_direction = face_edge_direction(data.faces()[second], edge);
        match (first_direction, second_direction) {
            (Some(a), Some(b)) if a != b => {}
            _ => conflicts += 1,
        }
    }
    conflicts
}

fn face_edge_direction(face: [u32; 3], edge: [u32; 2]) -> Option<bool> {
    for corner in 0..3 {
        let from = face[corner];
        let to = face[(corner + 1) % 3];
        if from == edge[0] && to == edge[1] {
            return Some(true);
        }
        if from == edge[1] && to == edge[0] {
            return Some(false);
        }
    }
    None
}

/// Asserts that every two-face manifold edge has opposite winding in its two faces.
pub fn assert_orientation_consistent(mesh: &mut Mesh, label: &str) {
    let data = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("{label}: to_cpu failed: {err}"),
    };
    let connectivity = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("{label}: connectivity failed: {err}"),
    };
    assert_eq!(
        orientation_conflicts(&data, &connectivity),
        0,
        "{label}: inconsistent manifold face orientations"
    );
}

/// Asserts simplified output validity and reference target bounds (`1 <= faces <= target`).
pub fn assert_simplified_valid(data: &MeshData, target: usize, label: &str) {
    assert!(
        data.num_faces() >= 1 && data.num_faces() <= target,
        "{label}: face count {} outside 1..={target}",
        data.num_faces()
    );
    for (vertex, position) in data.positions().iter().enumerate() {
        assert!(
            position.iter().all(|coordinate| coordinate.is_finite()),
            "{label}: vertex {vertex} has non-finite position {position:?}"
        );
    }
    for (face_id, face) in data.faces().iter().enumerate() {
        for &index in face {
            assert!(
                (index as usize) < data.num_vertices(),
                "{label}: face {face_id} index {index} out of range for {} vertices",
                data.num_vertices()
            );
        }
        assert!(
            face[0] != face[1] && face[1] != face[2] && face[0] != face[2],
            "{label}: face {face_id} has repeated index: {face:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Context and stats helpers
// ---------------------------------------------------------------------------

/// Returns whether a `WGMESH_REQUIRE_*` environment value enables gating.
///
/// Any value except `0` or `false` (case-insensitive) enables the flag.
pub fn flag_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|value| !matches!(value.to_ascii_lowercase().as_str(), "0" | "false"))
}

/// Returns whether an environment flag is set to a truthy value.
///
/// Any value except `0` or `false` (case-insensitive) enables the flag,
/// matching the `WGMESH_REQUIRE_* = 1` convention used by the verification
/// commands.
pub fn require_flag(name: &str) -> bool {
    flag_enabled(std::env::var(name).ok().as_deref())
}

/// Creates a CPU context.
pub fn cpu_context() -> GpuContext {
    cpu_ctx()
}

/// Process-wide GPU context shared by every test in this test binary.
///
/// Creating and dropping independent wgpu instances/devices concurrently from
/// parallel test threads can crash the Vulkan driver with a native access
/// violation. Sharing one context keeps a single device alive for the test
/// binary while still allowing test threads to run in parallel.
static SHARED_GPU_CONTEXT: OnceLock<Option<GpuContext>> = OnceLock::new();

/// Creates a shared GPU context or skips the GPU portion of a test.
///
/// Returns `None` and prints an explicit skip message when no adapter is
/// available and `WGMESH_REQUIRE_GPU` is unset. Panics when
/// `WGMESH_REQUIRE_GPU` is set.
pub fn gpu_context() -> Option<GpuContext> {
    SHARED_GPU_CONTEXT.get_or_init(create_gpu_context).clone()
}

fn create_gpu_context() -> Option<GpuContext> {
    match create_selected_gpu_context(Backend::Gpu(AdapterPreference::Auto)) {
        Ok(ctx) if ctx.supports_compute() => Some(ctx),
        Ok(_) if require_flag("WGMESH_REQUIRE_GPU") => {
            panic!("GPU required but no compute-capable adapter is available");
        }
        Ok(_) => {
            eprintln!("skipping GPU test: no compute-capable adapter");
            None
        }
        Err(err) if require_flag("WGMESH_REQUIRE_GPU") => {
            panic!("GPU required but context creation failed: {err}");
        }
        Err(
            err @ (WgMeshError::NoAdapter(_)
            | WgMeshError::BackendUnsupported(_)
            | WgMeshError::DeviceLost(_)),
        ) => {
            eprintln!("skipping GPU test: no adapter ({err})");
            None
        }
        Err(err) => panic!("unexpected GPU context error: {err}"),
    }
}

/// Returns the selected GPU adapter name.
pub fn adapter_name(ctx: &GpuContext) -> String {
    match ctx.adapter_info() {
        Ok(info) => info.name.clone(),
        Err(err) => panic!("adapter info failed: {err}"),
    }
}

/// Asserts CPU operation statistics.
pub fn assert_cpu_stats(stats: &OpStats, label: &str) {
    assert_eq!(stats.backend(), Backend::Cpu, "{label}: backend");
    assert_eq!(stats.adapter_name(), None, "{label}: adapter");
    assert_eq!(stats.stages(), 1, "{label}: stages");
    assert_eq!(stats.dispatches(), 0, "{label}: dispatches");
}

/// Asserts GPU operation statistics, including dispatch counts for non-empty work.
pub fn assert_gpu_stats(ctx: &GpuContext, stats: &OpStats, label: &str, expect_work: bool) {
    assert!(
        matches!(stats.backend(), Backend::Gpu(_)),
        "{label}: expected GPU backend, got {:?}",
        stats.backend()
    );
    let expected_adapter = adapter_name(ctx);
    assert!(!expected_adapter.is_empty(), "{label}: adapter name empty");
    assert_eq!(
        stats.adapter_name(),
        Some(expected_adapter.as_str()),
        "{label}: adapter"
    );
    if expect_work {
        assert!(stats.stages() > 0, "{label}: stages {}", stats.stages());
        assert!(
            stats.dispatches() > 0,
            "{label}: dispatches {}",
            stats.dispatches()
        );
        assert!(
            stats.dispatches() >= stats.stages(),
            "{label}: dispatches {} < stages {}",
            stats.dispatches(),
            stats.stages()
        );
    }
    assert!(
        stats.elapsed() <= common::gpu_elapsed_limit(&expected_adapter),
        "{label}: elapsed {:?}",
        stats.elapsed()
    );
}

// ---------------------------------------------------------------------------
// Bunny fixture discovery
// ---------------------------------------------------------------------------

fn bunny_missing(message: &str) -> Option<PathBuf> {
    if require_flag("WGMESH_REQUIRE_BUNNY") {
        panic!("bunny fixture required: {message}");
    }
    eprintln!("skipping bunny gate: {message}");
    None
}

/// Resolves the bunny PLY path from `WGMESH_BUNNY_PATH` or the test cache.
///
/// The default cache is `${WGMESH_TEST_CACHE:-<workspace-root>/target/test-cache}`.
/// Returns `None` with an explicit skip message when the file is absent and
/// `WGMESH_REQUIRE_BUNNY` is unset; panics when it is required.
pub fn bunny_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("WGMESH_BUNNY_PATH") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
        return bunny_missing("WGMESH_BUNNY_PATH does not point to a file");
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
        Some(path)
    } else {
        bunny_missing("bunny cache file is absent")
    }
}

/// Loads the cached bunny mesh, or returns `None` under skip semantics.
pub fn load_bunny() -> Option<MeshData> {
    let path = bunny_path()?;
    match wgmesh::io::load_mesh(&path) {
        Ok(data) => Some(data),
        Err(err) => panic!("failed to load bunny fixture: {err}"),
    }
}

// ---------------------------------------------------------------------------
// CLI discovery and process helpers
// ---------------------------------------------------------------------------

fn cli_missing(message: &str) -> Option<PathBuf> {
    if require_flag("WGMESH_REQUIRE_CLI") {
        panic!("CLI required: {message}");
    }
    eprintln!("skipping CLI parity test: {message}");
    None
}

/// Discovers the `wgmesh` CLI binary without a crate dependency.
///
/// Order: `WGMESH_CLI_BIN`, `CARGO_BIN_EXE_wgmesh`, then `wgmesh`/`wgmesh.exe`
/// in every ancestor directory of the test executable (nearest first). Missing
/// binaries skip with a printed message unless `WGMESH_REQUIRE_CLI` is set.
pub fn cli_binary() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("WGMESH_CLI_BIN") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
        return cli_missing("WGMESH_CLI_BIN does not point to a file");
    }
    if let Some(path) = std::env::var_os("CARGO_BIN_EXE_wgmesh") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    if let Ok(executable) = std::env::current_exe() {
        for dir in executable.ancestors().skip(1) {
            for name in ["wgmesh", "wgmesh.exe"] {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    cli_missing("wgmesh binary not found; set WGMESH_CLI_BIN or build wgmesh-cli")
}

/// Captured result of a CLI process invocation.
pub struct CliOutput {
    pub status: i32,
    pub stdout: String,
    pub stderr: String,
}

impl CliOutput {
    /// Asserts the process exited with `expected`.
    pub fn assert_exit(&self, expected: i32, label: &str) {
        assert_eq!(
            self.status, expected,
            "{label}: exit status {}\nstdout:\n{}\nstderr:\n{}",
            self.status, self.stdout, self.stderr
        );
    }

    /// Asserts the process succeeded.
    pub fn assert_success(&self, label: &str) {
        self.assert_exit(0, label);
    }

    /// Asserts stdout parsed as one JSON object and returned it.
    pub fn json_object(&self, label: &str) -> Json {
        let trimmed = self.stdout.trim();
        assert!(
            trimmed.starts_with('{') && trimmed.ends_with('}'),
            "{label}: expected one JSON object on stdout, got:\n{trimmed}\nstderr:\n{}",
            self.stderr
        );
        let value = Json::parse(trimmed);
        assert!(
            matches!(value, Json::Object(_)),
            "{label}: JSON stdout is not an object: {value:?}"
        );
        value
    }

    /// Asserts an error invocation produced no stdout and one diagnostic line.
    pub fn assert_error(&self, expected_status: i32, label: &str) {
        self.assert_exit(expected_status, label);
        assert!(
            self.stdout.trim().is_empty(),
            "{label}: expected empty stdout on error, got: {}",
            self.stdout
        );
        let stderr = self.stderr.trim();
        assert!(!stderr.is_empty(), "{label}: expected an error message");
        assert_eq!(
            stderr.lines().count(),
            1,
            "{label}: expected one error line on stderr, got:\n{stderr}"
        );
    }
}

/// Runs the CLI binary with `args`, capturing output.
pub fn run_cli<I, S>(binary: &Path, args: I) -> CliOutput
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let output = Command::new(binary)
        .args(args)
        .output()
        .unwrap_or_else(|err| panic!("failed to spawn {}: {err}", binary.display()));
    CliOutput {
        status: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

/// Searches recursively for an object key.
pub fn find_key<'a>(json: &'a Json, key: &str) -> Option<&'a Json> {
    let mut found = find_keys(json, key);
    found.drain(..).next()
}

/// Collects every object key equal to `key` in document order.
pub fn find_keys<'a>(json: &'a Json, key: &str) -> Vec<&'a Json> {
    let mut found = Vec::new();
    collect_keys(json, &mut |entry_key, value| {
        if entry_key == key {
            found.push(value);
        }
    });
    found
}

/// Collects every object key containing `needle` (case-insensitive).
pub fn find_keys_containing<'a>(json: &'a Json, needle: &str) -> Vec<(&'a str, &'a Json)> {
    let needle_lower = needle.to_ascii_lowercase();
    let mut found = Vec::new();
    collect_key_pairs(json, &mut |entry_key, value| {
        if entry_key.to_ascii_lowercase().contains(&needle_lower) {
            found.push((entry_key, value));
        }
    });
    found
}

fn collect_keys<'a>(json: &'a Json, visit: &mut impl FnMut(&'a str, &'a Json)) {
    match json {
        Json::Object(entries) => {
            for (key, value) in entries {
                visit(key, value);
                collect_keys(value, visit);
            }
        }
        Json::Array(values) => {
            for value in values {
                collect_keys(value, visit);
            }
        }
        _ => {}
    }
}

fn collect_key_pairs<'a>(json: &'a Json, visit: &mut impl FnMut(&'a str, &'a Json)) {
    collect_keys(json, visit);
}

/// Returns whether the JSON document contains at least one numeric leaf.
pub fn has_number_leaf(json: &Json) -> bool {
    match json {
        Json::Number(_) => true,
        Json::Array(values) => values.iter().any(has_number_leaf),
        Json::Object(entries) => entries.iter().any(|(_, value)| has_number_leaf(value)),
        _ => false,
    }
}

/// Asserts a tolerant summary shape for `clean`/`simplify` JSON output.
///
/// The exact per-command schema is owned by the CLI; this checks that output
/// is a non-empty JSON object with numeric counts/stats, a vertex/face/stage
/// field, and that any reported backend field reflects `expected_backend`.
pub fn assert_summary_json_shape(json: &Json, expected_backend: &str, label: &str) {
    let entries = json
        .as_object()
        .unwrap_or_else(|| panic!("{label}: summary is not a JSON object"));
    assert!(!entries.is_empty(), "{label}: summary object is empty");
    assert!(
        has_number_leaf(json),
        "{label}: summary has no numeric counts/stats: {json:?}"
    );
    let count_fields = find_keys_containing(json, "vert");
    let face_fields = find_keys_containing(json, "face");
    let stage_fields = find_keys_containing(json, "stage");
    let dispatch_fields = find_keys_containing(json, "dispatch");
    assert!(
        !count_fields.is_empty()
            || !face_fields.is_empty()
            || !stage_fields.is_empty()
            || !dispatch_fields.is_empty(),
        "{label}: summary has no vertex/face/stage/dispatch fields: {json:?}"
    );
    for (key, value) in find_keys_containing(json, "backend") {
        let reported = value
            .as_str()
            .unwrap_or_else(|| panic!("{label}: {key} is not a string: {value:?}"));
        assert!(
            reported.to_ascii_lowercase().contains(expected_backend),
            "{label}: {key} reports {reported:?}, expected {expected_backend:?}"
        );
    }
}

fn summary_usize(json: &Json, key: &str, label: &str) -> usize {
    json.get(key)
        .and_then(Json::as_usize)
        .unwrap_or_else(|| panic!("{label}: summary missing numeric field {key}: {json:?}"))
}

fn summary_non_negative_ms(json: &Json, label: &str) -> f64 {
    let value = json
        .get("elapsed_ms")
        .and_then(Json::as_f64)
        .unwrap_or_else(|| panic!("{label}: summary missing numeric elapsed_ms: {json:?}"));
    assert!(value >= 0.0, "{label}: elapsed_ms {value}");
    value
}

/// Asserts exact `clean` JSON counts, stage ordering and per-stage count chain.
///
/// Count pairs are `(vertices, faces)`.
pub fn assert_clean_summary_json(
    json: &Json,
    expected_backend: &str,
    input_counts: (usize, usize),
    expected_counts: (usize, usize),
    expected_stages: &[&str],
    label: &str,
) {
    let (input_vertices, input_faces) = input_counts;
    let (expected_vertices, expected_faces) = expected_counts;
    assert_summary_json_shape(json, expected_backend, label);
    assert_eq!(
        summary_usize(json, "vertices", label),
        expected_vertices,
        "{label}: summary vertices"
    );
    assert_eq!(
        summary_usize(json, "faces", label),
        expected_faces,
        "{label}: summary faces"
    );
    let stages = json
        .get("stages")
        .and_then(Json::as_array)
        .unwrap_or_else(|| panic!("{label}: summary missing stages array: {json:?}"));
    assert_eq!(stages.len(), expected_stages.len(), "{label}: stage count");
    let mut current_vertices = input_vertices;
    let mut current_faces = input_faces;
    for (index, (stage, expected_name)) in stages.iter().zip(expected_stages).enumerate() {
        let stage_label = format!("{label} stage {index}");
        assert_eq!(
            stage.get("name").and_then(Json::as_str),
            Some(*expected_name),
            "{stage_label}: stage name"
        );
        let vertices_before = summary_usize(stage, "vertices_before", &stage_label);
        let vertices_after = summary_usize(stage, "vertices_after", &stage_label);
        let faces_before = summary_usize(stage, "faces_before", &stage_label);
        let faces_after = summary_usize(stage, "faces_after", &stage_label);
        assert_eq!(
            vertices_before, current_vertices,
            "{stage_label}: vertices_before"
        );
        assert_eq!(faces_before, current_faces, "{stage_label}: faces_before");
        assert!(
            summary_usize(stage, "stages", &stage_label) >= 1,
            "{stage_label}: reported no execution stages"
        );
        summary_usize(stage, "dispatches", &stage_label);
        summary_non_negative_ms(stage, &stage_label);
        current_vertices = vertices_after;
        current_faces = faces_after;
    }
    assert_eq!(
        current_vertices, expected_vertices,
        "{label}: final stage vertices disagree with summary vertices"
    );
    assert_eq!(
        current_faces, expected_faces,
        "{label}: final stage faces disagree with summary faces"
    );
}

/// Asserts exact `simplify` JSON counts, target, stage stats and loaded mesh agreement.
pub fn assert_simplify_summary_json(
    json: &Json,
    expected_backend: &str,
    input_vertices: usize,
    input_faces: usize,
    loaded: &MeshData,
    target_faces: usize,
    label: &str,
) {
    assert_summary_json_shape(json, expected_backend, label);
    assert_eq!(
        summary_usize(json, "vertices", label),
        loaded.num_vertices(),
        "{label}: summary vertices"
    );
    assert_eq!(
        summary_usize(json, "faces", label),
        loaded.num_faces(),
        "{label}: summary faces"
    );
    assert_eq!(
        summary_usize(json, "vertices_before", label),
        input_vertices,
        "{label}: summary vertices_before"
    );
    assert_eq!(
        summary_usize(json, "faces_before", label),
        input_faces,
        "{label}: summary faces_before"
    );
    assert_eq!(
        summary_usize(json, "target_faces", label),
        target_faces,
        "{label}: summary target_faces"
    );
    assert!(
        summary_usize(json, "stages", label) >= 1,
        "{label}: summary reported no execution stages"
    );
    summary_usize(json, "dispatches", label);
    summary_non_negative_ms(json, label);
}

/// Unique temporary directory removed on drop.
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// Creates a fresh temporary directory tagged with the process id and `name`.
    pub fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("wgmesh-m2-task-9-{}-{name}", std::process::id()));
        if let Err(err) = fs::remove_dir_all(&path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            panic!("failed to clear temp dir {}: {err}", path.display());
        }
        if let Err(err) = fs::create_dir_all(&path) {
            panic!("failed to create temp dir {}: {err}", path.display());
        }
        Self { path }
    }

    /// Returns the temporary directory path.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Applies `remove_small_connected_components` with the given minimum area.
pub fn remove_small_components(mesh: &mut Mesh, min_area: f32) -> OpStats {
    mesh.remove_small_connected_components(
        RemoveSmallComponentsOptions::default().with_min_area(min_area),
    )
    .unwrap_or_else(|err| panic!("remove_small_connected_components failed: {err}"))
}

// ---------------------------------------------------------------------------
// M3 parity fixture helpers
// ---------------------------------------------------------------------------

/// Directory containing the committed M3 BVH golden fixture.
pub const M3_FIXTURES_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/m3");

/// Joins `relative` under the committed M3 fixture directory.
pub fn m3_fixture_path(relative: &str) -> PathBuf {
    Path::new(M3_FIXTURES_DIR).join(relative)
}

/// Reads and parses a committed M3 JSON fixture with `serde_json`.
pub fn load_m3_json(relative: &str) -> serde_json::Value {
    let path = m3_fixture_path(relative);
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("failed to read M3 fixture {relative}: {err}"));
    serde_json::from_str(&text)
        .unwrap_or_else(|err| panic!("failed to parse M3 fixture {relative}: {err}"))
}

/// Loads the committed M3 BVH golden fixture.
pub fn load_m3_bvh_queries() -> serde_json::Value {
    load_m3_json("bvh_queries.json")
}

/// Returns the reference remesh golden fixture directory.
///
/// The fixtures belong to `wgmesh-cpu` and are read-only here; they are never
/// regenerated by tests.
pub fn remesh_fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../wgmesh-cpu/tests/fixtures/remesh")
}

/// Returns the directory for one reference remesh golden (`cube_res32`, etc.).
pub fn remesh_fixture_dir(name: &str) -> PathBuf {
    remesh_fixtures_dir().join(name)
}

/// Reads a gzip-compressed float32 `.npy` matrix as row-major values.
pub fn read_npy_gz_f32(path: &Path) -> Vec<f32> {
    use flate2::read::GzDecoder;
    use ndarray::Array2;
    use ndarray_npy::ReadNpyExt;

    let file = fs::File::open(path)
        .unwrap_or_else(|err| panic!("failed to open {}: {err}", path.display()));
    let decoder = GzDecoder::new(std::io::BufReader::new(file));
    let array: Array2<f32> = Array2::read_npy(decoder)
        .unwrap_or_else(|err| panic!("failed to read npy {}: {err}", path.display()));
    array.iter().copied().collect()
}

/// Reads a gzip-compressed int32 `.npy` matrix as row-major `u32` values.
pub fn read_npy_gz_u32(path: &Path) -> Vec<u32> {
    use flate2::read::GzDecoder;
    use ndarray::Array2;
    use ndarray_npy::ReadNpyExt;

    let file = fs::File::open(path)
        .unwrap_or_else(|err| panic!("failed to open {}: {err}", path.display()));
    let decoder = GzDecoder::new(std::io::BufReader::new(file));
    let array: Array2<i32> = Array2::read_npy(decoder)
        .unwrap_or_else(|err| panic!("failed to read npy {}: {err}", path.display()));
    array.iter().map(|&value| value as u32).collect()
}

/// Divergence-theorem net signed volume of flat triangle data in `f64`.
///
/// Outputs of the reference dual-contouring pipeline are closed nested shells
/// with consistent winding (outer shell positive, inner cavity negative), so
/// this returns the net signed volume matching the reference goldens rather than
/// the sum of absolute shell volumes.
pub fn signed_volume_flat(vertices: &[f32], faces: &[u32]) -> f64 {
    assert_eq!(vertices.len() % 3, 0, "vertex buffer must hold xyz triples");
    assert_eq!(faces.len() % 3, 0, "face buffer must hold triangles");
    let mut volume = 0.0f64;
    for triangle in faces.as_chunks::<3>().0 {
        let mut points = [[0.0f64; 3]; 3];
        for (slot, &index) in points.iter_mut().zip(triangle.iter()) {
            let base = index as usize * 3;
            assert!(
                base + 2 < vertices.len(),
                "face index {index} outside the vertex buffer"
            );
            *slot = [
                f64::from(vertices[base]),
                f64::from(vertices[base + 1]),
                f64::from(vertices[base + 2]),
            ];
        }
        let [a, b, c] = points;
        volume += (a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))
            / 6.0;
    }
    volume
}

/// Signed volume of a `MeshData` mesh in `f64`.
pub fn signed_mesh_volume(data: &MeshData) -> f64 {
    signed_volume_flat(data.as_flat_vertices(), data.as_flat_faces())
}

/// Validates remesh output invariants shared by CPU, GPU and golden tests.
///
/// Checks finite vertex positions, in-range face indices, no repeated vertex
/// index inside a triangle, and (when `require_nonempty`) at least one face.
pub fn assert_remesh_output_valid(data: &MeshData, label: &str, require_nonempty: bool) {
    data.validate()
        .unwrap_or_else(|err| panic!("{label}: invalid output mesh: {err}"));
    if require_nonempty {
        assert!(
            data.num_vertices() > 0 && data.num_faces() > 0,
            "{label}: remesh output must be non-empty"
        );
    }
    let vertex_count = data.num_vertices();
    for (vertex, position) in data.positions().iter().enumerate() {
        assert!(
            position.iter().all(|value| value.is_finite()),
            "{label}: vertex {vertex} has non-finite position {position:?}"
        );
    }
    for (face_id, face) in data.faces().iter().enumerate() {
        for &index in face {
            assert!(
                (index as usize) < vertex_count,
                "{label}: face {face_id} index {index} outside {vertex_count} vertices"
            );
        }
        assert!(
            face[0] != face[1] && face[1] != face[2] && face[0] != face[2],
            "{label}: face {face_id} repeats a vertex index: {face:?}"
        );
    }
}

fn remesh_points_close(a: [f32; 3], b: [f32; 3], tolerance: f32) -> bool {
    (0..3).all(|axis| (a[axis] - b[axis]).abs() <= tolerance)
}

/// Order-insensitive vertex-set comparison within `tolerance` (absolute).
///
/// Mirrors the reference golden test semantics: every expected vertex
/// must have a distinct actual vertex within `tolerance` using a sorted-grid
/// candidate search (deterministic, no hash maps).
pub fn assert_vertex_sets_within(
    actual: &[[f32; 3]],
    expected: &[[f32; 3]],
    tolerance: f32,
    label: &str,
) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: vertex count mismatch"
    );
    if actual
        .iter()
        .zip(expected.iter())
        .all(|(a, b)| remesh_points_close(*a, *b, tolerance))
    {
        return;
    }
    let cell = (tolerance * 2.0).max(1e-6);
    let cell_key = |point: [f32; 3]| -> (i32, i32, i32) {
        (
            (point[0] / cell).round() as i32,
            (point[1] / cell).round() as i32,
            (point[2] / cell).round() as i32,
        )
    };
    let mut buckets: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
    for (index, point) in actual.iter().enumerate() {
        buckets.entry(cell_key(*point)).or_default().push(index);
    }
    let mut used = vec![false; actual.len()];
    let mut worst = 0.0f32;
    for (ordinal, &point) in expected.iter().enumerate() {
        let (kx, ky, kz) = cell_key(point);
        let mut best = f32::INFINITY;
        let mut best_index = usize::MAX;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(indices) = buckets.get(&(kx + dx, ky + dy, kz + dz)) else {
                        continue;
                    };
                    for &index in indices {
                        if used[index] {
                            continue;
                        }
                        let candidate = actual[index];
                        let distance = ((point[0] - candidate[0]).powi(2)
                            + (point[1] - candidate[1]).powi(2)
                            + (point[2] - candidate[2]).powi(2))
                        .sqrt();
                        if distance < best {
                            best = distance;
                            best_index = index;
                        }
                    }
                }
            }
        }
        assert!(
            best_index != usize::MAX && best <= tolerance,
            "{label}: expected vertex {ordinal} {point:?} has no unused actual vertex within {tolerance} (nearest distance {best})"
        );
        used[best_index] = true;
        worst = worst.max(best);
    }
    eprintln!("{label}: max matched vertex distance {worst}");
}

/// Asserts remesh parity: exact vertex/face counts, vertex set within `1e-4`,
/// and volume within `abs(diff) <= 1e-4 * max(abs(expected), 1.0)`.
///
/// Face arrays are intentionally not compared here because project-back and
/// backends may order vertices deterministically while the reference
/// vertex order is a hash/index artifact; callers compare faces explicitly
/// where the plan requires exact deterministic topology.
pub fn assert_remesh_parity(actual: &MeshData, expected: &MeshData, label: &str) {
    assert_remesh_output_valid(actual, &format!("{label} actual"), false);
    assert_remesh_output_valid(expected, &format!("{label} expected"), false);
    assert_eq!(
        actual.num_vertices(),
        expected.num_vertices(),
        "{label}: vertex count differs"
    );
    assert_eq!(
        actual.num_faces(),
        expected.num_faces(),
        "{label}: face count differs"
    );
    assert_vertex_sets_within(actual.positions(), expected.positions(), 1e-4, label);
    let actual_volume = signed_mesh_volume(actual);
    let expected_volume = signed_mesh_volume(expected);
    let tolerance = 1e-4 * expected_volume.abs().max(1.0);
    assert!(
        (actual_volume - expected_volume).abs() <= tolerance,
        "{label}: volume actual {actual_volume} expected {expected_volume} (tolerance {tolerance})"
    );
}
