use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("wgmesh-cli-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("temp dir created");
        Self { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn file_arg(&self, name: &str) -> String {
        self.file(name)
            .to_str()
            .expect("temp path is UTF-8")
            .to_owned()
    }

    fn write_query(&self, name: &str, contents: &str) -> String {
        fs::write(self.file(name), contents).expect("query file written");
        self.file_arg(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn fixture(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
        .to_str()
        .expect("fixture path is UTF-8")
        .to_owned()
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_wgmesh"))
        .args(args)
        .output()
        .expect("wgmesh binary runs")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn parse_json(output: &Output) -> Value {
    let text = stdout(output);
    assert_eq!(
        text.lines().count(),
        1,
        "stdout must be exactly one JSON line: {text:?}"
    );
    serde_json::from_str(&text).expect("stdout is valid JSON")
}

fn sorted_keys(value: &Value) -> Vec<&str> {
    let mut keys: Vec<&str> = value
        .as_object()
        .expect("JSON object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    keys
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("JSON number")
}

fn assert_close(value: &Value, expected: f64) {
    let got = number(value);
    assert!(
        (got - expected).abs() < 1e-5,
        "got {got}, expected {expected}"
    );
}

fn assert_vec3_close(value: &Value, expected: [f64; 3]) {
    let items = value.as_array().expect("JSON array");
    assert_eq!(items.len(), 3, "{value}");
    for (axis, item) in items.iter().enumerate() {
        let got = number(item);
        assert!(
            (got - expected[axis]).abs() < 1e-5,
            "axis {axis}: got {got}, expected {}",
            expected[axis]
        );
    }
}

fn assert_sanitized_error(output: &Output, temp: &TempDir, expected: &[&str]) {
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(output));
    assert!(stdout(output).is_empty(), "stdout: {}", stdout(output));
    let message = stderr(output);
    assert_eq!(message.trim().lines().count(), 1, "{message:?}");
    for fragment in expected {
        assert!(
            message.contains(fragment),
            "missing {fragment:?} in {message:?}"
        );
    }
    let temp_path = temp.path.to_str().expect("temp path is UTF-8");
    assert!(
        !message.contains(temp_path),
        "error must not include absolute paths: {message}"
    );
}

#[test]
fn bvh_unsigned_json_reports_distances_and_fields() {
    let temp = TempDir::new("bvh-unsigned");
    let query = temp.write_query("queries.txt", "0 0 0\n2 0.5 -0.5\n0.5 0.25 -1\n");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "unsigned",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(
        sorted_keys(&report),
        [
            "adapter",
            "backend",
            "dispatches",
            "elapsed_ms",
            "mode",
            "queries",
            "requested_backend",
            "stages",
            "uvw",
            "wgpu_backend",
        ]
    );
    assert_eq!(report["mode"], "unsigned");
    assert_eq!(report["uvw"], false);
    assert_eq!(report["backend"], "cpu");
    assert_eq!(report["requested_backend"], "cpu");
    assert!(report["adapter"].is_null());
    assert!(report["wgpu_backend"].is_null());
    assert_eq!(report["stages"], 1);
    assert_eq!(report["dispatches"], 0);
    assert!(report["elapsed_ms"].is_number());
    let queries = report["queries"].as_array().expect("queries array");
    assert_eq!(queries.len(), 3);
    for query in queries {
        assert_eq!(sorted_keys(query), ["distance", "face_id"]);
    }
    assert_close(&queries[0]["distance"], 1.0);
    assert_eq!(queries[0]["face_id"], 0);
    assert_close(&queries[1]["distance"], 1.0);
    assert_eq!(queries[1]["face_id"], 7);
    assert_close(&queries[2]["distance"], 0.0);
    assert_eq!(queries[2]["face_id"], 0);
}

#[test]
fn bvh_unsigned_uvw_reports_finite_barycentric_values() {
    let temp = TempDir::new("bvh-unsigned-uvw");
    let query = temp.write_query("queries.txt", "0 0 0\n2 0.5 -0.5\n");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "unsigned",
        "--uvw",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["uvw"], true);
    let queries = report["queries"].as_array().expect("queries array");
    assert_eq!(queries.len(), 2);
    for query in queries {
        assert_eq!(sorted_keys(query), ["distance", "face_id", "uvw"]);
        let uvw = query["uvw"].as_array().expect("uvw array");
        assert_eq!(uvw.len(), 3);
        let sum: f64 = uvw.iter().map(number).sum();
        assert!((sum - 1.0).abs() < 1e-5, "uvw sum {sum}");
        for component in uvw {
            let value = number(component);
            assert!((0.0..=1.0).contains(&value), "uvw {value}");
        }
    }
    assert_vec3_close(&queries[0]["uvw"], [0.5, 0.0, 0.5]);
    assert_vec3_close(&queries[1]["uvw"], [0.25, 0.25, 0.5]);
}

#[test]
fn bvh_signed_watertight_inside_outside_signs() {
    let temp = TempDir::new("bvh-watertight");
    let query = temp.write_query("queries.txt", "0 0 0\n2 0.5 -0.5\n");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "signed",
        "--signed-mode",
        "watertight",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["mode"], "signed");
    assert_eq!(report["signed_mode"], "watertight");
    assert_eq!(report["uvw"], false);
    let queries = report["queries"].as_array().expect("queries array");
    assert_eq!(queries.len(), 2);
    // The existing cube fixture is inward-wound, so the watertight normal-side
    // sign is positive inside and negative outside.
    assert_close(&queries[0]["distance"], 1.0);
    assert_eq!(queries[0]["face_id"], 0);
    assert_close(&queries[1]["distance"], -1.0);
    assert_eq!(queries[1]["face_id"], 7);
}

#[test]
fn bvh_signed_raystab_inside_outside_signs() {
    let temp = TempDir::new("bvh-raystab");
    let query = temp.write_query("queries.txt", "0 0 0\n2 0.5 -0.5\n");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "signed",
        "--signed-mode",
        "raystab",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["mode"], "signed");
    assert_eq!(report["signed_mode"], "raystab");
    let queries = report["queries"].as_array().expect("queries array");
    assert_eq!(queries.len(), 2);
    assert_close(&queries[0]["distance"], -1.0);
    assert_eq!(queries[0]["face_id"], 0);
    assert_close(&queries[1]["distance"], 1.0);
    assert_eq!(queries[1]["face_id"], 7);
}

#[test]
fn bvh_signed_without_signed_mode_defaults_to_watertight() {
    let temp = TempDir::new("bvh-default-signed");
    let query = temp.write_query("queries.txt", "0 0 0\n2 0.5 -0.5\n");
    let implicit = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "signed",
        "--backend",
        "cpu",
        "--json",
    ]);
    let explicit = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "signed",
        "--signed-mode",
        "watertight",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(implicit.status.success(), "stderr: {}", stderr(&implicit));
    assert!(explicit.status.success(), "stderr: {}", stderr(&explicit));
    let implicit_report = parse_json(&implicit);
    let explicit_report = parse_json(&explicit);
    assert_eq!(implicit_report["signed_mode"], "watertight");
    assert_eq!(
        implicit_report["signed_mode"],
        explicit_report["signed_mode"]
    );
    assert_eq!(implicit_report["queries"], explicit_report["queries"]);
}

#[test]
fn bvh_ray_hit_and_miss_json_fields() {
    let temp = TempDir::new("bvh-ray");
    let query = temp.write_query("queries.txt", "0 0 -5 0 0 1\n0 0 -5 0 0 -1\n");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "ray",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(
        sorted_keys(&report),
        [
            "adapter",
            "backend",
            "dispatches",
            "elapsed_ms",
            "mode",
            "queries",
            "requested_backend",
            "stages",
            "wgpu_backend",
        ]
    );
    assert_eq!(report["mode"], "ray");
    assert!(report.get("signed_mode").is_none());
    assert!(report.get("uvw").is_none());
    let queries = report["queries"].as_array().expect("queries array");
    assert_eq!(queries.len(), 2);
    for query in queries {
        assert_eq!(sorted_keys(query), ["depth", "face_id", "position"]);
    }
    assert_vec3_close(&queries[0]["position"], [0.0, 0.0, -1.0]);
    assert_eq!(queries[0]["face_id"], 0);
    assert_close(&queries[0]["depth"], 4.0);
    assert_vec3_close(&queries[1]["position"], [0.0, 0.0, -1005.0]);
    assert!(queries[1]["face_id"].is_null());
    assert_close(&queries[1]["depth"], 1000.0);
}

#[test]
fn bvh_signed_uvw_and_schema_are_mode_specific() {
    let temp = TempDir::new("bvh-signed-schema");
    let query = temp.write_query("queries.txt", "0 0 0\n2 0.5 -0.5\n");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "signed",
        "--signed-mode",
        "raystab",
        "--uvw",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(
        sorted_keys(&report),
        [
            "adapter",
            "backend",
            "dispatches",
            "elapsed_ms",
            "mode",
            "queries",
            "requested_backend",
            "signed_mode",
            "stages",
            "uvw",
            "wgpu_backend",
        ]
    );
    assert_eq!(report["signed_mode"], "raystab");
    assert_eq!(report["uvw"], true);
    let queries = report["queries"].as_array().expect("queries array");
    for query in queries {
        assert_eq!(sorted_keys(query), ["distance", "face_id", "uvw"]);
        assert_eq!(query["uvw"].as_array().map(Vec::len), Some(3));
    }

    let omitted = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "signed",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(omitted.status.success(), "stderr: {}", stderr(&omitted));
    let omitted_report = parse_json(&omitted);
    assert_eq!(omitted_report["uvw"], false);
    for query in omitted_report["queries"].as_array().expect("queries array") {
        assert_eq!(sorted_keys(query), ["distance", "face_id"]);
    }
}

#[test]
fn bvh_query_file_comments_and_blank_lines_are_ignored() {
    let temp = TempDir::new("bvh-comments");
    let query = temp.write_query(
        "queries.txt",
        "# leading comment\n   \n   # indented comment\n0 0 0\n\t\n2 0.5 -0.5\n",
    );
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "unsigned",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    let queries = report["queries"].as_array().expect("queries array");
    assert_eq!(queries.len(), 2);
    assert_close(&queries[0]["distance"], 1.0);
    assert_eq!(queries[0]["face_id"], 0);
    assert_close(&queries[1]["distance"], 1.0);
    assert_eq!(queries[1]["face_id"], 7);
}

#[test]
fn bvh_empty_and_comment_only_query_files_yield_empty_queries() {
    let temp = TempDir::new("bvh-empty");
    let cases = [
        ("empty-unsigned.txt", "", "unsigned"),
        ("empty-signed.txt", "# nothing here\n\n", "signed"),
        ("empty-ray.txt", "", "ray"),
    ];
    for (name, contents, mode) in cases {
        let query = temp.write_query(name, contents);
        let output = run(&[
            "bvh",
            &fixture("cube.obj"),
            "--query",
            &query,
            "--mode",
            mode,
            "--backend",
            "cpu",
            "--json",
        ]);
        assert!(
            output.status.success(),
            "{mode} stderr: {}",
            stderr(&output)
        );
        let report = parse_json(&output);
        assert_eq!(report["mode"], mode);
        assert_eq!(
            report["queries"].as_array().map(Vec::len),
            Some(0),
            "{report}"
        );
        assert_eq!(report["backend"], "cpu");
        assert_eq!(report["stages"], 1);
        assert_eq!(report["dispatches"], 0);
        if mode == "ray" {
            assert!(report.get("uvw").is_none());
            assert!(report.get("signed_mode").is_none());
        } else {
            assert_eq!(report["uvw"], false);
        }
    }
}

#[test]
fn bvh_malformed_query_lines_exit_one_with_line_number() {
    let temp = TempDir::new("bvh-malformed");
    let cases = [
        (
            "\n# comment\n1 2\n",
            "unsigned",
            3,
            "expected 3 coordinates, got 2",
        ),
        ("1 2 x\n", "unsigned", 1, "invalid number for point"),
        ("0 0 0\n", "ray", 1, "expected 6 values"),
        (
            "0 0 0 0 0 x\n",
            "ray",
            1,
            "invalid number for ray direction",
        ),
    ];
    for (index, (contents, mode, line, fragment)) in cases.into_iter().enumerate() {
        let name = format!("bad-{index}.txt");
        let query = temp.write_query(&name, contents);
        let output = run(&[
            "bvh",
            &fixture("cube.obj"),
            "--query",
            &query,
            "--mode",
            mode,
            "--backend",
            "cpu",
        ]);
        assert_sanitized_error(&output, &temp, &[&name, &format!("line {line}"), fragment]);
    }
}

#[test]
fn bvh_utf8_bom_query_file_is_accepted() {
    let temp = TempDir::new("bvh-bom");
    let query = temp.write_query("bom.txt", "\u{feff}0 0 0\n");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "unsigned",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    let queries = report["queries"].as_array().expect("queries array");
    assert_eq!(queries.len(), 1);
    assert_close(&queries[0]["distance"], 1.0);
}

#[test]
fn bvh_out_of_range_distance_point_reports_line_number() {
    let temp = TempDir::new("bvh-point-range");
    let query = temp.write_query("range.txt", "0 0 0\n1e20 0 0\n");
    for mode in ["unsigned", "signed"] {
        let output = run(&[
            "bvh",
            &fixture("cube.obj"),
            "--query",
            &query,
            "--mode",
            mode,
            "--backend",
            "cpu",
        ]);
        assert_sanitized_error(
            &output,
            &temp,
            &["range.txt", "line 2", "distance-query coordinate range"],
        );
    }
}

#[test]
fn bvh_non_finite_query_values_exit_one_with_line_number() {
    let temp = TempDir::new("bvh-non-finite");
    let cases = [
        (
            "0 0 0\n# comment\nnan 0 0\n",
            "unsigned",
            3,
            "point must be finite",
        ),
        ("0 0 0 0 inf 0\n", "ray", 1, "ray direction must be finite"),
        ("inf 0 0 0 0 1\n", "ray", 1, "ray origin must be finite"),
    ];
    for (index, (contents, mode, line, fragment)) in cases.into_iter().enumerate() {
        let name = format!("nonfinite-{index}.txt");
        let query = temp.write_query(&name, contents);
        let output = run(&[
            "bvh",
            &fixture("cube.obj"),
            "--query",
            &query,
            "--mode",
            mode,
            "--backend",
            "cpu",
        ]);
        assert_sanitized_error(&output, &temp, &[&name, &format!("line {line}"), fragment]);
    }
}

#[test]
fn bvh_ray_zero_direction_exits_one_with_line_number() {
    let temp = TempDir::new("bvh-zero-direction");
    let query = temp.write_query("zero.txt", "0 0 -5 0 0 0\n");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "ray",
        "--backend",
        "cpu",
    ]);
    assert_sanitized_error(
        &output,
        &temp,
        &["zero.txt", "line 1", "ray direction must be non-zero"],
    );
}

#[test]
fn bvh_ray_out_of_range_outputs_exit_one_with_line_number() {
    let temp = TempDir::new("bvh-ray-range");
    let cases = ["0 0 0 1e38 0 0\n", "3.4028235e38 0 0 1 0 0\n"];
    for (index, contents) in cases.into_iter().enumerate() {
        let name = format!("range-{index}.txt");
        let query = temp.write_query(&name, contents);
        let output = run(&[
            "bvh",
            &fixture("cube.obj"),
            "--query",
            &query,
            "--mode",
            "ray",
            "--backend",
            "cpu",
        ]);
        assert_sanitized_error(
            &output,
            &temp,
            &[&name, "line 1", "exceed the finite output range"],
        );
    }
}

#[test]
fn bvh_missing_query_file_exits_one_with_sanitized_error() {
    let temp = TempDir::new("bvh-missing-query");
    let missing = temp.file_arg("missing.txt");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &missing,
        "--mode",
        "unsigned",
        "--backend",
        "cpu",
    ]);
    assert_sanitized_error(&output, &temp, &["missing.txt"]);
}

#[test]
fn bvh_oversized_query_file_exits_one_with_limit_error() {
    let temp = TempDir::new("bvh-oversized-query");
    let path = temp.file("queries.txt");
    let file = fs::File::create(&path).expect("oversized query placeholder creates");
    file.set_len(wgmesh::io::MAX_INPUT_BYTES + 1)
        .expect("placeholder reaches limit + 1");
    drop(file);
    let query = temp.file_arg("queries.txt");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "unsigned",
        "--backend",
        "cpu",
    ]);
    assert_sanitized_error(
        &output,
        &temp,
        &["queries.txt", "maximum supported input size"],
    );
}

#[test]
fn bvh_uvw_with_ray_exits_two() {
    let temp = TempDir::new("bvh-uvw-ray");
    let query = temp.write_query("queries.txt", "0 0 0 0 0 1\n");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "ray",
        "--uvw",
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    assert!(stderr(&output).contains("--uvw requires --mode unsigned or --mode signed"));
}

#[test]
fn bvh_signed_mode_with_non_signed_mode_exits_two() {
    let temp = TempDir::new("bvh-signed-mode-conflict");
    let query = temp.write_query("queries.txt", "0 0 0\n");
    for (mode, signed_mode) in [("unsigned", "watertight"), ("ray", "raystab")] {
        let output = run(&[
            "bvh",
            &fixture("cube.obj"),
            "--query",
            &query,
            "--mode",
            mode,
            "--signed-mode",
            signed_mode,
            "--backend",
            "cpu",
        ]);
        assert_eq!(
            output.status.code(),
            Some(2),
            "{mode} stderr: {}",
            stderr(&output)
        );
        assert!(stdout(&output).is_empty());
        assert!(stderr(&output).contains("--signed-mode requires --mode signed"));
    }
}

#[test]
fn bvh_missing_or_invalid_mode_exits_two() {
    let temp = TempDir::new("bvh-mode");
    let query = temp.write_query("queries.txt", "0 0 0\n");
    let missing = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--backend",
        "cpu",
    ]);
    assert_eq!(
        missing.status.code(),
        Some(2),
        "stderr: {}",
        stderr(&missing)
    );
    assert!(stdout(&missing).is_empty());
    assert!(stderr(&missing).contains("--mode"));

    let invalid = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "ortho",
        "--backend",
        "cpu",
    ]);
    assert_eq!(
        invalid.status.code(),
        Some(2),
        "stderr: {}",
        stderr(&invalid)
    );
    assert!(stdout(&invalid).is_empty());
    assert!(stderr(&invalid).contains("--mode"));
}

#[test]
fn bvh_text_mode_prints_query_lines_and_summary() {
    let temp = TempDir::new("bvh-text");
    let query = temp.write_query("queries.txt", "0 0 0\n2 0.5 -0.5\n");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "unsigned",
        "--uvw",
        "--backend",
        "cpu",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(
        text.contains("query 0: distance 1.000000, face_id 0, uvw ["),
        "{text}"
    );
    assert!(
        text.contains("query 1: distance 1.000000, face_id 7, uvw ["),
        "{text}"
    );
    assert!(text.contains("mode: unsigned"), "{text}");
    assert!(text.contains("uvw: true"), "{text}");
    assert!(text.contains("queries: 2"), "{text}");
    assert!(text.contains("backend: cpu"), "{text}");
    assert!(text.contains("stages: 1"), "{text}");
    assert!(text.contains("dispatches: 0"), "{text}");
    assert!(text.contains("elapsed_ms: "), "{text}");
    assert!(!text.contains("{\""), "text mode must not mix JSON: {text}");
}

#[test]
fn bvh_ray_text_mode_reports_miss_as_none() {
    let temp = TempDir::new("bvh-ray-text");
    let query = temp.write_query("queries.txt", "0 0 -5 0 0 1\n0 0 -5 0 0 -1\n");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "ray",
        "--backend",
        "cpu",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(
        text.contains(
            "query 0: position [0.000000, 0.000000, -1.000000], face_id 0, depth 4.000000"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "query 1: position [0.000000, 0.000000, -1005.000000], face_id none, depth 1000.000000"
        ),
        "{text}"
    );
    assert!(text.contains("mode: ray"), "{text}");
    assert!(text.contains("queries: 2"), "{text}");
    assert!(!text.contains("signed_mode:"), "{text}");
    assert!(!text.contains("uvw:"), "{text}");
}

#[test]
fn bvh_verbose_keeps_json_stdout_clean_without_absolute_paths() {
    let temp = TempDir::new("bvh-verbose");
    let query = temp.write_query("queries.txt", "0 0 0\n");
    let output = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "unsigned",
        "--backend",
        "cpu",
        "--json",
        "--verbose",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["mode"], "unsigned");
    let diagnostics = stderr(&output);
    assert!(diagnostics.contains("wgmesh:"), "{diagnostics}");
    assert!(diagnostics.contains("queries.txt"), "{diagnostics}");
    assert!(diagnostics.contains("cube.obj"), "{diagnostics}");
    assert!(
        !diagnostics.contains(env!("CARGO_MANIFEST_DIR")),
        "verbose diagnostics must not leak absolute paths: {diagnostics}"
    );
    let temp_path = temp.path.to_str().expect("temp path is UTF-8");
    assert!(!diagnostics.contains(temp_path), "{diagnostics}");
    let text = stdout(&output);
    assert!(!text.contains(temp_path), "{text}");
}

#[test]
fn bvh_global_flags_before_subcommand() {
    let temp = TempDir::new("bvh-global");
    let query = temp.write_query("queries.txt", "0 0 0\n");
    let output = run(&[
        "--backend",
        "cpu",
        "--json",
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "unsigned",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["mode"], "unsigned");
    assert_eq!(report["backend"], "cpu");
    assert_eq!(report["queries"].as_array().map(Vec::len), Some(1));
}
