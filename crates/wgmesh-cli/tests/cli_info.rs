use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;

mod common;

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

#[test]
fn require_flag_parse_semantics_match_contract() {
    for value in [
        Some("1"),
        Some("true"),
        Some("TRUE"),
        Some("yes"),
        Some(""),
        None,
    ] {
        let expected = value.is_some();
        assert_eq!(common::flag_enabled(value), expected, "value {value:?}");
    }
    for value in [Some("0"), Some("false"), Some("False"), Some("FALSE")] {
        assert!(!common::flag_enabled(value), "value {value:?}");
    }
}

#[test]
fn info_json_cpu_reports_tetra_metrics() {
    let output = run(&["info", &fixture("tetra.obj"), "--backend", "cpu", "--json"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["vertices"], 4);
    assert_eq!(report["faces"], 4);
    assert_eq!(report["edges"], 6);
    assert_eq!(report["boundaries"], 0);
    assert_eq!(report["face_components"], 1);
    assert_eq!(report["boundary_loops"], 0);
    assert_eq!(report["euler_characteristic"], 2);
    assert_eq!(report["backend"], "cpu");
    assert_eq!(report["requested_backend"], "cpu");
    assert!(report["adapter"].is_null());
    assert!(report["wgpu_backend"].is_null());
    assert_eq!(report["stages"], 1);
    assert_eq!(report["dispatches"], 0);
    assert!(report["elapsed_ms"].is_number());
    assert_eq!(report["skipped_analysis"], false);
}

#[test]
fn info_json_skip_analysis_nulls_metrics() {
    let output = run(&[
        "info",
        &fixture("triangle.obj"),
        "--backend",
        "cpu",
        "--skip-analysis",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["vertices"], 3);
    assert_eq!(report["faces"], 1);
    assert!(report["edges"].is_null());
    assert!(report["boundaries"].is_null());
    assert!(report["face_components"].is_null());
    assert!(report["boundary_loops"].is_null());
    assert!(report["euler_characteristic"].is_null());
    assert_eq!(report["stages"], 0);
    assert_eq!(report["dispatches"], 0);
    assert_eq!(report["skipped_analysis"], true);
}

#[test]
fn info_text_mode_reports_fields() {
    let output = run(&["info", &fixture("triangle.obj"), "--backend", "cpu"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("vertices: 3"), "{text}");
    assert!(text.contains("faces: 1"), "{text}");
    assert!(text.contains("edges: 3"), "{text}");
    assert!(text.contains("boundaries: 3"), "{text}");
    assert!(text.contains("euler_characteristic: 1"), "{text}");
    assert!(text.contains("backend: cpu"), "{text}");
    assert!(text.contains("requested_backend: cpu"), "{text}");
    assert!(text.contains("adapter: none"), "{text}");
    assert!(text.contains("wgpu_backend: none"), "{text}");
}

#[test]
fn info_json_diagnostic_fields_have_contract_types() {
    let output = run(&[
        "info",
        &fixture("triangle.obj"),
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    let object = report.as_object().expect("info report is a JSON object");
    for key in ["backend", "requested_backend", "adapter", "wgpu_backend"] {
        assert!(
            object.contains_key(key),
            "missing diagnostic field {key}: {report}"
        );
    }
    assert!(report["backend"].is_string(), "{report}");
    assert!(report["requested_backend"].is_string(), "{report}");
    assert_eq!(report["backend"], "cpu");
    assert_eq!(report["requested_backend"], "cpu");
    assert!(report["adapter"].is_null(), "{report}");
    assert!(report["wgpu_backend"].is_null(), "{report}");
}

#[test]
fn info_global_flags_before_and_after_subcommand() {
    let fixture_path = fixture("tetra.obj");
    let before = run(&["--backend", "cpu", "--json", "info", &fixture_path]);
    let after = run(&["info", &fixture_path, "--backend", "cpu", "--json"]);
    assert!(before.status.success(), "stderr: {}", stderr(&before));
    assert!(after.status.success(), "stderr: {}", stderr(&after));
    let before_report = parse_json(&before);
    let after_report = parse_json(&after);
    for field in [
        "vertices",
        "faces",
        "edges",
        "boundaries",
        "face_components",
        "boundary_loops",
        "euler_characteristic",
        "backend",
        "requested_backend",
        "skipped_analysis",
    ] {
        assert_eq!(before_report[field], after_report[field], "field {field}");
    }
}

#[test]
fn info_quad_counts_boundaries_and_loops() {
    let output = run(&["info", &fixture("quad.obj"), "--backend", "cpu", "--json"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["vertices"], 4);
    assert_eq!(report["faces"], 2);
    assert_eq!(report["edges"], 5);
    assert_eq!(report["boundaries"], 4);
    assert_eq!(report["face_components"], 1);
    assert_eq!(report["boundary_loops"], 1);
    assert_eq!(report["euler_characteristic"], 1);
}

#[test]
fn info_verbose_keeps_json_stdout_clean() {
    let output = run(&[
        "info",
        &fixture("tetra.obj"),
        "--backend",
        "cpu",
        "--json",
        "--verbose",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["vertices"], 4);
    let diagnostics = stderr(&output);
    assert!(diagnostics.contains("wgmesh:"), "{diagnostics}");
    assert!(diagnostics.contains("tetra.obj"), "{diagnostics}");
    assert!(
        !diagnostics.contains(env!("CARGO_MANIFEST_DIR")),
        "verbose diagnostics must not leak absolute paths: {diagnostics}"
    );
}

/// GPU diagnostic contract. Fail-closed: if the CLI reports a missing adapter
/// while `WGMESH_REQUIRE_GPU` is enabled, the test panics instead of skipping.
///
/// The CLI always resolves GPU contexts through `wgpu::Backends::PRIMARY` and
/// exposes no backend mask flag, so this test cannot force DX12 versus Vulkan;
/// the backend matrix uses the testkit `WGMESH_TEST_BACKEND`/
/// `WGMESH_TEST_ADAPTER` selectors instead.
#[test]
fn info_gpu_backend_smoke() {
    if common::cli_gpu_tests_disabled() {
        eprintln!("skipping GPU info smoke: selector disables GPU or targets a software adapter");
        return;
    }
    let output = run(&["info", &fixture("tetra.obj"), "--backend", "gpu", "--json"]);
    if !output.status.success() {
        let message = stderr(&output);
        let gpu_missing = [
            "no suitable GPU adapter",
            "backend unsupported",
            "GPU device lost",
        ]
        .iter()
        .any(|needle| message.contains(needle));
        if gpu_missing && !common::require_flag("WGMESH_REQUIRE_GPU") {
            eprintln!("skipping GPU test: no adapter ({})", message.trim());
            return;
        }
        panic!(
            "GPU info failed: exit {:?}, stderr: {message}",
            output.status.code()
        );
    }
    let report = parse_json(&output);
    assert_eq!(report["vertices"], 4);
    assert_eq!(report["faces"], 4);
    assert_eq!(report["backend"], "gpu");
    assert_eq!(report["requested_backend"], "gpu");
    let adapter = report["adapter"]
        .as_str()
        .unwrap_or_else(|| panic!("GPU adapter must be a string: {report}"));
    assert!(
        !adapter.is_empty(),
        "GPU adapter must be non-empty: {report}"
    );
    let wgpu_backend = report["wgpu_backend"]
        .as_str()
        .unwrap_or_else(|| panic!("GPU wgpu_backend must be a string: {report}"));
    assert!(
        !wgpu_backend.is_empty(),
        "GPU wgpu_backend must be non-empty: {report}"
    );
    assert_eq!(report["euler_characteristic"], 2);
}
