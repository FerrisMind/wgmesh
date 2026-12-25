#![cfg(feature = "xatlas")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

mod common;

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

    fn path_str(&self) -> &str {
        self.path.to_str().expect("temp path is UTF-8")
    }

    fn entry_names(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&self.path)
            .expect("temp dir readable")
            .map(|entry| {
                entry
                    .expect("dir entry readable")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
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

fn assert_no_local_path(text: &str, temp: &TempDir, label: &str) {
    assert!(
        !text.contains(temp.path_str()),
        "{label} must not contain the temp path: {text}"
    );
    assert!(
        !text.contains(env!("CARGO_MANIFEST_DIR")),
        "{label} must not contain the manifest path: {text}"
    );
}

fn facade_chart_count(fixture_name: &str, page_size: u32, padding: u32) -> u32 {
    let data = wgmesh::io::load_mesh(fixture(fixture_name)).expect("fixture loads");
    let ctx = wgmesh::GpuContext::new(wgmesh::Backend::Cpu).expect("CPU context");
    let mut mesh = wgmesh::Mesh::from_mesh_data(&ctx, data).expect("facade mesh");
    let options = wgmesh::UvUnwrapOptions::default().with_pack(
        wgmesh::PackOptions::default()
            .with_resolution(page_size)
            .with_padding(padding),
    );
    let result = mesh.uv_unwrap(options).expect("facade unwrap");
    result.chart_count()
}

fn load_uv_mesh(path: &Path) -> (wgmesh::MeshData, wgmesh::io::ObjUvs) {
    wgmesh::io::load_obj_with_uvs(path).expect("OBJ with UVs parses")
}

fn assert_valid_uv_output(path: &Path, report: &Value) -> (wgmesh::MeshData, wgmesh::io::ObjUvs) {
    let (mesh, uvs) = load_uv_mesh(path);
    assert_eq!(mesh.num_vertices() as u64, report["vertices"]);
    assert_eq!(mesh.num_faces() as u64, report["faces"]);
    assert_eq!(uvs.face_uv_indices.len(), mesh.num_faces());
    for uv in &uvs.texcoords {
        assert!(uv[0].is_finite() && uv[1].is_finite(), "UV {uv:?}");
    }
    for face_uv in &uvs.face_uv_indices {
        for &index in face_uv {
            assert!(
                (index as usize) < uvs.texcoords.len(),
                "UV index {index} out of range"
            );
        }
    }
    (mesh, uvs)
}

fn assert_float_close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < 1e-6,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn help_lists_unwrap_and_keeps_bench_stub() {
    let top = run(&["--help"]);
    assert!(top.status.success(), "stderr: {}", stderr(&top));
    let top_text = stdout(&top);
    assert!(top_text.contains("unwrap"), "{top_text}");
    assert!(top_text.contains("bench"), "{top_text}");

    let help = run(&["unwrap", "--help"]);
    assert!(help.status.success(), "stderr: {}", stderr(&help));
    let text = stdout(&help);
    assert!(text.contains("--page-size <N>"), "{text}");
    assert!(text.contains("[default: 1024]"), "{text}");
    assert!(text.contains("--padding <P>"), "{text}");
    assert!(text.contains("[default: 2]"), "{text}");
    assert!(text.contains("<INPUT>"), "{text}");
    assert!(text.contains("<OUTPUT>"), "{text}");
    assert!(
        !text.contains("not implemented in this milestone"),
        "{text}"
    );
}

#[test]
fn help_output_contains_no_local_paths() {
    let temp = TempDir::new("help");
    let help = run(&["unwrap", "--help"]);
    assert!(help.status.success(), "stderr: {}", stderr(&help));
    let text = stdout(&help);
    assert_no_local_path(&text, &temp, "unwrap --help");
    assert!(!text.contains(":\\"), "help contains a drive path: {text}");
}

#[test]
fn page_size_zero_rejected_with_exit_two() {
    let temp = TempDir::new("page-zero");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--page-size",
        "0",
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    assert!(temp.entry_names().is_empty());
}

#[test]
fn non_numeric_page_size_rejected_with_exit_two() {
    let temp = TempDir::new("page-text");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--page-size",
        "abc",
    ]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    assert!(temp.entry_names().is_empty());
}

#[test]
fn unknown_flag_rejected_with_exit_two() {
    let temp = TempDir::new("unknown-flag");
    let output_path = temp.file_arg("out.obj");
    let output = run(&["unwrap", &fixture("triangle.obj"), &output_path, "--bogus"]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    assert!(temp.entry_names().is_empty());
}

#[test]
fn missing_positional_args_exit_two() {
    let temp = TempDir::new("missing-args");
    let input = fixture("triangle.obj");
    for args in [vec!["unwrap"], vec!["unwrap", input.as_str()]] {
        let output = run(&args);
        assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
        assert!(stdout(&output).is_empty());
        assert!(temp.entry_names().is_empty());
    }
}

#[test]
fn triangle_cpu_writes_valid_obj_with_uvs() {
    let temp = TempDir::new("triangle");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    let path = temp.file("out.obj");
    assert!(path.exists());
    let raw = fs::read_to_string(&path).expect("output readable");
    assert!(!raw.trim().is_empty());
    assert!(raw.lines().any(|line| line.starts_with("v ")), "{raw}");
    assert!(raw.lines().any(|line| line.starts_with("vt ")), "{raw}");
    assert!(
        raw.lines()
            .any(|line| line.starts_with("f ") && line.contains('/')),
        "{raw}"
    );
    let (mesh, _uvs) = assert_valid_uv_output(&path, &report);
    assert_eq!(mesh.num_faces(), 1);
    let input = wgmesh::io::load_mesh(fixture("triangle.obj")).expect("triangle loads");
    let expected = input.positions();
    for position in mesh.positions() {
        assert!(
            expected.iter().any(|candidate| {
                (0..3).all(|axis| (position[axis] - candidate[axis]).abs() < 1e-6)
            }),
            "unexpected position {position:?}"
        );
    }
    for expected_position in expected {
        assert!(
            mesh.positions().iter().any(|position| {
                (0..3).all(|axis| (position[axis] - expected_position[axis]).abs() < 1e-6)
            }),
            "missing position {expected_position:?}"
        );
    }
}

#[test]
fn cube_cpu_writes_valid_obj_with_uvs() {
    let temp = TempDir::new("cube");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("cube.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    let (mesh, _uvs) = assert_valid_uv_output(&temp.file("out.obj"), &report);
    assert_eq!(mesh.num_faces(), 12);
    assert_eq!(mesh.num_vertices(), 24);
    assert_eq!(report["vertices"], 24);
    assert_eq!(report["faces"], 12);
    for position in mesh.positions() {
        for value in position {
            assert_float_close(value.abs(), 1.0);
        }
    }
}

#[test]
fn json_report_has_exact_default_schema() {
    let temp = TempDir::new("schema");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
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
            "atlas_height",
            "atlas_width",
            "backend",
            "charts",
            "dispatches",
            "elapsed_ms",
            "faces",
            "requested_backend",
            "stages",
            "vertices",
            "wgpu_backend",
        ]
    );
    assert_eq!(report["backend"], "cpu");
    assert_eq!(report["requested_backend"], "cpu");
    assert!(report["adapter"].is_null());
    assert!(report["wgpu_backend"].is_null());
    assert_eq!(report["stages"], 3);
    assert_eq!(report["dispatches"], 0);
    assert!(report["elapsed_ms"].is_number());
    assert!(report["charts"].as_u64().expect("charts") >= 1);
    assert!(report["atlas_width"].as_u64().expect("width") > 0);
    assert!(report["atlas_height"].as_u64().expect("height") > 0);
    let text = stdout(&output);
    assert_no_local_path(&text, &temp, "json stdout");
    assert_no_local_path(&stderr(&output), &temp, "stderr");
}

#[test]
fn charts_matches_facade_chart_count_for_triangle() {
    let temp = TempDir::new("charts-triangle");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    let expected = facade_chart_count("triangle.obj", 1024, 2);
    assert_eq!(expected, 1, "single triangle is one CuMesh chart");
    assert_eq!(report["charts"].as_u64(), Some(u64::from(expected)));
}

#[test]
fn charts_matches_facade_chart_count_for_cube() {
    let temp = TempDir::new("charts-cube");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("cube.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    let expected = facade_chart_count("cube.obj", 1024, 2);
    assert!(expected > 0, "cube has charts");
    assert_eq!(report["charts"].as_u64(), Some(u64::from(expected)));
}

#[test]
fn text_mode_prints_all_report_fields() {
    let temp = TempDir::new("text");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("cube.obj"),
        &output_path,
        "--backend",
        "cpu",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(!text.trim_start().starts_with('{'), "{text}");
    assert!(text.lines().count() >= 12, "{text}");
    for field in [
        "vertices: ",
        "faces: ",
        "charts: ",
        "atlas_width: ",
        "atlas_height: ",
        "backend: cpu",
        "requested_backend: cpu",
        "adapter: none",
        "wgpu_backend: none",
        "stages: 3",
        "dispatches: 0",
        "elapsed_ms: ",
    ] {
        assert!(text.contains(field), "missing {field:?} in {text}");
    }
    assert_no_local_path(&text, &temp, "text stdout");
    assert_no_local_path(&stderr(&output), &temp, "stderr");
}

#[test]
fn verbose_diagnostics_stay_sanitized() {
    let temp = TempDir::new("verbose");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--verbose",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let messages = stderr(&output);
    for expected in [
        "loading triangle.obj",
        "loaded triangle.obj: 3 vertices, 1 faces, backend cpu",
        "unwrapping page_size 1024, padding 2",
        "writing out.obj",
        "wrote out.obj",
    ] {
        assert!(
            messages.contains(expected),
            "missing {expected:?}: {messages}"
        );
    }
    assert_no_local_path(&messages, &temp, "verbose stderr");
    let _report = parse_json(&output);
}

#[test]
fn custom_page_size_and_padding_runs_with_positive_atlas() {
    let temp = TempDir::new("custom");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("cube.obj"),
        &output_path,
        "--page-size",
        "256",
        "--padding",
        "4",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    // xatlas treats `resolution` as a packing target, not an exact image
    // size: observed 203x307 for the cube at 256 with padding 4, so height
    // can exceed the requested resolution. Only positivity is contractual.
    let width = report["atlas_width"].as_u64().expect("atlas_width");
    let height = report["atlas_height"].as_u64().expect("atlas_height");
    assert!(width > 0, "atlas_width {width}");
    assert!(height > 0, "atlas_height {height}");
    let _ = assert_valid_uv_output(&temp.file("out.obj"), &report);
}

#[test]
fn padding_zero_is_accepted() {
    let temp = TempDir::new("padding-zero");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--padding",
        "0",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert!(report["atlas_width"].as_u64().expect("width") > 0);
    assert!(report["atlas_height"].as_u64().expect("height") > 0);
    let _ = assert_valid_uv_output(&temp.file("out.obj"), &report);
}

#[test]
fn degenerate_input_is_cleaned_before_unwrap() {
    let temp = TempDir::new("degenerate");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("degenerate.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["faces"], 1);
    assert_eq!(report["vertices"], 3);
    assert_eq!(report["charts"], 1);
    let _ = assert_valid_uv_output(&temp.file("out.obj"), &report);
}

#[test]
fn uppercase_obj_extension_is_accepted() {
    let temp = TempDir::new("uppercase");
    let output_path = temp.file_arg("OUT.OBJ");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert!(temp.file("OUT.OBJ").exists());
    let _ = assert_valid_uv_output(&temp.file("OUT.OBJ"), &report);
}

#[test]
fn ply_output_rejected_without_creating_file() {
    let temp = TempDir::new("ply-out");
    let output_path = temp.file_arg("out.ply");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    let message = stderr(&output);
    assert_eq!(message.trim().lines().count(), 1, "{message:?}");
    assert!(message.contains("out.ply"), "{message}");
    assert!(message.contains(".obj"), "{message}");
    assert_no_local_path(&message, &temp, "error");
    assert!(temp.entry_names().is_empty(), "{:?}", temp.entry_names());
}

#[test]
fn stl_output_rejected_without_creating_file() {
    let temp = TempDir::new("stl-out");
    let output_path = temp.file_arg("out.stl");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    let message = stderr(&output);
    assert!(message.contains("out.stl"), "{message}");
    assert!(message.contains(".obj"), "{message}");
    assert_no_local_path(&message, &temp, "error");
    assert!(temp.entry_names().is_empty(), "{:?}", temp.entry_names());
}

#[test]
fn missing_output_extension_rejected() {
    let temp = TempDir::new("no-ext");
    let output_path = temp.file_arg("out");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    let message = stderr(&output);
    assert!(message.contains("out"), "{message}");
    assert!(message.contains(".obj"), "{message}");
    assert_no_local_path(&message, &temp, "error");
    assert!(temp.entry_names().is_empty(), "{:?}", temp.entry_names());
}

#[test]
fn output_format_is_validated_before_input_is_loaded() {
    let temp = TempDir::new("order");
    let output_path = temp.file_arg("out.ply");
    let missing_input = temp.file_arg("missing.obj");
    let output = run(&["unwrap", &missing_input, &output_path, "--backend", "cpu"]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    let message = stderr(&output);
    assert!(message.contains("out.ply"), "{message}");
    assert!(message.contains(".obj"), "{message}");
    assert!(!message.contains("missing.obj"), "{message}");
    assert!(temp.entry_names().is_empty(), "{:?}", temp.entry_names());
}

#[test]
fn malformed_input_exits_one_without_output() {
    let temp = TempDir::new("malformed");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("malformed.obj"),
        &output_path,
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    let message = stderr(&output);
    assert_eq!(message.trim().lines().count(), 1, "{message:?}");
    assert!(!message.trim().is_empty());
    assert!(!message.contains("panicked"), "{message}");
    assert_no_local_path(&message, &temp, "error");
    assert!(temp.entry_names().is_empty(), "{:?}", temp.entry_names());
}

#[test]
fn missing_input_exits_one_without_output() {
    let temp = TempDir::new("missing");
    let missing_input = temp.file_arg("missing.obj");
    let output_path = temp.file_arg("out.obj");
    let output = run(&["unwrap", &missing_input, &output_path, "--backend", "cpu"]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    let message = stderr(&output);
    assert_eq!(message.trim().lines().count(), 1, "{message:?}");
    assert!(message.contains("missing.obj"), "{message}");
    assert_no_local_path(&message, &temp, "error");
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn existing_output_replaced_on_success() {
    let temp = TempDir::new("replace");
    let path = temp.file("out.obj");
    fs::write(&path, "sentinel").expect("old output written");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    let raw = fs::read_to_string(&path).expect("output readable");
    assert!(!raw.contains("sentinel"), "{raw}");
    let _ = assert_valid_uv_output(&path, &report);
}

#[test]
fn failed_run_leaves_existing_output_untouched() {
    let temp = TempDir::new("keep-old");
    let path = temp.file("out.obj");
    fs::write(&path, "sentinel").expect("old output written");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("malformed.obj"),
        &output_path,
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert_eq!(
        fs::read_to_string(&path).expect("old output readable"),
        "sentinel"
    );
    assert_eq!(temp.entry_names(), ["out.obj"]);
}

#[test]
fn directory_output_target_is_preserved_on_failure() {
    let temp = TempDir::new("dir-output");
    let path = temp.file("out.obj");
    fs::create_dir(&path).expect("output directory created");
    fs::write(path.join("keep.txt"), "keep").expect("sentinel inside directory written");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    let message = stderr(&output);
    assert!(message.contains("out.obj"), "{message}");
    assert_no_local_path(&message, &temp, "error");
    assert!(path.is_dir(), "output directory must remain");
    assert_eq!(
        fs::read_to_string(path.join("keep.txt")).expect("directory sentinel readable"),
        "keep"
    );
    assert_eq!(temp.entry_names(), ["out.obj"]);
}

#[test]
fn bench_remains_stub() {
    let temp = TempDir::new("bench");
    let output = run(&[
        "bench",
        &fixture("triangle.obj"),
        "--op",
        "simplify",
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    assert_eq!(
        stderr(&output).trim(),
        "backend unsupported: bench is not implemented in this milestone"
    );
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn unwrap_is_no_longer_a_stub() {
    let temp = TempDir::new("not-stub");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(!stderr(&output).contains("not implemented in this milestone"));
    let report = parse_json(&output);
    assert_eq!(report["faces"], 1);
}

#[test]
fn clean_ply_output_still_supported_while_unwrap_is_obj_only() {
    let temp = TempDir::new("shared-validator");
    let ply_path = temp.file_arg("out.ply");
    let rejected = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &ply_path,
        "--backend",
        "cpu",
    ]);
    assert_eq!(
        rejected.status.code(),
        Some(1),
        "stderr: {}",
        stderr(&rejected)
    );
    assert!(!temp.file("out.ply").exists());

    let clean = run(&[
        "clean",
        &fixture("tetra.obj"),
        &ply_path,
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(clean.status.success(), "stderr: {}", stderr(&clean));
    let report = parse_json(&clean);
    assert_eq!(report["vertices"], 4);
    assert_eq!(report["faces"], 4);
    let mesh = wgmesh::io::load_mesh(temp.file("out.ply")).expect("PLY output loads");
    assert_eq!(mesh.num_vertices(), 4);
    assert_eq!(mesh.num_faces(), 4);
}

#[test]
fn gpu_smoke_reports_gpu_backend_and_valid_output() {
    if common::cli_gpu_tests_disabled() {
        eprintln!("skipping GPU unwrap smoke: selector disables GPU or targets a software adapter");
        return;
    }
    let temp = TempDir::new("gpu");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "unwrap",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "gpu",
        "--json",
    ]);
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
            "GPU unwrap failed: exit {:?}, stderr: {message}",
            output.status.code()
        );
    }
    let report = parse_json(&output);
    assert_eq!(report["backend"], "gpu");
    assert_eq!(report["requested_backend"], "gpu");
    assert!(report["adapter"].is_string(), "{report}");
    assert!(report["wgpu_backend"].is_string(), "{report}");
    assert!(report["stages"].as_u64().expect("stages") > 0, "{report}");
    assert!(
        report["dispatches"].as_u64().expect("dispatches") > 0,
        "{report}"
    );
    let _ = assert_valid_uv_output(&temp.file("out.obj"), &report);
}
