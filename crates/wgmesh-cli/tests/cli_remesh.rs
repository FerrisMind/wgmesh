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

#[test]
fn remesh_cpu_json_reports_counts_and_output_matches() {
    let temp = TempDir::new("remesh-json");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "remesh",
        &fixture("cube.obj"),
        &output_path,
        "--resolution",
        "8",
        "--band",
        "1",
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
    assert_eq!(report["stages"], 1);
    assert_eq!(report["dispatches"], 0);
    assert!(report["elapsed_ms"].is_number());
    let vertices = report["vertices"].as_u64().expect("vertices number");
    let faces = report["faces"].as_u64().expect("faces number");
    assert!(vertices > 0, "vertices {vertices}");
    assert!(faces > 0, "faces {faces}");

    let mesh = wgmesh::io::load_mesh(temp.file("out.obj")).expect("output mesh loads");
    assert_eq!(mesh.num_vertices() as u64, vertices);
    assert_eq!(mesh.num_faces() as u64, faces);
    assert_ne!(vertices, 8, "remesh must change the cube topology");
    assert_ne!(faces, 12, "remesh must change the cube topology");
}

#[test]
fn remesh_project_back_cpu_smoke() {
    let temp = TempDir::new("remesh-project-back");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "remesh",
        &fixture("cube.obj"),
        &output_path,
        "--resolution",
        "8",
        "--band",
        "1",
        "--project-back",
        "0.9",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    let vertices = report["vertices"].as_u64().expect("vertices number");
    let faces = report["faces"].as_u64().expect("faces number");
    assert!(vertices > 0 && faces > 0, "{report}");
    let mesh = wgmesh::io::load_mesh(temp.file("out.obj")).expect("output mesh loads");
    assert_eq!(mesh.num_vertices() as u64, vertices);
    assert_eq!(mesh.num_faces() as u64, faces);
}

#[test]
fn remesh_invalid_resolution_exits_one_without_output() {
    let temp = TempDir::new("remesh-resolution");
    let output_path = temp.file_arg("out.obj");
    for resolution in ["0", "1", "33", "4097"] {
        let output = run(&[
            "remesh",
            &fixture("cube.obj"),
            &output_path,
            "--resolution",
            resolution,
            "--backend",
            "cpu",
        ]);
        assert_eq!(
            output.status.code(),
            Some(1),
            "resolution {resolution} stderr: {}",
            stderr(&output)
        );
        assert!(stdout(&output).is_empty(), "{resolution}");
        let message = stderr(&output);
        assert_eq!(message.trim().lines().count(), 1, "{message:?}");
        assert!(message.contains("remesh requires"), "{message}");
        assert!(!temp.file("out.obj").exists(), "resolution {resolution}");
    }
}

#[test]
fn remesh_negative_band_exits_one_without_output() {
    let temp = TempDir::new("remesh-band");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "remesh",
        &fixture("cube.obj"),
        &output_path,
        "--resolution",
        "8",
        "--band=-1",
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    assert!(stderr(&output).contains("band must be finite and non-negative"));
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn remesh_negative_project_back_exits_one_without_output() {
    let temp = TempDir::new("remesh-project-back-negative");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "remesh",
        &fixture("cube.obj"),
        &output_path,
        "--resolution",
        "8",
        "--project-back=-0.5",
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    assert!(stderr(&output).contains("project_back must be finite and non-negative"));
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn remesh_invalid_output_extension_exits_one_without_output() {
    let temp = TempDir::new("remesh-extension");
    let output_path = temp.file_arg("out.xyz");
    let output = run(&[
        "remesh",
        &fixture("cube.obj"),
        &output_path,
        "--resolution",
        "8",
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    let message = stderr(&output);
    assert!(
        message.contains("unsupported or missing mesh file extension for out.xyz"),
        "{message}"
    );
    assert!(!temp.file("out.xyz").exists());
}

#[test]
fn remesh_missing_input_exits_one_with_sanitized_error() {
    let temp = TempDir::new("remesh-missing");
    let missing = temp.file_arg("missing.obj");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "remesh",
        &missing,
        &output_path,
        "--resolution",
        "8",
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    let message = stderr(&output);
    assert_eq!(message.trim().lines().count(), 1, "{message:?}");
    assert!(message.contains("missing.obj"), "{message}");
    assert!(
        !message.contains(temp.path.to_str().expect("temp path is UTF-8")),
        "error must not include absolute paths: {message}"
    );
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn remesh_empty_mesh_input_exits_one_without_output() {
    let temp = TempDir::new("remesh-empty");
    fs::write(temp.file("empty.obj"), "").expect("empty fixture written");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "remesh",
        &temp.file_arg("empty.obj"),
        &output_path,
        "--resolution",
        "8",
        "--backend",
        "cpu",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    assert!(stderr(&output).contains("non-empty"), "{}", stderr(&output));
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn remesh_text_mode_reports_summary() {
    let temp = TempDir::new("remesh-text");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "remesh",
        &fixture("cube.obj"),
        &output_path,
        "--resolution",
        "8",
        "--backend",
        "cpu",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("vertices: "), "{text}");
    assert!(text.contains("faces: "), "{text}");
    assert!(text.contains("backend: cpu"), "{text}");
    assert!(text.contains("requested_backend: cpu"), "{text}");
    assert!(text.contains("adapter: none"), "{text}");
    assert!(text.contains("wgpu_backend: none"), "{text}");
    assert!(text.contains("stages: 1"), "{text}");
    assert!(text.contains("dispatches: 0"), "{text}");
    assert!(text.contains("elapsed_ms: "), "{text}");
    assert!(!text.trim_start().starts_with('{'), "{text}");
    assert!(temp.file("out.obj").exists());
}

#[test]
fn remesh_verbose_keeps_json_stdout_clean_without_absolute_paths() {
    let temp = TempDir::new("remesh-verbose");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "remesh",
        &fixture("cube.obj"),
        &output_path,
        "--resolution",
        "8",
        "--backend",
        "cpu",
        "--json",
        "--verbose",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["backend"], "cpu");
    let diagnostics = stderr(&output);
    assert!(diagnostics.contains("wgmesh:"), "{diagnostics}");
    assert!(diagnostics.contains("cube.obj"), "{diagnostics}");
    assert!(diagnostics.contains("out.obj"), "{diagnostics}");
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
fn remesh_global_backend_flag_before_subcommand() {
    let temp = TempDir::new("remesh-global");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "--backend",
        "cpu",
        "--json",
        "remesh",
        &fixture("cube.obj"),
        &output_path,
        "--resolution",
        "8",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["backend"], "cpu");
    assert_eq!(report["requested_backend"], "cpu");
    assert!(temp.file("out.obj").exists());
}
