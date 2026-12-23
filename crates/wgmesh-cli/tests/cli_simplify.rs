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

#[test]
fn simplify_json_reports_target_and_stats() {
    let temp = TempDir::new("simplify");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "simplify",
        &fixture("cube.obj"),
        &output_path,
        "--target-faces",
        "6",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["vertices_before"], 8);
    assert_eq!(report["faces_before"], 12);
    assert_eq!(report["target_faces"], 6);
    let faces = report["faces"].as_u64().expect("faces number");
    assert!((1..=6).contains(&faces), "faces {faces}");
    assert_eq!(report["backend"], "cpu");
    assert_eq!(report["requested_backend"], "cpu");
    assert!(report["adapter"].is_null());
    assert_eq!(report["stages"], 1);
    assert_eq!(report["dispatches"], 0);
    assert!(report["elapsed_ms"].is_number());
    let mesh = wgmesh::io::load_mesh(temp.file("out.obj")).expect("output loads");
    assert_eq!(mesh.num_faces() as u64, faces);
}

#[test]
fn simplify_custom_weights_accepted() {
    let temp = TempDir::new("weights");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "simplify",
        &fixture("cube.obj"),
        &output_path,
        "--target-faces",
        "6",
        "--thresh",
        "1e-8",
        "--lambda-edge-length",
        "0.01",
        "--lambda-skinny",
        "0.001",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    let faces = report["faces"].as_u64().expect("faces number");
    assert!((1..=6).contains(&faces), "faces {faces}");
    assert!(temp.file("out.obj").exists());
}

#[test]
fn simplify_text_mode_reports_counts() {
    let temp = TempDir::new("simplify-text");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "simplify",
        &fixture("cube.obj"),
        &output_path,
        "--target-faces",
        "6",
        "--backend",
        "cpu",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("faces: 12 ->"), "{text}");
    assert!(text.contains("(target 6)"), "{text}");
    assert!(text.contains("backend: cpu"), "{text}");
    assert!(text.contains("stages: 1"), "{text}");
}

#[test]
fn simplify_target_above_face_count_is_noop() {
    let temp = TempDir::new("simplify-noop");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "simplify",
        &fixture("quad.obj"),
        &output_path,
        "--target-faces",
        "100",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["faces_before"], 2);
    assert_eq!(report["faces"], 2);
    assert_eq!(report["target_faces"], 100);
    let input_mesh = wgmesh::io::load_mesh(fixture("quad.obj")).expect("input loads");
    let output_mesh = wgmesh::io::load_mesh(temp.file("out.obj")).expect("output loads");
    assert_eq!(input_mesh, output_mesh);
}

#[test]
fn simplify_global_backend_flag_before_subcommand() {
    let temp = TempDir::new("simplify-global");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "--backend",
        "cpu",
        "--json",
        "simplify",
        &fixture("cube.obj"),
        &output_path,
        "--target-faces",
        "6",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["backend"], "cpu");
    let faces = report["faces"].as_u64().expect("faces number");
    assert!((1..=6).contains(&faces), "faces {faces}");
}
