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
fn malformed_input_exits_one_without_output() {
    let temp = TempDir::new("malformed");
    let output_path = temp.file_arg("out.obj");
    for args in [
        vec![
            "clean".to_owned(),
            fixture("malformed.obj"),
            output_path.clone(),
            "--backend".to_owned(),
            "cpu".to_owned(),
        ],
        vec![
            "info".to_owned(),
            fixture("malformed.obj"),
            "--backend".to_owned(),
            "cpu".to_owned(),
        ],
    ] {
        let borrowed: Vec<&str> = args.iter().map(String::as_str).collect();
        let output = run(&borrowed);
        assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
        assert!(stdout(&output).is_empty(), "stdout: {}", stdout(&output));
        let message = stderr(&output);
        assert!(!message.trim().is_empty(), "stderr must describe error");
        assert_eq!(
            message.trim().lines().count(),
            1,
            "runtime error must be one line: {message:?}"
        );
        assert!(!message.contains("panicked"), "{message}");
    }
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn missing_input_file_exits_one_with_sanitized_error() {
    let temp = TempDir::new("missing");
    let missing = temp.file_arg("missing.obj");
    let output = run(&["info", &missing, "--backend", "cpu"]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stdout(&output).is_empty());
    let message = stderr(&output);
    assert_eq!(message.trim().lines().count(), 1, "{message:?}");
    assert!(message.contains("missing.obj"), "{message}");
    assert!(
        !message.contains(temp.path.to_str().expect("temp path is UTF-8")),
        "error must not include absolute paths: {message}"
    );
}

#[test]
fn unsupported_output_extension_exits_one_without_output() {
    let temp = TempDir::new("extension");
    let output_path = temp.file_arg("out.xyz");
    let output = run(&[
        "clean",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--remove-duplicate-faces",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    let message = stderr(&output);
    assert!(
        message.contains("unsupported or missing mesh file extension"),
        "{message}"
    );
    assert!(!temp.file("out.xyz").exists());
}

#[test]
fn clean_conflicting_non_manifold_flags_exit_two() {
    let temp = TempDir::new("conflict");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("nonmanifold.obj"),
        &output_path,
        "--repair-non-manifold-edges",
        "--remove-non-manifold-faces",
    ]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
    assert!(stderr(&output).contains("cannot be used with"));
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn degenerate_threshold_requires_flag_exit_two() {
    let temp = TempDir::new("requires");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("degenerate.obj"),
        &output_path,
        "--degenerate-abs-thresh",
        "1e-5",
    ]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
    assert!(stderr(&output).contains("--remove-degenerate-faces"));
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn invalid_backend_value_exits_two() {
    let output = run(&["info", &fixture("triangle.obj"), "--backend", "metal"]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
}

#[test]
fn adapter_without_gpu_backend_exits_two() {
    let output = run(&[
        "info",
        &fixture("triangle.obj"),
        "--backend",
        "cpu",
        "--adapter",
        "low-power",
    ]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
    assert!(stderr(&output).contains("--adapter requires --backend gpu"));
}

#[test]
fn simplify_zero_target_exits_one_without_output() {
    let temp = TempDir::new("zero-target");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "simplify",
        &fixture("quad.obj"),
        &output_path,
        "--target-faces",
        "0",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stderr(&output).contains("target_faces must be greater than zero"));
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn simplify_negative_weight_exits_one_without_output() {
    let temp = TempDir::new("negative-weight");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "simplify",
        &fixture("quad.obj"),
        &output_path,
        "--target-faces",
        "1",
        "--thresh=-1",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stderr(&output).contains("thresh must be finite and non-negative"));
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn clean_negative_fill_holes_exits_one_without_output() {
    let temp = TempDir::new("negative-fill");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("triangle.obj"),
        &output_path,
        "--fill-holes=-1",
    ]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(stderr(&output).contains("max_hole_perimeter must be finite and non-negative"));
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn unsupported_stubs_exit_one_without_output() {
    let temp = TempDir::new("stubs");
    let input = fixture("triangle.obj");
    let output_path = temp.file_arg("out.obj");
    let cases: [(&str, Vec<String>); 2] = [
        (
            "unwrap",
            vec![
                input.clone(),
                output_path.clone(),
                "--page-size".to_owned(),
                "1024".to_owned(),
            ],
        ),
        (
            "bench",
            vec![
                input.clone(),
                "--op".to_owned(),
                "simplify".to_owned(),
                "--backend".to_owned(),
                "cpu".to_owned(),
            ],
        ),
    ];
    for (command, extra) in cases {
        let mut args = vec![command.to_owned()];
        args.extend(extra);
        let borrowed: Vec<&str> = args.iter().map(String::as_str).collect();
        let output = run(&borrowed);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{command} stderr: {}",
            stderr(&output)
        );
        assert!(
            stdout(&output).is_empty(),
            "{command} stdout: {}",
            stdout(&output)
        );
        assert_eq!(
            stderr(&output).trim(),
            format!("backend unsupported: {command} is not implemented in this milestone")
        );
    }
    assert!(!temp.file("out.obj").exists());
}

#[test]
fn existing_clean_and_simplify_json_keep_their_fields() {
    let temp = TempDir::new("m2-json");
    let output_path = temp.file_arg("out.obj");

    let clean = run(&[
        "clean",
        &fixture("tetra.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(clean.status.success(), "stderr: {}", stderr(&clean));
    let clean_report = parse_json(&clean);
    assert_eq!(
        sorted_keys(&clean_report),
        [
            "adapter",
            "backend",
            "faces",
            "requested_backend",
            "stages",
            "vertices",
        ]
    );
    assert!(clean_report.get("wgpu_backend").is_none());

    let staged = run(&[
        "clean",
        &fixture("duplicate.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--remove-duplicate-faces",
        "--json",
    ]);
    assert!(staged.status.success(), "stderr: {}", stderr(&staged));
    let staged_report = parse_json(&staged);
    let stage = &staged_report["stages"][0];
    assert_eq!(
        sorted_keys(stage),
        [
            "adapter",
            "backend",
            "dispatches",
            "elapsed_ms",
            "faces_after",
            "faces_before",
            "name",
            "requested_backend",
            "stages",
            "vertices_after",
            "vertices_before",
        ]
    );
    assert!(stage.get("wgpu_backend").is_none());

    let simplify = run(&[
        "simplify",
        &fixture("cube.obj"),
        &output_path,
        "--target-faces",
        "6",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(simplify.status.success(), "stderr: {}", stderr(&simplify));
    let simplify_report = parse_json(&simplify);
    assert_eq!(
        sorted_keys(&simplify_report),
        [
            "adapter",
            "backend",
            "dispatches",
            "elapsed_ms",
            "faces",
            "faces_before",
            "requested_backend",
            "stages",
            "target_faces",
            "vertices",
            "vertices_before",
        ]
    );
    assert!(simplify_report.get("wgpu_backend").is_none());
}

#[test]
fn new_commands_report_null_wgpu_backend_on_cpu_and_string_on_gpu() {
    let temp = TempDir::new("wgpu-backend");
    let output_path = temp.file_arg("out.obj");

    let remesh = run(&[
        "remesh",
        &fixture("cube.obj"),
        &output_path,
        "--resolution",
        "8",
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(remesh.status.success(), "stderr: {}", stderr(&remesh));
    let remesh_report = parse_json(&remesh);
    assert!(remesh_report["adapter"].is_null());
    assert!(remesh_report["wgpu_backend"].is_null());

    let query_path = temp.file("queries.txt");
    fs::write(&query_path, "0 0 0\n").expect("query file written");
    let query = temp.file_arg("queries.txt");
    let cpu = run(&[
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
    assert!(cpu.status.success(), "stderr: {}", stderr(&cpu));
    let cpu_report = parse_json(&cpu);
    assert!(cpu_report["adapter"].is_null());
    assert!(cpu_report["wgpu_backend"].is_null());

    let gpu = run(&[
        "bvh",
        &fixture("cube.obj"),
        "--query",
        &query,
        "--mode",
        "unsigned",
        "--backend",
        "gpu",
        "--json",
    ]);
    if !gpu.status.success() {
        let message = stderr(&gpu);
        let gpu_missing = [
            "no suitable GPU adapter",
            "backend unsupported",
            "GPU device lost",
        ]
        .iter()
        .any(|needle| message.contains(needle));
        if gpu_missing && std::env::var("WGMESH_REQUIRE_GPU").as_deref() != Ok("1") {
            eprintln!("skipping GPU test: no adapter ({})", message.trim());
            return;
        }
        panic!(
            "GPU bvh failed: exit {:?}, stderr: {message}",
            gpu.status.code()
        );
    }
    let gpu_report = parse_json(&gpu);
    assert_eq!(gpu_report["backend"], "gpu");
    assert_eq!(gpu_report["requested_backend"], "gpu");
    assert!(gpu_report["adapter"].is_string(), "{gpu_report}");
    assert!(gpu_report["wgpu_backend"].is_string(), "{gpu_report}");
}
