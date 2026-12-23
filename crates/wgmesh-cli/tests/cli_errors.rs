use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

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
    let cases: [(&str, Vec<String>); 4] = [
        ("remesh", vec![input.clone(), output_path.clone()]),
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
            "bvh",
            vec![
                input.clone(),
                "--query".to_owned(),
                "points.txt".to_owned(),
                "--mode".to_owned(),
                "unsigned".to_owned(),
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
