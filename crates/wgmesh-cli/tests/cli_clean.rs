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
fn clean_no_flags_copies_mesh() {
    let temp = TempDir::new("copy");
    let output_path = temp.file_arg("copy.obj");
    let output = run(&[
        "clean",
        &fixture("tetra.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["vertices"], 4);
    assert_eq!(report["faces"], 4);
    assert_eq!(report["stages"].as_array().map(Vec::len), Some(0));
    assert_eq!(report["backend"], "cpu");
    let input_mesh = wgmesh::io::load_mesh(fixture("tetra.obj")).expect("input loads");
    let output_mesh = wgmesh::io::load_mesh(temp.file("copy.obj")).expect("output loads");
    assert_eq!(input_mesh, output_mesh);
}

#[test]
fn clean_remove_duplicate_faces_reports_stage() {
    let temp = TempDir::new("duplicate");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("duplicate.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--remove-duplicate-faces",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["faces"], 1);
    let stages = report["stages"].as_array().expect("stages array");
    assert_eq!(stages.len(), 1);
    assert_eq!(stages[0]["name"], "remove_duplicate_faces");
    assert_eq!(stages[0]["vertices_before"], 3);
    assert_eq!(stages[0]["vertices_after"], 3);
    assert_eq!(stages[0]["faces_before"], 2);
    assert_eq!(stages[0]["faces_after"], 1);
    assert_eq!(stages[0]["backend"], "cpu");
    assert_eq!(stages[0]["requested_backend"], "cpu");
    assert_eq!(stages[0]["stages"], 1);
    assert_eq!(stages[0]["dispatches"], 0);
    assert!(stages[0]["elapsed_ms"].is_number());
    let mesh = wgmesh::io::load_mesh(temp.file("out.obj")).expect("output loads");
    assert_eq!(mesh.num_faces(), 1);
}

#[test]
fn clean_remove_duplicates_spec_alias_matches_existing_flag() {
    let temp = TempDir::new("duplicate-alias");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("duplicate.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--remove-duplicates",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["faces"], 1);
    let stages = report["stages"].as_array().expect("stages array");
    assert_eq!(stages.len(), 1);
    assert_eq!(stages[0]["name"], "remove_duplicate_faces");
    let mesh = wgmesh::io::load_mesh(temp.file("out.obj")).expect("output loads");
    assert_eq!(mesh.num_faces(), 1);
}

#[test]
fn clean_remove_degenerate_faces_removes_collinear_face() {
    let temp = TempDir::new("degenerate");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("degenerate.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--remove-degenerate-faces",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["faces"], 1);
    let stage = &report["stages"][0];
    assert_eq!(stage["name"], "remove_degenerate_faces");
    assert_eq!(stage["faces_before"], 2);
    assert_eq!(stage["faces_after"], 1);
    assert_eq!(stage["vertices_before"], 4);
    assert_eq!(stage["vertices_after"], 3);
}

#[test]
fn clean_stage_order_is_fixed() {
    let temp = TempDir::new("order");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("duplicate.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--remove-unreferenced-vertices",
        "--unify-face-orientations",
        "--remove-small-components",
        "0",
        "--repair-non-manifold-edges",
        "--fill-holes",
        "10",
        "--remove-degenerate-faces",
        "--remove-duplicate-faces",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    let names: Vec<&str> = report["stages"]
        .as_array()
        .expect("stages array")
        .iter()
        .map(|stage| stage["name"].as_str().expect("stage name"))
        .collect();
    assert_eq!(
        names,
        [
            "remove_duplicate_faces",
            "remove_degenerate_faces",
            "fill_holes",
            "repair_non_manifold_edges",
            "remove_small_components",
            "unify_face_orientations",
            "remove_unreferenced_vertices",
        ]
    );
    for stage in report["stages"].as_array().expect("stages array") {
        assert_eq!(stage["backend"], "cpu");
        assert_eq!(stage["requested_backend"], "cpu");
        assert_eq!(stage["stages"], 1);
        assert_eq!(stage["dispatches"], 0);
        assert!(stage["elapsed_ms"].is_number());
    }
    assert!(temp.file("out.obj").exists());
}

#[test]
fn clean_remove_non_manifold_faces_stage() {
    let temp = TempDir::new("nonmanifold-faces");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("nonmanifold.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--remove-non-manifold-faces",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["faces"], 2);
    let stage = &report["stages"][0];
    assert_eq!(stage["name"], "remove_non_manifold_faces");
    assert_eq!(stage["faces_before"], 3);
    assert_eq!(stage["faces_after"], 2);
}

#[test]
fn clean_repair_non_manifold_edges_keeps_all_faces() {
    let temp = TempDir::new("nonmanifold-repair");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("nonmanifold.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--repair-non-manifold-edges",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["faces"], 3);
    let stage = &report["stages"][0];
    assert_eq!(stage["name"], "repair_non_manifold_edges");
    assert_eq!(stage["faces_before"], 3);
    assert_eq!(stage["faces_after"], 3);
    assert!(stage["vertices_after"].as_u64().unwrap() > stage["vertices_before"].as_u64().unwrap());
}

#[test]
fn clean_remove_small_components_uses_min_area() {
    let temp = TempDir::new("small-components");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("two_components.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--remove-small-components",
        "1.0",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["faces"], 1);
    let stage = &report["stages"][0];
    assert_eq!(stage["name"], "remove_small_components");
    assert_eq!(stage["faces_before"], 2);
    assert_eq!(stage["faces_after"], 1);
    assert_eq!(stage["vertices_after"], 3);
}

#[test]
fn clean_fill_holes_closes_boundary() {
    let temp = TempDir::new("fill-holes");
    let output_path = temp.file_arg("out.obj");
    let clean = run(&[
        "clean",
        &fixture("triangle.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--fill-holes",
        "10",
        "--json",
    ]);
    assert!(clean.status.success(), "stderr: {}", stderr(&clean));
    let report = parse_json(&clean);
    assert_eq!(report["faces"], 4);
    assert_eq!(report["stages"][0]["name"], "fill_holes");
    let info = run(&["info", &output_path, "--backend", "cpu", "--json"]);
    assert!(info.status.success(), "stderr: {}", stderr(&info));
    let info_report = parse_json(&info);
    assert_eq!(info_report["boundary_loops"], 0);
    assert_eq!(info_report["boundaries"], 0);
}

#[test]
fn clean_remove_unreferenced_vertices_stage() {
    let temp = TempDir::new("unreferenced");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("unreferenced.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--remove-unreferenced-vertices",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["vertices"], 3);
    assert_eq!(report["faces"], 1);
    let stage = &report["stages"][0];
    assert_eq!(stage["name"], "remove_unreferenced_vertices");
    assert_eq!(stage["vertices_before"], 4);
    assert_eq!(stage["vertices_after"], 3);
}

#[test]
fn clean_output_format_inferred_from_ply_extension() {
    let temp = TempDir::new("ply-output");
    let output_path = temp.file_arg("out.ply");
    let output = run(&[
        "clean",
        &fixture("tetra.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let mesh = wgmesh::io::load_mesh(temp.file("out.ply")).expect("PLY output loads");
    assert_eq!(mesh.num_vertices(), 4);
    assert_eq!(mesh.num_faces(), 4);
}

#[test]
fn clean_text_mode_lists_stage_and_summary() {
    let temp = TempDir::new("text");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("duplicate.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--remove-duplicate-faces",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("stage remove_duplicate_faces:"), "{text}");
    assert!(text.contains("faces 2 -> 1"), "{text}");
    assert!(text.contains("vertices: 3"), "{text}");
    assert!(text.contains("faces: 1"), "{text}");
    assert!(text.contains("backend: cpu"), "{text}");
}

#[test]
fn clean_custom_degenerate_thresholds_accepted() {
    let temp = TempDir::new("thresholds");
    let output_path = temp.file_arg("out.obj");
    let output = run(&[
        "clean",
        &fixture("degenerate.obj"),
        &output_path,
        "--backend",
        "cpu",
        "--remove-degenerate-faces",
        "--degenerate-abs-thresh",
        "1e-20",
        "--degenerate-rel-thresh",
        "1e-10",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let report = parse_json(&output);
    assert_eq!(report["faces"], 1);
    assert_eq!(report["stages"][0]["name"], "remove_degenerate_faces");
}
