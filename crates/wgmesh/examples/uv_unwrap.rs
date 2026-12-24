//! Reference-style `uv_unwrap` example.
//!
//! Loads a mesh from `<input>`, runs the reference-compatible default UV unwrap
//! flow (degenerate-face cleanup, chart computation, xatlas packing and UV
//! assembly), writes the parameterized mesh to `<output.obj>` with OBJ `vt`
//! and `f v/vt` records, and prints a short summary.
//!
//! Usage: `uv_unwrap <input> <output.obj>`
//!
//! No network access is performed and the default backend selection
//! (`Backend::Auto`) uses the GPU when a compute adapter is available and
//! falls back to the deterministic CPU path otherwise.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use wgmesh::{Backend, GpuContext, Mesh, MeshData, UvUnwrapOptions};

fn run(input: &PathBuf, output: &PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    let data = wgmesh::io::load_mesh(input)?;
    let input_vertices = data.num_vertices();
    let input_faces = data.num_faces();
    let ctx = GpuContext::new(Backend::Auto)?;
    let mut mesh = Mesh::from_mesh_data(&ctx, data)?;
    let result = mesh.uv_unwrap(UvUnwrapOptions::default().with_return_vmaps(true))?;

    let positions = result.vertices().to_vec();
    let faces = result.faces().to_vec();
    let output_data = MeshData::new(positions, faces)?;
    let obj = wgmesh::io::write_obj_with_uv(&output_data, result.uvs(), result.faces())?;
    std::fs::write(output, obj).map_err(|err| {
        let name = output
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "output".to_owned());
        format!("failed to write {name}: {err}")
    })?;

    let stats = result.stats();
    let adapter = stats.adapter_name().unwrap_or("none");
    println!("Original mesh: {input_vertices} vertices, {input_faces} faces");
    println!(
        "Parameterized mesh: {} vertices, {} faces, {} charts",
        result.vertices().len(),
        result.faces().len(),
        result.chart_count()
    );
    println!("Atlas: {}x{}", result.atlas_width(), result.atlas_height());
    println!(
        "Backend: {:?} (adapter: {adapter}), stages: {}, dispatches: {}",
        stats.backend(),
        stats.stages(),
        stats.dispatches()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if args.len() != 2 {
        eprintln!("usage: uv_unwrap <input> <output.obj>");
        return ExitCode::from(2);
    }
    match run(&args[0], &args[1]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("uv_unwrap: {err}");
            ExitCode::from(1)
        }
    }
}
