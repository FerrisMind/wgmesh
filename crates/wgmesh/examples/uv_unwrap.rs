//! Reference-style `uv_unwrap` example.
//!
//! Loads a mesh from `<input>`, runs the reference-compatible default UV unwrap
//! flow (degenerate-face cleanup, chart computation, xatlas packing and UV
//! assembly), writes the parameterized mesh to `<output.obj>` with OBJ `vt`
//! and `f v/vt` records, and prints a short summary. The output path must use
//! the `.obj` extension and is written atomically.
//!
//! Usage: `uv_unwrap <input> <output.obj>`
//!
//! No network access is performed and the default backend selection
//! (`Backend::Auto`) uses the GPU when a compute adapter is available and
//! falls back to the deterministic CPU path otherwise.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use wgmesh::{Backend, GpuContext, Mesh, MeshData, UvUnwrapOptions};

fn validate_output_path(output: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let is_obj = output
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("obj"));
    if !is_obj {
        let name = output
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "output".to_owned());
        return Err(format!("uv_unwrap requires an .obj output file; got {name}").into());
    }
    Ok(())
}

fn run(input: &PathBuf, output: &PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    validate_output_path(output)?;
    let data = wgmesh::io::load_mesh(input)?;
    let input_vertices = data.num_vertices();
    let input_faces = data.num_faces();
    let ctx = GpuContext::new(Backend::Auto)?;
    let mut mesh = Mesh::from_mesh_data(&ctx, data)?;
    let result = mesh.uv_unwrap(UvUnwrapOptions::default().with_return_vmaps(true))?;

    let positions = result.vertices().to_vec();
    let faces = result.faces().to_vec();
    let output_data = MeshData::new(positions, faces)?;
    let uvs = wgmesh::io::ObjUvs {
        texcoords: result.uvs().to_vec(),
        face_uv_indices: result.faces().to_vec(),
    };
    wgmesh::io::save_obj_with_uvs(output, &output_data, &uvs)?;

    let stats = result.stats();
    let adapter = stats.adapter_name().unwrap_or("none");
    println!("Original mesh: {input_vertices} vertices, {input_faces} faces");
    println!(
        "Parameterized mesh: {} vertices, {} faces, {} chart-partition charts (CuMesh chart partition count, not xatlas)",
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
