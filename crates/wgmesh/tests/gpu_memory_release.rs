mod common;

use common::{cpu_ctx, cube, gpu_context, mesh_from};
use wgmesh::Backend;

#[test]
fn cpu_mesh_release_gpu_memory_is_noop() {
    let ctx = cpu_ctx();
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    assert_eq!(
        mesh.backend(),
        Backend::Cpu,
        "CPU context must produce CPU storage"
    );
    let before = mesh.to_cpu().expect("to_cpu before release");
    let vertices_before = mesh.num_vertices();
    let faces_before = mesh.num_faces();

    mesh.release_gpu_memory()
        .expect("Mesh::release_gpu_memory must succeed on a CPU mesh");

    let after = mesh.to_cpu().expect("to_cpu after release");
    assert_eq!(
        after, before,
        "CPU mesh data must be unchanged by release_gpu_memory"
    );
    assert_eq!(mesh.num_vertices(), vertices_before);
    assert_eq!(mesh.num_faces(), faces_before);
    assert_eq!(mesh.backend(), Backend::Cpu);
}

#[test]
fn gpu_mesh_release_gpu_memory_keeps_data_readable() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (vertices, faces) = cube();
    let mut mesh = mesh_from(&ctx, &vertices, &faces);
    assert!(
        matches!(mesh.backend(), Backend::Gpu(_)),
        "expected GPU storage, got {:?}",
        mesh.backend()
    );
    let original = mesh.to_cpu().expect("to_cpu before operation");

    let geometry = mesh
        .geometry()
        .expect("GPU geometry operation must succeed");
    assert_eq!(
        geometry.face_areas().len(),
        original.num_faces(),
        "geometry must cover every cube face"
    );

    mesh.release_gpu_memory()
        .expect("Mesh::release_gpu_memory must succeed on a GPU mesh");

    let after = mesh
        .to_cpu()
        .expect("to_cpu after release_gpu_memory must succeed");
    assert_eq!(
        after, original,
        "GPU mesh data must survive release_gpu_memory"
    );
}
