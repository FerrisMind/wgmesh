use super::*;

#[test]
fn cpu_queries_cache_bvh_and_clear_cache_rebuilds() {
    let ctx = GpuContext::new(Backend::Cpu).expect("cpu context");
    let mut mesh = Mesh::from_cpu(
        &ctx,
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        &[0, 1, 2],
    )
    .expect("mesh");
    assert!(mesh.cpu_bvh.is_none());
    let origins = [[0.25f32, 0.25, -1.0]];
    let directions = [[0.0f32, 0.0, 1.0]];
    let first = mesh.ray_trace(&origins, &directions).expect("first ray");
    assert!(mesh.cpu_bvh.is_some(), "first query caches the topology");
    let pointer = mesh.cpu_bvh.as_ref().map(|topology| topology as *const _);
    let second = mesh.ray_trace(&origins, &directions).expect("second ray");
    assert_eq!(first.face_ids(), second.face_ids());
    assert_eq!(
        pointer,
        mesh.cpu_bvh.as_ref().map(|topology| topology as *const _),
        "second query reuses the same topology allocation"
    );
    mesh.clear_cache();
    assert!(mesh.cpu_bvh.is_none(), "clear_cache drops the topology");
    let _ = mesh.ray_trace(&origins, &directions).expect("after clear");
    assert!(mesh.cpu_bvh.is_some());
}

#[test]
fn mutating_op_invalidates_cached_bvh() {
    let ctx = GpuContext::new(Backend::Cpu).expect("cpu context");
    let mut mesh = Mesh::from_cpu(
        &ctx,
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 5.0, 5.0],
        &[0, 1, 2],
    )
    .expect("mesh");
    let _ = mesh
        .ray_trace(&[[0.25f32, 0.25, -1.0]], &[[0.0f32, 0.0, 1.0]])
        .expect("ray");
    assert!(mesh.cpu_bvh.is_some());
    let _stats = mesh.remove_unreferenced_vertices().expect("mutation");
    assert!(
        mesh.cpu_bvh.is_none(),
        "mutation clears the cached topology"
    );
}
