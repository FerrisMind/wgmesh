use super::*;
use crate::mesh::GpuMeshData;
use wgmesh_core::{Backend, MeshData, WgMeshError};

fn gpu_context() -> Option<GpuContext> {
    match wgmesh_gpu_testkit::TestGpu::new(wgpu::Backends::PRIMARY) {
        Ok(probe) => {
            drop(probe);
            Some(GpuContext::new(Backend::Auto).expect("context init"))
        }
        Err(err) if std::env::var_os("WGMESH_REQUIRE_GPU").is_some() => {
            panic!("GPU required but testkit initialization failed: {err}");
        }
        Err(WgMeshError::NoAdapter(_)) => None,
        Err(other) => panic!("unexpected testkit error: {other}"),
    }
}

#[test]
fn build_edges_counts_carry_mesh_metadata() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let cpu = MeshData::new(vec![[0.0; 3]; 6], vec![[0, 1, 2], [3, 4, 5]]).expect("mesh");
    let mesh = GpuMeshData::upload(&ctx, &cpu).expect("upload");
    let edges = build_edges(&ctx, &mut pool, &mut cache, &mesh).expect("edges");
    let raw = pool
        .readback::<u32>(&edges.counts, COUNTS_LEN)
        .expect("counts");
    assert_eq!(raw[COUNT_EDGE_COUNT], 6);
    assert_eq!(raw[COUNT_FACE_TOTAL], 2);
    assert_eq!(raw[COUNT_VERTEX_TOTAL], 6);

    let empty = GpuMeshData::upload(&ctx, &MeshData::default()).expect("empty upload");
    let empty_edges = build_edges(&ctx, &mut pool, &mut cache, &empty).expect("empty edges");
    let raw = pool
        .readback::<u32>(&empty_edges.counts, COUNTS_LEN)
        .expect("empty counts");
    assert!(raw.iter().all(|&value| value == 0), "{raw:?}");
}

#[test]
fn empty_shortcuts_zero_owned_counts_and_initialize_outputs() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let cpu = MeshData::new(vec![[0.0; 3]; 3], Vec::new()).expect("isolated mesh");
    let mesh = GpuMeshData::upload(&ctx, &cpu).expect("upload");
    let queue = ctx.queue().expect("queue");

    let stale_counts = init_counts_for_mesh(&mut pool, &mesh).expect("stale counts");
    queue.write_buffer(&stale_counts, (COUNT_EDGE_COUNT as u64) * 4, &[0xFF; 4]);
    let _ = encode_edges(&ctx, &mut pool, &mut cache, &mesh, &stale_counts).expect("edges");
    let raw = pool
        .readback::<u32>(&stale_counts, COUNTS_LEN)
        .expect("stale edge counts");
    assert_eq!(raw[COUNT_EDGE_COUNT], 0);
    assert_eq!(raw[COUNT_FACE_TOTAL], 0);
    assert_eq!(raw[COUNT_VERTEX_TOTAL], 3);

    let edges = build_edges(&ctx, &mut pool, &mut cache, &mesh).expect("edges");
    let counts = &edges.counts;
    for slot in [
        COUNT_BOUNDARY_COUNT,
        COUNT_FACE_COMPONENTS,
        COUNT_BOUNDARY_COMPONENTS,
        COUNT_BOUNDARY_LOOPS,
        COUNT_BOUNDARY_LOOP_EDGES,
        COUNT_MANIFOLD_FACE_ADJ,
        COUNT_MANIFOLD_BOUND_ADJ,
    ] {
        queue.write_buffer(counts, (slot as u64) * 4, &[0xFF; 4]);
    }

    let vert2edge =
        build_vert2edge(&ctx, &mut pool, &mut cache, &mesh, &edges, counts).expect("vert2edge");
    let edge_adjacency = build_edge_adjacency(&ctx, &mut pool, &mut cache, &mesh, &edges, counts)
        .expect("edge adjacency");
    let vertex_adjacency = build_vertex_adjacency(
        &ctx,
        &mut pool,
        &mut cache,
        &mesh,
        &edges,
        &edge_adjacency,
        &vert2edge.csr,
        counts,
    )
    .expect("vertex adjacency");
    let (face_components, _) = build_components(
        &ctx,
        &mut pool,
        &mut cache,
        0,
        &edge_adjacency.manifold_face_adj,
        0,
        COUNT_MANIFOLD_FACE_ADJ,
        COUNT_FACE_TOTAL,
        COUNT_FACE_COMPONENTS,
        counts,
    )
    .expect("face components");
    assert_eq!(face_components.capacity, 0);
    let (boundary_components, _) = build_components(
        &ctx,
        &mut pool,
        &mut cache,
        0,
        &vertex_adjacency.manifold_bound_adj,
        0,
        COUNT_MANIFOLD_BOUND_ADJ,
        COUNT_BOUNDARY_COUNT,
        COUNT_BOUNDARY_COMPONENTS,
        counts,
    )
    .expect("boundary components");
    assert_eq!(boundary_components.capacity, 0);
    let loops = build_boundary_loops(
        &ctx,
        &mut pool,
        &mut cache,
        &mesh,
        &edges,
        &edge_adjacency,
        &vertex_adjacency,
        &boundary_components,
        counts,
    )
    .expect("boundary loops");

    let raw = pool.readback::<u32>(counts, COUNTS_LEN).expect("counts");
    for (slot, &value) in raw.iter().take(8).enumerate() {
        assert_eq!(value, 0, "count slot {slot} must be zero");
    }
    assert_eq!(raw[COUNT_FACE_TOTAL], 0);
    assert_eq!(raw[COUNT_VERTEX_TOTAL], 3);

    for (buffer, label) in [
        (&edge_adjacency.edge_face_counts, "edge face counts"),
        (&edge_adjacency.edge2face.offsets, "edge2face offsets"),
        (&edge_adjacency.boundaries, "boundaries"),
        (&edge_adjacency.boundary_prefix, "boundary prefix"),
        (&edge_adjacency.manifold_face_adj, "manifold face adj"),
        (&vertex_adjacency.manifold_bound_adj, "manifold bound adj"),
        (
            &vertex_adjacency.manifold_bound_prefix,
            "manifold bound prefix",
        ),
        (&loops.offsets, "loop offsets"),
        (&loops.edges, "loop edges"),
    ] {
        assert!(buffer.size() >= 4, "{label} must be initialized");
        assert_eq!(
            pool.readback::<u32>(buffer, 1).expect(label),
            vec![0],
            "{label} must be zero"
        );
    }

    let empty = GpuMeshData::upload(&ctx, &MeshData::default()).expect("empty upload");
    let gpu = build_connectivity(&ctx, &mut pool, &mut cache, &empty).expect("empty pipeline");
    let raw = pool
        .readback::<u32>(&gpu.counts, COUNTS_LEN)
        .expect("empty pipeline counts");
    assert!(raw.iter().all(|&value| value == 0), "{raw:?}");
}

#[test]
fn face_without_vertices_is_rejected() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let mesh = GpuMeshData::from_buffers(
        pool.upload(&[0u32]).expect("positions"),
        pool.upload(&[[0u32, 1, 2, 0]]).expect("faces"),
        0,
        1,
    )
    .expect("from_buffers");
    let err = match build_edges(&ctx, &mut pool, &mut cache, &mesh) {
        Ok(_) => panic!("faces without vertices must fail"),
        Err(err) => err,
    };
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    let err = match build_connectivity(&ctx, &mut pool, &mut cache, &mesh) {
        Ok(_) => panic!("faces without vertices must fail"),
        Err(err) => err,
    };
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
}
