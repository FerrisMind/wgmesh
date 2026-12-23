mod common;

use common::gpu_context;
use wgmesh_core::WgMeshError;
use wgmesh_gpu::primitives::union_find::union_find_u32;
use wgmesh_gpu::{BufferPool, GpuContext, PipelineCache};

fn setup(ctx: &GpuContext) -> (BufferPool, PipelineCache) {
    let pool = BufferPool::from_context(ctx).expect("GPU context required");
    let cache = PipelineCache::new(ctx.device().expect("GPU context required"));
    (pool, cache)
}

fn find(parent: &mut [u32], mut vertex: u32) -> u32 {
    let mut root = vertex;
    while parent[root as usize] != root {
        root = parent[root as usize];
    }
    while parent[vertex as usize] != root {
        let next = parent[vertex as usize];
        parent[vertex as usize] = root;
        vertex = next;
    }
    root
}

fn cpu_union_find(n_vertices: u32, edges: &[[u32; 2]]) -> Vec<u32> {
    let mut parent: Vec<u32> = (0..n_vertices).collect();
    for &[u, v] in edges {
        let ru = find(&mut parent, u);
        let rv = find(&mut parent, v);
        if ru != rv {
            let (lo, hi) = if ru < rv { (ru, rv) } else { (rv, ru) };
            parent[hi as usize] = lo;
        }
    }
    (0..n_vertices).map(|v| find(&mut parent, v)).collect()
}

fn chain_edges(n_vertices: u32) -> Vec<[u32; 2]> {
    (0..n_vertices.saturating_sub(1))
        .map(|i| [i, i + 1])
        .collect()
}

fn reverse_chain_edges(n_vertices: u32) -> Vec<[u32; 2]> {
    (0..n_vertices.saturating_sub(1))
        .map(|i| [i + 1, i])
        .collect()
}

fn star_edges(n_vertices: u32) -> Vec<[u32; 2]> {
    (1..n_vertices).map(|i| [0, i]).collect()
}

fn pseudo_random_edges(n_vertices: u32, count: usize, seed: u32) -> Vec<[u32; 2]> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state
    };
    let mut edges = Vec::with_capacity(count);
    for _ in 0..count {
        let u = next() % n_vertices;
        let v = next() % n_vertices;
        edges.push([u, v]);
    }
    edges
}

#[test]
fn union_find_matches_cpu_reference_on_boundary_sizes() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    for n_vertices in [0u32, 1, 63, 64, 65, 257] {
        let random = if n_vertices > 0 {
            pseudo_random_edges(
                n_vertices,
                n_vertices as usize * 2,
                0x1234_5678 ^ n_vertices,
            )
        } else {
            Vec::new()
        };
        let patterns: [(&str, Vec<[u32; 2]>); 4] = [
            ("chain", chain_edges(n_vertices)),
            ("reverse chain", reverse_chain_edges(n_vertices)),
            ("star", star_edges(n_vertices)),
            ("pseudo-random", random),
        ];
        for (label, edges) in patterns {
            let expected = cpu_union_find(n_vertices, &edges);
            let actual = union_find_u32(&ctx, &mut pool, &mut cache, n_vertices, &edges)
                .expect("union find");
            assert_eq!(actual, expected, "n_vertices {n_vertices}, pattern {label}");
        }
    }
}

#[test]
fn union_find_empty_edges_returns_identity_roots() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let roots = union_find_u32(&ctx, &mut pool, &mut cache, 5, &[]).expect("identity roots");
    assert_eq!(roots, [0, 1, 2, 3, 4]);
    let empty = union_find_u32(&ctx, &mut pool, &mut cache, 0, &[]).expect("empty roots");
    assert!(empty.is_empty());
}

#[test]
fn union_find_self_and_duplicate_edges_are_noops() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let edges = [[0, 0], [1, 1], [0, 2], [2, 0], [0, 2]];
    let roots =
        union_find_u32(&ctx, &mut pool, &mut cache, 4, &edges).expect("self and duplicate edges");
    assert_eq!(roots, [0, 1, 0, 3]);
}

#[test]
fn union_find_disconnected_components_keep_minimum_root() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let edges = [[3, 1], [1, 2], [6, 5], [5, 5]];
    let roots =
        union_find_u32(&ctx, &mut pool, &mut cache, 8, &edges).expect("disconnected components");
    assert_eq!(roots, [0, 1, 1, 1, 4, 5, 5, 7]);
}

#[test]
fn union_find_out_of_range_edges_return_invalid_input() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let result = union_find_u32(&ctx, &mut pool, &mut cache, 4, &[[0, 4]]);
    assert!(matches!(result, Err(WgMeshError::InvalidInput(_))));
}

#[test]
fn union_find_is_deterministic_across_runs() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let n_vertices = 257u32;
    let edges = pseudo_random_edges(n_vertices, 400, 0xDEAD_BEEF);
    let expected = cpu_union_find(n_vertices, &edges);
    let first = union_find_u32(&ctx, &mut pool, &mut cache, n_vertices, &edges).expect("first run");
    let second =
        union_find_u32(&ctx, &mut pool, &mut cache, n_vertices, &edges).expect("second run");
    assert_eq!(first, second);
    assert_eq!(first, expected);
}
