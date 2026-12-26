mod common;

use std::collections::{BTreeMap, VecDeque};

use common::gpu_context;
use wgmesh_core::{FillHolesOptions, MeshData, WgMeshError};
use wgmesh_gpu::GpuContext;
use wgmesh_gpu::mesh::{GpuExecutor, GpuOpResult};

fn mesh(positions: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> MeshData {
    MeshData::new(positions, faces).expect("test mesh must be valid")
}

fn vertex(vertices: &[f32], index: u32) -> [f32; 3] {
    let base = index as usize * 3;
    [vertices[base], vertices[base + 1], vertices[base + 2]]
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn find_root(parent: &mut [u32], mut node: u32) -> u32 {
    while parent[node as usize] != node {
        parent[node as usize] = parent[parent[node as usize] as usize];
        node = parent[node as usize];
    }
    node
}

fn union_min(parent: &mut [u32], a: u32, b: u32) {
    let root_a = find_root(parent, a);
    let root_b = find_root(parent, b);
    if root_a == root_b {
        return;
    }
    if root_a < root_b {
        parent[root_b as usize] = root_a;
    } else {
        parent[root_a as usize] = root_b;
    }
}

fn find_corner(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

fn union_corner_min(parent: &mut [usize], a: usize, b: usize) {
    let root_a = find_corner(parent, a);
    let root_b = find_corner(parent, b);
    if root_a == root_b {
        return;
    }
    if root_a < root_b {
        parent[root_b] = root_a;
    } else {
        parent[root_a] = root_b;
    }
}

/// CPU reference implementation of `fill_holes_with_centroids` (reference default pass).
fn reference_fill_holes(
    vertices: &[f32],
    faces: &[u32],
    max_hole_perimeter: f32,
) -> (Vec<f32>, Vec<u32>) {
    let vertex_count = vertices.len() / 3;
    let vertex_count_u32 = vertex_count as u32;
    let mut valid_faces: Vec<[u32; 3]> = Vec::with_capacity(faces.len() / 3);
    let mut edge_count: BTreeMap<[u32; 2], u32> = BTreeMap::new();
    for face in faces.as_chunks::<3>().0 {
        let (a, b, c) = (face[0], face[1], face[2]);
        let in_range = a < vertex_count_u32 && b < vertex_count_u32 && c < vertex_count_u32;
        if !in_range || a == b || b == c || a == c {
            continue;
        }
        valid_faces.push([a, b, c]);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u <= v { [u, v] } else { [v, u] };
            *edge_count.entry(key).or_insert(0) += 1;
        }
    }

    let mut new_vertices = vertices.to_vec();
    let mut new_faces: Vec<u32> = Vec::with_capacity(valid_faces.len() * 3);
    for face in &valid_faces {
        new_faces.extend_from_slice(face);
    }

    let mut non_manifold_vertex = vec![false; vertex_count];
    for face in &valid_faces {
        for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
            let key = if a <= b { [a, b] } else { [b, a] };
            if edge_count[&key] > 2 {
                non_manifold_vertex[a as usize] = true;
                non_manifold_vertex[b as usize] = true;
            }
        }
    }
    let mut boundary_edges: Vec<[u32; 2]> = edge_count
        .iter()
        .filter(|entry| *entry.1 == 1)
        .map(|(&key, _)| key)
        .collect();
    boundary_edges.sort_unstable();

    let boundary_count = boundary_edges.len();
    if boundary_count > 0 {
        let mut boundary_adj: Vec<Vec<u32>> = vec![Vec::new(); vertex_count];
        for (index, edge) in boundary_edges.iter().enumerate() {
            for &v in edge {
                boundary_adj[v as usize].push(index as u32);
            }
        }
        let mut parent: Vec<u32> = (0..boundary_count as u32).collect();
        for v in 0..vertex_count {
            if non_manifold_vertex[v] {
                continue;
            }
            let incident = &boundary_adj[v];
            if incident.len() == 2 {
                union_min(&mut parent, incident[0], incident[1]);
            }
        }
        let mut root_comp: BTreeMap<u32, u32> = BTreeMap::new();
        let mut edge_comp: Vec<u32> = vec![0; boundary_count];
        let mut comp_count = 0u32;
        for i in 0..boundary_count as u32 {
            let root = find_root(&mut parent, i);
            let comp = *root_comp.entry(root).or_insert_with(|| {
                let id = comp_count;
                comp_count += 1;
                id
            });
            edge_comp[i as usize] = comp;
        }
        let mut comp_is_loop = vec![true; comp_count as usize];
        for i in 0..boundary_count {
            let comp = edge_comp[i];
            if !comp_is_loop[comp as usize] {
                continue;
            }
            let edge = boundary_edges[i];
            for &v in &edge {
                let has_peer = boundary_adj[v as usize]
                    .iter()
                    .any(|&j| j as usize != i && edge_comp[j as usize] == comp);
                if !has_peer {
                    comp_is_loop[comp as usize] = false;
                    break;
                }
            }
        }
        let mut comp_edges: Vec<Vec<u32>> = vec![Vec::new(); comp_count as usize];
        for i in 0..boundary_count {
            comp_edges[edge_comp[i] as usize].push(i as u32);
        }
        for comp in 0..comp_count as usize {
            if !comp_is_loop[comp] {
                continue;
            }
            let edges_idx = &comp_edges[comp];
            let n = edges_idx.len();
            let mut perimeter = 0.0_f32;
            let mut midpoint_sum = [0.0_f32; 3];
            for &ei in edges_idx {
                let edge = boundary_edges[ei as usize];
                let a = vertex(vertices, edge[0]);
                let b = vertex(vertices, edge[1]);
                perimeter += distance(a, b);
                midpoint_sum[0] += (a[0] + b[0]) * 0.5;
                midpoint_sum[1] += (a[1] + b[1]) * 0.5;
                midpoint_sum[2] += (a[2] + b[2]) * 0.5;
            }
            if perimeter.is_nan() || perimeter >= max_hole_perimeter {
                continue;
            }
            let count_f = n as f32;
            let centroid = [
                midpoint_sum[0] / count_f,
                midpoint_sum[1] / count_f,
                midpoint_sum[2] / count_f,
            ];
            let centroid_index = (new_vertices.len() / 3) as u32;
            new_vertices.extend_from_slice(&centroid);
            for &ei in edges_idx {
                let edge = boundary_edges[ei as usize];
                new_faces.extend_from_slice(&[edge[1], edge[0], centroid_index]);
            }
        }
    }
    (new_vertices, new_faces)
}

/// CPU reference implementation of `repair_non_manifold_edges`.
fn reference_repair(vertices: &[f32], faces: &[u32]) -> (Vec<f32>, Vec<u32>) {
    let vertex_count = vertices.len() / 3;
    let mut kept: Vec<[u32; 3]> = Vec::with_capacity(faces.len() / 3);
    for face in faces.as_chunks::<3>().0 {
        let (a, b, c) = (face[0], face[1], face[2]);
        let in_range =
            a < vertex_count as u32 && b < vertex_count as u32 && c < vertex_count as u32;
        if !in_range || a == b || b == c || a == c {
            continue;
        }
        kept.push([a, b, c]);
    }
    if kept.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut edge_faces: BTreeMap<[u32; 2], Vec<(usize, usize, usize)>> = BTreeMap::new();
    for (fi, face) in kept.iter().enumerate() {
        for (local, (u, v)) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])]
            .into_iter()
            .enumerate()
        {
            let next_local = (local + 1) % 3;
            let (lo, hi, lo_local, hi_local) = if u <= v {
                (u, v, local, next_local)
            } else {
                (v, u, next_local, local)
            };
            edge_faces
                .entry([lo, hi])
                .or_default()
                .push((fi, lo_local, hi_local));
        }
    }

    let corner_count = kept.len() * 3;
    let mut parent: Vec<usize> = (0..corner_count).collect();
    for incident in edge_faces.values() {
        if incident.len() != 2 {
            continue;
        }
        let (face_a, lo_a, hi_a) = incident[0];
        let (face_b, lo_b, hi_b) = incident[1];
        union_corner_min(&mut parent, 3 * face_a + lo_a, 3 * face_b + lo_b);
        union_corner_min(&mut parent, 3 * face_a + hi_a, 3 * face_b + hi_b);
    }

    let mut root_to_new: BTreeMap<usize, u32> = BTreeMap::new();
    let mut new_vertices: Vec<f32> = Vec::new();
    let mut new_faces: Vec<u32> = Vec::with_capacity(corner_count);
    for (fi, face) in kept.iter().enumerate() {
        for (local, &corner) in face.iter().enumerate() {
            let root = find_corner(&mut parent, 3 * fi + local);
            let new_index = *root_to_new.entry(root).or_insert_with(|| {
                let original = vertex(vertices, corner);
                new_vertices.extend_from_slice(&original);
                (new_vertices.len() / 3 - 1) as u32
            });
            new_faces.push(new_index);
        }
    }
    (new_vertices, new_faces)
}

/// CPU reference implementation of `unify_face_orientations` (default anchor semantics).
fn reference_unify(vertices: &[f32], faces: &[u32]) -> Vec<u32> {
    let vertex_count_u32 = (vertices.len() / 3) as u32;
    let mut valid: Vec<[u32; 3]> = Vec::with_capacity(faces.len() / 3);
    for face in faces.as_chunks::<3>().0 {
        let (a, b, c) = (face[0], face[1], face[2]);
        if a >= vertex_count_u32 || b >= vertex_count_u32 || c >= vertex_count_u32 {
            continue;
        }
        if a == b || b == c || a == c {
            continue;
        }
        valid.push([a, b, c]);
    }

    let mut edge_faces: BTreeMap<[u32; 2], Vec<(usize, bool)>> = BTreeMap::new();
    for (fi, face) in valid.iter().enumerate() {
        for (u, v) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
            let (lo, hi, winds_lo_to_hi) = if u <= v { (u, v, true) } else { (v, u, false) };
            edge_faces
                .entry([lo, hi])
                .or_default()
                .push((fi, winds_lo_to_hi));
        }
    }
    let mut adjacency: Vec<Vec<(usize, bool)>> = vec![Vec::new(); valid.len()];
    for incident in edge_faces.values() {
        if incident.len() != 2 {
            continue;
        }
        let (f, df) = incident[0];
        let (g, dg) = incident[1];
        adjacency[f].push((g, df == dg));
        adjacency[g].push((f, df == dg));
    }

    let mut flipped = vec![false; valid.len()];
    let mut visited = vec![false; valid.len()];
    for root in 0..valid.len() {
        if visited[root] {
            continue;
        }
        visited[root] = true;
        let mut queue = VecDeque::new();
        queue.push_back(root);
        while let Some(f) = queue.pop_front() {
            for &(g, same_dir) in &adjacency[f] {
                if visited[g] {
                    continue;
                }
                if flipped[f] ^ flipped[g] ^ same_dir {
                    flipped[g] = !flipped[g];
                }
                visited[g] = true;
                queue.push_back(g);
            }
        }
    }

    let mut out = Vec::with_capacity(valid.len() * 3);
    for (fi, face) in valid.iter().enumerate() {
        if flipped[fi] {
            out.extend_from_slice(&[face[0], face[2], face[1]]);
        } else {
            out.extend_from_slice(face);
        }
    }
    out
}

fn cube() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
    )
}

fn triangle() -> MeshData {
    mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
}

fn bowtie() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-1.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    )
}

fn grid(rows: u32, cols: u32) -> MeshData {
    let mut positions = Vec::new();
    for y in 0..=rows {
        for x in 0..=cols {
            positions.push([
                x as f32 / cols.max(1) as f32,
                y as f32 / rows.max(1) as f32,
                ((x * 3 + y * 5) % 7) as f32 * 0.05,
            ]);
        }
    }
    let mut faces = Vec::new();
    for y in 0..rows {
        for x in 0..cols {
            let a = y * (cols + 1) + x;
            let b = a + 1;
            let d = a + (cols + 1);
            let c = d + 1;
            faces.push([a, c, b]);
            faces.push([a, d, c]);
        }
    }
    mesh(positions, faces)
}

fn face_index(mesh: &MeshData, index: u32) -> [u32; 3] {
    mesh.faces()[index as usize]
}

fn without_faces(data: &MeshData, removed: &[u32]) -> MeshData {
    let faces: Vec<[u32; 3]> = data
        .faces()
        .iter()
        .enumerate()
        .filter(|(i, _)| !removed.contains(&(*i as u32)))
        .map(|(_, &f)| f)
        .collect();
    mesh(data.positions().to_vec(), faces)
}

fn to_mesh_data(ctx: &GpuContext, result: &GpuOpResult) -> MeshData {
    result
        .mesh()
        .to_mesh_data(ctx)
        .expect("GPU result readback must succeed")
}

fn assert_positions_close(actual: &[[f32; 3]], expected_flat: &[f32], label: &str) {
    assert_eq!(
        actual.len() * 3,
        expected_flat.len(),
        "{label}: vertex count mismatch"
    );
    for (index, position) in actual.iter().enumerate() {
        for axis in 0..3 {
            let expected = expected_flat[index * 3 + axis];
            let tolerance = 1e-4 + expected.abs() * 1e-5;
            assert!(
                (position[axis] - expected).abs() <= tolerance,
                "{label}: vertex {index} axis {axis}: expected {expected}, got {}",
                position[axis]
            );
        }
    }
}

fn assert_faces_equal(actual: &[u32], expected: &[u32], label: &str) {
    let actual_chunks: Vec<[u32; 3]> = actual.as_chunks::<3>().0.to_vec();
    let expected_chunks: Vec<[u32; 3]> = expected.as_chunks::<3>().0.to_vec();
    assert_eq!(actual_chunks, expected_chunks, "{label}: face mismatch");
}

fn run_fill(
    ctx: &GpuContext,
    executor: &mut GpuExecutor,
    data: &MeshData,
    max_perimeter: f32,
) -> (MeshData, u32) {
    let gpu_mesh = executor.upload(data).expect("upload");
    let options = FillHolesOptions::default().with_max_hole_perimeter(max_perimeter);
    let result = executor
        .fill_holes(&gpu_mesh, &options)
        .expect("GPU fill_holes must succeed");
    let dispatches = result.passes().dispatches();
    (to_mesh_data(ctx, &result), dispatches)
}

fn run_repair(ctx: &GpuContext, executor: &mut GpuExecutor, data: &MeshData) -> (MeshData, u32) {
    let gpu_mesh = executor.upload(data).expect("upload");
    let result = executor
        .repair_non_manifold_edges(&gpu_mesh)
        .expect("GPU repair_non_manifold_edges must succeed");
    let dispatches = result.passes().dispatches();
    (to_mesh_data(ctx, &result), dispatches)
}

fn run_unify(ctx: &GpuContext, executor: &mut GpuExecutor, data: &MeshData) -> (MeshData, u32) {
    let gpu_mesh = executor.upload(data).expect("upload");
    let result = executor
        .unify_face_orientations(&gpu_mesh)
        .expect("GPU unify_face_orientations must succeed");
    let dispatches = result.passes().dispatches();
    (to_mesh_data(ctx, &result), dispatches)
}

#[test]
fn empty_and_vertex_only_meshes_do_not_dispatch() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let empty = MeshData::default();
    let gpu_empty = executor.upload(&empty).expect("upload empty");

    let unfilled = executor
        .fill_holes(&gpu_empty, &FillHolesOptions::default())
        .expect("empty fill");
    assert_eq!(unfilled.passes().stages(), 0);
    assert_eq!(unfilled.passes().dispatches(), 0);
    assert_eq!(
        unfilled.mesh().to_mesh_data(&ctx).expect("readback"),
        MeshData::default()
    );

    let repaired = executor
        .repair_non_manifold_edges(&gpu_empty)
        .expect("empty repair");
    assert_eq!(repaired.passes().dispatches(), 0);
    assert_eq!(
        repaired.mesh().to_mesh_data(&ctx).expect("readback"),
        MeshData::default()
    );

    let unified = executor
        .unify_face_orientations(&gpu_empty)
        .expect("empty unify");
    assert_eq!(unified.passes().dispatches(), 0);
    assert_eq!(
        unified.mesh().to_mesh_data(&ctx).expect("readback"),
        MeshData::default()
    );

    let vertices_only = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        Vec::new(),
    );
    let gpu_vertices = executor.upload(&vertices_only).expect("upload vertices");
    let filled = executor
        .fill_holes(&gpu_vertices, &FillHolesOptions::default())
        .expect("vertices fill");
    assert_eq!(filled.passes().dispatches(), 0);
    assert_eq!(
        filled.mesh().to_mesh_data(&ctx).expect("readback"),
        vertices_only
    );
    let unified = executor
        .unify_face_orientations(&gpu_vertices)
        .expect("vertices unify");
    assert_eq!(unified.passes().dispatches(), 0);
    assert_eq!(
        unified.mesh().to_mesh_data(&ctx).expect("readback"),
        vertices_only
    );
    let repaired = executor
        .repair_non_manifold_edges(&gpu_vertices)
        .expect("vertices repair");
    assert_eq!(repaired.passes().dispatches(), 0);
    assert_eq!(
        repaired.mesh().to_mesh_data(&ctx).expect("readback"),
        MeshData::default(),
        "repair compacts away every vertex when no valid face survives"
    );
}

#[test]
fn fill_holes_closes_cube_top_hole_like_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let data = without_faces(&cube(), &[2, 3]);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, dispatches) = run_fill(&ctx, &mut executor, &data, 4.001);
    let (vertices, faces) =
        reference_fill_holes(data.as_flat_vertices(), data.as_flat_faces(), 4.001);
    assert!(dispatches > 0);
    assert_faces_equal(gpu.as_flat_faces(), &faces, "cube top hole");
    assert_positions_close(gpu.positions(), &vertices, "cube top hole");
    assert_eq!(gpu.num_vertices(), 9);
    assert_eq!(gpu.num_faces(), 14);
    assert_eq!(
        &faces[30..],
        &[5, 4, 8, 7, 4, 8, 6, 5, 8, 7, 6, 8],
        "CuMesh sorted packed-edge fan winding"
    );
}

#[test]
fn fill_holes_respects_strict_perimeter_threshold() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let data = without_faces(&cube(), &[2, 3]);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");

    let (exact, _) = run_fill(&ctx, &mut executor, &data, 4.0);
    assert_eq!(
        exact.as_flat_faces(),
        data.as_flat_faces(),
        "perimeter == max must not fill"
    );
    assert_eq!(exact.positions(), data.positions());

    let (filled, _) = run_fill(&ctx, &mut executor, &data, 4.001);
    let expected = reference_fill_holes(data.as_flat_vertices(), data.as_flat_faces(), 4.001);
    assert_faces_equal(filled.as_flat_faces(), &expected.1, "strict fill");
    assert_positions_close(filled.positions(), &expected.0, "strict fill");
}

#[test]
fn fill_holes_closes_triangle_and_nondirected_open_chain() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");

    let single = triangle();
    let (gpu_single, _) = run_fill(&ctx, &mut executor, &single, 10.0);
    let expected = reference_fill_holes(single.as_flat_vertices(), single.as_flat_faces(), 10.0);
    assert_faces_equal(gpu_single.as_flat_faces(), &expected.1, "triangle fill");
    assert_positions_close(gpu_single.positions(), &expected.0, "triangle fill");
    assert_eq!(
        gpu_single.as_flat_faces(),
        &[0, 1, 2, 1, 0, 3, 2, 0, 3, 2, 1, 3]
    );

    let cube_data = cube();
    let open_chain = mesh(cube_data.positions().to_vec(), vec![[0, 1, 5], [0, 4, 5]]);
    let (gpu_chain, _) = run_fill(&ctx, &mut executor, &open_chain, 100.0);
    let expected = reference_fill_holes(
        open_chain.as_flat_vertices(),
        open_chain.as_flat_faces(),
        100.0,
    );
    assert_faces_equal(gpu_chain.as_flat_faces(), &expected.1, "open chain");
    assert_positions_close(gpu_chain.positions(), &expected.0, "open chain");
    assert_eq!(
        gpu_chain.as_flat_faces(),
        &[0, 1, 5, 0, 4, 5, 1, 0, 8, 4, 0, 8, 5, 1, 8, 5, 4, 8]
    );
}

#[test]
fn fill_holes_handles_multiple_loops_in_deterministic_order() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let cube_data = without_faces(&cube(), &[2, 3]);
    let mut positions = cube_data.positions().to_vec();
    positions.extend_from_slice(&[[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [10.0, 1.0, 0.0]]);
    let mut faces = cube_data.faces().to_vec();
    faces.push([8, 9, 10]);
    let data = mesh(positions, faces);

    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (first, dispatches) = run_fill(&ctx, &mut executor, &data, 10.0);
    let (second, dispatches_again) = run_fill(&ctx, &mut executor, &data, 10.0);
    assert_eq!(dispatches, dispatches_again);
    assert_eq!(first.as_flat_faces(), second.as_flat_faces());
    assert_eq!(first.positions(), second.positions());
    let expected = reference_fill_holes(data.as_flat_vertices(), data.as_flat_faces(), 10.0);
    assert_faces_equal(first.as_flat_faces(), &expected.1, "multiple loops");
    assert_positions_close(first.positions(), &expected.0, "multiple loops");
    assert_eq!(first.num_vertices(), 11 + 2);
}

#[test]
fn fill_holes_drops_repeated_index_faces_and_keeps_vertices() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let base = cube();
    let mut faces = base.faces().to_vec();
    faces.push([0, 1, 1]);
    faces.push([3, 3, 3]);
    let data = mesh(base.positions().to_vec(), faces);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, _) = run_fill(&ctx, &mut executor, &data, 0.001);
    let expected = reference_fill_holes(data.as_flat_vertices(), data.as_flat_faces(), 0.001);
    assert_faces_equal(gpu.as_flat_faces(), &expected.1, "repeated faces");
    assert_positions_close(gpu.positions(), &expected.0, "repeated faces");
    assert_eq!(gpu.num_faces(), base.num_faces());
}

#[test]
fn fill_holes_handles_nonmanifold_and_pinched_boundaries() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");

    // Non-manifold edge: three faces share edge (0, 1); the third face makes
    // the edge count exceed two and adds a non-manifold vertex flag.
    let three = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
    );
    let (gpu_three, _) = run_fill(&ctx, &mut executor, &three, 10.0);
    let expected = reference_fill_holes(three.as_flat_vertices(), three.as_flat_faces(), 10.0);
    assert_faces_equal(gpu_three.as_flat_faces(), &expected.1, "three faces");
    assert_positions_close(gpu_three.positions(), &expected.0, "three faces");

    // Bow-tie: two triangles touch at vertex 0 only (pinched boundary loops).
    let bow = bowtie();
    let (gpu_bow, _) = run_fill(&ctx, &mut executor, &bow, 10.0);
    let expected = reference_fill_holes(bow.as_flat_vertices(), bow.as_flat_faces(), 10.0);
    assert_faces_equal(gpu_bow.as_flat_faces(), &expected.1, "bowtie");
    assert_positions_close(gpu_bow.positions(), &expected.0, "bowtie");
}

#[test]
fn fill_holes_random_grid_matches_cpu_and_is_deterministic() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let full = grid(4, 4);
    // Remove a scattered set of faces to create holes of varying perimeter.
    let remove = [0u32, 1, 3, 10, 11, 19, 20, 30];
    let data = without_faces(&full, &remove);
    let options = FillHolesOptions::default().with_max_hole_perimeter(5.0);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let first = executor.fill_holes(&gpu_mesh, &options).expect("first");
    let first_passes = first.passes();
    let first_data = to_mesh_data(&ctx, &first);
    let second = executor.fill_holes(&gpu_mesh, &options).expect("second");
    assert_eq!(first_passes, second.passes());
    let second_data = to_mesh_data(&ctx, &second);
    assert_eq!(first_data.as_flat_faces(), second_data.as_flat_faces());
    assert_eq!(first_data.positions(), second_data.positions());

    let expected = reference_fill_holes(data.as_flat_vertices(), data.as_flat_faces(), 5.0);
    assert_faces_equal(first_data.as_flat_faces(), &expected.1, "grid holes");
    assert_positions_close(first_data.positions(), &expected.0, "grid holes");
}

#[test]
fn fill_holes_invalid_options_are_rejected_before_dispatch() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let data = cube();
    let gpu_mesh = executor.upload(&data).expect("upload");
    for invalid in [-1.0_f32, f32::NAN, f32::INFINITY] {
        let options = FillHolesOptions::default().with_max_hole_perimeter(invalid);
        let err = executor
            .fill_holes(&gpu_mesh, &options)
            .expect_err("invalid perimeter must be rejected");
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    }
}

#[test]
fn repair_non_manifold_edges_matches_cpu_on_shared_nonmanifold_edge() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
    );
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, dispatches) = run_repair(&ctx, &mut executor, &data);
    let (vertices, faces) = reference_repair(data.as_flat_vertices(), data.as_flat_faces());
    assert!(dispatches > 0);
    assert_eq!(gpu.num_faces(), 3);
    assert_eq!(gpu.num_vertices(), 9);
    assert_faces_equal(gpu.as_flat_faces(), &faces, "three shared faces");
    assert_positions_close(gpu.positions(), &vertices, "three shared faces");
}

#[test]
fn repair_non_manifold_edges_splits_bowtie_like_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let data = bowtie();
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, _) = run_repair(&ctx, &mut executor, &data);
    let (vertices, faces) = reference_repair(data.as_flat_vertices(), data.as_flat_faces());
    assert_eq!(gpu.num_vertices(), 6);
    assert_faces_equal(gpu.as_flat_faces(), &faces, "bowtie repair");
    assert_positions_close(gpu.positions(), &vertices, "bowtie repair");
}

#[test]
fn repair_non_manifold_edges_keeps_manifold_cube_and_is_deterministic() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let data = cube();
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let first = executor
        .repair_non_manifold_edges(&gpu_mesh)
        .expect("first repair");
    let first_passes = first.passes();
    let first_data = to_mesh_data(&ctx, &first);
    let second = executor
        .repair_non_manifold_edges(&gpu_mesh)
        .expect("second repair");
    assert_eq!(first_passes, second.passes());
    let second_data = to_mesh_data(&ctx, &second);
    let (vertices, faces) = reference_repair(data.as_flat_vertices(), data.as_flat_faces());
    assert_eq!(first_data.num_vertices(), 8);
    assert_eq!(first_data.num_faces(), 12);
    assert_faces_equal(first_data.as_flat_faces(), &faces, "cube repair");
    assert_positions_close(first_data.positions(), &vertices, "cube repair");
    assert_eq!(first_data.as_flat_faces(), second_data.as_flat_faces());
    assert_eq!(first_data.positions(), second_data.positions());
}

#[test]
fn repair_non_manifold_edges_drops_repeated_faces_and_handles_duplicates() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");

    let base = cube();
    let mut faces = base.faces().to_vec();
    faces.push([0, 1, 1]);
    faces.push([4, 4, 5]);
    let with_junk = mesh(base.positions().to_vec(), faces);
    let (gpu_junk, _) = run_repair(&ctx, &mut executor, &with_junk);
    let (vertices, expected_faces) =
        reference_repair(with_junk.as_flat_vertices(), with_junk.as_flat_faces());
    assert_eq!(gpu_junk.num_faces(), 12);
    assert_faces_equal(gpu_junk.as_flat_faces(), &expected_faces, "cube junk");
    assert_positions_close(gpu_junk.positions(), &vertices, "cube junk");

    // Duplicate triangles: each edge is shared by the two identical faces, so
    // the repair merges matching corners into one copy per original vertex.
    let duplicate = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2], [0, 1, 2]],
    );
    let (gpu_dup, _) = run_repair(&ctx, &mut executor, &duplicate);
    let (vertices, expected_faces) =
        reference_repair(duplicate.as_flat_vertices(), duplicate.as_flat_faces());
    assert_faces_equal(gpu_dup.as_flat_faces(), &expected_faces, "duplicates");
    assert_positions_close(gpu_dup.positions(), &vertices, "duplicates");
}

#[test]
fn repair_non_manifold_edges_drops_all_repeated_faces() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 0, 1], [2, 2, 2]],
    );
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, _) = run_repair(&ctx, &mut executor, &data);
    assert_eq!(gpu, MeshData::default());
}

#[test]
fn unify_face_orientations_repairs_single_inverted_face_like_cpu() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let base = cube();
    let mut faces = base.faces().to_vec();
    let mut first = face_index(&base, 0);
    first.swap(1, 2);
    faces[0] = first;
    let data = mesh(base.positions().to_vec(), faces);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, dispatches) = run_unify(&ctx, &mut executor, &data);
    let expected = reference_unify(data.as_flat_vertices(), data.as_flat_faces());
    assert!(dispatches > 0);
    assert_eq!(gpu.num_faces(), 12);
    assert_eq!(gpu.positions(), data.positions());
    assert_faces_equal(gpu.as_flat_faces(), &expected, "single flip");
    assert_ne!(gpu.as_flat_faces(), data.as_flat_faces());
}

#[test]
fn unify_face_orientations_matches_cpu_on_random_grid_flips() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let base = grid(3, 5);
    let mut faces = base.faces().to_vec();
    for (index, face) in faces.iter_mut().enumerate() {
        if (index * 7 + 3) % 5 < 2 {
            face.swap(1, 2);
        }
    }
    let data = mesh(base.positions().to_vec(), faces);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let first = executor
        .unify_face_orientations(&gpu_mesh)
        .expect("first unify");
    let first_passes = first.passes();
    let first_data = to_mesh_data(&ctx, &first);
    let second = executor
        .unify_face_orientations(&gpu_mesh)
        .expect("second unify");
    assert_eq!(first_passes, second.passes());
    let second_data = to_mesh_data(&ctx, &second);

    let expected = reference_unify(data.as_flat_vertices(), data.as_flat_faces());
    assert_eq!(first_data.num_faces(), data.num_faces());
    assert_faces_equal(first_data.as_flat_faces(), &expected, "grid flips");
    assert_eq!(first_data.as_flat_faces(), second_data.as_flat_faces());
    assert_eq!(first_data.positions(), data.positions());
}

#[test]
fn unify_face_orientations_anchors_min_face_and_keeps_open_strip() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");

    // Consistently inverted cube keeps its inward winding (anchor is face 0).
    let base = cube();
    let inverted_faces: Vec<[u32; 3]> = base
        .faces()
        .iter()
        .map(|&face| [face[0], face[2], face[1]])
        .collect();
    let inverted = mesh(base.positions().to_vec(), inverted_faces.clone());
    let (gpu_inverted, _) = run_unify(&ctx, &mut executor, &inverted);
    assert_faces_equal(
        gpu_inverted.as_flat_faces(),
        &reference_unify(inverted.as_flat_vertices(), inverted.as_flat_faces()),
        "inverted cube",
    );
    assert_eq!(gpu_inverted.faces(), inverted_faces.as_slice());

    let strip_data = mesh(base.positions().to_vec(), vec![[0, 1, 5], [0, 5, 4]]);
    let (gpu_strip, _) = run_unify(&ctx, &mut executor, &strip_data);
    assert_eq!(gpu_strip.faces(), strip_data.faces());
}

#[test]
fn unify_face_orientations_handles_multiple_components_anchored_at_min_face() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    for (offset, flip_first) in [(0.0_f32, true), (10.0_f32, false)] {
        positions.extend_from_slice(&[
            [offset, 0.0, 0.0],
            [offset + 1.0, 0.0, 0.0],
            [offset, 1.0, 0.0],
            [offset, 0.0, 1.0],
        ]);
        let base = positions.len() as u32 - 4;
        let mut component = vec![
            [base, base + 2, base + 1],
            [base, base + 1, base + 3],
            [base + 1, base + 2, base + 3],
            [base + 2, base, base + 3],
        ];
        // Flip non-anchor faces in both components; flip the anchor face too
        // in the first component to exercise per-component anchoring.
        for (index, face) in component.iter_mut().enumerate().skip(1) {
            if (index + usize::from(flip_first)) % 2 == 0 {
                face.swap(1, 2);
            }
        }
        if flip_first {
            component[0].swap(1, 2);
        }
        faces.extend(component);
    }
    let data = mesh(positions, faces);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (gpu, _) = run_unify(&ctx, &mut executor, &data);
    let expected = reference_unify(data.as_flat_vertices(), data.as_flat_faces());
    assert_faces_equal(gpu.as_flat_faces(), &expected, "two components");
    assert_eq!(gpu.num_faces(), 8);
    assert_eq!(gpu.positions(), data.positions());
}

#[test]
fn unify_face_orientations_drops_repeated_faces_and_handles_nonmanifold_edges() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");

    let base = cube();
    let mut faces = base.faces().to_vec();
    faces[1].swap(1, 2);
    faces.push([0, 2, 2]);
    faces.push([5, 5, 5]);
    let data = mesh(base.positions().to_vec(), faces);
    let (gpu, _) = run_unify(&ctx, &mut executor, &data);
    let expected = reference_unify(data.as_flat_vertices(), data.as_flat_faces());
    assert_eq!(gpu.num_faces(), base.num_faces());
    assert_faces_equal(gpu.as_flat_faces(), &expected, "repeated + flip");

    // Non-manifold edge (three faces sharing edge 0-1): orientation must not
    // propagate through the non-manifold edge.
    let nonmanifold = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    );
    let (gpu_nonmanifold, _) = run_unify(&ctx, &mut executor, &nonmanifold);
    let expected = reference_unify(nonmanifold.as_flat_vertices(), nonmanifold.as_flat_faces());
    assert_faces_equal(
        gpu_nonmanifold.as_flat_faces(),
        &expected,
        "non-manifold edge",
    );
}

#[test]
fn unify_face_orientations_nonorientable_mobius_uses_cumesh_tie_break() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    // A closed 6-face Möbius strip is a non-orientable manifold with boundary:
    // conflicting parity constraints make a global orientation impossible.
    // The reference behavior is authoritative, so the GPU keeps its deterministic
    // hook/compress atomicMin tie-break (minimum root, then minimum parity).
    // The CPU reference BFS below uses edge-order first-wins and flips faces
    // 3, 4 and 5, whereas the reference flips only face 5; orientable inputs still
    // match the CPU reference exactly.
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.8, 0.0],
            [1.5, 0.8, 0.0],
            [1.0, 1.6, 0.0],
            [2.0, 1.6, 0.0],
        ],
        vec![
            [0, 2, 1],
            [1, 2, 3],
            [2, 4, 3],
            [3, 4, 5],
            [4, 1, 5],
            [5, 1, 0],
        ],
    );
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let first = executor
        .unify_face_orientations(&gpu_mesh)
        .expect("first unify");
    let first_passes = first.passes();
    let first_data = to_mesh_data(&ctx, &first);
    let second = executor
        .unify_face_orientations(&gpu_mesh)
        .expect("second unify");
    assert_eq!(first_passes, second.passes());
    let second_data = to_mesh_data(&ctx, &second);

    let expected = [
        [0, 2, 1],
        [1, 2, 3],
        [2, 4, 3],
        [3, 4, 5],
        [4, 1, 5],
        [5, 0, 1],
    ];
    assert_eq!(first_data.num_faces(), 6);
    assert_eq!(first_data.positions(), data.positions());
    assert_eq!(
        first_data.faces(),
        expected,
        "CuMesh anchor/tie-break flips only the last face"
    );
    assert_eq!(second_data.faces(), expected);
    assert_eq!(second_data.positions(), data.positions());
    let cpu = reference_unify(data.as_flat_vertices(), data.as_flat_faces());
    let cpu_faces: Vec<[u32; 3]> = cpu.as_chunks::<3>().0.to_vec();
    assert_ne!(
        cpu_faces, expected,
        "CPU BFS first-wins diverges on non-orientable input"
    );
}

#[test]
fn cleanup_operations_release_and_reuse_pooled_buffers() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let data = without_faces(&cube(), &[2, 3]);
    let gpu_mesh = executor.upload(&data).expect("upload");

    for invalid in [-1.0_f32, f32::NAN, f32::INFINITY] {
        let options = FillHolesOptions::default().with_max_hole_perimeter(invalid);
        let err = executor
            .fill_holes(&gpu_mesh, &options)
            .expect_err("invalid perimeter must be rejected");
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    }
    assert_eq!(
        executor.buffer_pool().free_buffer_count(),
        0,
        "option validation happens before any pooling"
    );

    let options = FillHolesOptions::default().with_max_hole_perimeter(4.001);
    let first = executor
        .fill_holes(&gpu_mesh, &options)
        .expect("fill after rejected options");
    let first_passes = first.passes();
    let first_data = to_mesh_data(&ctx, &first);
    assert_eq!(
        executor.buffer_pool().free_buffer_count(),
        0,
        "successful fill drops the parked pool buffers"
    );

    let second = executor
        .fill_holes(&gpu_mesh, &options)
        .expect("second fill");
    assert_eq!(first_passes, second.passes());
    let second_data = to_mesh_data(&ctx, &second);
    assert_eq!(first_data.as_flat_faces(), second_data.as_flat_faces());
    assert_eq!(first_data.positions(), second_data.positions());
    assert_eq!(
        executor.buffer_pool().free_buffer_count(),
        0,
        "repeated fill drops the parked pool buffers again"
    );

    let repair_first = executor
        .repair_non_manifold_edges(&gpu_mesh)
        .expect("first repair");
    let repair_passes = repair_first.passes();
    let repair_data = to_mesh_data(&ctx, &repair_first);
    assert_eq!(
        executor.buffer_pool().free_buffer_count(),
        0,
        "successful repair drops the parked pool buffers"
    );
    let repair_second = executor
        .repair_non_manifold_edges(&gpu_mesh)
        .expect("second repair");
    assert_eq!(repair_passes, repair_second.passes());
    assert_eq!(repair_data, to_mesh_data(&ctx, &repair_second));
    assert_eq!(
        executor.buffer_pool().free_buffer_count(),
        0,
        "repeated repair drops the parked pool buffers again"
    );

    let unify_first = executor
        .unify_face_orientations(&gpu_mesh)
        .expect("first unify");
    let unify_passes = unify_first.passes();
    let unify_data = to_mesh_data(&ctx, &unify_first);
    assert_eq!(
        executor.buffer_pool().free_buffer_count(),
        0,
        "successful unify drops the parked pool buffers"
    );
    let unify_second = executor
        .unify_face_orientations(&gpu_mesh)
        .expect("second unify");
    assert_eq!(unify_passes, unify_second.passes());
    assert_eq!(unify_data, to_mesh_data(&ctx, &unify_second));
    assert_eq!(
        executor.buffer_pool().free_buffer_count(),
        0,
        "repeated unify drops the parked pool buffers again"
    );

    executor.buffer_pool_mut().clear();
    assert_eq!(executor.buffer_pool().free_buffer_count(), 0);
    let after_clear = executor
        .fill_holes(&gpu_mesh, &options)
        .expect("fill after pool clear");
    assert_eq!(first_passes, after_clear.passes());
    assert_eq!(
        executor.buffer_pool().free_buffer_count(),
        0,
        "fill after clear also drops the parked pool buffers"
    );
}

#[test]
fn unify_and_repair_empty_face_meshes_drop_malformed_faces() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let base = triangle();
    let data = mesh(base.positions().to_vec(), vec![[0, 1, 1], [2, 2, 2]]);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let (unified, _) = run_unify(&ctx, &mut executor, &data);
    assert_eq!(unified.as_flat_faces(), &[] as &[u32]);
    assert_eq!(unified.positions(), base.positions());
    let (repaired, _) = run_repair(&ctx, &mut executor, &data);
    assert_eq!(repaired, MeshData::default());
}
