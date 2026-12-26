mod common;

use std::collections::BTreeMap;

use common::{gpu_context, gpu_context_with_max_workgroups, gpu_elapsed_limit};
use rustc_hash::FxHashSet;
use wgmesh_core::{MeshData, RemoveDegenerateOptions, RemoveSmallComponentsOptions, WgMeshError};
use wgmesh_gpu::mesh::GpuExecutor;

fn mesh(positions: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> MeshData {
    MeshData::new(positions, faces).expect("test mesh must be valid")
}

fn triangle() -> MeshData {
    mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
}

fn square() -> MeshData {
    mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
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
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
    }
    mesh(positions, faces)
}

fn torus(segments: u32, rings: u32) -> MeshData {
    let mut positions = Vec::new();
    for i in 0..rings {
        let v = i as f32 / rings as f32 * std::f32::consts::TAU;
        for j in 0..segments {
            let u = j as f32 / segments as f32 * std::f32::consts::TAU;
            let r = 1.0 + 0.25 * v.cos();
            positions.push([r * u.cos(), r * u.sin(), 0.25 * v.sin()]);
        }
    }
    let mut faces = Vec::new();
    for i in 0..rings {
        for j in 0..segments {
            let a = i * segments + j;
            let b = i * segments + (j + 1) % segments;
            let c = ((i + 1) % rings) * segments + j;
            let d = ((i + 1) % rings) * segments + (j + 1) % segments;
            faces.push([a, b, d]);
            faces.push([a, d, c]);
        }
    }
    mesh(positions, faces)
}

fn strip(triangles: u32) -> MeshData {
    let mut positions = Vec::new();
    for i in 0..=triangles {
        positions.push([i as f32, 0.0, 0.0]);
        positions.push([i as f32, 1.0, 0.0]);
    }
    let mut faces = Vec::new();
    for i in 0..triangles {
        let a = i * 2;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        if i % 2 == 0 {
            faces.push([a, b, c]);
            faces.push([b, d, c]);
        } else {
            faces.push([a, b, d]);
            faces.push([a, d, c]);
        }
    }
    faces.truncate(triangles as usize);
    mesh(positions, faces)
}

fn cpu_compact(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> MeshData {
    let mut referenced = vec![false; positions.len()];
    for face in faces {
        for &index in face {
            referenced[index as usize] = true;
        }
    }
    let mut old_to_new = vec![u32::MAX; positions.len()];
    let mut new_positions = Vec::new();
    for (old, &keep) in referenced.iter().enumerate() {
        if keep {
            old_to_new[old] = new_positions.len() as u32;
            new_positions.push(positions[old]);
        }
    }
    let new_faces: Vec<[u32; 3]> = faces
        .iter()
        .map(|face| {
            [
                old_to_new[face[0] as usize],
                old_to_new[face[1] as usize],
                old_to_new[face[2] as usize],
            ]
        })
        .collect();
    mesh(new_positions, new_faces)
}

fn cpu_remove_faces(data: &MeshData, mask: &[bool]) -> MeshData {
    let faces: Vec<[u32; 3]> = data
        .faces()
        .iter()
        .zip(mask)
        .filter(|&(_, &removed)| !removed)
        .map(|(face, _)| *face)
        .collect();
    cpu_compact(data.positions(), &faces)
}

fn cpu_remove_unreferenced(data: &MeshData) -> MeshData {
    cpu_compact(data.positions(), data.faces())
}

fn cpu_remove_duplicate_faces(data: &MeshData) -> MeshData {
    let mut seen: FxHashSet<[u32; 3]> = FxHashSet::default();
    let mut faces = Vec::new();
    for face in data.faces() {
        let mut key = *face;
        key.sort_unstable();
        if seen.insert(key) {
            faces.push(*face);
        }
    }
    cpu_compact(data.positions(), &faces)
}

fn cpu_vertex(positions: &[[f32; 3]], index: u32) -> [f32; 3] {
    positions[index as usize]
}

fn cpu_triangle_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
}

fn cpu_dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn cpu_remove_degenerate_faces(data: &MeshData, options: &RemoveDegenerateOptions) -> MeshData {
    let positions = data.positions();
    let mut kept = Vec::new();
    for face in data.faces() {
        let [a, b, c] = *face;
        if a == b || b == c || a == c {
            continue;
        }
        let v0 = cpu_vertex(positions, a);
        let v1 = cpu_vertex(positions, b);
        let v2 = cpu_vertex(positions, c);
        let e0 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let e1 = [v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]];
        let cross = [
            e0[1] * e1[2] - e0[2] * e1[1],
            e0[2] * e1[0] - e0[0] * e1[2],
            e0[0] * e1[1] - e0[1] * e1[0],
        ];
        let area = 0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        let max_edge_len_sq = cpu_dist_sq(v0, v1)
            .max(cpu_dist_sq(v1, v2))
            .max(cpu_dist_sq(v2, v0));
        let thresh = (options.rel_thresh() * max_edge_len_sq).min(options.abs_thresh());
        if area < thresh {
            continue;
        }
        kept.push(*face);
    }
    cpu_compact(positions, &kept)
}

fn cpu_remove_non_manifold_faces(data: &MeshData) -> MeshData {
    let positions = data.positions();
    let mut valid: Vec<[u32; 3]> = Vec::new();
    let mut edge_faces: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
    for face in data.faces() {
        let [a, b, c] = *face;
        if a == b || b == c || a == c {
            continue;
        }
        let face_index = valid.len();
        valid.push(*face);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u <= v { [u, v] } else { [v, u] };
            edge_faces.entry(key).or_default().push(face_index);
        }
    }
    let mut removed = vec![false; valid.len()];
    for incident in edge_faces.values() {
        for &face_index in incident.iter().skip(2) {
            removed[face_index] = true;
        }
    }
    let kept: Vec<[u32; 3]> = valid
        .iter()
        .enumerate()
        .filter(|&(index, _)| !removed[index])
        .map(|(_, face)| *face)
        .collect();
    cpu_compact(positions, &kept)
}

fn cpu_remove_small_components(
    data: &MeshData,
    options: &RemoveSmallComponentsOptions,
) -> MeshData {
    let positions = data.positions();
    let mut kept: Vec<[u32; 3]> = Vec::new();
    for face in data.faces() {
        let [a, b, c] = *face;
        if a == b || b == c || a == c {
            continue;
        }
        kept.push(*face);
    }
    if kept.is_empty() {
        return cpu_compact(positions, &[]);
    }
    let mut edge_faces: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
    for (index, face) in kept.iter().enumerate() {
        for local in 0..3 {
            let u = face[local];
            let v = face[(local + 1) % 3];
            let key = if u <= v { [u, v] } else { [v, u] };
            edge_faces.entry(key).or_default().push(index);
        }
    }
    let mut parent: Vec<usize> = (0..kept.len()).collect();
    fn find(parent: &mut [usize], mut node: usize) -> usize {
        while parent[node] != node {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }
        node
    }
    for incident in edge_faces.values() {
        if incident.len() != 2 {
            continue;
        }
        let root_a = find(&mut parent, incident[0]);
        let root_b = find(&mut parent, incident[1]);
        if root_a != root_b {
            if root_a < root_b {
                parent[root_b] = root_a;
            } else {
                parent[root_a] = root_b;
            }
        }
    }
    let mut component_area: BTreeMap<usize, f32> = BTreeMap::new();
    for (index, face) in kept.iter().enumerate() {
        let root = find(&mut parent, index);
        let area = cpu_triangle_area(
            cpu_vertex(positions, face[0]),
            cpu_vertex(positions, face[1]),
            cpu_vertex(positions, face[2]),
        );
        *component_area.entry(root).or_insert(0.0) += area;
    }
    let surviving: Vec<[u32; 3]> = kept
        .iter()
        .enumerate()
        .filter(|&(index, _)| {
            let root = find(&mut parent, index);
            component_area[&root] >= options.min_area()
        })
        .map(|(_, face)| *face)
        .collect();
    cpu_compact(positions, &surviving)
}

fn assert_matches(
    result: &wgmesh_gpu::mesh::GpuOpResult,
    expected: &MeshData,
    ctx: &wgmesh_gpu::GpuContext,
) {
    let actual = result
        .mesh()
        .to_mesh_data(ctx)
        .expect("result mesh must read back");
    assert_eq!(&actual, expected);
}

fn assert_passes(result: &wgmesh_gpu::mesh::GpuOpResult, nonempty: bool) {
    let passes = result.passes();
    if nonempty {
        assert!(passes.stages() > 0, "expected recorded stages");
        assert!(
            passes.dispatches() >= passes.stages(),
            "each recorded stage issues at least one dispatch: {passes:?}"
        );
    }
}

fn run_remove_faces(data: &MeshData, mask: &[bool]) -> Option<MeshData> {
    let ctx = gpu_context()?;
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(data).expect("upload");
    let result = executor
        .remove_faces(&gpu_mesh, mask)
        .expect("remove_faces");
    assert_passes(&result, !data.is_empty());
    let actual = result.mesh().to_mesh_data(&ctx).expect("readback");
    Some(actual)
}

#[test]
fn remove_faces_matches_cpu_square() {
    let data = square();
    let mask = [true, false];
    let Some(actual) = run_remove_faces(&data, &mask) else {
        return;
    };
    assert_eq!(actual, cpu_remove_faces(&data, &mask));
}

#[test]
fn remove_faces_matches_cpu_cube_and_compacts_vertices() {
    let data = cube();
    let mask = [
        false, false, true, true, false, true, false, false, true, false, true, false,
    ];
    let Some(actual) = run_remove_faces(&data, &mask) else {
        return;
    };
    let expected = cpu_remove_faces(&data, &mask);
    assert_eq!(actual, expected);
    assert!(actual.num_vertices() < data.num_vertices());
}

#[test]
fn remove_faces_handles_empty_single_and_all_removed() {
    let empty = mesh(Vec::new(), Vec::new());
    let Some(result) = run_remove_faces(&empty, &[]) else {
        return;
    };
    assert_eq!(result, cpu_remove_faces(&empty, &[]));

    let single = triangle();
    let Some(kept) = run_remove_faces(&single, &[false]) else {
        return;
    };
    assert_eq!(kept, cpu_remove_faces(&single, &[false]));

    let Some(removed) = run_remove_faces(&single, &[true]) else {
        return;
    };
    assert_eq!(removed, cpu_remove_faces(&single, &[true]));
    assert!(removed.is_empty());
}

#[test]
fn remove_faces_rejects_mismatched_mask_length() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&square()).expect("upload");
    let err = executor
        .remove_faces(&gpu_mesh, &[true])
        .expect_err("length mismatch must fail");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
}

#[test]
fn remove_faces_workgroup_boundary_sizes_match_cpu() {
    for triangles in [63u32, 64, 65] {
        let data = strip(triangles);
        let mask: Vec<bool> = (0..data.num_faces()).map(|i| i % 3 == 1).collect();
        let Some(actual) = run_remove_faces(&data, &mask) else {
            return;
        };
        assert_eq!(
            actual,
            cpu_remove_faces(&data, &mask),
            "triangles={triangles}"
        );
    }
}

#[test]
fn remove_unreferenced_vertices_compacts_ascending_old_id() {
    let data = mesh(
        vec![
            [9.0, 9.0, 9.0],
            [0.0, 0.0, 0.0],
            [8.0, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [7.0, 7.0, 7.0],
        ],
        vec![[1, 3, 4]],
    );
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let result = executor
        .remove_unreferenced_vertices(&gpu_mesh)
        .expect("remove_unreferenced_vertices");
    assert_passes(&result, true);
    assert_matches(&result, &cpu_remove_unreferenced(&data), &ctx);
    assert_eq!(result.mesh().vertex_count(), 3);
}

#[test]
fn remove_unreferenced_vertices_matches_cpu_meshes() {
    for data in [cube(), grid(4, 5), torus(6, 5)] {
        let Some(ctx) = gpu_context() else {
            return;
        };
        let mut executor = GpuExecutor::new(&ctx).expect("executor");
        let gpu_mesh = executor.upload(&data).expect("upload");
        let first = executor
            .remove_unreferenced_vertices(&gpu_mesh)
            .expect("first");
        assert_matches(&first, &cpu_remove_unreferenced(&data), &ctx);
        let second = executor
            .remove_unreferenced_vertices(&gpu_mesh)
            .expect("second");
        assert_eq!(
            first.mesh().to_mesh_data(&ctx).expect("first readback"),
            second.mesh().to_mesh_data(&ctx).expect("second readback")
        );
        assert_eq!(first.passes(), second.passes());
    }
}

#[test]
fn remove_duplicate_faces_keeps_first_occurrence_and_winding() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![
            [0, 1, 2],
            [2, 0, 1],
            [1, 2, 0],
            [0, 1, 3],
            [0, 1, 2],
            [1, 3, 0],
        ],
    );
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let result = executor
        .remove_duplicate_faces(&gpu_mesh)
        .expect("remove_duplicate_faces");
    assert_passes(&result, true);
    assert_matches(&result, &cpu_remove_duplicate_faces(&data), &ctx);
}

#[test]
fn remove_duplicate_faces_preserves_repeated_index_faces() {
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 1], [0, 1, 1], [0, 1, 2], [2, 1, 0], [1, 0, 0]],
    );
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let result = executor
        .remove_duplicate_faces(&gpu_mesh)
        .expect("remove_duplicate_faces");
    assert_matches(&result, &cpu_remove_duplicate_faces(&data), &ctx);
}

#[test]
fn remove_duplicate_faces_matches_cpu_meshes_and_repeats() {
    for data in [square(), cube(), grid(3, 4), torus(5, 4)] {
        let Some(ctx) = gpu_context() else {
            return;
        };
        let mut executor = GpuExecutor::new(&ctx).expect("executor");
        let gpu_mesh = executor.upload(&data).expect("upload");
        let first = executor.remove_duplicate_faces(&gpu_mesh).expect("first");
        assert_passes(&first, !data.is_empty());
        assert_matches(&first, &cpu_remove_duplicate_faces(&data), &ctx);
        let second = executor.remove_duplicate_faces(&gpu_mesh).expect("second");
        assert_eq!(first.passes(), second.passes());
        assert_eq!(
            first.mesh().to_mesh_data(&ctx).expect("first readback"),
            second.mesh().to_mesh_data(&ctx).expect("second readback")
        );
    }
}

#[test]
fn remove_duplicate_faces_handles_empty_and_single() {
    let empty = mesh(Vec::new(), Vec::new());
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_empty = executor.upload(&empty).expect("upload empty");
    let result = executor.remove_duplicate_faces(&gpu_empty).expect("empty");
    assert_eq!(result.passes().stages(), 0);
    assert!(
        result
            .mesh()
            .to_mesh_data(&ctx)
            .expect("readback")
            .is_empty()
    );

    let single = triangle();
    let gpu_single = executor.upload(&single).expect("upload single");
    let result = executor
        .remove_duplicate_faces(&gpu_single)
        .expect("single");
    assert_passes(&result, true);
    assert_matches(&result, &cpu_remove_duplicate_faces(&single), &ctx);
}

#[test]
fn remove_degenerate_faces_threshold_equality_is_kept() {
    let data = triangle();
    let options = RemoveDegenerateOptions::default()
        .with_abs_thresh(0.5)
        .with_rel_thresh(1.0e30);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let kept = executor
        .remove_degenerate_faces(&gpu_mesh, &options)
        .expect("equality kept");
    assert_matches(&kept, &cpu_remove_degenerate_faces(&data, &options), &ctx);
    assert_eq!(kept.mesh().face_count(), 1);

    let strict = options.with_abs_thresh(0.500001);
    let dropped = executor
        .remove_degenerate_faces(&gpu_mesh, &strict)
        .expect("below threshold dropped");
    assert_matches(&dropped, &cpu_remove_degenerate_faces(&data, &strict), &ctx);
    assert_eq!(dropped.mesh().face_count(), 0);
}

#[test]
fn remove_degenerate_faces_matches_cpu_mixed_mesh() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0e-8, 0.0],
            [2.0, 0.0, 0.0],
        ],
        vec![
            [0, 1, 2],
            [0, 1, 1],
            [0, 2, 3],
            [0, 1, 4],
            [1, 5, 0],
            [1, 2, 4],
        ],
    );
    let options = RemoveDegenerateOptions::default()
        .with_abs_thresh(1.0e-12)
        .with_rel_thresh(1.0e-12);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let result = executor
        .remove_degenerate_faces(&gpu_mesh, &options)
        .expect("remove_degenerate_faces");
    assert_passes(&result, true);
    assert_matches(&result, &cpu_remove_degenerate_faces(&data, &options), &ctx);
}

#[test]
fn remove_degenerate_faces_matches_cpu_cube_torus_and_repeats() {
    for data in [cube(), grid(3, 3), torus(5, 4)] {
        let options = RemoveDegenerateOptions::default();
        let Some(ctx) = gpu_context() else {
            return;
        };
        let mut executor = GpuExecutor::new(&ctx).expect("executor");
        let gpu_mesh = executor.upload(&data).expect("upload");
        let first = executor
            .remove_degenerate_faces(&gpu_mesh, &options)
            .expect("first");
        assert_matches(&first, &cpu_remove_degenerate_faces(&data, &options), &ctx);
        let second = executor
            .remove_degenerate_faces(&gpu_mesh, &options)
            .expect("second");
        assert_eq!(
            first.mesh().to_mesh_data(&ctx).expect("first readback"),
            second.mesh().to_mesh_data(&ctx).expect("second readback")
        );
        assert_eq!(first.passes(), second.passes());
    }
}

#[test]
fn remove_degenerate_faces_rejects_invalid_options() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&triangle()).expect("upload");
    for options in [
        RemoveDegenerateOptions::default().with_abs_thresh(-1.0),
        RemoveDegenerateOptions::default().with_rel_thresh(f32::NAN),
        RemoveDegenerateOptions::default().with_abs_thresh(f32::INFINITY),
    ] {
        let err = executor
            .remove_degenerate_faces(&gpu_mesh, &options)
            .expect_err("invalid options must fail");
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    }
}

#[test]
fn remove_non_manifold_faces_keeps_first_two_per_edge() {
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [0, 1, 4], [0, 1, 5], [0, 4, 2]],
    );
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let result = executor
        .remove_non_manifold_faces(&gpu_mesh)
        .expect("remove_non_manifold_faces");
    assert_passes(&result, true);
    assert_matches(&result, &cpu_remove_non_manifold_faces(&data), &ctx);
}

#[test]
fn remove_non_manifold_faces_drops_repeated_and_matches_cube_torus() {
    let mixed = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 1], [0, 1, 3], [1, 2, 3], [0, 2, 3]],
    );
    for data in [mixed, cube(), grid(3, 3), torus(6, 5)] {
        let Some(ctx) = gpu_context() else {
            return;
        };
        let mut executor = GpuExecutor::new(&ctx).expect("executor");
        let gpu_mesh = executor.upload(&data).expect("upload");
        let first = executor
            .remove_non_manifold_faces(&gpu_mesh)
            .expect("first");
        assert_matches(&first, &cpu_remove_non_manifold_faces(&data), &ctx);
        let second = executor
            .remove_non_manifold_faces(&gpu_mesh)
            .expect("second");
        assert_eq!(
            first.mesh().to_mesh_data(&ctx).expect("first readback"),
            second.mesh().to_mesh_data(&ctx).expect("second readback")
        );
        assert_eq!(first.passes(), second.passes());
    }
}

#[test]
fn remove_non_manifold_faces_handles_empty_and_single() {
    let empty = mesh(Vec::new(), Vec::new());
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_empty = executor.upload(&empty).expect("upload empty");
    let result = executor
        .remove_non_manifold_faces(&gpu_empty)
        .expect("empty");
    assert!(
        result
            .mesh()
            .to_mesh_data(&ctx)
            .expect("readback")
            .is_empty()
    );

    let single = triangle();
    let gpu_single = executor.upload(&single).expect("upload single");
    let result = executor
        .remove_non_manifold_faces(&gpu_single)
        .expect("single");
    assert_matches(&result, &cpu_remove_non_manifold_faces(&single), &ctx);
}

#[test]
fn remove_small_components_threshold_and_manifold_connectivity() {
    // Two disjoint triangles: area 0.5 and area 2.0, plus a repeated-index face.
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [12.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5], [0, 1, 1]],
    );
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");

    let keep_large = RemoveSmallComponentsOptions::default().with_min_area(0.75);
    let result = executor
        .remove_small_connected_components(&gpu_mesh, &keep_large)
        .expect("small components");
    assert_passes(&result, true);
    assert_matches(
        &result,
        &cpu_remove_small_components(&data, &keep_large),
        &ctx,
    );
    assert_eq!(result.mesh().face_count(), 1);

    let keep_equal = RemoveSmallComponentsOptions::default().with_min_area(0.5);
    let result = executor
        .remove_small_connected_components(&gpu_mesh, &keep_equal)
        .expect("equality kept");
    assert_matches(
        &result,
        &cpu_remove_small_components(&data, &keep_equal),
        &ctx,
    );
    assert_eq!(result.mesh().face_count(), 2);

    let drop_all = RemoveSmallComponentsOptions::default().with_min_area(2.01);
    let result = executor
        .remove_small_connected_components(&gpu_mesh, &drop_all)
        .expect("all dropped");
    assert_matches(
        &result,
        &cpu_remove_small_components(&data, &drop_all),
        &ctx,
    );
    assert!(
        result
            .mesh()
            .to_mesh_data(&ctx)
            .expect("readback")
            .is_empty()
    );
}

#[test]
fn remove_small_components_matches_cpu_meshes_and_repeats() {
    for data in [square(), cube(), grid(3, 3), torus(6, 5)] {
        let options = RemoveSmallComponentsOptions::default().with_min_area(0.01);
        let Some(ctx) = gpu_context() else {
            return;
        };
        let mut executor = GpuExecutor::new(&ctx).expect("executor");
        let gpu_mesh = executor.upload(&data).expect("upload");
        let first = executor
            .remove_small_connected_components(&gpu_mesh, &options)
            .expect("first");
        assert_matches(&first, &cpu_remove_small_components(&data, &options), &ctx);
        let second = executor
            .remove_small_connected_components(&gpu_mesh, &options)
            .expect("second");
        assert_eq!(
            first.mesh().to_mesh_data(&ctx).expect("first readback"),
            second.mesh().to_mesh_data(&ctx).expect("second readback")
        );
        assert_eq!(first.passes(), second.passes());
    }
}

#[test]
fn remove_small_components_bowtie_edge_is_not_manifold_bridge() {
    // Two triangles touching only at a non-manifold region through a shared
    // edge with a third triangle: non-manifold edges do not merge components.
    let data = mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
    );
    let options = RemoveSmallComponentsOptions::default().with_min_area(0.75);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let result = executor
        .remove_small_connected_components(&gpu_mesh, &options)
        .expect("small components");
    assert_matches(&result, &cpu_remove_small_components(&data, &options), &ctx);
}

#[test]
fn remove_small_components_rejects_invalid_options() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&triangle()).expect("upload");
    for options in [
        RemoveSmallComponentsOptions::default().with_min_area(-0.1),
        RemoveSmallComponentsOptions::default().with_min_area(f32::NAN),
        RemoveSmallComponentsOptions::default().with_min_area(f32::INFINITY),
    ] {
        let err = executor
            .remove_small_connected_components(&gpu_mesh, &options)
            .expect_err("invalid options must fail");
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    }
}

#[test]
fn all_ops_handle_empty_and_single_triangle_boundaries() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let empty = mesh(Vec::new(), Vec::new());
    let single = triangle();
    for data in [&empty, &single] {
        let gpu_mesh = executor.upload(data).expect("upload");
        let mask = vec![false; data.num_faces()];

        let faces = executor
            .remove_faces(&gpu_mesh, &mask)
            .expect("remove_faces");
        assert_matches(&faces, &cpu_remove_faces(data, &mask), &ctx);

        let unreferenced = executor
            .remove_unreferenced_vertices(&gpu_mesh)
            .expect("remove_unreferenced_vertices");
        assert_matches(&unreferenced, &cpu_remove_unreferenced(data), &ctx);

        let duplicates = executor
            .remove_duplicate_faces(&gpu_mesh)
            .expect("remove_duplicate_faces");
        assert_matches(&duplicates, &cpu_remove_duplicate_faces(data), &ctx);

        let degenerate_options = RemoveDegenerateOptions::default();
        let degenerate = executor
            .remove_degenerate_faces(&gpu_mesh, &degenerate_options)
            .expect("remove_degenerate_faces");
        assert_matches(
            &degenerate,
            &cpu_remove_degenerate_faces(data, &degenerate_options),
            &ctx,
        );

        let non_manifold = executor
            .remove_non_manifold_faces(&gpu_mesh)
            .expect("remove_non_manifold_faces");
        assert_matches(&non_manifold, &cpu_remove_non_manifold_faces(data), &ctx);

        let small_options = RemoveSmallComponentsOptions::default();
        let small = executor
            .remove_small_connected_components(&gpu_mesh, &small_options)
            .expect("remove_small_connected_components");
        assert_matches(
            &small,
            &cpu_remove_small_components(data, &small_options),
            &ctx,
        );
    }
}

#[test]
fn oversized_non_manifold_dispatch_returns_limit_exceeded() {
    let Some(ctx) = gpu_context_with_max_workgroups(1) else {
        return;
    };
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]; 65],
    );
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let err = executor
        .remove_non_manifold_faces(&gpu_mesh)
        .expect_err("oversized dispatch must fail");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)), "{err}");
    assert!(
        err.to_string().contains("grid capacity"),
        "error must mention the grid capacity: {err}"
    );

    // Positive twin: a dispatch exceeding one dimension fits the 2D grid and
    // matches the CPU reference.
    let Some(ctx) = gpu_context_with_max_workgroups(256) else {
        return;
    };
    let data = grid(50, 55);
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let result = executor
        .remove_non_manifold_faces(&gpu_mesh)
        .expect("dispatch exceeding one dimension must fit the 2D grid");
    let expected = cpu_remove_non_manifold_faces(&data);
    assert_matches(&result, &expected, &ctx);
}

fn repeated_index_only() -> MeshData {
    mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 1]],
    )
}

fn assert_exact_passes(result: &wgmesh_gpu::mesh::GpuOpResult, stages: u32, dispatches: u32) {
    let passes = result.passes();
    assert_eq!(
        passes.stages(),
        stages,
        "unexpected stage count: {passes:?}"
    );
    assert_eq!(
        passes.dispatches(),
        dispatches,
        "unexpected dispatch count: {passes:?}"
    );
}

#[test]
fn cleanup_ops_record_exact_pass_stats_on_empty_and_shortcuts() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let degenerate_options = RemoveDegenerateOptions::default();
    let small_options = RemoveSmallComponentsOptions::default();

    let empty = mesh(Vec::new(), Vec::new());
    let gpu_empty = executor.upload(&empty).expect("upload empty");
    let result = executor
        .remove_faces(&gpu_empty, &[])
        .expect("empty remove_faces");
    assert_exact_passes(&result, 0, 0);
    assert!(
        result
            .mesh()
            .to_mesh_data(&ctx)
            .expect("readback")
            .is_empty()
    );
    let result = executor
        .remove_unreferenced_vertices(&gpu_empty)
        .expect("empty remove_unreferenced_vertices");
    assert_exact_passes(&result, 0, 0);
    let result = executor
        .remove_duplicate_faces(&gpu_empty)
        .expect("empty remove_duplicate_faces");
    assert_exact_passes(&result, 0, 0);
    let result = executor
        .remove_degenerate_faces(&gpu_empty, &degenerate_options)
        .expect("empty remove_degenerate_faces");
    assert_exact_passes(&result, 0, 0);
    let result = executor
        .remove_non_manifold_faces(&gpu_empty)
        .expect("empty remove_non_manifold_faces");
    assert_exact_passes(&result, 0, 0);
    let result = executor
        .remove_small_connected_components(&gpu_empty, &small_options)
        .expect("empty remove_small_connected_components");
    assert_exact_passes(&result, 0, 0);

    // Vertex compaction with zero faces: clear, vertex scan, position scatter.
    let vertices_only = mesh(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], Vec::new());
    let gpu_vertices = executor.upload(&vertices_only).expect("upload vertices");
    let result = executor
        .remove_faces(&gpu_vertices, &[])
        .expect("vertices-only remove_faces");
    assert_exact_passes(&result, 3, 5);
    let result = executor
        .remove_unreferenced_vertices(&gpu_vertices)
        .expect("vertices-only remove_unreferenced_vertices");
    assert_exact_passes(&result, 3, 5);
    let result = executor
        .remove_duplicate_faces(&gpu_vertices)
        .expect("vertices-only remove_duplicate_faces");
    assert_exact_passes(&result, 3, 5);
    let result = executor
        .remove_degenerate_faces(&gpu_vertices, &degenerate_options)
        .expect("vertices-only remove_degenerate_faces");
    assert_exact_passes(&result, 3, 5);
    let result = executor
        .remove_non_manifold_faces(&gpu_vertices)
        .expect("vertices-only remove_non_manifold_faces");
    assert_exact_passes(&result, 3, 5);
    let result = executor
        .remove_small_connected_components(&gpu_vertices, &small_options)
        .expect("vertices-only remove_small_connected_components");
    assert_exact_passes(&result, 3, 5);

    // All-invalid face paths stop after valid-face filtering and compaction.
    let repeated = repeated_index_only();
    let gpu_repeated = executor.upload(&repeated).expect("upload repeated");
    let result = executor
        .remove_degenerate_faces(&gpu_repeated, &degenerate_options)
        .expect("repeated-only remove_degenerate_faces");
    assert_exact_passes(&result, 7, 11);
    let result = executor
        .remove_non_manifold_faces(&gpu_repeated)
        .expect("repeated-only remove_non_manifold_faces");
    assert_exact_passes(&result, 7, 11);
    let result = executor
        .remove_small_connected_components(&gpu_repeated, &small_options)
        .expect("repeated-only remove_small_connected_components");
    assert_exact_passes(&result, 7, 11);

    // Square: one compaction (6 stages/10 dispatches), duplicate scan
    // (9 stages/66 dispatches), and the connectivity-based pipelines.
    let data = square();
    let gpu_square = executor.upload(&data).expect("upload square");
    let result = executor
        .remove_faces(&gpu_square, &[true, false])
        .expect("square remove_faces");
    assert_exact_passes(&result, 6, 10);
    let result = executor
        .remove_unreferenced_vertices(&gpu_square)
        .expect("square remove_unreferenced_vertices");
    assert_exact_passes(&result, 6, 10);
    let result = executor
        .remove_duplicate_faces(&gpu_square)
        .expect("square remove_duplicate_faces");
    assert_exact_passes(&result, 15, 64);
    let result = executor
        .remove_non_manifold_faces(&gpu_square)
        .expect("square remove_non_manifold_faces");
    assert_exact_passes(&result, 33, 94);
    let result = executor
        .remove_small_connected_components(
            &gpu_square,
            &RemoveSmallComponentsOptions::default().with_min_area(0.01),
        )
        .expect("square remove_small_connected_components");
    assert_exact_passes(&result, 95, 249);

    let tri = triangle();
    let gpu_tri = executor.upload(&tri).expect("upload triangle");
    let result = executor
        .remove_degenerate_faces(&gpu_tri, &degenerate_options)
        .expect("triangle remove_degenerate_faces");
    assert_exact_passes(&result, 7, 11);
    let result = executor
        .remove_duplicate_faces(&gpu_tri)
        .expect("triangle remove_duplicate_faces");
    assert_exact_passes(&result, 15, 64);
}

fn large_grid_with_components() -> MeshData {
    let base = grid(100, 250);
    let mut positions = base.positions().to_vec();
    let mut faces = base.faces().to_vec();
    assert_eq!(faces.len(), 50_000);
    for i in 0..60u32 {
        let x0 = 100.0 + f32::from(u16::try_from(i).expect("index fits")) * 10.0;
        let index = u32::try_from(positions.len()).expect("index fits");
        if i < 30 {
            // Area 0.05: below the 0.5 threshold, dropped.
            positions.push([x0, 0.0, 0.0]);
            positions.push([x0 + 0.1, 0.0, 0.0]);
            positions.push([x0, 1.0, 0.0]);
        } else {
            // Area 2.0: above the 0.5 threshold, kept.
            positions.push([x0, 0.0, 0.0]);
            positions.push([x0 + 2.0, 0.0, 0.0]);
            positions.push([x0, 2.0, 0.0]);
        }
        faces.push([index, index + 1, index + 2]);
    }
    mesh(positions, faces)
}

#[test]
fn remove_small_components_interleaved_components_match_cpu() {
    // Two manifold strips with interleaved face ids: one unit strip and one
    // scaled-down strip alternates in the face list. Components must still be
    // separated by compressed id and summed in ascending face-id order.
    let large = strip(40);
    let small = strip(40);
    let mut positions = large.positions().to_vec();
    let base = u32::try_from(positions.len()).expect("vertex count fits");
    for &[x, y, z] in small.positions() {
        positions.push([x * 0.1, y * 0.1 + 10.0, z]);
    }
    let mut faces = Vec::with_capacity(large.faces().len() * 2);
    for (index, &face) in large.faces().iter().enumerate() {
        faces.push(face);
        let other = small.faces()[index];
        faces.push([other[0] + base, other[1] + base, other[2] + base]);
    }
    let data = mesh(positions, faces);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload interleaved");

    let keep_large = RemoveSmallComponentsOptions::default().with_min_area(5.0);
    let result = executor
        .remove_small_connected_components(&gpu_mesh, &keep_large)
        .expect("drop small interleaved component");
    assert_matches(
        &result,
        &cpu_remove_small_components(&data, &keep_large),
        &ctx,
    );
    assert_eq!(result.mesh().face_count(), 40);

    let keep_all = RemoveSmallComponentsOptions::default().with_min_area(0.0);
    let result = executor
        .remove_small_connected_components(&gpu_mesh, &keep_all)
        .expect("keep all interleaved components");
    assert_matches(
        &result,
        &cpu_remove_small_components(&data, &keep_all),
        &ctx,
    );
    assert_eq!(result.mesh().face_count(), 80);
}

#[test]
fn remove_small_components_large_grid_matches_cpu_and_is_fast() {
    let data = large_grid_with_components();
    assert_eq!(data.num_faces(), 50_060);
    let options = RemoveSmallComponentsOptions::default().with_min_area(0.5);
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload large grid");
    let start = std::time::Instant::now();
    let result = executor
        .remove_small_connected_components(&gpu_mesh, &options)
        .expect("large remove_small_connected_components");
    let elapsed = start.elapsed();
    assert_passes(&result, true);
    let adapter = ctx.adapter_info().expect("adapter info").name.clone();
    assert!(
        elapsed < gpu_elapsed_limit(&adapter),
        "large small-component cleanup took {elapsed:?} on {adapter}"
    );
    let expected = cpu_remove_small_components(&data, &options);
    assert_eq!(expected.num_faces(), 50_030);
    assert_eq!(
        result.mesh().face_count(),
        u32::try_from(expected.num_faces()).expect("face count fits")
    );
    assert_matches(&result, &expected, &ctx);
}

#[test]
fn oversized_degenerate_and_small_component_dispatch_fail_before_allocating() {
    let Some(ctx) = gpu_context_with_max_workgroups(1) else {
        return;
    };
    let data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]; 65],
    );
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    let gpu_mesh = executor.upload(&data).expect("upload");
    let options = RemoveDegenerateOptions::default();
    for _ in 0..2 {
        let err = executor
            .remove_degenerate_faces(&gpu_mesh, &options)
            .expect_err("oversized degenerate dispatch must fail");
        assert!(matches!(err, WgMeshError::LimitExceeded(_)), "{err}");
        assert!(
            err.to_string().contains("grid capacity"),
            "error must mention the grid capacity: {err}"
        );
        let err = executor
            .remove_small_connected_components(&gpu_mesh, &RemoveSmallComponentsOptions::default())
            .expect_err("oversized small-component dispatch must fail");
        assert!(matches!(err, WgMeshError::LimitExceeded(_)), "{err}");
        assert!(
            err.to_string().contains("grid capacity"),
            "error must mention the grid capacity: {err}"
        );
    }

    // Positive twin for degenerate removal: 130 faces fit a 2 x 2 grid.
    let Some(ctx2) = gpu_context_with_max_workgroups(2) else {
        return;
    };
    let degenerate_data = mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]; 130],
    );
    let mut executor2 = GpuExecutor::new(&ctx2).expect("executor");
    let gpu_mesh2 = executor2.upload(&degenerate_data).expect("upload");
    let result = executor2
        .remove_degenerate_faces(&gpu_mesh2, &options)
        .expect("degenerate dispatch exceeding one dimension must fit the 2D grid");
    let expected = cpu_remove_degenerate_faces(&degenerate_data, &options);
    assert_matches(&result, &expected, &ctx2);

    // Positive twin for small components: 2,800 faces need 6 * 2,800 entries,
    // which exceeds 256 blocks but fits the 256 x 256 grid.
    let Some(ctx3) = gpu_context_with_max_workgroups(256) else {
        return;
    };
    let small_data = grid(40, 35);
    let mut executor3 = GpuExecutor::new(&ctx3).expect("executor");
    let gpu_mesh3 = executor3.upload(&small_data).expect("upload");
    let small_options = RemoveSmallComponentsOptions::default();
    let result = executor3
        .remove_small_connected_components(&gpu_mesh3, &small_options)
        .expect("small-component dispatch exceeding one dimension must fit the 2D grid");
    let expected = cpu_remove_small_components(&small_data, &small_options);
    assert_matches(&result, &expected, &ctx3);
}
