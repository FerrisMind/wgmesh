//! Reusable CPU mesh post-processing ops (hole filling, decimation, cleanup).
//!
//! Pure-`std` triangle-mesh utilities shared by every model family's export
//! path. They follow the reference post-processing semantics without pulling in
//! any framework-specific types:
//!
//! - The reference pipeline runs `fill_holes` / `simplify` /
//!   `remove_duplicate_faces` / `repair_non_manifold_edges` /
//!   `remove_small_connected_components` / `unify_face_orientations` on the
//!   decoded dual-grid mesh before export.
//! - An alternative pipeline uses merge-close-vertices and quadric
//!   decimation for `--faces`.
//!
//! Conventions:
//! - Vertices are a flat `[x0, y0, z0, x1, ...]` `f32` buffer; a "vertex
//!   count" is always `vertices.len() / 3` (a trailing partial vertex is
//!   ignored).
//! - Faces are triangles of zero-based `u32` vertex indices, 3 per face.
//! - Every function validates index bounds and never panics on malformed
//!   input: out-of-range faces are skipped (or yield an empty result).
//!   Repeated-index faces are preserved by [`remove_duplicate_faces`] (which
//!   only drops duplicate canonical unordered triples); operations that need
//!   real triangles skip them explicitly.
//! - All operations are deterministic: results depend only on the input
//!   buffers (no FxHashMap iteration order leaks into any output, and the
//!   simplifier is the deterministic port of the reference QEM algorithm in `qem`).

use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use wgmesh_core::ErrorDetail;
use wgmesh_core::{Result, SimplifyOptions, WgMeshError};

/// Result of an edit that may add, drop, or reorder vertices.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MeshEditResult {
    /// Vertex positions of the edited mesh, flat `[x, y, z, ...]`.
    pub vertices: Vec<f32>,
    /// Triangle indices into `vertices` (3 per face).
    pub faces: Vec<u32>,
    /// Maps *new* vertex index -> *old* (input) vertex index, so callers can
    /// transfer per-vertex attributes (e.g. colors) with
    /// `new_color[i] = old_color[vertex_remap[i]]`. `vertex_remap.len() ==
    /// vertices.len() / 3` always holds.
    pub vertex_remap: Vec<u32>,
}

/// Drop unreferenced vertices, keeping the surviving vertices in ascending
/// original-index order (matching the reference `remove_unreferenced_vertices`).
///
/// Faces with any out-of-range index are dropped as invalid input; all other
/// faces are kept in input order (deduplication and degeneracy removal are
/// [`remove_duplicate_faces`] / [`remove_degenerate_faces`]'s job).
/// `vertex_remap[new] == old`.
pub fn compact_mesh(vertices: &[f32], faces: &[u32]) -> MeshEditResult {
    let vertex_count = vertices.len() / 3;
    let mut referenced = vec![false; vertex_count];
    let mut new_faces = Vec::with_capacity(faces.len());
    // Mark referenced vertices and drop out-of-range faces.
    for face in faces.as_chunks::<3>().0 {
        let (a, b, c) = (face[0] as usize, face[1] as usize, face[2] as usize);
        if a >= vertex_count || b >= vertex_count || c >= vertex_count {
            continue;
        }
        referenced[a] = true;
        referenced[b] = true;
        referenced[c] = true;
        new_faces.extend_from_slice(face);
    }

    let mut old_to_new = vec![u32::MAX; vertex_count];
    let mut vertex_remap = Vec::new();
    let mut new_vertices = Vec::new();
    for (old, &keep) in referenced.iter().enumerate() {
        if !keep {
            continue;
        }
        old_to_new[old] = vertex_remap.len() as u32;
        vertex_remap.push(old as u32);
        new_vertices.extend_from_slice(&vertices[old * 3..old * 3 + 3]);
    }
    for face in new_faces.as_chunks_mut::<3>().0 {
        for index in face {
            *index = old_to_new[*index as usize];
        }
    }

    MeshEditResult {
        vertices: new_vertices,
        faces: new_faces,
        vertex_remap,
    }
}

/// Drop faces selected by `face_mask` and compact the surviving vertices.
///
/// `face_mask` has one entry per face; `face_mask[i] == true` removes face `i`
/// and faces with `face_mask[i] == false` are kept in input order, then
/// [`compact_mesh`] renumbers the surviving vertices in ascending old-index
/// order (matching the reference `_remove_faces`). Vertices are never removed
/// manually: compaction handles unreferenced vertices.
///
/// The `true = remove` polarity matches the reference documented contract.
/// The reference runtime keeps `true` entries internally (its internal masks
/// use `true = keep`); this helper intentionally follows the documented
/// contract instead.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] when `faces.len()` is not a multiple
/// of three or when `face_mask.len()` does not equal the face count.
pub fn remove_faces(vertices: &[f32], faces: &[u32], face_mask: &[bool]) -> Result<MeshEditResult> {
    if !faces.len().is_multiple_of(3) {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "face slice length {} is not a multiple of 3",
            faces.len()
        ))));
    }
    let face_count = faces.len() / 3;
    if face_mask.len() != face_count {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "face mask length {} does not match face count {face_count}",
            face_mask.len()
        ))));
    }
    let mut kept = Vec::with_capacity(faces.len());
    for (face, &removed) in faces.as_chunks::<3>().0.iter().zip(face_mask) {
        if !removed {
            kept.extend_from_slice(face);
        }
    }
    Ok(compact_mesh(vertices, &kept))
}

/// Drop only duplicate faces by unordered index triple; repeated-index faces
/// are preserved, matching the reference `remove_duplicate_faces`; out-of-range faces
/// are skipped as invalid input.
///
/// First occurrence wins and winding is ignored. `vertices_len` is the vertex
/// count of the mesh the faces refer to.
pub fn remove_duplicate_faces(vertices_len: usize, faces: &[u32]) -> Vec<u32> {
    let vertices_len = vertices_len as u32;
    let mut seen = FxHashSet::default();
    let mut out = Vec::with_capacity(faces.len());
    for face in faces.as_chunks::<3>().0 {
        let (a, b, c) = (face[0], face[1], face[2]);
        if a >= vertices_len || b >= vertices_len || c >= vertices_len {
            continue;
        }
        let mut key = [a, b, c];
        key.sort_unstable();
        if seen.insert(key) {
            out.extend_from_slice(face);
        }
    }
    out
}

/// Fill boundary loops whose perimeter is `< max_hole_perimeter` (the reference
/// masks loops with `LessThanOp`).
///
/// A boundary edge is an undirected vertex pair used by exactly one face;
/// boundary edges are joined into components through manifold boundary
/// vertices, matching the reference `get_boundary_loops`. Each component whose edges
/// all have a same-component peer at both endpoints and whose total edge
/// length fits the threshold `< max_hole_perimeter` is closed with a centroid
/// vertex (mean of boundary-edge midpoints) and a centroid fan: one triangle
/// per loop edge, emitted in sorted packed-edge order `(min << 32) | max` as
/// `{max, min, centroid}`, matching the reference `fill_holes` exactly. Every
/// selected loop is covered, including 3-edge loops (which become three
/// triangles, not one) and non-directed loops; winding direction does not
/// suppress a fill. Only the reference default pass runs here — no
/// position-welded closure (that extension is in [`fill_holes_robust`]).
///
/// **Virtual vertices:** this function's return type carries faces only. Any
/// newly added centroid vertex is referred to by an index `>=` the input
/// vertex count: centroid `k` (loops are filled in boundary-discovery order)
/// sits at index `vertex_count + k`, and its position is the mean of that
/// loop's boundary vertices. Use [`fill_holes_with_centroids`] (or
/// [`postprocess_mesh`]) when you need the extended vertex buffer;
/// [`compact_mesh`] only sees the buffer it is given, so passing it the
/// original vertices drops faces that reference out-of-range centroid
/// indices.
pub fn fill_holes(vertices: &[f32], faces: &[u32], max_hole_perimeter: f32) -> Vec<u32> {
    fill_holes_with_centroids(vertices, faces, max_hole_perimeter).1
}

/// Extension: reference default plus an additional welded-geometric pass.
pub fn fill_holes_robust(vertices: &[f32], faces: &[u32], max_hole_perimeter: f32) -> Vec<u32> {
    fill_holes_with_centroids_robust(vertices, faces, max_hole_perimeter).1
}

/// reference-compatible hole filling: closes boundary loops with perimeter
/// strictly below `max_hole_perimeter`.
///
/// Returns `(vertices, faces)` where `vertices` is the input vertex buffer
/// with one centroid appended per filled loop (in fill order) and `faces`
/// indexes into that extended buffer.
///
/// Boundary-loop selection follows the reference `fill_holes` /
/// `get_boundary_loops` semantics: boundary edges are the undirected vertex
/// pairs used by exactly one face; boundary edges are joined into components
/// through manifold boundary vertices (a vertex with at most two boundary
/// edges and no incident edge shared by more than two faces). A component is
/// a loop when every one of its boundary edges has another boundary edge of
/// the same component at each endpoint. Loops with perimeter (strictly) below
/// `max_hole_perimeter` are closed with one centroid vertex (the mean of the
/// boundary edge midpoints) and a `{max, min, centroid}` fan emitted in sorted
/// packed boundary-edge order `(min << 32) | max`, matching the reference `fill_holes`
/// exactly (including 3-edge loops and non-directed loops). No position-welded
/// pass runs here; welded pinhole closure is the separate extension in
/// [`fill_holes_with_centroids_robust`].
pub fn fill_holes_with_centroids(
    vertices: &[f32],
    faces: &[u32],
    max_hole_perimeter: f32,
) -> (Vec<f32>, Vec<u32>) {
    fill_holes_with_centroids_impl(vertices, faces, max_hole_perimeter, false, None)
}

/// Extension: the reference hole filling plus welded-geometric pinhole closure.
///
/// The first pass is identical to [`fill_holes_with_centroids`]. The second
/// (welded) pass has its own extension semantics: it walks cycles in
/// position-welded topology and emits fills oriented against the owning face
/// direction (a single triangle for a 3-cycle, otherwise `{next, cur,
/// centroid}` in walk order), rather than the reference sorted `{max, min,
/// centroid}` fan.
pub fn fill_holes_with_centroids_robust(
    vertices: &[f32],
    faces: &[u32],
    max_hole_perimeter: f32,
) -> (Vec<f32>, Vec<u32>) {
    fill_holes_with_centroids_impl(vertices, faces, max_hole_perimeter, true, None)
}

/// Internal entry point: when `origins` is `Some`, it is extended with one
/// provenance entry per appended centroid vertex (the origin of a boundary
/// vertex belonging to the filled loop). Callers pass an `origins` slice whose
/// length equals `vertices.len() / 3`; entries for pre-existing vertices are
/// left untouched.
fn fill_holes_with_centroids_tracked(
    vertices: &[f32],
    faces: &[u32],
    max_hole_perimeter: f32,
    origins: &mut Vec<u32>,
) -> (Vec<f32>, Vec<u32>) {
    fill_holes_with_centroids_impl(vertices, faces, max_hole_perimeter, false, Some(origins))
}

fn fill_holes_with_centroids_impl(
    vertices: &[f32],
    faces: &[u32],
    max_hole_perimeter: f32,
    close_welded: bool,
    mut origins: Option<&mut Vec<u32>>,
) -> (Vec<f32>, Vec<u32>) {
    let vertex_count = vertices.len() / 3;
    let vertex_count_u32 = vertex_count as u32;
    let mut valid_faces: Vec<[u32; 3]> = Vec::with_capacity(faces.len() / 3);
    let mut edge_count: FxHashMap<[u32; 2], u32> = FxHashMap::default();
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

    // ---- reference boundary components -------------------------------------
    // Boundary edges are undirected pairs `[min, max]`, processed in sorted
    // packed-edge order (`(min << 32) | max`) like the reference `get_edges`.
    let mut boundary_edges: Vec<[u32; 2]> = Vec::new();
    let mut non_manifold_vertex = vec![false; vertex_count];
    for face in &valid_faces {
        for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
            let key = if a <= b { [a, b] } else { [b, a] };
            let count = edge_count[&key];
            if count > 2 {
                non_manifold_vertex[a as usize] = true;
                non_manifold_vertex[b as usize] = true;
            }
        }
    }
    for (&key, &count) in edge_count.iter() {
        if count == 1 {
            boundary_edges.push(key);
        }
    }
    boundary_edges.sort_unstable();

    let boundary_count = boundary_edges.len();
    if boundary_count > 0 {
        let mut boundary_adj: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut boundary_vertices: Vec<u32> = Vec::new();
        for (index, edge) in boundary_edges.iter().enumerate() {
            for &v in edge {
                let entry = boundary_adj.entry(v).or_insert_with(|| {
                    boundary_vertices.push(v);
                    Vec::new()
                });
                entry.push(index as u32);
            }
        }
        // Union boundary edges through manifold boundary vertices.
        let mut parent: Vec<u32> = (0..boundary_count as u32).collect();
        fn find(parent: &mut [u32], mut node: u32) -> u32 {
            while parent[node as usize] != node {
                parent[node as usize] = parent[parent[node as usize] as usize];
                node = parent[node as usize];
            }
            node
        }
        fn union(parent: &mut [u32], a: u32, b: u32) {
            let root_a = find(parent, a);
            let root_b = find(parent, b);
            if root_a == root_b {
                return;
            }
            if root_a < root_b {
                parent[root_b as usize] = root_a;
            } else {
                parent[root_a as usize] = root_b;
            }
        }
        for &v in &boundary_vertices {
            if non_manifold_vertex[v as usize] {
                continue;
            }
            let incident = &boundary_adj[&v];
            // More than two boundary edges makes the vertex non-manifold
            // (`vert_is_manifold` requires num_boundaries <= 2).
            if incident.len() == 2 {
                union(&mut parent, incident[0], incident[1]);
            }
        }
        let mut root_comp: FxHashMap<u32, u32> = FxHashMap::default();
        let mut edge_comp: Vec<u32> = vec![0; boundary_count];
        let mut comp_count = 0u32;
        for i in 0..boundary_count as u32 {
            let root = find(&mut parent, i);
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
            let edge = &boundary_edges[i];
            for &v in edge {
                let has_peer = boundary_adj[&v]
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
            let mut perimeter = 0.0f32;
            let mut midpoint_sum = [0.0f32; 3];
            for &ei in edges_idx {
                let edge = &boundary_edges[ei as usize];
                let a = vertex(vertices, edge[0]);
                let b = vertex(vertices, edge[1]);
                perimeter += dist(a, b);
                midpoint_sum[0] += (a[0] + b[0]) * 0.5;
                midpoint_sum[1] += (a[1] + b[1]) * 0.5;
                midpoint_sum[2] += (a[2] + b[2]) * 0.5;
            }
            // the reference masks loops with `LessThanOp`: a NaN threshold or
            // perimeter fails the strict comparison and rejects the loop.
            let within_limit = perimeter < max_hole_perimeter;
            if !within_limit {
                continue;
            }

            let count_f = n as f32;
            let centroid = [
                midpoint_sum[0] / count_f,
                midpoint_sum[1] / count_f,
                midpoint_sum[2] / count_f,
            ];
            let centroid_index = (new_vertices.len() / 3) as u32;
            if let Some(origins) = origins.as_deref_mut() {
                debug_assert_eq!(origins.len(), centroid_index as usize);
                // Inherit the origin of the loop's first sorted boundary
                // edge endpoint so attribute transfer has an in-range input
                // index even for added centroid vertices.
                let inherited = origins[boundary_edges[edges_idx[0] as usize][0] as usize];
                origins.push(inherited);
            }
            new_vertices.extend_from_slice(&centroid);
            for &ei in edges_idx {
                // the reference packs `(min << 32) | max`, then decodes
                // `e0 = e & 0xFFFFFFFF` (max) and `e1 = e >> 32` (min),
                // emitting `{max, min, centroid}`.
                let edge = &boundary_edges[ei as usize];
                new_faces.extend_from_slice(&[edge[1], edge[0], centroid_index]);
            }
        }
    }

    // Second pass: geometric (position-welded) pinholes. The component pass
    // above only closes loops in index-space manifold topology; decoded
    // dual-grid meshes are non-manifold and split sheets can leave geometric
    // pinholes whose boundary does not form an index-space loop. Fill those
    // by welding positions for the cycle search; the emitted triangles
    // reference one representative index per welded position.
    if close_welded {
        fill_welded_boundary_cycles(
            &mut new_vertices,
            &mut new_faces,
            max_hole_perimeter,
            origins,
        );
    }

    (new_vertices, new_faces)
}

/// Fill closed boundary cycles in POSITION-WELDED topology (the geometric
/// pinholes the directed walk misses on non-manifold / split-sheet meshes).
///
/// Boundary edges are the undirected vertex pairs used by exactly one face of
/// `faces`; vertices at identical `f32` positions are welded for the graph.
/// Every connected component whose nodes all have degree 2 is a simple cycle;
/// cycles with at least 3 positions and `perimeter < max_hole_perimeter` are
/// closed exactly like the directed pass (one triangle for a 3-cycle, a
/// centroid fan otherwise). Winding follows the owning face's direction when
/// it is available (the walk is reversed if needed); components with pinched
/// boundaries (degree > 2) are left untouched.
fn fill_welded_boundary_cycles(
    vertices: &mut Vec<f32>,
    faces: &mut Vec<u32>,
    max_hole_perimeter: f32,
    mut origins: Option<&mut Vec<u32>>,
) {
    if faces.len() < 3 {
        return;
    }
    let vertex_count = vertices.len() / 3;
    // Undirected welded edge -> (count, one owning face direction, normal).
    type WeldEdgeInfo = (u32, (u32, u32), [f32; 3]);
    // (welded endpoint a, welded endpoint b, owning direction, face normal).
    type WeldBoundaryEdge = (u32, u32, (u32, u32), [f32; 3]);
    // Position weld: exact float bits. Faces are remapped to welded ids and
    // edge counts are taken in WELDED space, so the many index-space boundary
    // edges produced by split sheets (same position, different copies) do not
    // pollute the geometric boundary.
    let mut weld_positions: Vec<[f32; 3]> = Vec::new();
    let mut weld_representative: Vec<u32> = Vec::new();
    let mut position_to_weld: FxHashMap<[u32; 3], u32> = FxHashMap::default();
    let mut edge_count: FxHashMap<[u32; 2], WeldEdgeInfo> = FxHashMap::default();
    let mut weld_of: Vec<u32> = vec![u32::MAX; vertex_count];
    fn welded_of(
        index: u32,
        vertices: &[f32],
        weld_of: &mut [u32],
        position_to_weld: &mut FxHashMap<[u32; 3], u32>,
        weld_positions: &mut Vec<[f32; 3]>,
        weld_representative: &mut Vec<u32>,
    ) -> u32 {
        if weld_of[index as usize] != u32::MAX {
            return weld_of[index as usize];
        }
        let base = index as usize * 3;
        let key = [
            vertices[base].to_bits(),
            vertices[base + 1].to_bits(),
            vertices[base + 2].to_bits(),
        ];
        if let Some(&id) = position_to_weld.get(&key) {
            weld_of[index as usize] = id;
            return id;
        }
        let id = weld_positions.len() as u32;
        weld_positions.push([vertices[base], vertices[base + 1], vertices[base + 2]]);
        weld_representative.push(index);
        position_to_weld.insert(key, id);
        weld_of[index as usize] = id;
        id
    }
    for face in faces.as_chunks::<3>().0 {
        let (a, b, c) = (face[0] as usize, face[1] as usize, face[2] as usize);
        if a >= vertex_count || b >= vertex_count || c >= vertex_count {
            continue;
        }
        if a == b || b == c || a == c {
            continue;
        }
        let wa = welded_of(
            face[0],
            vertices,
            &mut weld_of,
            &mut position_to_weld,
            &mut weld_positions,
            &mut weld_representative,
        );
        let wb = welded_of(
            face[1],
            vertices,
            &mut weld_of,
            &mut position_to_weld,
            &mut weld_positions,
            &mut weld_representative,
        );
        let wc = welded_of(
            face[2],
            vertices,
            &mut weld_of,
            &mut position_to_weld,
            &mut weld_positions,
            &mut weld_representative,
        );
        if wa == wb || wb == wc || wa == wc {
            continue;
        }
        let pa = weld_positions[wa as usize];
        let pb = weld_positions[wb as usize];
        let pc = weld_positions[wc as usize];
        let face_normal = cross(sub(pb, pa), sub(pc, pa));
        for (u, v) in [(wa, wb), (wb, wc), (wc, wa)] {
            let key = if u <= v { [u, v] } else { [v, u] };
            let entry = edge_count.entry(key).or_insert((0, (u, v), face_normal));
            entry.0 += 1;
        }
    }

    let mut boundary_edges: Vec<WeldBoundaryEdge> = Vec::new();
    for (&edge, &(count, direction, face_normal)) in edge_count.iter() {
        if count == 1 {
            boundary_edges.push((edge[0], edge[1], direction, face_normal));
        }
    }
    // FxHashMap iteration order must not leak: sort the boundary edges by their
    // welded endpoints (deterministic, and a stable seed order for the walk).
    boundary_edges.sort_unstable_by_key(|a| (a.0, a.1));

    let mut adjacency: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
    let mut edge_direction: FxHashMap<[u32; 2], (u32, u32, [f32; 3])> = FxHashMap::default();
    for &(a, b, direction, face_normal) in &boundary_edges {
        adjacency.entry(a).or_default().push(b);
        adjacency.entry(b).or_default().push(a);
        let key = if a <= b { [a, b] } else { [b, a] };
        edge_direction
            .entry(key)
            .or_insert((direction.0, direction.1, face_normal));
    }

    let mut visited: FxHashSet<u32> = FxHashSet::default();
    for &(seed, _, _, _) in &boundary_edges {
        if visited.contains(&seed) {
            continue;
        }
        // Collect the connected component (welded ids).
        let mut component: Vec<u32> = Vec::new();
        let mut stack = vec![seed];
        while let Some(node) = stack.pop() {
            if !visited.insert(node) {
                continue;
            }
            component.push(node);
            if let Some(neighbours) = adjacency.get(&node) {
                for &next in neighbours {
                    if !visited.contains(&next) {
                        stack.push(next);
                    }
                }
            }
        }
        let simple_cycle = component
            .iter()
            .all(|node| adjacency.get(node).map_or(0, Vec::len) == 2);
        if !simple_cycle || component.len() < 3 {
            continue;
        }
        // Walk the cycle from the smallest welded id.
        component.sort_unstable();
        let start = component[0];
        let mut loop_welded: Vec<u32> = vec![start];
        let mut previous = u32::MAX;
        let mut current = start;
        loop {
            let neighbours = &adjacency[&current];
            let next = if neighbours[0] == previous {
                neighbours[1]
            } else {
                neighbours[0]
            };
            if next == start {
                break;
            }
            loop_welded.push(next);
            previous = current;
            current = next;
            if loop_welded.len() > component.len() {
                break;
            }
        }
        if loop_welded.len() != component.len() {
            continue;
        }
        let n = loop_welded.len();
        let mut perimeter = 0.0_f32;
        for i in 0..n {
            let a = weld_positions[loop_welded[i] as usize];
            let b = weld_positions[loop_welded[(i + 1) % n] as usize];
            perimeter += dist(a, b);
        }
        // Same `LessThanOp` NaN rejection as the reference pass.
        let within_limit = perimeter < max_hole_perimeter;
        if !within_limit {
            continue;
        }
        // Follow the owning face's direction: the fill must traverse every
        // shared boundary edge opposite to the existing face.
        let key = {
            let (a, b) = (loop_welded[0], loop_welded[1]);
            if a <= b { [a, b] } else { [b, a] }
        };
        if let Some(&(u, v, _)) = edge_direction.get(&key) {
            let walk_is_forward = loop_welded[0] == u && loop_welded[1] == v;
            if !walk_is_forward {
                loop_welded.reverse();
            }
        }
        let representative = |welded: u32| weld_representative[welded as usize];
        // A geometric cycle whose cap disagrees with the adjacent face
        // normals is a fold/self-intersection, not a hole (e.g. two triangles
        // sharing an edge in the same direction). Filling it would add a
        // spurious surface over the fold.
        let cap_disagrees = |cap_normal: [f32; 3]| {
            for i in 0..n {
                let cur = loop_welded[i];
                let next = loop_welded[(i + 1) % n];
                let key = if cur <= next {
                    [cur, next]
                } else {
                    [next, cur]
                };
                if let Some(&(_, _, face_normal)) = edge_direction.get(&key) {
                    let dot = cap_normal[0] * face_normal[0]
                        + cap_normal[1] * face_normal[1]
                        + cap_normal[2] * face_normal[2];
                    if dot < 0.0 {
                        return true;
                    }
                }
            }
            false
        };
        if n == 3 {
            let p0 = weld_positions[loop_welded[0] as usize];
            let p1 = weld_positions[loop_welded[1] as usize];
            let p2 = weld_positions[loop_welded[2] as usize];
            // Emitted triangle is (loop_0, loop_2, loop_1).
            let cap_normal = cross(sub(p2, p0), sub(p1, p0));
            if cap_disagrees(cap_normal) {
                continue;
            }
            faces.extend_from_slice(&[
                representative(loop_welded[0]),
                representative(loop_welded[2]),
                representative(loop_welded[1]),
            ]);
            continue;
        }
        let mut centroid = [0.0_f32; 3];
        for &welded in &loop_welded {
            let p = weld_positions[welded as usize];
            centroid[0] += p[0];
            centroid[1] += p[1];
            centroid[2] += p[2];
        }
        let centroid = [
            centroid[0] / n as f32,
            centroid[1] / n as f32,
            centroid[2] / n as f32,
        ];
        let mut fan_disagrees = false;
        for i in 0..n {
            let cur = loop_welded[i];
            let next = loop_welded[(i + 1) % n];
            let p_cur = weld_positions[cur as usize];
            let p_next = weld_positions[next as usize];
            // Emitted triangle is (next, cur, centroid).
            let cap_normal = cross(sub(p_cur, p_next), sub(centroid, p_next));
            let key = if cur <= next {
                [cur, next]
            } else {
                [next, cur]
            };
            if let Some(&(_, _, face_normal)) = edge_direction.get(&key) {
                let dot = cap_normal[0] * face_normal[0]
                    + cap_normal[1] * face_normal[1]
                    + cap_normal[2] * face_normal[2];
                if dot < 0.0 {
                    fan_disagrees = true;
                    break;
                }
            }
        }
        if fan_disagrees {
            continue;
        }
        let centroid_index = (vertices.len() / 3) as u32;
        if let Some(origins) = origins.as_deref_mut() {
            debug_assert_eq!(origins.len(), centroid_index as usize);
            let inherited = origins[representative(loop_welded[0]) as usize];
            origins.push(inherited);
        }
        vertices.extend_from_slice(&centroid);
        for i in 0..n {
            let cur = representative(loop_welded[i]);
            let next = representative(loop_welded[(i + 1) % n]);
            faces.extend_from_slice(&[next, cur, centroid_index]);
        }
    }
}

/// Drop connected components whose total triangle area is `< min_area`.
///
/// Faces are connected through manifold face adjacency: two faces are
/// neighbours only when they share an edge used by exactly two faces (not by
/// mere vertex sharing, and non-manifold edges do not join components). Areas
/// are computed per valid triangle; out-of-range and degenerate faces are
/// dropped. A component survives when its total area is `>= min_area` (the reference
/// `GreaterThanOrEqualToOp`).
pub fn remove_small_connected_components(
    vertices: &[f32],
    faces: &[u32],
    min_area: f32,
) -> Vec<u32> {
    let vertex_count = vertices.len() / 3;

    // Face connectivity in the reference is MANIFOLD face adjacency: two faces are
    // neighbours when they share an edge used by exactly two faces
    // (non-manifold sheets do not join components). Faces are unioned,
    // components are summed by face area, and components with
    // `area >= min_area` are kept.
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
        return Vec::new();
    }

    let mut edge_faces: FxHashMap<[u32; 2], Vec<usize>> = FxHashMap::default();
    for (fi, face) in kept.iter().enumerate() {
        for local in 0..3 {
            let u = face[local];
            let v = face[(local + 1) % 3];
            let key = if u <= v { [u, v] } else { [v, u] };
            edge_faces.entry(key).or_default().push(fi);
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

    let mut component_area: FxHashMap<usize, f32> = FxHashMap::default();
    for (fi, face) in kept.iter().enumerate() {
        let root = find(&mut parent, fi);
        let area = triangle_area(
            vertex(vertices, face[0]),
            vertex(vertices, face[1]),
            vertex(vertices, face[2]),
        );
        *component_area.entry(root).or_insert(0.0) += area;
    }

    let mut out = Vec::with_capacity(faces.len());
    for (fi, face) in kept.iter().enumerate() {
        let root = find(&mut parent, fi);
        if component_area[&root] >= min_area {
            out.extend_from_slice(face);
        }
    }
    out
}

/// Split vertices to repair non-manifold edges (the reference
/// `repair_non_manifold_edges`).
///
/// the reference does **not** drop faces here. It unions the face-corner occurrences
/// of the same input vertex across every MANIFOLD edge (an undirected edge
/// used by exactly two faces), then renumbers those corner groups: a vertex
/// touched by several non-manifold sheets becomes one output vertex per
/// sheet. All faces are preserved; only vertex sharing changes.
///
/// Concretely, for each edge used by exactly two faces `f0`, `f1`, the two
/// shared endpoint vertices are found in both faces and the corresponding
/// corner slots (`3 * face + local_index`) are unioned. Corner groups are
/// emitted in ascending root order (the reference `compress_ids` order), which is
/// first-use order because unions attach the larger root under the smaller
/// one.
///
/// Out-of-range and repeated-index faces are dropped before the repair (they
/// cannot participate in manifold adjacency); every other face is kept.
pub fn repair_non_manifold_edges(vertices: &[f32], faces: &[u32]) -> MeshEditResult {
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
        return compact_mesh(vertices, &[]);
    }

    // edge (lo, hi) -> [(face index, local corner of lo, local corner of hi)]
    let mut edge_faces: FxHashMap<[u32; 2], Vec<(usize, usize, usize)>> = FxHashMap::default();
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

    // Union-find over the 3 * F face corners.
    let corner_count = kept.len() * 3;
    let mut parent: Vec<usize> = (0..corner_count).collect();
    fn find(parent: &mut [usize], mut node: usize) -> usize {
        while parent[node] != node {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }
        node
    }
    fn union(parent: &mut [usize], a: usize, b: usize) {
        let root_a = find(parent, a);
        let root_b = find(parent, b);
        if root_a == root_b {
            return;
        }
        // Attach the larger root under the smaller one so the root of a
        // corner group is its lowest corner index (the reference id order).
        if root_a < root_b {
            parent[root_b] = root_a;
        } else {
            parent[root_a] = root_b;
        }
    }
    for incident in edge_faces.values() {
        if incident.len() != 2 {
            continue;
        }
        let (face_a, lo_a, hi_a) = incident[0];
        let (face_b, lo_b, hi_b) = incident[1];
        union(&mut parent, 3 * face_a + lo_a, 3 * face_b + lo_b);
        union(&mut parent, 3 * face_a + hi_a, 3 * face_b + hi_b);
    }

    // Compress roots in ascending order (root == lowest corner index).
    let mut root_to_new: FxHashMap<usize, u32> =
        FxHashMap::with_capacity_and_hasher(corner_count, Default::default());
    let mut new_vertices: Vec<f32> = Vec::new();
    let mut vertex_remap: Vec<u32> = Vec::new();
    let mut new_faces: Vec<u32> = Vec::with_capacity(corner_count);
    for (fi, face) in kept.iter().enumerate() {
        for (local, &corner) in face.iter().enumerate() {
            let root = find(&mut parent, 3 * fi + local);
            let new_index = *root_to_new.entry(root).or_insert_with(|| {
                let original = corner as usize;
                vertex_remap.push(original as u32);
                new_vertices.extend_from_slice(&vertices[original * 3..original * 3 + 3]);
                vertex_remap.len() as u32 - 1
            });
            new_faces.push(new_index);
        }
    }

    MeshEditResult {
        vertices: new_vertices,
        faces: new_faces,
        vertex_remap,
    }
}

/// Make face winding consistent across manifold adjacency (the reference
/// `unify_face_orientations`).
///
/// Faces are connected when they share an edge used by exactly two faces
/// (manifold adjacency); a neighbour whose shared-edge direction agrees with
/// its own is flipped so the two faces traverse the edge in opposite
/// directions. Non-manifold edges do not propagate orientation. Each
/// connected component is anchored at its minimum-index face (parity 0),
/// exactly like the reference: no per-component signed-volume normalization is
/// performed, so consistently inward, open, or isolated components keep their
/// anchor-relative winding. Use [`unify_face_orientations_outward`] for the
/// extension that also orients components outward.
///
/// Out-of-range and repeated-index faces are dropped.
pub fn unify_face_orientations(vertices: &[f32], faces: &[u32]) -> Vec<u32> {
    unify_face_orientations_impl(vertices, faces, false)
}

/// Extension: [`unify_face_orientations`] plus per-component positive signed
/// volume normalization (an extension beyond the reference behavior).
///
/// After consistency propagation, each connected component whose signed
/// volume (sum of `dot(v0, cross(v1, v2)) / 6`) is negative is flipped as a
/// whole. Note that signed volume is origin-dependent for open components.
pub fn unify_face_orientations_outward(vertices: &[f32], faces: &[u32]) -> Vec<u32> {
    unify_face_orientations_impl(vertices, faces, true)
}

fn unify_face_orientations_impl(vertices: &[f32], faces: &[u32], outward: bool) -> Vec<u32> {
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

    // Manifold adjacency: edge -> the two faces using it, with the direction
    // each face traverses the (lo, hi) edge. Edge keys are visited in sorted
    // order so adjacency lists (and therefore BFS order) are deterministic.
    let mut edge_faces: FxHashMap<[u32; 2], Vec<(usize, bool)>> = FxHashMap::default();
    for (fi, face) in valid.iter().enumerate() {
        for (u, v) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
            let (lo, hi, winds_lo_to_hi) = if u <= v { (u, v, true) } else { (v, u, false) };
            edge_faces
                .entry([lo, hi])
                .or_default()
                .push((fi, winds_lo_to_hi));
        }
    }
    let mut edge_keys: Vec<[u32; 2]> = edge_faces.keys().copied().collect();
    edge_keys.sort_unstable();

    let mut adjacency: Vec<Vec<(usize, bool)>> = vec![Vec::new(); valid.len()];
    for key in &edge_keys {
        let incident = &edge_faces[key];
        if incident.len() != 2 {
            continue;
        }
        let (f, df) = incident[0];
        let (g, dg) = incident[1];
        adjacency[f].push((g, df == dg));
        adjacency[g].push((f, df == dg));
    }

    // BFS consistency: a neighbour reached across an edge whose two faces
    // traverse it in the same direction must be flipped. Constraint for the
    // edge (f, g): `flipped[f] ^ flipped[g] == same_dir`.
    let mut flipped = vec![false; valid.len()];
    let mut visited = vec![false; valid.len()];
    let mut component_of = vec![usize::MAX; valid.len()];
    let mut component_count = 0usize;
    for root in 0..valid.len() {
        if visited[root] {
            continue;
        }
        let component = component_count;
        component_count += 1;
        visited[root] = true;
        component_of[root] = component;
        let mut queue = VecDeque::new();
        queue.push_back(root);
        while let Some(f) = queue.pop_front() {
            for &(g, same_dir) in &adjacency[f] {
                if visited[g] {
                    // Conflicting constraints (non-orientable patches) are
                    // tolerated: the first assignment wins.
                    continue;
                }
                if flipped[f] ^ flipped[g] ^ same_dir {
                    flipped[g] = !flipped[g];
                }
                visited[g] = true;
                component_of[g] = component;
                queue.push_back(g);
            }
        }
    }

    // Per-component signed volume with the (possibly flipped) windings. Only
    // computed for the outward extension; the reference's default path stops after
    // consistency propagation.
    let mut component_volume = vec![0.0f32; component_count];
    if outward {
        for (fi, face) in valid.iter().enumerate() {
            let (a, b, c) = if flipped[fi] {
                (face[0], face[2], face[1])
            } else {
                (face[0], face[1], face[2])
            };
            component_volume[component_of[fi]] += signed_volume_contribution(
                vertex(vertices, a),
                vertex(vertices, b),
                vertex(vertices, c),
            );
        }
    }

    let mut out = Vec::with_capacity(valid.len() * 3);
    for (fi, face) in valid.iter().enumerate() {
        let component_negative = outward && component_volume[component_of[fi]] < 0.0;
        if flipped[fi] ^ component_negative {
            out.extend_from_slice(&[face[0], face[2], face[1]]);
        } else {
            out.extend_from_slice(face);
        }
    }
    out
}

/// Merge vertices closer than `epsilon` (pymeshlab
/// `meshing_merge_close_vertices` equivalent).
///
/// The reference pipeline runs `ms.meshing_merge_close_vertices()`
/// (no arguments) before `meshing_decimation_quadric_edge_collapse` for the
/// `--faces` target. The MeshLab filter collapses every cluster of vertices
/// that fit inside the threshold distance onto a single representative
/// vertex; pymeshlab documents the default threshold as `1/10000 of bounding
/// box diagonal` (the rendered `PercentageValue = 1%` row in the filter list
/// conflicts with its own description text; we follow the description).
///
/// Semantics (documented, deterministic):
/// - Vertices are visited in input-index order. A vertex joins the first
///   already-kept representative within `epsilon` Euclidean distance
///   (candidates found through a spatial hash grid with cell size
///   `epsilon`; a point within `epsilon` always lies in the 3x3x3 cell
///   neighbourhood, so the search is exhaustive). Otherwise it becomes a new
///   representative. The representative position is the FIRST vertex of the
///   cluster (lowest input index) — positions are not averaged.
/// - `vertex_remap[new] == old` points at the representative's input index.
/// - Faces are rewritten through the merge remap; faces with out-of-range
///   indices and faces that collapse to a repeated vertex (pre-existing or
///   produced by the merge) are dropped, matching what the following
///   decimation pass would discard anyway.
/// - `epsilon` is an absolute distance in world units. `epsilon <= 0`, NaN,
///   infinite, or an empty mesh returns the compacted input unchanged
///   (pymeshlab with a zero threshold merges nothing; non-finite thresholds
///   are not merge-everything sentinels).
/// - Non-finite vertices are treated as unmergeable (they stay their own
///   representatives, and only their out-of-range faces are dropped).
pub fn merge_close_vertices(vertices: &[f32], faces: &[u32], epsilon: f32) -> MeshEditResult {
    let vertex_count = vertices.len() / 3;
    if vertex_count == 0 {
        return MeshEditResult::default();
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return compact_mesh(vertices, faces);
    }

    // Compare squared distances in f64: f32 squares overflow for large finite
    // epsilons and underflow for small ones, which would merge points outside
    // the documented Euclidean threshold.
    let epsilon_f64 = f64::from(epsilon);
    let epsilon_sq = epsilon_f64 * epsilon_f64;
    let cell_size = epsilon;

    // Spatial hash: cell key -> kept representative indices (insertion order).
    let mut cells: FxHashMap<[i64; 3], Vec<u32>> = FxHashMap::default();
    // Kept representative positions, in first-kept (input-index) order.
    let mut kept: Vec<[f32; 3]> = Vec::with_capacity(vertex_count);
    // Input index of the vertex that created each representative.
    let mut kept_origin: Vec<u32> = Vec::with_capacity(vertex_count);
    let mut remap = vec![u32::MAX; vertex_count];
    for (index, slot) in remap.iter_mut().enumerate() {
        let point = vertex(vertices, index as u32);
        let cell = hash_cell(point, cell_size);
        // Lowest-index already-kept representative within epsilon wins, even
        // though candidates are visited in spatial-cell order.
        let mut target: Option<u32> = None;
        if point.iter().all(|value| value.is_finite()) {
            for dx in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dz in -1_i64..=1 {
                        // Saturating adds mirror `hash_cell`'s saturating
                        // float-to-int casts: huge finite coordinates collapse
                        // into the boundary cells instead of overflowing the
                        // neighbour key in debug builds or wrapping in release.
                        let key = [
                            cell[0].saturating_add(dx),
                            cell[1].saturating_add(dy),
                            cell[2].saturating_add(dz),
                        ];
                        let Some(reps) = cells.get(&key) else {
                            continue;
                        };
                        for &rep in reps {
                            let rep_point = kept[rep as usize];
                            if dist_sq_f64(point, rep_point) <= epsilon_sq
                                && target.is_none_or(|best| rep < best)
                            {
                                target = Some(rep);
                            }
                        }
                    }
                }
            }
        }
        let target = match target {
            Some(target) => target,
            None => {
                let target = kept.len() as u32;
                kept.push(point);
                kept_origin.push(index as u32);
                cells.entry(cell).or_default().push(target);
                target
            }
        };
        *slot = target;
    }

    let mut new_vertices = Vec::with_capacity(kept.len() * 3);
    for point in &kept {
        new_vertices.extend_from_slice(point);
    }
    let mut new_faces = Vec::with_capacity(faces.len());
    for face in faces.as_chunks::<3>().0 {
        let (a, b, c) = (face[0] as usize, face[1] as usize, face[2] as usize);
        if a >= vertex_count || b >= vertex_count || c >= vertex_count {
            continue;
        }
        let mapped = [remap[a], remap[b], remap[c]];
        if mapped[0] == mapped[1] || mapped[1] == mapped[2] || mapped[0] == mapped[2] {
            continue;
        }
        new_faces.extend_from_slice(&mapped);
    }

    MeshEditResult {
        vertices: new_vertices,
        faces: new_faces,
        vertex_remap: kept_origin,
    }
}

/// Spatial-hash cell key for `point` with cell size `cell_size` (floor of the
/// scaled coordinates; float -> int casts saturate, so coordinates beyond the
/// i64 range collapse into the boundary cells rather than panicking).
fn hash_cell(point: [f32; 3], cell_size: f32) -> [i64; 3] {
    [
        (point[0] / cell_size).floor() as i64,
        (point[1] / cell_size).floor() as i64,
        (point[2] / cell_size).floor() as i64,
    ]
}

fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    dx * dx + dy * dy + dz * dz
}

fn dist_sq_f64(a: [f32; 3], b: [f32; 3]) -> f64 {
    let dx = f64::from(a[0]) - f64::from(b[0]);
    let dy = f64::from(a[1]) - f64::from(b[1]);
    let dz = f64::from(a[2]) - f64::from(b[2]);
    dx * dx + dy * dy + dz * dz
}

/// Drop faces on non-manifold edges (the reference `remove_non_manifold_faces`).
///
/// For every undirected edge incident to more than two faces, keep the first
/// two faces in deterministic face-index order and drop the rest. All other
/// faces are preserved in input order; the result is compacted with
/// [`compact_mesh`] (ascending old-index vertex order). Out-of-range and
/// repeated-index faces are dropped as invalid input.
pub fn remove_non_manifold_faces(vertices: &[f32], faces: &[u32]) -> MeshEditResult {
    let vertex_count_u32 = (vertices.len() / 3) as u32;
    let mut valid: Vec<[u32; 3]> = Vec::with_capacity(faces.len() / 3);
    let mut edge_faces: FxHashMap<[u32; 2], Vec<usize>> = FxHashMap::default();
    for face in faces.as_chunks::<3>().0 {
        let (a, b, c) = (face[0], face[1], face[2]);
        let in_range = a < vertex_count_u32 && b < vertex_count_u32 && c < vertex_count_u32;
        if !in_range || a == b || b == c || a == c {
            continue;
        }
        let face_index = valid.len();
        valid.push([a, b, c]);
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
    let kept: Vec<u32> = valid
        .iter()
        .enumerate()
        .filter(|&(index, _)| !removed[index])
        .flat_map(|(_, face)| face.iter().copied())
        .collect();
    compact_mesh(vertices, &kept)
}

/// Default absolute area threshold for [`remove_degenerate_faces`], matching
/// the reference `remove_degenerate_faces(abs_thresh=1e-24, rel_thresh=1e-12)`.
pub const DEFAULT_DEGENERATE_ABS_THRESH: f32 = 1e-24;
/// Default relative area threshold for [`remove_degenerate_faces`], matching
/// the reference `remove_degenerate_faces(abs_thresh=1e-24, rel_thresh=1e-12)`.
pub const DEFAULT_DEGENERATE_REL_THRESH: f32 = 1e-12;

/// Drop repeated-index faces and faces whose area is below the reference
/// degeneracy threshold (the reference `remove_degenerate_faces`).
///
/// A face is dropped when it has a repeated vertex index or when
/// `area < min(rel_thresh * max_edge_len^2, abs_thresh)` (equality is kept).
/// Out-of-range faces are dropped as invalid input. Surviving faces keep
/// input order; the result is compacted with [`compact_mesh`] (ascending
/// old-index vertex order).
pub fn remove_degenerate_faces(
    vertices: &[f32],
    faces: &[u32],
    abs_thresh: f32,
    rel_thresh: f32,
) -> MeshEditResult {
    let vertex_count_u32 = (vertices.len() / 3) as u32;
    let mut kept: Vec<u32> = Vec::with_capacity(faces.len());
    for face in faces.as_chunks::<3>().0 {
        let (a, b, c) = (face[0], face[1], face[2]);
        let in_range = a < vertex_count_u32 && b < vertex_count_u32 && c < vertex_count_u32;
        if !in_range || a == b || b == c || a == c {
            continue;
        }
        let v0 = vertex(vertices, a);
        let v1 = vertex(vertices, b);
        let v2 = vertex(vertices, c);
        let e0 = sub(v1, v0);
        let e1 = sub(v2, v1);
        let area = 0.5 * length(cross(e0, e1));
        let max_edge_len_sq = dist_sq(v0, v1).max(dist_sq(v1, v2)).max(dist_sq(v2, v0));
        let thresh = (rel_thresh * max_edge_len_sq).min(abs_thresh);
        if area < thresh {
            continue;
        }
        kept.extend_from_slice(face);
    }
    compact_mesh(vertices, &kept)
}

/// [`remove_degenerate_faces`] with the reference default thresholds
/// (`abs = 1e-24`, `rel = 1e-12`).
pub fn remove_degenerate_faces_default(vertices: &[f32], faces: &[u32]) -> MeshEditResult {
    remove_degenerate_faces(
        vertices,
        faces,
        DEFAULT_DEGENERATE_ABS_THRESH,
        DEFAULT_DEGENERATE_REL_THRESH,
    )
}

/// Quadric-error mesh decimation (deterministic CPU reference QEM).
///
/// Reduces the mesh toward `target_faces` triangles using the reference
/// the reference edge-collapse semantic implemented in [`super::qem`]: per-vertex
/// face-plane QEM, midpoint / boundary-endpoint placement, flip rejection,
/// skinny-triangle penalty, the bitwise per-face minimum-cost barrier, and
/// the reference default threshold loop (starting at `1e-8` and multiplied by 10
/// when a pass removes under 1% of faces). It works on closed manifolds and on
/// the heavily non-manifold dual-grid sheet soup alike, without panics.
///
/// When the mesh is simplified the result references a compacted vertex
/// buffer; `vertex_remap` maps new vertex indices back to the input vertex
/// buffer (see [`MeshEditResult`]).
///
/// - Faces with out-of-range or repeated indices are dropped before
///   simplification.
/// - `target_faces == 0` (or a mesh without valid faces) yields an empty
///   mesh.
/// - When the valid face count is already at or below `target_faces`, the
///   remaining valid faces are returned unchanged (original vertices, face
///   order and identity `vertex_remap`), matching the reference's early return after
///   invalid-face filtering.
/// - For a positive target the result is non-empty (`1 <= faces <= target`)
///   whenever a partial final pass can reach that bound instead of deleting
///   every remaining face. This is a WgMesh contract extension over the reference's
///   uncapped collapse pass, which can empty an aggressively reduced mesh.
/// - The simplifier never grows the mesh and is deterministic.
pub fn simplify_mesh(vertices: &[f32], faces: &[u32], target_faces: usize) -> MeshEditResult {
    super::qem::simplify_cumesh(vertices, faces, target_faces)
}

/// [`simplify_mesh`] with explicit the reference QEM weights.
///
/// Forwards `target_faces`, `thresh`, `lambda_edge_length` and `lambda_skinny`
/// from `options` to the parameterized the reference QEM port. The default options
/// reproduce [`simplify_mesh`] with an unlimited target (no-op above any
/// mesh), except that out-of-range and repeated-index faces are still dropped
/// before the target check.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] when `options` fails validation
/// (zero `target_faces`, or a negative, NaN or infinite weight or threshold).
pub fn simplify_mesh_with_options(
    vertices: &[f32],
    faces: &[u32],
    options: &SimplifyOptions,
) -> Result<MeshEditResult> {
    options.validate()?;
    Ok(super::qem::simplify_cumesh_with(
        vertices,
        faces,
        super::qem::SimplifyParams {
            target_faces: options.target_faces(),
            thresh: options.thresh(),
            lambda_edge_length: options.lambda_edge_length(),
            lambda_skinny: options.lambda_skinny(),
        },
    ))
}

/// Full post-processing pipeline.
///
/// Follows the reference export order. The first simplify pass is the
/// aggressive pass at `decimation_target * 3` triangles; the second targets
/// `decimation_target`:
///
/// 0. `fill_holes(fill_hole_perimeter)`
/// 1. `simplify(decimation_target * 3)` — skipped when `decimation_target == 0`
/// 2. `remove_duplicate_faces`
/// 3. `repair_non_manifold_edges`
/// 4. `remove_small_connected_components(min_component_area)`
/// 5. `fill_holes`
/// 6. `simplify(decimation_target)` — skipped when `decimation_target == 0`
/// 7. `remove_duplicate_faces`
/// 8. `repair_non_manifold_edges`
/// 9. `remove_small_connected_components(min_component_area)`
/// 10. `fill_holes`
/// 11. `unify_face_orientations`
/// 12. `compact_mesh`
///
/// `vertex_remap` is composed through every stage back to the original input
/// vertex buffer: a surviving vertex maps to the input index it descends from
/// (simplification/repair keep the provenance of the collapsed or split
/// representative). A centroid vertex added by a hole-fill pass inherits the
/// input index of a boundary vertex of the loop it closes, so every returned
/// mapping is always a valid index into the input vertex buffer.
///
/// Free of pipeline-specific types; usable by any family.
pub fn postprocess_mesh(
    vertices: &[f32],
    faces: &[u32],
    fill_hole_perimeter: f32,
    decimation_target: usize,
    min_component_area: f32,
) -> MeshEditResult {
    let input_vertex_count = vertices.len() / 3;
    let mut origins: Vec<u32> = (0..input_vertex_count as u32).collect();

    let (vertices, faces) =
        fill_holes_with_centroids_tracked(vertices, faces, fill_hole_perimeter, &mut origins);
    let result = if decimation_target > 0 {
        // Step 1: aggressive simplification to 3x the final target.
        simplify_mesh(&vertices, &faces, decimation_target.saturating_mul(3))
    } else {
        compact_mesh(&vertices, &faces)
    };
    let (vertices, faces, mut origins) = compose_stage(result, origins);

    let faces = remove_duplicate_faces(vertices.len() / 3, &faces);
    let repaired = repair_non_manifold_edges(&vertices, &faces);
    let (vertices, faces, origins2) = compose_stage(repaired, origins);
    origins = origins2;
    let faces = remove_small_connected_components(&vertices, &faces, min_component_area);

    let (vertices, faces) =
        fill_holes_with_centroids_tracked(&vertices, &faces, fill_hole_perimeter, &mut origins);
    let result = if decimation_target > 0 {
        simplify_mesh(&vertices, &faces, decimation_target)
    } else {
        compact_mesh(&vertices, &faces)
    };
    let (vertices, faces, mut origins) = compose_stage(result, origins);

    let faces = remove_duplicate_faces(vertices.len() / 3, &faces);
    let repaired = repair_non_manifold_edges(&vertices, &faces);
    let (vertices, faces, origins2) = compose_stage(repaired, origins);
    origins = origins2;
    let faces = remove_small_connected_components(&vertices, &faces, min_component_area);

    let (vertices, faces) =
        fill_holes_with_centroids_tracked(&vertices, &faces, fill_hole_perimeter, &mut origins);
    let faces = unify_face_orientations(&vertices, &faces);
    let staged = compact_mesh(&vertices, &faces);
    let vertex_remap = staged
        .vertex_remap
        .iter()
        .map(|&old| origins[old as usize])
        .collect();
    MeshEditResult {
        vertices: staged.vertices,
        faces: staged.faces,
        vertex_remap,
    }
}

/// Applies a stage's `vertex_remap` to the running provenance vector so the
/// returned origins still point at original input vertices.
fn compose_stage(result: MeshEditResult, origins: Vec<u32>) -> (Vec<f32>, Vec<u32>, Vec<u32>) {
    let composed = result
        .vertex_remap
        .iter()
        .map(|&old| origins[old as usize])
        .collect();
    (result.vertices, result.faces, composed)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Position of vertex `i` (callers guarantee `i < vertices.len() / 3`).
fn vertex(vertices: &[f32], i: u32) -> [f32; 3] {
    let base = i as usize * 3;
    [vertices[base], vertices[base + 1], vertices[base + 2]]
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Triangle area `|cross(b - a, c - a)| / 2`.
fn triangle_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let (ab, ac) = (sub(b, a), sub(c, a));
    let n = cross(ab, ac);
    0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
}

/// Signed tetrahedron contribution `dot(a, cross(b, c)) / 6`.
fn signed_volume_contribution(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let bc = cross(b, c);
    (a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2]) / 6.0
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length(v: [f32; 3]) -> f32 {
    dot(v, v).sqrt()
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests;
