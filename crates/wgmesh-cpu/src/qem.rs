//! Deterministic CPU QEM edge-collapse simplifier.
//!
//! Follows the reference semantics:
//!
//! * Per-vertex quadric is the sum of outer products of the incident face
//!   planes (`n = normalize(cross(b - a, c - a))`, `d = -n . a`).
//! * Per-edge collapse placement is the midpoint, except that when exactly one
//!   endpoint lies on a boundary edge (an edge used by a single face) the
//!   boundary endpoint is kept.
//! * Per-edge cost is
//!   `QEM(e0) + QEM(e1)` evaluated at the placement
//!   `+ lambda_edge_length * |v1 - v0|^2`
//!   `+ lambda_skinny * mean_skinny * |v1 - v0|^2`.
//!   The defaults are `lambda_edge_length = 1e-2` and
//!   `lambda_skinny = 1e-3`; see
//!   [`crate::mesh_ops::simplify_mesh_with_options`] for custom weights.
//!   The skinny term averages `1 - clamp(4*sqrt(3)*area / sum_edge_len^2, 0, 1)`
//!   over the non-shared incident triangles whose vertex positions are updated
//!   to the placement. Any incident non-shared triangle whose new normal has a
//!   negative dot product with its old normal rejects the edge (infinite cost).
//! * A face barrier: an edge may collapse only when every face incident to
//!   either endpoint has that edge as its minimum incident cost (bitwise pack
//!   of `(cost, edge_id)`), so simultaneous collapses are vertex-disjoint.
//! * The threshold loop starts at `thresh` (default `1e-8`); after a pass that
//!   removes fewer than 1% of the faces the threshold is multiplied by 10. A
//!   pass removes every eligible edge whose cost is at most the threshold,
//!   then compacts vertices and faces in ascending old-index order.
//! * WgMesh contract extension (stricter than the reference uncapped pass): when
//!   applying every selected collapse in a pass would delete all remaining
//!   faces (possible once duplicated faces make a selected edge incident to
//!   more than two faces), the implementation applies only the deterministic
//!   prefix of
//!   selected collapses that lands in `1..=target` when such a prefix exists.
//!   If no prefix satisfies that bound, the pass is unchanged from the
//!   reference behavior.
//!
//! Unlike the GPU implementation the pass is expressed over dense CPU
//! adjacency arrays with `rayon` data parallelism. The result is
//! deterministic: every parallel loop writes independent indexed slots,
//! edges are ordered by their sorted `(min, max)` vertex key, and face/vertex
//! compaction preserves input order. Non-manifold inputs are handled as-is
//! (an edge may have any number of incident faces); degenerate faces and
//! non-finite queries never panic and are dropped or rejected.

use rayon::prelude::*;

use super::mesh_ops::MeshEditResult;

const LAMBDA_EDGE_LENGTH: f32 = 1e-2;
const LAMBDA_SKINNY: f32 = 1e-3;
const INITIAL_THRESHOLD: f32 = 1e-8;
/// Hard upper bound on passes, a safety net for pathological non-manifold
/// meshes where no edge can ever be collapsed. Normal inputs finish in a few
/// dozen passes (the reference threshold loop has the same shape).
const MAX_PASSES: usize = 512;
/// Parallel chunk size for per-edge loops.
const EDGE_CHUNK: usize = 4096;

/// Symmetric 4x4 quadric stored as the 10 unique upper-triangular entries,
/// in the reference order:
/// `[xx, xy, xz, xd, yy, yz, yd, zz, zd, dd]`.
#[derive(Clone, Copy, Default)]
struct Qem {
    e: [f32; 10],
}

impl Qem {
    #[inline]
    fn add_plane(&mut self, p: [f32; 4]) {
        let (a, b, c, d) = (p[0], p[1], p[2], p[3]);
        self.e[0] += a * a;
        self.e[1] += a * b;
        self.e[2] += a * c;
        self.e[3] += a * d;
        self.e[4] += b * b;
        self.e[5] += b * c;
        self.e[6] += b * d;
        self.e[7] += c * c;
        self.e[8] += c * d;
        self.e[9] += d * d;
    }

    #[inline]
    fn add(&self, other: &Qem) -> Qem {
        let mut out = Qem::default();
        for i in 0..10 {
            out.e[i] = self.e[i] + other.e[i];
        }
        out
    }

    #[inline]
    fn evaluate(&self, p: [f32; 3]) -> f32 {
        let (x, y, z) = (p[0], p[1], p[2]);
        let e = &self.e;
        e[0] * x * x
            + 2.0 * e[1] * x * y
            + 2.0 * e[2] * x * z
            + 2.0 * e[3] * x
            + e[4] * y * y
            + 2.0 * e[5] * y * z
            + 2.0 * e[6] * y
            + e[7] * z * z
            + 2.0 * e[8] * z
            + e[9]
    }
}

/// Pack `(edge id, cost)` into the same unsigned ordering key the reference uses
/// (`float bits << 32 | edge id`). the reference does not normalize the sign of the
/// cost before packing: a small negative QEM value sets the sign bit and thus
/// orders above every non-negative cost (it is simply never the local minimum
/// when any non-negative edge touches the same face). Mirror that ordering
/// exactly instead of clamping common tiny negative round-off values to zero.
#[inline]
fn pack_edge(id: u32, cost: f32) -> u64 {
    ((cost.to_bits() as u64) << 32) | id as u64
}

#[inline]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm2(a: [f32; 3]) -> f32 {
    dot(a, a)
}

/// Collapse placement: midpoint, except that when exactly one endpoint is a
/// boundary vertex the boundary endpoint position is kept. Returns the weight
/// of the lower-index endpoint (`w0`) and the placement position.
#[inline]
fn collapse_placement(p0: [f32; 3], p1: [f32; 3], b0: bool, b1: bool) -> (f32, [f32; 3]) {
    let w0 = if b0 && !b1 {
        1.0f32
    } else if !b0 && b1 {
        0.0f32
    } else {
        0.5f32
    };
    let v_new = [
        p0[0] * w0 + p1[0] * (1.0 - w0),
        p0[1] * w0 + p1[1] * (1.0 - w0),
        p0[2] * w0 + p1[2] * (1.0 - w0),
    ];
    (w0, v_new)
}

/// True when face vertex `a` is within a triangle whose vertices are valid.
#[inline]
fn face_contains(face: [u32; 3], v: u32) -> bool {
    face[0] == v || face[1] == v || face[2] == v
}

/// Per-edge incident-triangle evaluator: flip check + skinny term for
/// triangles that do not contain the removed endpoint.
struct IncidentEval<'a> {
    positions: &'a [[f32; 3]],
    faces: &'a [[u32; 3]],
    v_new: [f32; 3],
    skinny_cost: f32,
    num_tri: u32,
}

impl IncidentEval<'_> {
    /// Reference `process_incident_tri`: flip check + skinny term for one
    /// incident triangle that does not contain the removed endpoint.
    #[inline]
    fn process(&mut self, tri: usize, keep: u32, other: u32) -> bool {
        let f = self.faces[tri];
        if face_contains(f, other) {
            // Shared triangle disappears with the collapse.
            return true;
        }
        let a = self.positions[f[0] as usize];
        let b = self.positions[f[1] as usize];
        let c = self.positions[f[2] as usize];
        let old_normal = cross(sub(b, a), sub(c, a));

        let na = if f[0] == keep { self.v_new } else { a };
        let nb = if f[1] == keep { self.v_new } else { b };
        let nc = if f[2] == keep { self.v_new } else { c };
        let new_e1 = sub(nb, na);
        let new_e2 = sub(nc, na);
        let new_normal = cross(new_e1, new_e2);
        if dot(old_normal, new_normal) < 0.0 {
            return false;
        }
        let new_e0 = sub(nc, nb);
        let mut denom = norm2(new_e0) + norm2(new_e1) + norm2(new_e2);
        if denom < 1e-12 {
            denom = 1e-12;
        }
        let new_area = 0.5 * norm2(new_normal).sqrt();
        let shape = 4.0 * 3.0f32.sqrt() * new_area / denom;
        let term = 1.0 - shape.clamp(0.0, 1.0);
        self.skinny_cost += term;
        self.num_tri += 1;
        true
    }
}

/// Per-pass state after one threshold-limited collapse sweep.
struct PassOutput {
    positions: Vec<[f32; 3]>,
    origins: Vec<u32>,
    faces: Vec<[u32; 3]>,
    collapsed: usize,
}

/// Parameters of the reference QEM simplifier.
#[derive(Clone, Copy)]
pub(super) struct SimplifyParams {
    /// Target face count.
    pub target_faces: usize,
    /// Initial collapse cost threshold.
    pub thresh: f32,
    /// Edge-length penalty weight (`1e-2` in the reference).
    pub lambda_edge_length: f32,
    /// Skinny-triangle penalty weight (`1e-3` in the reference).
    pub lambda_skinny: f32,
}

/// Simplify `vertices`/`faces` toward `target_faces` with the default the reference
/// QEM weights and return the final compacted mesh.
///
/// The internal sweep keeps the input vertex and face numbering until the final
/// compaction: the reference's parallel collapse tie-breaking (edge id pack, QEM
/// summation order, and threshold escalation) depends on it, and first-use
/// renumbering measurably shifts the pass counts on symmetric remeshed grids.
///
/// The public `geometry::simplify_mesh` API converts the result into a
/// [`MeshEditResult`].
pub(super) fn simplify_cumesh(
    vertices: &[f32],
    faces: &[u32],
    target_faces: usize,
) -> MeshEditResult {
    simplify_cumesh_with(
        vertices,
        faces,
        SimplifyParams {
            target_faces,
            thresh: INITIAL_THRESHOLD,
            lambda_edge_length: LAMBDA_EDGE_LENGTH,
            lambda_skinny: LAMBDA_SKINNY,
        },
    )
}

/// Parameterized reference QEM simplifier: same tie-breaking, barrier, pass
/// caps and compaction rules as [`simplify_cumesh`], with explicit threshold
/// and penalty weights.
pub(super) fn simplify_cumesh_with(
    vertices: &[f32],
    faces: &[u32],
    params: SimplifyParams,
) -> MeshEditResult {
    let target_faces = params.target_faces;
    let vertex_count = vertices.len() / 3;
    let mut valid_faces: Vec<u32> = Vec::with_capacity(faces.len());
    for face in faces.as_chunks::<3>().0 {
        let (a, b, c) = (face[0], face[1], face[2]);
        if (a as usize) < vertex_count
            && (b as usize) < vertex_count
            && (c as usize) < vertex_count
            && a != b
            && b != c
            && a != c
        {
            valid_faces.extend_from_slice(face);
        }
    }
    if target_faces == 0 || valid_faces.is_empty() {
        return MeshEditResult::default();
    }
    if valid_faces.len() / 3 <= target_faces {
        // the reference returns immediately when `num_faces <= target_num_faces` and
        // leaves the mesh untouched: no compaction, vertex reordering, or
        // dropping of unreferenced vertices.
        return MeshEditResult {
            vertices: vertices.to_vec(),
            faces: valid_faces,
            vertex_remap: (0..vertex_count as u32).collect(),
        };
    }

    // Keep the input vertex numbering while simplifying: the reference's parallel
    // collapse and edge barriers are sensitive to vertex/edge id tie-breaking,
    // and renumbering to first-use order perturbs the pass thresholds and
    // final face counts on symmetric remeshed grids. Unreferenced input
    // vertices are dropped only in the final compaction below.
    let mut positions: Vec<[f32; 3]> = (0..vertex_count)
        .map(|v| {
            let b = v * 3;
            [vertices[b], vertices[b + 1], vertices[b + 2]]
        })
        .collect();
    let mut origins: Vec<u32> = (0..vertex_count as u32).collect();
    let mut face_vec: Vec<[u32; 3]> = valid_faces.as_chunks::<3>().0.to_vec();

    let mut threshold = params.thresh;
    let mut passes = 0usize;
    let mut zero_collapse_streak = 0usize;
    while face_vec.len() > target_faces && passes < MAX_PASSES {
        let before = face_vec.len();
        let output = simplify_pass_with_target(
            &positions,
            &origins,
            &face_vec,
            threshold,
            params.lambda_edge_length,
            params.lambda_skinny,
            Some(target_faces),
        );
        passes += 1;
        let after = output.faces.len();
        let collapsed = output.collapsed;
        positions = output.positions;
        origins = output.origins;
        face_vec = output.faces;

        if face_vec.len() <= target_faces {
            break;
        }
        if collapsed == 0 || after >= before {
            zero_collapse_streak += 1;
            threshold *= 10.0;
            if !threshold.is_finite() || threshold > 1e30 || zero_collapse_streak >= 64 {
                break;
            }
            continue;
        }
        zero_collapse_streak = 0;
        let removed = (before - after) as f64 / before as f64;
        if removed < 1e-2 {
            threshold *= 10.0;
            if !threshold.is_finite() {
                break;
            }
        }
    }

    // Drop unreferenced vertices (isolated input vertices survive the
    // per-pass compaction because collapse only removes edge endpoints).
    let mut used = vec![false; positions.len()];
    for f in &face_vec {
        used[f[0] as usize] = true;
        used[f[1] as usize] = true;
        used[f[2] as usize] = true;
    }
    let mut final_id = vec![u32::MAX; positions.len()];
    let mut out_vertices = Vec::with_capacity(positions.len() * 3);
    let mut out_origins = Vec::with_capacity(positions.len());
    for (v, p) in positions.iter().enumerate() {
        if used[v] {
            final_id[v] = out_origins.len() as u32;
            out_vertices.extend_from_slice(p);
            out_origins.push(origins[v]);
        }
    }
    let mut out_faces = Vec::with_capacity(face_vec.len() * 3);
    for f in &face_vec {
        out_faces.extend_from_slice(&[
            final_id[f[0] as usize],
            final_id[f[1] as usize],
            final_id[f[2] as usize],
        ]);
    }
    MeshEditResult {
        vertices: out_vertices,
        faces: out_faces,
        vertex_remap: out_origins,
    }
}

#[cfg(test)]
fn simplify_pass(
    positions: &[[f32; 3]],
    origins: &[u32],
    faces: &[[u32; 3]],
    threshold: f32,
    lambda_edge_length: f32,
    lambda_skinny: f32,
) -> PassOutput {
    simplify_pass_with_target(
        positions,
        origins,
        faces,
        threshold,
        lambda_edge_length,
        lambda_skinny,
        None,
    )
}

fn simplify_pass_with_target(
    positions: &[[f32; 3]],
    origins: &[u32],
    faces: &[[u32; 3]],
    threshold: f32,
    lambda_edge_length: f32,
    lambda_skinny: f32,
    target_faces: Option<usize>,
) -> PassOutput {
    let vertex_count = positions.len();
    let face_count = faces.len();
    if face_count == 0 || vertex_count == 0 {
        return PassOutput {
            positions: positions.to_vec(),
            origins: origins.to_vec(),
            faces: faces.to_vec(),
            collapsed: 0,
        };
    }

    // ---- vertex -> face CSR adjacency -------------------------------------
    let mut offsets = vec![0u32; vertex_count + 1];
    for f in faces {
        for &v in f {
            offsets[v as usize + 1] += 1;
        }
    }
    for i in 0..vertex_count {
        offsets[i + 1] += offsets[i];
    }
    let mut cursor = offsets.clone();
    let mut vert2face = vec![0u32; face_count * 3];
    for (fi, f) in faces.iter().enumerate() {
        for &v in f {
            let slot = &mut cursor[v as usize];
            vert2face[*slot as usize] = fi as u32;
            *slot += 1;
        }
    }

    // ---- face planes -------------------------------------------------------
    let mut planes = vec![[0.0f32; 4]; face_count];
    planes.par_iter_mut().enumerate().for_each(|(fi, plane)| {
        let f = faces[fi];
        let a = positions[f[0] as usize];
        let b = positions[f[1] as usize];
        let c = positions[f[2] as usize];
        let mut n = cross(sub(b, a), sub(c, a));
        let len_sq = norm2(n);
        if len_sq > 0.0 && len_sq.is_finite() {
            let inv = 1.0 / len_sq.sqrt();
            n[0] *= inv;
            n[1] *= inv;
            n[2] *= inv;
            let d = -dot(n, a);
            *plane = [n[0], n[1], n[2], d];
        } else {
            // the reference normalizes with rsqrtf, so a zero/degenerate normal makes
            // the vertex quadrics (and therefore incident edge costs) NaN.
            // Those edges are rejected by the finite-cost guard below; storing
            // NaN here reproduces that contamination for the involved face's
            // three vertices without letting it spread elsewhere.
            *plane = [f32::NAN; 4];
        }
    });

    // ---- unique edges (sorted by (min, max) vertex key) + boundary flags --
    let mut edge_keys: Vec<u64> = Vec::with_capacity(face_count * 3);
    for f in faces {
        for (u, v) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            let (lo, hi) = if u <= v { (u, v) } else { (v, u) };
            edge_keys.push(((lo as u64) << 32) | hi as u64);
        }
    }
    edge_keys.par_sort_unstable();
    let mut boundary = vec![false; vertex_count];
    let mut write = 0usize;
    let mut read = 0usize;
    while read < edge_keys.len() {
        let key = edge_keys[read];
        let mut end = read + 1;
        while end < edge_keys.len() && edge_keys[end] == key {
            end += 1;
        }
        if end - read == 1 {
            let e0 = (key >> 32) as u32;
            let e1 = (key & 0xffff_ffff) as u32;
            boundary[e0 as usize] = true;
            boundary[e1 as usize] = true;
        }
        edge_keys[write] = key;
        write += 1;
        read = end;
    }
    edge_keys.truncate(write);
    let edges = edge_keys;

    // ---- per-vertex QEM ----------------------------------------------------
    let mut qems = vec![Qem::default(); vertex_count];
    qems.par_iter_mut().enumerate().for_each(|(v, qem)| {
        let start = offsets[v] as usize;
        let end = offsets[v + 1] as usize;
        for &face_id in &vert2face[start..end] {
            qem.add_plane(planes[face_id as usize]);
        }
    });

    // ---- per-edge collapse cost -------------------------------------------
    let mut costs = vec![f32::INFINITY; edges.len()];
    costs
        .par_iter_mut()
        .zip(edges.par_iter())
        .for_each(|(cost_out, &key)| {
            let e0 = (key >> 32) as u32;
            let e1 = (key & 0xffff_ffff) as u32;
            let (e0i, e1i) = (e0 as usize, e1 as usize);
            let p0 = positions[e0i];
            let p1 = positions[e1i];
            let b0 = boundary[e0i];
            let b1 = boundary[e1i];
            let (_, v_new) = collapse_placement(p0, p1, b0, b1);
            let q = qems[e0i].add(&qems[e1i]);
            let mut cost = q.evaluate(v_new);
            let edge_length2 = norm2(sub(p1, p0));
            cost += lambda_edge_length * edge_length2;

            let mut eval = IncidentEval {
                positions,
                faces,
                v_new,
                skinny_cost: 0.0,
                num_tri: 0,
            };
            let mut ok = true;
            for &tri in &vert2face[offsets[e0i] as usize..offsets[e0i + 1] as usize] {
                if !eval.process(tri as usize, e0, e1) {
                    ok = false;
                    break;
                }
            }
            if ok {
                for &tri in &vert2face[offsets[e1i] as usize..offsets[e1i + 1] as usize] {
                    if !eval.process(tri as usize, e1, e0) {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                *cost_out = f32::INFINITY;
                return;
            }
            if eval.num_tri > 0 {
                eval.skinny_cost /= eval.num_tri as f32;
            }
            let skinny_cost = eval.skinny_cost;
            cost += lambda_skinny * skinny_cost * edge_length2;
            *cost_out = if !cost.is_finite() {
                f32::INFINITY
            } else {
                cost
            };
        });

    // ---- propagate the per-edge minimum cost to faces ---------------------
    // Reference semantics: a face's propagated cost is the minimum packed
    // (cost, edge id) over all edges incident to ANY of its vertices, which
    // equals min over its three vertices' per-vertex incident-edge minima.
    let mut vertex_min = vec![u64::MAX; vertex_count];
    for (edge_index, &key) in edges.iter().enumerate() {
        let pack = pack_edge(edge_index as u32, costs[edge_index]);
        let e0 = (key >> 32) as usize;
        let e1 = (key & 0xffff_ffff) as usize;
        if pack < vertex_min[e0] {
            vertex_min[e0] = pack;
        }
        if pack < vertex_min[e1] {
            vertex_min[e1] = pack;
        }
    }
    let propagated: Vec<u64> = faces
        .par_iter()
        .map(|f| {
            vertex_min[f[0] as usize]
                .min(vertex_min[f[1] as usize])
                .min(vertex_min[f[2] as usize])
        })
        .collect();

    // ---- select edges whose incident faces agree they are the minimum -----
    let mut selected = vec![false; edges.len()];
    selected
        .par_chunks_mut(EDGE_CHUNK)
        .zip(edges.par_chunks(EDGE_CHUNK))
        .zip(costs.par_chunks(EDGE_CHUNK))
        .enumerate()
        .for_each(|(chunk_index, ((flags, edge_chunk), cost_chunk))| {
            let base = chunk_index * EDGE_CHUNK;
            for local in 0..edge_chunk.len() {
                let cost = cost_chunk[local];
                if cost.is_nan() || cost > threshold {
                    continue;
                }
                let key = edge_chunk[local];
                let pack = pack_edge((base + local) as u32, cost);
                let e0 = (key >> 32) as u32;
                let e1 = (key & 0xffff_ffff) as u32;
                let mut ok = true;
                for &face in
                    &vert2face[offsets[e0 as usize] as usize..offsets[e0 as usize + 1] as usize]
                {
                    if propagated[face as usize] != pack {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    for &face in
                        &vert2face[offsets[e1 as usize] as usize..offsets[e1 as usize + 1] as usize]
                    {
                        if propagated[face as usize] != pack {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    flags[local] = true;
                }
            }
        });

    // ---- decide which selected collapses to apply -------------------------
    // A pass normally applies every selected collapse. On degenerate
    // intermediate meshes (duplicated faces left by an earlier collapse that
    // did not satisfy the link condition) one selected edge can be shared by
    // more than two faces, so applying the whole selection can delete every
    // remaining face. WgMesh's positive-target contract (stricter than
    // the reference's uncapped pass) requires a non-empty result: when the full
    // selection would empty the mesh, apply only the deterministic prefix of
    // selected collapses that lands in `1..=target`. If no subset can satisfy
    // that bound, keep the full selection unchanged.
    let mut apply_selected = selected.clone();
    if let Some(target) = target_faces {
        let mut shared_counts = vec![0usize; edges.len()];
        let mut total_deleted = 0usize;
        let mut dry_used = vec![false; vertex_count];
        for (edge_index, &key) in edges.iter().enumerate() {
            if !selected[edge_index] {
                continue;
            }
            let e0 = (key >> 32) as u32;
            let e1 = (key & 0xffff_ffff) as u32;
            let (e0i, e1i) = (e0 as usize, e1 as usize);
            if e0 == e1 || dry_used[e0i] || dry_used[e1i] {
                continue;
            }
            let (_, v_new) =
                collapse_placement(positions[e0i], positions[e1i], boundary[e0i], boundary[e1i]);
            if !v_new.iter().all(|value| value.is_finite()) {
                continue;
            }
            dry_used[e0i] = true;
            dry_used[e1i] = true;
            let shared = vert2face[offsets[e0i] as usize..offsets[e0i + 1] as usize]
                .iter()
                .filter(|&&face_id| face_contains(faces[face_id as usize], e1))
                .count();
            shared_counts[edge_index] = shared;
            total_deleted += shared;
        }
        if total_deleted >= faces.len() {
            let mut remaining = faces.len();
            let mut keep = vec![false; edges.len()];
            let mut subset_used = vec![false; vertex_count];
            for (edge_index, &key) in edges.iter().enumerate() {
                if !selected[edge_index] {
                    continue;
                }
                let e0 = (key >> 32) as u32;
                let e1 = (key & 0xffff_ffff) as u32;
                let (e0i, e1i) = (e0 as usize, e1 as usize);
                if e0 == e1 || subset_used[e0i] || subset_used[e1i] {
                    continue;
                }
                let (_, v_new) = collapse_placement(
                    positions[e0i],
                    positions[e1i],
                    boundary[e0i],
                    boundary[e1i],
                );
                if !v_new.iter().all(|value| value.is_finite()) {
                    continue;
                }
                if remaining <= target {
                    break;
                }
                let shared = shared_counts[edge_index];
                if shared < remaining {
                    keep[edge_index] = true;
                    remaining -= shared;
                    subset_used[e0i] = true;
                    subset_used[e1i] = true;
                }
            }
            if (1..=target).contains(&remaining) {
                apply_selected = keep;
            }
        }
    }

    // ---- apply the (vertex-disjoint) collapses ----------------------------
    let mut used = vec![false; vertex_count];
    let mut redirect = vec![u32::MAX; vertex_count];
    let mut updated_positions = positions.to_vec();
    let mut updated_origins = origins.to_vec();
    let mut collapsed = 0usize;

    // Track whether a collapse stole the boundary endpoint's position so the
    // remap keeps pointing at the origin whose position was retained.
    for (edge_index, &key) in edges.iter().enumerate() {
        if !apply_selected[edge_index] {
            continue;
        }
        let e0 = (key >> 32) as u32;
        let e1 = (key & 0xffff_ffff) as u32;
        let (e0i, e1i) = (e0 as usize, e1 as usize);
        if e0 == e1 || used[e0i] || used[e1i] {
            continue;
        }
        let p0 = positions[e0i];
        let p1 = positions[e1i];
        let b0 = boundary[e0i];
        let b1 = boundary[e1i];
        let (w0, v_new) = collapse_placement(p0, p1, b0, b1);
        if !v_new.iter().all(|value| value.is_finite()) {
            continue;
        }
        used[e0i] = true;
        used[e1i] = true;
        redirect[e1i] = e0;
        updated_positions[e0i] = v_new;
        if w0 == 0.0 {
            updated_origins[e0i] = origins[e1i];
        }
        collapsed += 1;
    }

    if collapsed == 0 {
        return PassOutput {
            positions: positions.to_vec(),
            origins: origins.to_vec(),
            faces: faces.to_vec(),
            collapsed: 0,
        };
    }

    // Compact vertices in ascending old-index order (reference compress order).
    let mut new_id = vec![u32::MAX; vertex_count];
    let mut out_positions: Vec<[f32; 3]> = Vec::with_capacity(vertex_count - collapsed);
    let mut out_origins: Vec<u32> = Vec::with_capacity(vertex_count - collapsed);
    for v in 0..vertex_count {
        if redirect[v] == u32::MAX {
            new_id[v] = out_positions.len() as u32;
            out_positions.push(updated_positions[v]);
            out_origins.push(updated_origins[v]);
        }
    }
    for v in 0..vertex_count {
        if redirect[v] != u32::MAX {
            let target = redirect[v] as usize;
            new_id[v] = new_id[target];
        }
    }

    let mut out_faces: Vec<[u32; 3]> = Vec::with_capacity(faces.len());
    for f in faces {
        let a = new_id[f[0] as usize];
        let b = new_id[f[1] as usize];
        let c = new_id[f[2] as usize];
        if a == b || b == c || a == c {
            continue;
        }
        out_faces.push([a, b, c]);
    }

    PassOutput {
        positions: out_positions,
        origins: out_origins,
        faces: out_faces,
        collapsed,
    }
}

#[cfg(test)]
mod tests;
