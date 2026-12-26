// Deterministic face barrier, edge selection and collapse application.
//
// The CPU reference packs `(cost_bits, edge_id)` into a single `u64` key and
// propagates the lexicographic minimum to every face incident to either edge
// endpoint. WGSL has no `u64`, so every comparison uses explicit two-word
// lexicographic order over `(cost_bits, edge_id)`.
//
// Selection accepts an edge only when:
// - `cost <= threshold` (which also rejects NaN/INF), and
// - every face incident to either endpoint propagates exactly the same
//   `(cost_bits, edge_id)` pair.
//
// The barrier makes selected edges vertex-disjoint, so the collapse apply
// kernel runs one invocation per selected edge without conflict.

struct SimplifyParams {
    n: u32,
    vertex_count: u32,
    face_count: u32,
    target_faces: u32,
    lambda_edge_length: f32,
    lambda_skinny: f32,
    threshold: f32,
    exact_zero: u32,
};

@group(0) @binding(0) var<uniform> params: SimplifyParams;

@group(0) @binding(1) var<storage, read> vert2face_offsets: array<u32>;
@group(0) @binding(2) var<storage, read> vert2face_indices: array<u32>;
@group(0) @binding(3) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> face2edge: array<u32>;
@group(0) @binding(5) var<storage, read> edge_endpoints: array<u32>;
@group(0) @binding(6) var<storage, read> edge_costs: array<f32>;
@group(0) @binding(7) var<storage, read_write> vertex_min_pairs: array<u32>;
@group(0) @binding(8) var<storage, read_write> face_propagated: array<u32>;
@group(0) @binding(9) var<storage, read_write> selected_edges: array<u32>;
@group(0) @binding(10) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> boundary_vertex: array<u32>;
@group(0) @binding(12) var<storage, read_write> updated_positions: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read_write> removed_vertices: array<u32>;
@group(0) @binding(14) var<storage, read_write> moved_vertices: array<u32>;
@group(0) @binding(15) var<storage, read_write> redirect_vertices: array<u32>;

// Positive-target fallback state: slot 0 is the sum of shared faces deleted
// by all selected edges in the current pass. `edge_fallback` rewrites
// `selected_edges` to the deterministic ascending-id prefix when applying the
// full selection would delete every remaining face.
@group(0) @binding(16) var<storage, read_write> fallback_state: array<atomic<u32>>;
@group(0) @binding(17) var<storage, read> edge_face_counts_read: array<u32>;

struct PackedEdge {
    cost_bits: u32,
    edge_id: u32,
};

fn simpl_pair_less(a: PackedEdge, b: PackedEdge) -> bool {
    if (a.cost_bits != b.cost_bits) {
        return a.cost_bits < b.cost_bits;
    }
    return a.edge_id < b.edge_id;
}

fn simpl_pair_min(a: PackedEdge, b: PackedEdge) -> PackedEdge {
    if (simpl_pair_less(a, b)) {
        return a;
    }
    return b;
}

@compute @workgroup_size(64)
fn vertex_min_pack(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.n) {
        return;
    }
    var best = PackedEdge(0xffffffffu, 0xffffffffu);
    let start = vert2face_offsets[vertex];
    let end = vert2face_offsets[vertex + 1u];
    var index = start;
    loop {
        if (index >= end) {
            break;
        }
        let face_id = vert2face_indices[index];
        var corner = 0u;
        loop {
            if (corner >= 3u) {
                break;
            }
            let edge_id = face2edge[face_id * 3u + corner];
            let e0 = edge_endpoints[edge_id * 2u];
            let e1 = edge_endpoints[edge_id * 2u + 1u];
            if (e0 == vertex || e1 == vertex) {
                let candidate = PackedEdge(bitcast<u32>(edge_costs[edge_id]), edge_id);
                if (simpl_pair_less(candidate, best)) {
                    best = candidate;
                }
            }
            corner = corner + 1u;
        }
        index = index + 1u;
    }
    vertex_min_pairs[vertex * 2u] = best.cost_bits;
    vertex_min_pairs[vertex * 2u + 1u] = best.edge_id;
}

@compute @workgroup_size(64)
fn propagate_face_min(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id == 0u) {
        atomicStore(&fallback_state[0], 0u);
    }
    if (face_id >= params.n) {
        return;
    }
    let f = faces[face_id];
    let p0 = PackedEdge(
        vertex_min_pairs[f.x * 2u],
        vertex_min_pairs[f.x * 2u + 1u],
    );
    let p1 = PackedEdge(
        vertex_min_pairs[f.y * 2u],
        vertex_min_pairs[f.y * 2u + 1u],
    );
    let p2 = PackedEdge(
        vertex_min_pairs[f.z * 2u],
        vertex_min_pairs[f.z * 2u + 1u],
    );
    let best = simpl_pair_min(simpl_pair_min(p0, p1), p2);
    face_propagated[face_id * 2u] = best.cost_bits;
    face_propagated[face_id * 2u + 1u] = best.edge_id;
}

@compute @workgroup_size(64)
fn edge_select(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let edge_id = global_id.x + global_id.y * grid.x * 64u;
    if (edge_id >= params.n) {
        return;
    }
    let cost = edge_costs[edge_id];
    if (!simpl_le(cost, params.threshold)) {
        selected_edges[edge_id] = 0u;
        return;
    }
    let cost_bits = bitcast<u32>(cost);
    let e0 = edge_endpoints[edge_id * 2u];
    let e1 = edge_endpoints[edge_id * 2u + 1u];
    var ok = true;

    let start0 = vert2face_offsets[e0];
    let end0 = vert2face_offsets[e0 + 1u];
    var index0 = start0;
    loop {
        if (index0 >= end0) {
            break;
        }
        let face_id = vert2face_indices[index0];
        if (face_propagated[face_id * 2u] != cost_bits ||
            face_propagated[face_id * 2u + 1u] != edge_id) {
            ok = false;
            break;
        }
        index0 = index0 + 1u;
    }
    if (ok) {
        let start1 = vert2face_offsets[e1];
        let end1 = vert2face_offsets[e1 + 1u];
        var index1 = start1;
        loop {
            if (index1 >= end1) {
                break;
            }
            let face_id = vert2face_indices[index1];
            if (face_propagated[face_id * 2u] != cost_bits ||
                face_propagated[face_id * 2u + 1u] != edge_id) {
                ok = false;
                break;
            }
            index1 = index1 + 1u;
        }
    }
    if (ok) {
        selected_edges[edge_id] = 1u;
        atomicAdd(&fallback_state[0], edge_face_counts_read[edge_id]);
    } else {
        selected_edges[edge_id] = 0u;
    }
}

// Matches the CPU positive-target extension (`simplify_pass_with_target`):
// selected edges are vertex-disjoint, so each selected edge deletes exactly
// `edge_face_counts[edge_id]` faces. If deleting all selected edges would
// remove every remaining face, keep the deterministic ascending-edge-id
// subset that leaves `1..=target` faces; otherwise leave selection unchanged.
@compute @workgroup_size(64)
fn edge_fallback(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if (global_id.x != 0u) {
        return;
    }
    let total = atomicLoad(&fallback_state[0]);
    if (total < params.face_count) {
        return;
    }
    let target_count = params.target_faces;
    var remaining = params.face_count;
    var i = 0u;
    loop {
        if (i >= params.n || remaining <= target_count) {
            break;
        }
        if (selected_edges[i] != 0u) {
            let shared_faces = edge_face_counts_read[i];
            if (shared_faces < remaining) {
                remaining = remaining - shared_faces;
            }
        }
        i = i + 1u;
    }
    if (remaining < 1u || remaining > target_count) {
        return;
    }
    var remaining2 = params.face_count;
    var j = 0u;
    loop {
        if (j >= params.n) {
            break;
        }
        if (selected_edges[j] != 0u) {
            var keep = 0u;
            if (remaining2 > target_count) {
                let shared_faces = edge_face_counts_read[j];
                if (shared_faces < remaining2) {
                    keep = 1u;
                    remaining2 = remaining2 - shared_faces;
                }
            }
            selected_edges[j] = keep;
        }
        j = j + 1u;
    }
}

@compute @workgroup_size(64)
fn apply_collapse(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let edge_id = global_id.x + global_id.y * grid.x * 64u;
    if (edge_id >= params.n) {
        return;
    }
    if (selected_edges[edge_id] == 0u) {
        return;
    }
    let e0 = edge_endpoints[edge_id * 2u];
    let e1 = edge_endpoints[edge_id * 2u + 1u];
    if (e0 == e1) {
        return;
    }
    let zero = params.exact_zero;
    let p0 = positions[e0].xyz;
    let p1 = positions[e1].xyz;
    let b0 = boundary_vertex[e0] != 0u;
    let b1 = boundary_vertex[e1] != 0u;
    let v_new = simpl_collapse_placement(p0, p1, b0, b1, zero);
    if (!(xm_is_finite(v_new.x) && xm_is_finite(v_new.y) && xm_is_finite(v_new.z))) {
        return;
    }
    removed_vertices[e1] = 1u;
    redirect_vertices[e1] = e0;
    moved_vertices[e0] = 1u;
    updated_positions[e0] = vec4<f32>(v_new.x, v_new.y, v_new.z, 0.0);
}
