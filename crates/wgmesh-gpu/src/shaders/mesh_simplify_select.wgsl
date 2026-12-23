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
    edge_count: u32,
    lambda_edge_length: f32,
    lambda_skinny: f32,
    threshold: f32,
    _pad: u32,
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

fn simpl_finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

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
fn vertex_min_pack(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let vertex = global_id.x;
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
fn propagate_face_min(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let face_id = global_id.x;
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
fn edge_select(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let edge_id = global_id.x;
    if (edge_id >= params.n) {
        return;
    }
    let cost = edge_costs[edge_id];
    if (!(cost <= params.threshold)) {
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
    } else {
        selected_edges[edge_id] = 0u;
    }
}

@compute @workgroup_size(64)
fn apply_collapse(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let edge_id = global_id.x;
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
    let p0 = positions[e0].xyz;
    let p1 = positions[e1].xyz;
    let b0 = boundary_vertex[e0] != 0u;
    let b1 = boundary_vertex[e1] != 0u;
    var w0 = 0.5;
    if (b0 && !b1) {
        w0 = 1.0;
    } else if (!b0 && b1) {
        w0 = 0.0;
    }
    let v_new = vec3<f32>(
        p0.x * w0 + p1.x * (1.0 - w0),
        p0.y * w0 + p1.y * (1.0 - w0),
        p0.z * w0 + p1.z * (1.0 - w0)
    );
    if (!(simpl_finite(v_new.x) && simpl_finite(v_new.y) && simpl_finite(v_new.z))) {
        return;
    }
    removed_vertices[e1] = 1u;
    redirect_vertices[e1] = e0;
    moved_vertices[e0] = 1u;
    updated_positions[e0] = vec4<f32>(v_new.x, v_new.y, v_new.z, 0.0);
}
