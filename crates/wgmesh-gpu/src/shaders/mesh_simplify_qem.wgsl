// Deterministic QEM face planes, per-vertex quadrics and per-edge collapse
// costs for the GPU simplifier.
//
// Semantics mirror the CPU reference (`wgmesh-cpu::qem`):
// - a face plane is `n = normalize(cross(b - a, c - a))`, `d = -n . a`;
//   zero or non-finite crosses store all-NaN planes so incident quadrics are
//   poisoned and their edge costs become non-finite;
// - each vertex quadric sums the 10 upper-triangle coefficients over its
//   incident faces in canonical ascending face id order (CSR row order);
// - edge cost is `QEM(midpoint or kept boundary endpoint)
//   + lambda_edge_length * len^2 + lambda_skinny * mean_skinny * len^2`,
//   rejecting edges whose incident non-shared triangles flip normal or are
//   non-finite.
//
// All floating-point operations use the shared portable exact `xm_*` helpers
// (prepended by `simplify.rs`) in the same unfused order as the CPU reference:
// separate rounded multiply/add/subtract, exact correctly rounded sqrt and
// division, bitwise negation, and bit-key comparisons. Native device sqrt,
// division, min/max/clamp and unary negation are not used for QEM arithmetic.
// All loops are fixed-order; no floating-point atomics are used. The only
// integer atomic counts unique edge face occurrences.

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

@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> face_planes: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> vert2face_offsets: array<u32>;
@group(0) @binding(5) var<storage, read> vert2face_indices: array<u32>;
@group(0) @binding(6) var<storage, read_write> quadrics: array<f32>;
@group(0) @binding(7) var<storage, read> edge_endpoints: array<u32>;
@group(0) @binding(8) var<storage, read_write> boundary_vertex: array<u32>;
@group(0) @binding(9) var<storage, read_write> edge_costs: array<f32>;
@group(0) @binding(10) var<storage, read> face2edge: array<u32>;
@group(0) @binding(11) var<storage, read_write> edge_face_counts_atomic: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> clear_target: array<u32>;
@group(0) @binding(13) var<storage, read> edge_face_counts_read: array<u32>;
@group(0) @binding(14) var<storage, read_write> edge_skinny: array<f32>;

fn simpl_vec3_finite(value: vec3<f32>) -> bool {
    return xm_is_finite(value.x) && xm_is_finite(value.y) && xm_is_finite(value.z);
}

// The helpers below drive fixed 3-element loops with a runtime trip count
// derived from the runtime zero word. This keeps one exact call site per
// operation instead of duplicating the exact integer fallbacks across
// components, which otherwise makes device shader compilation very slow.
fn simpl_sub3(a: vec3<f32>, b: vec3<f32>, z: u32) -> vec3<f32> {
    let av = array<f32, 3>(a.x, a.y, a.z);
    let bv = array<f32, 3>(b.x, b.y, b.z);
    var out = array<f32, 3>(0.0, 0.0, 0.0);
    let count = z + 3u;
    for (var i = 0u; i < count; i = i + 1u) {
        out[i] = xm_sub(av[i], bv[i], z);
    }
    return vec3<f32>(out[0], out[1], out[2]);
}

fn simpl_cross(a: vec3<f32>, b: vec3<f32>, z: u32) -> vec3<f32> {
    let av = array<f32, 3>(a.x, a.y, a.z);
    let bv = array<f32, 3>(b.x, b.y, b.z);
    var out = array<f32, 3>(0.0, 0.0, 0.0);
    let count = z + 3u;
    for (var i = 0u; i < count; i = i + 1u) {
        let i1 = (i + 1u) % 3u;
        let i2 = (i + 2u) % 3u;
        out[i] = xm_sub(
            xm_mul(av[i1], bv[i2], z),
            xm_mul(av[i2], bv[i1], z),
            z
        );
    }
    return vec3<f32>(out[0], out[1], out[2]);
}

// Left-associative dot product matching CPU `a[0]*b[0] + a[1]*b[1] + a[2]*b[2]`.
fn simpl_dot(a: vec3<f32>, b: vec3<f32>, z: u32) -> f32 {
    let av = array<f32, 3>(a.x, a.y, a.z);
    let bv = array<f32, 3>(b.x, b.y, b.z);
    var acc = 0.0;
    let count = z + 3u;
    for (var i = 0u; i < count; i = i + 1u) {
        let term = xm_mul(av[i], bv[i], z);
        if (i == 0u) {
            acc = term;
        } else {
            acc = xm_add(acc, term, z);
        }
    }
    return acc;
}

fn simpl_norm2(a: vec3<f32>, z: u32) -> f32 {
    return simpl_dot(a, a, z);
}

struct IncidentResult {
    ok: bool,
    skinny: f32,
    count: u32,
};

// Evaluate one incident triangle of an edge collapse. `keep_v` is the endpoint
// retained at `v_new`, `other_v` is the removed endpoint. Triangles containing
// the removed endpoint disappear with the collapse and contribute nothing.
fn simpl_incident_triangle(
    tri: u32,
    keep_v: u32,
    other_v: u32,
    v_new: vec3<f32>,
    zero: u32,
) -> IncidentResult {
    let f = faces[tri];
    if (f.x == other_v || f.y == other_v || f.z == other_v) {
        return IncidentResult(true, 0.0, 0u);
    }
    let a = positions[f.x].xyz;
    let b = positions[f.y].xyz;
    let c = positions[f.z].xyz;
    let old_normal = simpl_cross(
        simpl_sub3(b, a, zero),
        simpl_sub3(c, a, zero),
        zero
    );

    var na = a;
    var nb = b;
    var nc = c;
    if (f.x == keep_v) {
        na = v_new;
    }
    if (f.y == keep_v) {
        nb = v_new;
    }
    if (f.z == keep_v) {
        nc = v_new;
    }
    let new_e1 = simpl_sub3(nb, na, zero);
    let new_e2 = simpl_sub3(nc, na, zero);
    let new_normal = simpl_cross(new_e1, new_e2, zero);
    let old_dot_new = simpl_dot(old_normal, new_normal, zero);
    if (simpl_lt(old_dot_new, 0.0)) {
        return IncidentResult(false, 0.0, 0u);
    }
    let new_e0 = simpl_sub3(nc, nb, zero);
    let edge_vecs = array<vec3<f32>, 3>(new_e0, new_e1, new_e2);
    var denom = 0.0;
    let count3 = zero + 3u;
    for (var i = 0u; i < count3; i = i + 1u) {
        let n = simpl_norm2(edge_vecs[i], zero);
        if (i == 0u) {
            denom = n;
        } else {
            denom = xm_add(denom, n, zero);
        }
    }
    // Exact f32 bit pattern of `1e-12` matching the CPU reference.
    let denom_floor = bitcast<f32>(0x2b8cbcccu);
    if (simpl_lt(denom, denom_floor)) {
        denom = denom_floor;
    }
    let new_area = xm_mul(0.5, xm_sqrt(simpl_norm2(new_normal, zero), zero), zero);
    // Correctly rounded f32 sqrt(3.0) = 0x3fddb3d7 (CPU constant-folded).
    let sqrt_three = bitcast<f32>(0x3fddb3d7u);
    let shape = xm_div(
        xm_mul(xm_mul(4.0, sqrt_three, zero), new_area, zero),
        denom,
        zero
    );
    let term = xm_sub(1.0, simpl_clamp01(shape), zero);
    return IncidentResult(true, term, 1u);
}

@compute @workgroup_size(64)
fn clear_u32(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.n) {
        return;
    }
    clear_target[index] = 0u;
}

// Store the raw face normal in xyz and `len_sq` in w. Normalization is a
// separate dispatch so the exact sqrt/reciprocal/component scaling below
// matches the CPU reference bit-for-bit.
@compute @workgroup_size(64)
fn build_face_planes(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let face_id = global_id.x;
    if (face_id >= params.face_count) {
        return;
    }
    let zero = params.exact_zero;
    let f = faces[face_id];
    let a = positions[f.x].xyz;
    let b = positions[f.y].xyz;
    let c = positions[f.z].xyz;
    let raw = simpl_cross(
        simpl_sub3(b, a, zero),
        simpl_sub3(c, a, zero),
        zero
    );
    let len_sq = simpl_norm2(raw, zero);
    if (simpl_gt(len_sq, 0.0) && xm_is_finite(len_sq)) {
        face_planes[face_id] = vec4<f32>(raw.x, raw.y, raw.z, len_sq);
    } else {
        let poison = bitcast<f32>(0x7fc00000u);
        face_planes[face_id] = vec4<f32>(poison, poison, poison, poison);
    }
}

@compute @workgroup_size(64)
fn normalize_face_planes(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let face_id = global_id.x;
    if (face_id >= params.face_count) {
        return;
    }
    let zero = params.exact_zero;
    let p = face_planes[face_id];
    if (!(simpl_vec3_finite(p.xyz) && xm_is_finite(p.w))) {
        return;
    }
    let s = xm_sqrt(p.w, zero);
    let inv = xm_div(1.0, s, zero);
    let normal = vec3<f32>(
        xm_mul(p.x, inv, zero),
        xm_mul(p.y, inv, zero),
        xm_mul(p.z, inv, zero)
    );
    let f = faces[face_id];
    let a = positions[f.x].xyz;
    let d = xm_bneg(simpl_dot(normal, a, zero));
    face_planes[face_id] = vec4<f32>(normal.x, normal.y, normal.z, d);
}

@compute @workgroup_size(64)
fn vertex_quadrics(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let vertex = global_id.x;
    if (vertex >= params.vertex_count) {
        return;
    }
    let zero = params.exact_zero;
    var q0 = 0.0;
    var q1 = 0.0;
    var q2 = 0.0;
    var q3 = 0.0;
    var q4 = 0.0;
    var q5 = 0.0;
    var q6 = 0.0;
    var q7 = 0.0;
    var q8 = 0.0;
    var q9 = 0.0;
    let start = vert2face_offsets[vertex];
    let end = vert2face_offsets[vertex + 1u];
    var index = start;
    loop {
        if (index >= end) {
            break;
        }
        let face_id = vert2face_indices[index];
        let p = face_planes[face_id];
        let a = p.x;
        let b = p.y;
        let c = p.z;
        let d = p.w;
        q0 = xm_add(q0, xm_mul(a, a, zero), zero);
        q1 = xm_add(q1, xm_mul(a, b, zero), zero);
        q2 = xm_add(q2, xm_mul(a, c, zero), zero);
        q3 = xm_add(q3, xm_mul(a, d, zero), zero);
        q4 = xm_add(q4, xm_mul(b, b, zero), zero);
        q5 = xm_add(q5, xm_mul(b, c, zero), zero);
        q6 = xm_add(q6, xm_mul(b, d, zero), zero);
        q7 = xm_add(q7, xm_mul(c, c, zero), zero);
        q8 = xm_add(q8, xm_mul(c, d, zero), zero);
        q9 = xm_add(q9, xm_mul(d, d, zero), zero);
        index = index + 1u;
    }
    let base = vertex * 10u;
    quadrics[base] = q0;
    quadrics[base + 1u] = q1;
    quadrics[base + 2u] = q2;
    quadrics[base + 3u] = q3;
    quadrics[base + 4u] = q4;
    quadrics[base + 5u] = q5;
    quadrics[base + 6u] = q6;
    quadrics[base + 7u] = q7;
    quadrics[base + 8u] = q8;
    quadrics[base + 9u] = q9;
}

@compute @workgroup_size(64)
fn count_edge_faces(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let slot = global_id.x;
    if (slot >= params.n) {
        return;
    }
    let edge_id = face2edge[slot];
    atomicAdd(&edge_face_counts_atomic[edge_id], 1u);
}

// A vertex is a boundary vertex when any edge incident to it is used by
// exactly one face. Walk the ascending vertex-to-face row and inspect the
// three edge slots of each incident face, keeping only edges touching the
// vertex.
@compute @workgroup_size(64)
fn vertex_boundary_flags(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let vertex = global_id.x;
    if (vertex >= params.vertex_count) {
        return;
    }
    var is_boundary = 0u;
    let start = vert2face_offsets[vertex];
    let end = vert2face_offsets[vertex + 1u];
    var index = start;
    loop {
        if (index >= end || is_boundary != 0u) {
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
            if ((e0 == vertex || e1 == vertex) && edge_face_counts_read[edge_id] == 1u) {
                is_boundary = 1u;
            }
            corner = corner + 1u;
        }
        index = index + 1u;
    }
    boundary_vertex[vertex] = is_boundary;
}

// Accumulate the mean skinny term for each edge. This is a separate dispatch
// from `edge_cost` so each kernel's exact-arithmetic call graph stays small
// (device shader compilers otherwise take minutes on one large kernel).
// `edge_skinny[2 * id]` holds the averaged skinny term and
// `edge_skinny[2 * id + 1]` holds the average count as f32 bits, or
// `0xffffffff` when an incident triangle flipped its normal.
@compute @workgroup_size(64)
fn edge_incident(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let edge_id = global_id.x;
    if (edge_id >= params.n) {
        return;
    }
    let zero = params.exact_zero;
    let e0 = edge_endpoints[edge_id * 2u];
    let e1 = edge_endpoints[edge_id * 2u + 1u];
    let p0 = positions[e0].xyz;
    let p1 = positions[e1].xyz;
    let b0 = boundary_vertex[e0] != 0u;
    let b1 = boundary_vertex[e1] != 0u;
    let v_new = simpl_collapse_placement(p0, p1, b0, b1, zero);

    var skinny = 0.0;
    var num_tri = 0u;
    var ok = true;
    var use_e1 = false;
    var index = vert2face_offsets[e0];
    var limit = vert2face_offsets[e0 + 1u];
    loop {
        if (index >= limit) {
            if (use_e1) {
                break;
            }
            use_e1 = true;
            index = vert2face_offsets[e1];
            limit = vert2face_offsets[e1 + 1u];
            continue;
        }
        var keep_v = e0;
        var other_v = e1;
        if (use_e1) {
            keep_v = e1;
            other_v = e0;
        }
        let result = simpl_incident_triangle(
            vert2face_indices[index], keep_v, other_v, v_new, zero
        );
        if (!result.ok) {
            ok = false;
            break;
        }
        if (result.count != 0u) {
            skinny = xm_add(skinny, result.skinny, zero);
            num_tri = num_tri + result.count;
        }
        index = index + 1u;
    }
    var status = 0xffffffffu;
    if (ok) {
        if (num_tri > 0u) {
            skinny = xm_div(skinny, f32(num_tri), zero);
        }
        status = num_tri;
    }
    edge_skinny[edge_id * 2u] = skinny;
    edge_skinny[edge_id * 2u + 1u] = bitcast<f32>(status);
}

@compute @workgroup_size(64)
fn edge_cost(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let edge_id = global_id.x;
    if (edge_id >= params.n) {
        return;
    }
    let zero = params.exact_zero;
    let infinity = bitcast<f32>(0x7f800000u);
    let status = bitcast<u32>(edge_skinny[edge_id * 2u + 1u]);
    if (status == 0xffffffffu) {
        edge_costs[edge_id] = infinity;
        return;
    }
    let e0 = edge_endpoints[edge_id * 2u];
    let e1 = edge_endpoints[edge_id * 2u + 1u];
    let p0 = positions[e0].xyz;
    let p1 = positions[e1].xyz;
    let b0 = boundary_vertex[e0] != 0u;
    let b1 = boundary_vertex[e1] != 0u;
    let v_new = simpl_collapse_placement(p0, p1, b0, b1, zero);

    let base0 = e0 * 10u;
    let base1 = e1 * 10u;
    var q = array<f32, 10>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let count10 = zero + 10u;
    for (var i = 0u; i < count10; i = i + 1u) {
        q[i] = xm_add(quadrics[base0 + i], quadrics[base1 + i], zero);
    }
    let x = v_new.x;
    let y = v_new.y;
    let z = v_new.z;
    // Left-associative CPU order:
    // q0*x*x + 2*q1*x*y + 2*q2*x*z + 2*q3*x + q4*y*y + 2*q5*y*z
    // + 2*q6*y + q7*z*z + 2*q8*z + q9.
    var cost = 0.0;
    for (var i = 0u; i < count10; i = i + 1u) {
        var two = 1.0;
        var f1 = 1.0;
        var f2 = 1.0;
        if (i <= 3u) {
            f1 = x;
        } else if (i <= 6u) {
            f1 = y;
        } else if (i <= 8u) {
            f1 = z;
        }
        if (i == 0u) {
            f2 = x;
        } else if (i == 1u || i == 4u) {
            f2 = y;
        } else if (i == 2u || i == 5u || i == 7u) {
            f2 = z;
        }
        if (i == 1u || i == 2u || i == 3u || i == 5u || i == 6u || i == 8u) {
            two = 2.0;
        }
        let term = xm_mul(xm_mul(xm_mul(q[i], two, zero), f1, zero), f2, zero);
        if (i == 0u) {
            cost = term;
        } else {
            cost = xm_add(cost, term, zero);
        }
    }
    let edge_length2 = simpl_norm2(simpl_sub3(p1, p0, zero), zero);
    cost = xm_add(cost, xm_mul(params.lambda_edge_length, edge_length2, zero), zero);
    let skinny = edge_skinny[edge_id * 2u];
    cost = xm_add(
        cost,
        xm_mul(xm_mul(params.lambda_skinny, skinny, zero), edge_length2, zero),
        zero
    );
    if (!xm_is_finite(cost)) {
        edge_costs[edge_id] = infinity;
    } else {
        edge_costs[edge_id] = cost;
    }
}
