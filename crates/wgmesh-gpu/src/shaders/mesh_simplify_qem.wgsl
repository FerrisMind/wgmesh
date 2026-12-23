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
// All loops are fixed-order; no floating-point atomics are used. The only
// integer atomic counts unique edge face occurrences.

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

fn simpl_finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn simpl_vec3_finite(value: vec3<f32>) -> bool {
    return simpl_finite(value.x) && simpl_finite(value.y) && simpl_finite(value.z);
}

fn simpl_cross(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

fn simpl_norm2(a: vec3<f32>) -> f32 {
    return a.x * a.x + a.y * a.y + a.z * a.z;
}

fn simpl_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    return vec2<f32>(s, err);
}

fn simpl_split(a: f32) -> vec2<f32> {
    let c = 4097.0 * a;
    let hi = c - (c - a);
    return vec2<f32>(hi, a - hi);
}

fn simpl_two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let sa = simpl_split(a);
    let sb = simpl_split(b);
    let err = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
    return vec2<f32>(p, err);
}

fn simpl_df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = simpl_two_sum(a.x, b.x);
    let t = simpl_two_sum(a.y, b.y);
    let c = simpl_two_sum(s.y, t.x);
    let v = simpl_two_sum(s.x, c.x);
    let low = simpl_two_sum(c.y, t.y);
    let w = simpl_two_sum(v.y, low.x);
    let total = simpl_two_sum(w.x, low.y);
    return simpl_two_sum(v.x, total.x + total.y);
}

fn simpl_df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return simpl_df_add(a, vec2<f32>(-b.x, -b.y));
}

fn simpl_df_gt(a: vec2<f32>, b: vec2<f32>) -> bool {
    let d = simpl_df_sub(a, b);
    return d.x > 0.0 || (d.x == 0.0 && d.y > 0.0);
}

fn simpl_next_up_positive(v: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) + 1u);
}

fn simpl_next_down_positive(v: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) - 1u);
}

// Exact square of the midpoint between two adjacent positive normal f32
// values `a < b`: (a + b)^2 / 4 = a*b + ((b - a) / 2)^2. Returned as a
// double-float pair `(hi, lo)` so rounding decisions can be exact.
fn simpl_midpoint_sq(a: f32, b: f32) -> vec2<f32> {
    let h = (b - a) * 0.5;
    let prod = simpl_two_prod(a, b);
    return simpl_df_add(prod, vec2<f32>(h * h, 0.0));
}

// Correctly rounded `sqrt(x)` for positive finite `x`. The device sqrt can be
// off by an ULP, and tiny face-normal roundoff differences flip near-zero QEM
// cancellation costs, so refine with an exact residual and an exact
// midpoint-rounded correction. `x` is scaled into [1, 4) so the double-float
// products cannot overflow or underflow; the result is scaled back exactly by
// a power of two.
fn simpl_sqrt_corrected(x: f32) -> f32 {
    var scaled_x = x;
    var exp_adj = 0i;
    let bits = bitcast<u32>(scaled_x);
    if ((bits & 0x7f800000u) == 0u) {
        scaled_x = scaled_x * 16777216.0;
        exp_adj = -12i;
    }
    let norm_bits = bitcast<u32>(scaled_x);
    let e = i32((norm_bits >> 23u) & 0xffu) - 127i;
    let odd = e & 1i;
    let k = (e - odd) / 2i;
    let scale_exp = odd - e;
    let scale_bits = u32(scale_exp + 127i) << 23u;
    let scaled = scaled_x * bitcast<f32>(scale_bits);
    let scaled_df = vec2<f32>(scaled, 0.0);

    var s = sqrt(scaled);
    let square = simpl_two_prod(s, s);
    let residual = simpl_df_sub(scaled_df, square);
    s = s + residual.x / (2.0 * s);

    for (var iter = 0u; iter < 4u; iter = iter + 1u) {
        let up = simpl_next_up_positive(s);
        if (simpl_df_gt(scaled_df, simpl_midpoint_sq(s, up))) {
            s = up;
            continue;
        }
        let down = simpl_next_down_positive(s);
        if (simpl_df_gt(simpl_midpoint_sq(down, s), scaled_df)) {
            s = down;
            continue;
        }
        break;
    }

    let total_exp = k + exp_adj;
    let out_scale_bits = u32(total_exp + 127i) << 23u;
    return s * bitcast<f32>(out_scale_bits);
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
) -> IncidentResult {
    let f = faces[tri];
    if (f.x == other_v || f.y == other_v || f.z == other_v) {
        return IncidentResult(true, 0.0, 0u);
    }
    let a = positions[f.x].xyz;
    let b = positions[f.y].xyz;
    let c = positions[f.z].xyz;
    let old_normal = simpl_cross(b - a, c - a);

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
    let new_e1 = nb - na;
    let new_e2 = nc - na;
    let new_normal = simpl_cross(new_e1, new_e2);
    let old_dot_new =
        old_normal.x * new_normal.x +
        old_normal.y * new_normal.y +
        old_normal.z * new_normal.z;
    if (old_dot_new < 0.0) {
        return IncidentResult(false, 0.0, 0u);
    }
    let new_e0 = nc - nb;
    var denom = simpl_norm2(new_e0) + simpl_norm2(new_e1) + simpl_norm2(new_e2);
    if (denom < 1e-12) {
        denom = 1e-12;
    }
    let new_area = 0.5 * sqrt(simpl_norm2(new_normal));
    let shape = 4.0 * sqrt(3.0) * new_area / denom;
    let term = 1.0 - clamp(shape, 0.0, 1.0);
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
// separate dispatch and refines the device sqrt with one Newton step so the
// rounded `sqrt(len_sq)` matches the CPU reference bit-for-bit before the
// reciprocal and component scaling are rounded.
@compute @workgroup_size(64)
fn build_face_planes(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let face_id = global_id.x;
    if (face_id >= params.face_count) {
        return;
    }
    let f = faces[face_id];
    let a = positions[f.x].xyz;
    let b = positions[f.y].xyz;
    let c = positions[f.z].xyz;
    let raw = simpl_cross(b - a, c - a);
    let len_sq = simpl_norm2(raw);
    if (len_sq > 0.0 && simpl_finite(len_sq)) {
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
    let p = face_planes[face_id];
    if (!(simpl_vec3_finite(p.xyz) && simpl_finite(p.w))) {
        return;
    }
    let s = simpl_sqrt_corrected(p.w);
    let inv = 1.0 / s;
    let normal = vec3<f32>(p.x * inv, p.y * inv, p.z * inv);
    let f = faces[face_id];
    let a = positions[f.x].xyz;
    let d = -(normal.x * a.x + normal.y * a.y + normal.z * a.z);
    face_planes[face_id] = vec4<f32>(normal.x, normal.y, normal.z, d);
}

@compute @workgroup_size(64)
fn vertex_quadrics(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let vertex = global_id.x;
    if (vertex >= params.vertex_count) {
        return;
    }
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
        q0 = q0 + a * a;
        q1 = q1 + a * b;
        q2 = q2 + a * c;
        q3 = q3 + a * d;
        q4 = q4 + b * b;
        q5 = q5 + b * c;
        q6 = q6 + b * d;
        q7 = q7 + c * c;
        q8 = q8 + c * d;
        q9 = q9 + d * d;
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

@compute @workgroup_size(64)
fn edge_cost(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let edge_id = global_id.x;
    if (edge_id >= params.n) {
        return;
    }
    let e0 = edge_endpoints[edge_id * 2u];
    let e1 = edge_endpoints[edge_id * 2u + 1u];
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

    let base0 = e0 * 10u;
    let base1 = e1 * 10u;
    let q0 = quadrics[base0] + quadrics[base1];
    let q1 = quadrics[base0 + 1u] + quadrics[base1 + 1u];
    let q2 = quadrics[base0 + 2u] + quadrics[base1 + 2u];
    let q3 = quadrics[base0 + 3u] + quadrics[base1 + 3u];
    let q4 = quadrics[base0 + 4u] + quadrics[base1 + 4u];
    let q5 = quadrics[base0 + 5u] + quadrics[base1 + 5u];
    let q6 = quadrics[base0 + 6u] + quadrics[base1 + 6u];
    let q7 = quadrics[base0 + 7u] + quadrics[base1 + 7u];
    let q8 = quadrics[base0 + 8u] + quadrics[base1 + 8u];
    let q9 = quadrics[base0 + 9u] + quadrics[base1 + 9u];
    let x = v_new.x;
    let y = v_new.y;
    let z = v_new.z;
    var cost =
        q0 * x * x +
        2.0 * q1 * x * y +
        2.0 * q2 * x * z +
        2.0 * q3 * x +
        q4 * y * y +
        2.0 * q5 * y * z +
        2.0 * q6 * y +
        q7 * z * z +
        2.0 * q8 * z +
        q9;
    let edge_length2 = simpl_norm2(p1 - p0);
    cost = cost + params.lambda_edge_length * edge_length2;

    var skinny = 0.0;
    var num_tri = 0u;
    var ok = true;
    let start0 = vert2face_offsets[e0];
    let end0 = vert2face_offsets[e0 + 1u];
    var index = start0;
    loop {
        if (index >= end0) {
            break;
        }
        let result = simpl_incident_triangle(vert2face_indices[index], e0, e1, v_new);
        if (!result.ok) {
            ok = false;
            break;
        }
        skinny = skinny + result.skinny;
        num_tri = num_tri + result.count;
        index = index + 1u;
    }
    if (ok) {
        let start1 = vert2face_offsets[e1];
        let end1 = vert2face_offsets[e1 + 1u];
        var index1 = start1;
        loop {
            if (index1 >= end1) {
                break;
            }
            let result = simpl_incident_triangle(vert2face_indices[index1], e1, e0, v_new);
            if (!result.ok) {
                ok = false;
                break;
            }
            skinny = skinny + result.skinny;
            num_tri = num_tri + result.count;
            index1 = index1 + 1u;
        }
    }
    let infinity = bitcast<f32>(0x7f800000u);
    if (!ok) {
        edge_costs[edge_id] = infinity;
        return;
    }
    if (num_tri > 0u) {
        skinny = skinny / f32(num_tri);
    }
    cost = cost + params.lambda_skinny * skinny * edge_length2;
    if (!simpl_finite(cost)) {
        edge_costs[edge_id] = infinity;
    } else {
        edge_costs[edge_id] = cost;
    }
}
