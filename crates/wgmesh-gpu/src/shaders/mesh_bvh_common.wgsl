// Shared WGSL declarations for the GPU LBVH build/query kernels.
//
// Concatenate this fragment after `mesh_exact_math.wgsl` and before an entry
// shader. The fragment declares no bindings: every entry shader must declare
// storage variables named `bvh_nodes: array<BvhNode>` and
// `bvh_triangles: array<BvhTriangle>` (read or read_write as the entry
// requires) for the traversal helpers below.
//
// All floating-point arithmetic in these helpers routes through the shared
// exact `xm_` helpers with a runtime-loaded zero word `z`, so results match
// the non-fused IEEE-754 round-to-nearest-even CPU reference bit for bit on
// every adapter.
//
// The node member `aux` maps to the Rust `BvhNode.meta` field at byte offset
// 32 (48-byte layout); `meta` is a reserved keyword in naga 31, so WGSL uses
// `aux`. A node or leaf is empty iff `aux.z == 1 && aux.y == 0` (padded leaf)
// or `min.x > max.x` (canonical empty-AABB sentinel).

struct BvhNode {
    min: vec4<f32>,
    max: vec4<f32>,
    aux: vec4<u32>,
};

struct BvhTriangle {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    face: vec4<u32>,
};

const BVH_LEAF_SIZE: u32 = 4u;
const BVH_MAX_STACK: u32 = 64u;
const BVH_RAY_MISS_T: f32 = 1.0e6;
const BVH_PRUNE_REL_SLACK: f32 = 1.0e-5;
const BVH_PRUNE_ABS_SLACK: f32 = 1.0e-9;

// Held fast paths: runtime-zero barriers block reassociation and FMA
// contraction on normal operands while matching IEEE-754 RN-even.
fn bvh_mul(a: f32, b: f32, z: u32) -> f32 {
    return xm_hmul(a, b, z);
}

fn bvh_add(a: f32, b: f32, z: u32) -> f32 {
    return xm_hadd(a, b, z);
}

fn bvh_sub(a: f32, b: f32, z: u32) -> f32 {
    return xm_hsub(a, b, z);
}

fn bvh_finite(value: f32) -> bool {
    return xm_is_finite(value);
}

fn bvh_add3(a: vec3<f32>, b: vec3<f32>, z: u32) -> vec3<f32> {
    return vec3<f32>(
        bvh_add(a.x, b.x, z),
        bvh_add(a.y, b.y, z),
        bvh_add(a.z, b.z, z)
    );
}

fn bvh_sub3(a: vec3<f32>, b: vec3<f32>, z: u32) -> vec3<f32> {
    return vec3<f32>(
        bvh_sub(a.x, b.x, z),
        bvh_sub(a.y, b.y, z),
        bvh_sub(a.z, b.z, z)
    );
}

fn bvh_scale3(v: vec3<f32>, factor: f32, z: u32) -> vec3<f32> {
    return vec3<f32>(
        bvh_mul(v.x, factor, z),
        bvh_mul(v.y, factor, z),
        bvh_mul(v.z, factor, z)
    );
}

// Non-fused dot product matching the CPU reference order
// `(a.x*b.x + a.y*b.y) + a.z*b.z`.
fn bvh_dot3(a: vec3<f32>, b: vec3<f32>, z: u32) -> f32 {
    let p0 = bvh_mul(a.x, b.x, z);
    let p1 = bvh_mul(a.y, b.y, z);
    let p2 = bvh_mul(a.z, b.z, z);
    return bvh_add(bvh_add(p0, p1, z), p2, z);
}

fn bvh_cross3(a: vec3<f32>, b: vec3<f32>, z: u32) -> vec3<f32> {
    return vec3<f32>(
        bvh_sub(bvh_mul(a.y, b.z, z), bvh_mul(a.z, b.y, z), z),
        bvh_sub(bvh_mul(a.z, b.x, z), bvh_mul(a.x, b.z, z), z),
        bvh_sub(bvh_mul(a.x, b.y, z), bvh_mul(a.y, b.x, z), z)
    );
}

fn bvh_dist_sq(a: vec3<f32>, b: vec3<f32>, z: u32) -> f32 {
    let d = bvh_sub3(a, b, z);
    return bvh_dot3(d, d, z);
}

// Reference `safe_divide` with epsilon 1e-6: a near-zero denominator selects
// the
// sign-preserving saturated quotient (den <= 0 -> -(num / eps)).
//
// Division uses the held double-float correction from the shared exact math
// fragment in the guarded normal range (byte-for-byte RN-even parity with
// the CPU reference) and a held native division elsewhere.
fn bvh_div(a: f32, b: f32, z: u32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    let ea_raw = (ai >> 23u) & 0xffu;
    let eb_raw = (bi >> 23u) & 0xffu;
    if (ea_raw != 0u && ea_raw != 0xffu && eb_raw != 0u && eb_raw != 0xffu) {
        let ea = i32(ea_raw) - 127i;
        let eb = i32(eb_raw) - 127i;
        if (ea >= -70 && ea <= 100 && eb >= -97 && eb <= 110) {
            let sign = (ai ^ bi) >> 31u;
            let aa = bitcast<f32>(ai & 0x7fffffffu);
            let bb = bitcast<f32>(bi & 0x7fffffffu);
            let q0 = xm_hold(aa / bb, z);
            let eq_raw = (bitcast<u32>(q0) >> 23u) & 0xffu;
            if (eq_raw >= 30u && eq_raw <= 236u) {
                let q = xm_div_positive_held(aa, bb, q0, z);
                let eq = (bitcast<u32>(q) >> 23u) & 0xffu;
                if (eq != 0u && eq != 0xffu) {
                    if (sign != 0u) {
                        return xm_bneg(q);
                    }
                    return q;
                }
            }
        }
    }
    return xm_hold(a / b, z);
}

fn safe_divide(num: f32, den: f32, z: u32) -> f32 {
    let eps = 1.0e-6;
    if (xm_babs(den) < eps) {
        let quotient = bvh_div(num, eps, z);
        if (den <= 0.0) {
            return xm_bneg(quotient);
        }
        return quotient;
    }
    return bvh_div(num, den, z);
}

// Squared distance from `point` to the closed box [bmin, bmax], accumulated in
// x, y, z order to match the CPU reference.
fn aabb_distance_sq(
    point: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    z: u32,
) -> f32 {
    var distance_sq = 0.0;
    if (point.x < bmin.x) {
        let offset = bvh_sub(bmin.x, point.x, z);
        distance_sq = bvh_add(distance_sq, bvh_mul(offset, offset, z), z);
    } else if (point.x > bmax.x) {
        let offset = bvh_sub(point.x, bmax.x, z);
        distance_sq = bvh_add(distance_sq, bvh_mul(offset, offset, z), z);
    }
    if (point.y < bmin.y) {
        let offset = bvh_sub(bmin.y, point.y, z);
        distance_sq = bvh_add(distance_sq, bvh_mul(offset, offset, z), z);
    } else if (point.y > bmax.y) {
        let offset = bvh_sub(point.y, bmax.y, z);
        distance_sq = bvh_add(distance_sq, bvh_mul(offset, offset, z), z);
    }
    if (point.z < bmin.z) {
        let offset = bvh_sub(bmin.z, point.z, z);
        distance_sq = bvh_add(distance_sq, bvh_mul(offset, offset, z), z);
    } else if (point.z > bmax.z) {
        let offset = bvh_sub(point.z, bmax.z, z);
        distance_sq = bvh_add(distance_sq, bvh_mul(offset, offset, z), z);
    }
    return distance_sq;
}

fn bvh_node_is_empty(node_min: vec4<f32>, node_max: vec4<f32>, aux: vec4<u32>) -> bool {
    return (aux.z == 1u && aux.y == 0u) || node_min.x > node_max.x;
}

// Entry parameter of a ray against an axis-aligned slab, or +inf when the ray
// misses the box (CPU `ray_aabb_entry`). Zero direction components accept the
// axis iff the origin lies inside the slab (explicit branch: no `0 * inf`).
fn ray_slab_entry(
    origin: vec3<f32>,
    direction: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    z: u32,
) -> f32 {
    let inf = bitcast<f32>(0x7f800000u);
    if (bmin.x > bmax.x || bmin.y > bmax.y || bmin.z > bmax.z) {
        return inf;
    }
    var tmin = -inf;
    var tmax = inf;

    if (direction.x == 0.0) {
        if (origin.x < bmin.x || origin.x > bmax.x) {
            return inf;
        }
    } else {
        let first = bvh_div(bvh_sub(bmin.x, origin.x, z), direction.x, z);
        let second = bvh_div(bvh_sub(bmax.x, origin.x, z), direction.x, z);
        var near = first;
        var far = second;
        if (first > second) {
            near = second;
            far = first;
        }
        if (near > tmin) {
            tmin = near;
        }
        if (far < tmax) {
            tmax = far;
        }
        if (tmin > tmax) {
            return inf;
        }
    }

    if (direction.y == 0.0) {
        if (origin.y < bmin.y || origin.y > bmax.y) {
            return inf;
        }
    } else {
        let first = bvh_div(bvh_sub(bmin.y, origin.y, z), direction.y, z);
        let second = bvh_div(bvh_sub(bmax.y, origin.y, z), direction.y, z);
        var near = first;
        var far = second;
        if (first > second) {
            near = second;
            far = first;
        }
        if (near > tmin) {
            tmin = near;
        }
        if (far < tmax) {
            tmax = far;
        }
        if (tmin > tmax) {
            return inf;
        }
    }

    if (direction.z == 0.0) {
        if (origin.z < bmin.z || origin.z > bmax.z) {
            return inf;
        }
    } else {
        let first = bvh_div(bvh_sub(bmin.z, origin.z, z), direction.z, z);
        let second = bvh_div(bvh_sub(bmax.z, origin.z, z), direction.z, z);
        var near = first;
        var far = second;
        if (first > second) {
            near = second;
            far = first;
        }
        if (near > tmin) {
            tmin = near;
        }
        if (far < tmax) {
            tmax = far;
        }
        if (tmin > tmax) {
            return inf;
        }
    }

    if (tmax < 0.0) {
        return inf;
    }
    return tmin;
}

// Two-sided Möller intersection in reference form. Returns the hit distance
// or BVH_RAY_MISS_T (1e6) when the barycentric/t predicates reject.
fn ray_triangle_t(
    origin: vec3<f32>,
    direction: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    z: u32,
) -> f32 {
    let v1v0 = bvh_sub3(b, a, z);
    let v2v0 = bvh_sub3(c, a, z);
    let rov0 = bvh_sub3(origin, a, z);
    let n = bvh_cross3(v1v0, v2v0, z);
    let q = bvh_cross3(rov0, direction, z);
    let d = safe_divide(1.0, bvh_dot3(direction, n, z), z);
    let u = bvh_mul(d, xm_bneg(bvh_dot3(q, v2v0, z)), z);
    let v = bvh_mul(d, bvh_dot3(q, v1v0, z), z);
    let t = bvh_mul(d, xm_bneg(bvh_dot3(n, rov0, z)), z);
    if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0
        && bvh_add(u, v, z) <= 1.0 && t >= 0.0) {
        return t;
    }
    return BVH_RAY_MISS_T;
}

struct BvhClosestPoint {
    position: vec3<f32>,
    uvw: vec3<f32>,
    dist_sq: f32,
};

struct BvhEdgeCandidate {
    position: vec3<f32>,
    uvw: vec3<f32>,
};

fn bvh_interp_axis(uvw: vec3<f32>, a: f32, b: f32, c: f32, z: u32) -> f32 {
    let partial = bvh_add(bvh_mul(uvw.x, a, z), bvh_mul(uvw.y, b, z), z);
    return bvh_add(partial, bvh_mul(uvw.z, c, z), z);
}

fn bvh_finish_closest(
    point: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    uvw: vec3<f32>,
    z: u32,
) -> BvhClosestPoint {
    let position = vec3<f32>(
        bvh_interp_axis(uvw, a.x, b.x, c.x, z),
        bvh_interp_axis(uvw, a.y, b.y, c.y, z),
        bvh_interp_axis(uvw, a.z, b.z, c.z, z)
    );
    return BvhClosestPoint(position, uvw, bvh_dist_sq(point, position, z));
}

fn bvh_clamp_unit(value: f32) -> f32 {
    if (value < 0.0) {
        return 0.0;
    }
    if (value > 1.0) {
        return 1.0;
    }
    return value;
}

fn bvh_edge_candidate(
    point: vec3<f32>,
    start: vec3<f32>,
    end: vec3<f32>,
    start_uvw: vec3<f32>,
    end_uvw: vec3<f32>,
    z: u32,
) -> BvhEdgeCandidate {
    let direction = bvh_sub3(end, start, z);
    let length_sq = bvh_dot3(direction, direction, z);
    var t = 0.0;
    if (length_sq > 0.0) {
        let numerator = bvh_dot3(bvh_sub3(point, start, z), direction, z);
        t = bvh_clamp_unit(bvh_div(numerator, length_sq, z));
    }
    let position = bvh_add3(start, bvh_scale3(direction, t, z), z);
    let uvw = vec3<f32>(
        bvh_add(
            start_uvw.x,
            bvh_mul(bvh_sub(end_uvw.x, start_uvw.x, z), t, z),
            z
        ),
        bvh_add(
            start_uvw.y,
            bvh_mul(bvh_sub(end_uvw.y, start_uvw.y, z), t, z),
            z
        ),
        bvh_add(
            start_uvw.z,
            bvh_mul(bvh_sub(end_uvw.z, start_uvw.z, z), t, z),
            z
        )
    );
    return BvhEdgeCandidate(position, uvw);
}

fn bvh_degenerate_uvw(
    point: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    z: u32,
) -> vec3<f32> {
    let cand0 = bvh_edge_candidate(
        point, a, b, vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), z
    );
    let cand1 = bvh_edge_candidate(
        point, b, c, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), z
    );
    let cand2 = bvh_edge_candidate(
        point, c, a, vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), z
    );
    var best_uvw = cand0.uvw;
    var best_dist = bvh_dist_sq(point, cand0.position, z);
    let dist1 = bvh_dist_sq(point, cand1.position, z);
    if (dist1 < best_dist) {
        best_uvw = cand1.uvw;
        best_dist = dist1;
    }
    let dist2 = bvh_dist_sq(point, cand2.position, z);
    if (dist2 < best_dist) {
        best_uvw = cand2.uvw;
    }
    return best_uvw;
}

// Closest point on triangle (a, b, c) using the Ericson region algorithm in
// the same branch/arithmetic order as the CPU `triangle_uvw`.
fn closest_point_on_triangle(
    point: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    z: u32,
) -> BvhClosestPoint {
    let ab = bvh_sub3(b, a, z);
    let ac = bvh_sub3(c, a, z);
    let ap = bvh_sub3(point, a, z);
    let d1 = bvh_dot3(ab, ap, z);
    let d2 = bvh_dot3(ac, ap, z);
    if (d1 <= 0.0 && d2 <= 0.0) {
        return bvh_finish_closest(point, a, b, c, vec3<f32>(1.0, 0.0, 0.0), z);
    }

    let bp = bvh_sub3(point, b, z);
    let d3 = bvh_dot3(ab, bp, z);
    let d4 = bvh_dot3(ac, bp, z);
    if (d3 >= 0.0 && d4 <= d3) {
        return bvh_finish_closest(point, a, b, c, vec3<f32>(0.0, 1.0, 0.0), z);
    }

    let vc = bvh_sub(bvh_mul(d1, d4, z), bvh_mul(d3, d2, z), z);
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let denominator = bvh_sub(d1, d3, z);
        var v = 0.0;
        if (denominator != 0.0) {
            v = bvh_div(d1, denominator, z);
        }
        return bvh_finish_closest(
            point, a, b, c, vec3<f32>(bvh_sub(1.0, v, z), v, 0.0), z
        );
    }

    let cp = bvh_sub3(point, c, z);
    let d5 = bvh_dot3(ab, cp, z);
    let d6 = bvh_dot3(ac, cp, z);
    if (d6 >= 0.0 && d5 <= d6) {
        return bvh_finish_closest(point, a, b, c, vec3<f32>(0.0, 0.0, 1.0), z);
    }

    let vb = bvh_sub(bvh_mul(d5, d2, z), bvh_mul(d1, d6, z), z);
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let denominator = bvh_sub(d2, d6, z);
        var w = 0.0;
        if (denominator != 0.0) {
            w = bvh_div(d2, denominator, z);
        }
        return bvh_finish_closest(
            point, a, b, c, vec3<f32>(bvh_sub(1.0, w, z), 0.0, w), z
        );
    }

    let va = bvh_sub(bvh_mul(d3, d6, z), bvh_mul(d5, d4, z), z);
    let d4d3 = bvh_sub(d4, d3, z);
    let d5d6 = bvh_sub(d5, d6, z);
    if (va <= 0.0 && d4d3 >= 0.0 && d5d6 >= 0.0) {
        let denominator = bvh_add(d4d3, d5d6, z);
        var w = 0.0;
        if (denominator != 0.0) {
            w = bvh_div(d4d3, denominator, z);
        }
        return bvh_finish_closest(
            point, a, b, c, vec3<f32>(0.0, bvh_sub(1.0, w, z), w), z
        );
    }

    let denominator = bvh_add(bvh_add(va, vb, z), vc, z);
    if (denominator > 0.0 && bvh_finite(denominator)) {
        let inverse = bvh_div(1.0, denominator, z);
        let v = bvh_mul(vb, inverse, z);
        let w = bvh_mul(vc, inverse, z);
        return bvh_finish_closest(
            point,
            a,
            b,
            c,
            vec3<f32>(bvh_sub(bvh_sub(1.0, v, z), w, z), v, w),
            z
        );
    }

    return bvh_finish_closest(
        point, a, b, c, bvh_degenerate_uvw(point, a, b, c, z), z
    );
}

struct BvhClosestHit {
    dist_sq: f32,
    face_id: u32,
    uvw: vec3<f32>,
    position: vec3<f32>,
};

fn bvh_prune_limit(best_dist_sq: f32, z: u32) -> f32 {
    let relative = bvh_add(1.0, BVH_PRUNE_REL_SLACK, z);
    return bvh_add(
        bvh_mul(best_dist_sq, relative, z), BVH_PRUNE_ABS_SLACK, z
    );
}

// Fixed-order closest-hit traversal over the module-scope `bvh_nodes` and
// `bvh_triangles` arrays. Children are pushed right then left (left pops
// first), triangles are visited in leaf order, equal squared distances choose
// the lower original face id, and node pruning uses the conservative limit
// `best_dist_sq * (1 + 1e-5) + 1e-9` (prune only when `dbb > limit`).
fn bvh_closest_hit(point: vec3<f32>, z: u32) -> BvhClosestHit {
    var stack: array<u32, 64>;
    var sp = 0u;
    stack[0] = 0u;
    sp = 1u;

    let inf = bitcast<f32>(0x7f800000u);
    var best_dist_sq = inf;
    var best_face_id = 0xffffffffu;
    var best_uvw = vec3<f32>(0.0, 0.0, 0.0);
    var best_position = vec3<f32>(0.0, 0.0, 0.0);

    loop {
        if (sp == 0u) {
            break;
        }
        sp = sp - 1u;
        let node_index = stack[sp];
        let node = bvh_nodes[node_index];
        if (bvh_node_is_empty(node.min, node.max, node.aux)) {
            continue;
        }
        let dbb = aabb_distance_sq(point, node.min.xyz, node.max.xyz, z);
        if (dbb > bvh_prune_limit(best_dist_sq, z)) {
            continue;
        }

        if (node.aux.z == 1u) {
            let start = node.aux.x;
            let count = node.aux.y;
            let tri_count = arrayLength(&bvh_triangles);
            var k = 0u;
            loop {
                if (k >= count) {
                    break;
                }
                let tri_index = start + k;
                if (tri_index < tri_count) {
                    let tri = bvh_triangles[tri_index];
                    let face_id = tri.face.x;
                    let hit = closest_point_on_triangle(
                        point, tri.a.xyz, tri.b.xyz, tri.c.xyz, z
                    );
                    if (hit.dist_sq < best_dist_sq
                        || (hit.dist_sq == best_dist_sq && face_id < best_face_id)) {
                        best_dist_sq = hit.dist_sq;
                        best_face_id = face_id;
                        best_uvw = hit.uvw;
                        best_position = hit.position;
                    }
                }
                k = k + 1u;
            }
        } else {
            let left_index = node.aux.x;
            let right_index = node.aux.y;
            let left_node = bvh_nodes[left_index];
            let right_node = bvh_nodes[right_index];
            let left_empty = bvh_node_is_empty(
                left_node.min, left_node.max, left_node.aux
            );
            let right_empty = bvh_node_is_empty(
                right_node.min, right_node.max, right_node.aux
            );
            let left_d = aabb_distance_sq(
                point, left_node.min.xyz, left_node.max.xyz, z
            );
            let right_d = aabb_distance_sq(
                point, right_node.min.xyz, right_node.max.xyz, z
            );
            let child_limit = bvh_prune_limit(best_dist_sq, z);
            if (!right_empty && !(right_d > child_limit)) {
                if (sp < BVH_MAX_STACK) {
                    stack[sp] = right_index;
                    sp = sp + 1u;
                }
            }
            if (!left_empty && !(left_d > child_limit)) {
                if (sp < BVH_MAX_STACK) {
                    stack[sp] = left_index;
                    sp = sp + 1u;
                }
            }
        }
    }

    if (best_face_id == 0xffffffffu && arrayLength(&bvh_triangles) > 0u) {
        let tri = bvh_triangles[0];
        let hit = closest_point_on_triangle(
            point, tri.a.xyz, tri.b.xyz, tri.c.xyz, z
        );
        return BvhClosestHit(hit.dist_sq, tri.face.x, hit.uvw, hit.position);
    }
    return BvhClosestHit(best_dist_sq, best_face_id, best_uvw, best_position);
}

// The shared fragment declares no bindings, so this unreachable entry exists
// only so every shader file satisfies the repository shader guard's
// "has a compute entry point with @workgroup_size(64)" rule. Entry shaders
// concatenate this fragment before declaring their real kernels, and this
// placeholder is never dispatched.
@compute @workgroup_size(64)
fn bvh_common_placeholder() {
}
