// Shared WGSL declarations for the GPU LBVH build/query kernels.
//
// Concatenate this fragment before an entry shader. The fragment declares no
// bindings: every entry shader must declare storage variables named
// `bvh_nodes: array<BvhNode>` and `bvh_triangles: array<BvhTriangle>` (read or
// read_write as the entry requires) for the traversal helpers below.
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
const BVH_SLAB_REJECT: f32 = 1.0e30;
const BVH_RAY_MISS_T: f32 = 1.0e6;
const BVH_PRUNE_REL_SLACK: f32 = 1.0e-5;
const BVH_PRUNE_ABS_SLACK: f32 = 1.0e-9;

fn bvh_finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn bvh_dot3(a: vec3<f32>, b: vec3<f32>) -> f32 {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

fn bvh_cross3(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

fn bvh_dist_sq(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let d = a - b;
    return bvh_dot3(d, d);
}

// Reference `safe_divide` with epsilon 1e-6: a near-zero denominator selects
// the
// sign-preserving saturated quotient (den <= 0 -> -(num / eps)).
fn safe_divide(num: f32, den: f32) -> f32 {
    let eps = 1.0e-6;
    if (abs(den) < eps) {
        if (den <= 0.0) {
            return -(num / eps);
        }
        return num / eps;
    }
    return num / den;
}

// Squared distance from `point` to the closed box [bmin, bmax], accumulated in
// x, y, z order to match the CPU reference.
fn aabb_distance_sq(point: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> f32 {
    var dx = 0.0;
    if (point.x < bmin.x) {
        let o = bmin.x - point.x;
        dx = o * o;
    } else if (point.x > bmax.x) {
        let o = point.x - bmax.x;
        dx = o * o;
    }
    var dy = 0.0;
    if (point.y < bmin.y) {
        let o = bmin.y - point.y;
        dy = o * o;
    } else if (point.y > bmax.y) {
        let o = point.y - bmax.y;
        dy = o * o;
    }
    var dz = 0.0;
    if (point.z < bmin.z) {
        let o = bmin.z - point.z;
        dz = o * o;
    } else if (point.z > bmax.z) {
        let o = point.z - bmax.z;
        dz = o * o;
    }
    return dx + dy + dz;
}

fn bvh_node_is_empty(node_min: vec4<f32>, node_max: vec4<f32>, aux: vec4<u32>) -> bool {
    return (aux.z == 1u && aux.y == 0u) || node_min.x > node_max.x;
}

// Entry parameter of a ray against an axis-aligned slab, or BVH_SLAB_REJECT
// when the ray misses the box. Zero direction components accept the axis iff
// the origin lies inside the slab (explicit branch: no `0 * inf`/NaN).
fn ray_slab_entry(
    origin: vec3<f32>,
    direction: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
) -> f32 {
    if (bmin.x > bmax.x || bmin.y > bmax.y || bmin.z > bmax.z) {
        return BVH_SLAB_REJECT;
    }
    let inf = bitcast<f32>(0x7f800000u);
    var tmin = -inf;
    var tmax = inf;

    if (direction.x == 0.0) {
        if (origin.x < bmin.x || origin.x > bmax.x) {
            return BVH_SLAB_REJECT;
        }
    } else {
        let t1 = (bmin.x - origin.x) / direction.x;
        let t2 = (bmax.x - origin.x) / direction.x;
        let lo = min(t1, t2);
        let hi = max(t1, t2);
        tmin = max(tmin, lo);
        tmax = min(tmax, hi);
        if (tmin > tmax) {
            return BVH_SLAB_REJECT;
        }
    }

    if (direction.y == 0.0) {
        if (origin.y < bmin.y || origin.y > bmax.y) {
            return BVH_SLAB_REJECT;
        }
    } else {
        let t1 = (bmin.y - origin.y) / direction.y;
        let t2 = (bmax.y - origin.y) / direction.y;
        let lo = min(t1, t2);
        let hi = max(t1, t2);
        tmin = max(tmin, lo);
        tmax = min(tmax, hi);
        if (tmin > tmax) {
            return BVH_SLAB_REJECT;
        }
    }

    if (direction.z == 0.0) {
        if (origin.z < bmin.z || origin.z > bmax.z) {
            return BVH_SLAB_REJECT;
        }
    } else {
        let t1 = (bmin.z - origin.z) / direction.z;
        let t2 = (bmax.z - origin.z) / direction.z;
        let lo = min(t1, t2);
        let hi = max(t1, t2);
        tmin = max(tmin, lo);
        tmax = min(tmax, hi);
        if (tmin > tmax) {
            return BVH_SLAB_REJECT;
        }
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
) -> f32 {
    let v1v0 = b - a;
    let v2v0 = c - a;
    let rov0 = origin - a;
    let n = bvh_cross3(v1v0, v2v0);
    let q = bvh_cross3(rov0, direction);
    let d = safe_divide(1.0, bvh_dot3(direction, n));
    let u = d * (-bvh_dot3(q, v2v0));
    let v = d * bvh_dot3(q, v1v0);
    var t = d * (-bvh_dot3(n, rov0));
    if (u < 0.0 || u > 1.0 || v < 0.0 || (u + v) > 1.0 || t < 0.0) {
        t = BVH_RAY_MISS_T;
    }
    return t;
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

fn bvh_finish_closest(
    point: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    uvw: vec3<f32>,
) -> BvhClosestPoint {
    let position = vec3<f32>(
        uvw.x * a.x + uvw.y * b.x + uvw.z * c.x,
        uvw.x * a.y + uvw.y * b.y + uvw.z * c.y,
        uvw.x * a.z + uvw.y * b.z + uvw.z * c.z
    );
    return BvhClosestPoint(position, uvw, bvh_dist_sq(point, position));
}

fn bvh_edge_candidate(
    point: vec3<f32>,
    start: vec3<f32>,
    end: vec3<f32>,
    start_uvw: vec3<f32>,
    end_uvw: vec3<f32>,
) -> BvhEdgeCandidate {
    let direction = end - start;
    let length_sq = bvh_dot3(direction, direction);
    var t = 0.0;
    if (length_sq > 0.0) {
        t = clamp(bvh_dot3(point - start, direction) / length_sq, 0.0, 1.0);
    }
    let position = start + direction * t;
    let uvw = start_uvw + (end_uvw - start_uvw) * t;
    return BvhEdgeCandidate(position, uvw);
}

fn bvh_degenerate_uvw(
    point: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
) -> vec3<f32> {
    let cand0 = bvh_edge_candidate(
        point, a, b, vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0)
    );
    let cand1 = bvh_edge_candidate(
        point, b, c, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0)
    );
    let cand2 = bvh_edge_candidate(
        point, c, a, vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0)
    );
    var best_uvw = cand0.uvw;
    var best_dist = bvh_dist_sq(point, cand0.position);
    let dist1 = bvh_dist_sq(point, cand1.position);
    if (dist1 < best_dist) {
        best_uvw = cand1.uvw;
        best_dist = dist1;
    }
    let dist2 = bvh_dist_sq(point, cand2.position);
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
) -> BvhClosestPoint {
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let d1 = bvh_dot3(ab, ap);
    let d2 = bvh_dot3(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        return bvh_finish_closest(point, a, b, c, vec3<f32>(1.0, 0.0, 0.0));
    }

    let bp = point - b;
    let d3 = bvh_dot3(ab, bp);
    let d4 = bvh_dot3(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        return bvh_finish_closest(point, a, b, c, vec3<f32>(0.0, 1.0, 0.0));
    }

    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let denominator = d1 - d3;
        var v = 0.0;
        if (denominator != 0.0) {
            v = d1 / denominator;
        }
        return bvh_finish_closest(point, a, b, c, vec3<f32>(1.0 - v, v, 0.0));
    }

    let cp = point - c;
    let d5 = bvh_dot3(ab, cp);
    let d6 = bvh_dot3(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        return bvh_finish_closest(point, a, b, c, vec3<f32>(0.0, 0.0, 1.0));
    }

    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let denominator = d2 - d6;
        var w = 0.0;
        if (denominator != 0.0) {
            w = d2 / denominator;
        }
        return bvh_finish_closest(point, a, b, c, vec3<f32>(1.0 - w, 0.0, w));
    }

    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let denominator = (d4 - d3) + (d5 - d6);
        var w = 0.0;
        if (denominator != 0.0) {
            w = (d4 - d3) / denominator;
        }
        return bvh_finish_closest(point, a, b, c, vec3<f32>(0.0, 1.0 - w, w));
    }

    let denominator = va + vb + vc;
    if (denominator > 0.0 && bvh_finite(denominator)) {
        let inverse = 1.0 / denominator;
        let v = vb * inverse;
        let w = vc * inverse;
        return bvh_finish_closest(
            point, a, b, c, vec3<f32>(1.0 - v - w, v, w)
        );
    }

    return bvh_finish_closest(
        point, a, b, c, bvh_degenerate_uvw(point, a, b, c)
    );
}

struct BvhClosestHit {
    dist_sq: f32,
    face_id: u32,
    uvw: vec3<f32>,
    position: vec3<f32>,
};

// Fixed-order closest-hit traversal over the module-scope `bvh_nodes` and
// `bvh_triangles` arrays. Children are pushed right then left (left pops
// first), triangles are visited in leaf order, equal squared distances choose
// the lower original face id, and node pruning uses the conservative limit
// `best_dist_sq * (1 + 1e-5) + 1e-9` (prune only when `dbb > limit`).
fn bvh_closest_hit(point: vec3<f32>) -> BvhClosestHit {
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
        let dbb = aabb_distance_sq(point, node.min.xyz, node.max.xyz);
        let limit = best_dist_sq * (1.0 + BVH_PRUNE_REL_SLACK) + BVH_PRUNE_ABS_SLACK;
        if (dbb > limit) {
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
                        point, tri.a.xyz, tri.b.xyz, tri.c.xyz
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
            let left_d = aabb_distance_sq(point, left_node.min.xyz, left_node.max.xyz);
            let right_d = aabb_distance_sq(point, right_node.min.xyz, right_node.max.xyz);
            let child_limit =
                best_dist_sq * (1.0 + BVH_PRUNE_REL_SLACK) + BVH_PRUNE_ABS_SLACK;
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
            point, tri.a.xyz, tri.b.xyz, tri.c.xyz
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
