// GPU signed-distance queries over the built LBVH.
//
// Concatenated after `mesh_exact_math.wgsl` and `mesh_bvh_common.wgsl`;
// declares the module-scope `bvh_nodes`/`bvh_triangles` storage bindings read
// by the common helpers. Both entries compute the closest point/face/UVW with
// `bvh_closest_hit`. `signed_watertight` signs that distance with the mean of
// unit normals of every triangle within squared distance `< 1e-6` of the
// closest point (fixed traversal order, closest-normal fallback resolved from
// the triangle table even if the thresholded traversal prunes the closest
// face, then positive fallback when no valid normal exists, bitwise
// `copy_sign` including signed zero). `signed_raystab` casts 32
// Fibonacci-lattice directions in both signs using the ray predicates and the
// deterministic point-bit hash offset; all 64 hits mean negative, any miss
// positive. Face id and UVW come from the closest hit.

struct SignedDistanceParams {
    point_count: u32,
    zero: f32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: SignedDistanceParams;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> bvh_triangles: array<BvhTriangle>;
@group(0) @binding(3) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_distances: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_face_ids: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_uvw: array<vec4<f32>>;

// Per-invocation traversal stack for stab rays. Kept at module scope because a
// function-local array inside the 64-ray loop does not work reliably on all
// implementations.
var<private> signed_traversal_stack: array<u32, 64>;
var<private> signed_traversal_entry: array<f32, 64>;

const SIGNED_NORMAL_EPSILON_SQ: f32 = 1.0e-6;
const SIGNED_STAB_RAYS: u32 = 32u;
const SIGNED_LATTICE_EPSILON: f32 = 1.33;
const SIGNED_GOLDEN_RATIO: f32 = 1.618033988749895;
const SIGNED_PI: f32 = 3.141592653589793;
const SIGNED_MAX_DISTANCE: f32 = 1000.0;
const SIGNED_MISS_FACE: u32 = 0xffffffffu;

// Bit-level sign copy matching Rust `f32::copysign` on finite values,
// including signed zero (`-0.0`). WGSL has no `copysign` builtin.
fn copy_sign(mag: f32, s: f32) -> f32 {
    let m = bitcast<u32>(mag) & 0x7fffffffu;
    let sign = bitcast<u32>(s) & 0x80000000u;
    return bitcast<f32>(m | sign);
}

// Little-endian 32-bit rotate used by the RayStab offset hash.
fn rotl(v: u32, n: u32) -> u32 {
    return (v << n) | (v >> (32u - n));
}

// Order-independent integer hash used by `signed_point_offset`.
fn hash_mix(v_in: u32) -> u32 {
    var v = v_in;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    v = v ^ (v >> 16u);
    return v;
}

// Deterministic RayStab lattice offset derived from the query point bits.
fn signed_point_offset(point: vec3<f32>, z: u32) -> vec2<f32> {
    let x = bitcast<u32>(point.x);
    let y = rotl(bitcast<u32>(point.y), 13u);
    let z_bits = rotl(bitcast<u32>(point.z), 23u);
    let h = hash_mix(x ^ y ^ z_bits);
    let h2 = hash_mix(h ^ 0x9e3779b9u);
    return vec2<f32>(
        bvh_mul(f32(h >> 8u), 1.0 / 16777216.0, z),
        bvh_mul(f32(h2 >> 8u), 1.0 / 16777216.0, z)
    );
}

// Fractional part `x - floor(x)`.
fn signed_fract(x: f32, z: u32) -> f32 {
    return bvh_sub(x, floor(x), z);
}

// Fibonacci-lattice direction with the deterministic point-hash offset.
fn fibonacci_direction(index: u32, offset: vec2<f32>, z: u32) -> vec3<f32> {
    let count = f32(SIGNED_STAB_RAYS);
    let epsilon = SIGNED_LATTICE_EPSILON;
    let numerator = bvh_add(f32(index), epsilon, z);
    let denominator = bvh_add(
        bvh_sub(count, 1.0, z), bvh_mul(2.0, epsilon, z), z
    );
    let px = signed_fract(
        bvh_add(bvh_div(numerator, denominator, z), offset.x, z), z
    );
    let py = signed_fract(
        bvh_add(bvh_div(f32(index), SIGNED_GOLDEN_RATIO, z), offset.y, z), z
    );
    let cos_theta = bvh_add(bvh_mul(-2.0, px, z), 1.0, z);
    let phi = bvh_mul(
        bvh_mul(2.0, SIGNED_PI, z), bvh_sub(py, 0.5, z), z
    );
    let cos_sq = bvh_mul(cos_theta, cos_theta, z);
    let sin_theta_sq = xm_fmax(bvh_sub(1.0, cos_sq, z), 0.0);
    let sin_theta = bvh_sqrt(sin_theta_sq, z);
    let sin_phi = sin(phi);
    let cos_phi = cos(phi);
    return vec3<f32>(
        bvh_mul(sin_theta, cos_phi, z),
        bvh_mul(sin_theta, sin_phi, z),
        cos_theta
    );
}

struct SignedUnitNormal {
    normal: vec3<f32>,
    valid: u32,
};

// Unit normal of `(a, b, c)`, or invalid for a zero-area or overflowed normal.
fn signed_unit_normal(
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    z: u32,
) -> SignedUnitNormal {
    let zero = vec3<f32>(0.0, 0.0, 0.0);
    let normal = bvh_cross3(bvh_sub3(b, a, z), bvh_sub3(c, a, z), z);
    let length_sq = bvh_dot3(normal, normal, z);
    if (!bvh_finite(length_sq) || length_sq <= 0.0) {
        return SignedUnitNormal(zero, 0u);
    }
    let length = bvh_sqrt(length_sq, z);
    if (!bvh_finite(length) || length == 0.0) {
        return SignedUnitNormal(zero, 0u);
    }
    let inverse = bvh_reciprocal(length, z);
    if (!bvh_finite(inverse)) {
        return SignedUnitNormal(zero, 0u);
    }
    let unit = bvh_scale3(normal, inverse, z);
    if (!bvh_finite(unit.x) || !bvh_finite(unit.y) || !bvh_finite(unit.z)) {
        return SignedUnitNormal(zero, 0u);
    }
    return SignedUnitNormal(unit, 1u);
}

struct SignedNormalAccum {
    sum: vec3<f32>,
    count: u32,
    closest_normal: vec3<f32>,
    closest_valid: u32,
    closest_included: u32,
    closest_seen: u32,
};

// Fixed-order traversal averaging unit normals of triangles within squared
// distance `< 1e-6` of `sample`. Left children are visited first and leaf
// triangles in leaf order, matching the CPU reference. The closest triangle's
// normal is captured even when rounding puts its sampled distance at or above
// the threshold.
fn signed_normal_accumulation(
    sample: vec3<f32>,
    closest_face: u32,
    z: u32,
) -> SignedNormalAccum {
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var count = 0u;
    var closest_normal = vec3<f32>(0.0, 0.0, 0.0);
    var closest_valid = 0u;
    var closest_included = 0u;
    var closest_seen = 0u;

    var stack: array<u32, 64>;
    var sp = 0u;
    stack[0] = 0u;
    sp = 1u;
    let tri_count = arrayLength(&bvh_triangles);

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
        let dbb = aabb_distance_sq(sample, node.min.xyz, node.max.xyz, z);
        if (dbb >= SIGNED_NORMAL_EPSILON_SQ) {
            continue;
        }
        if (node.aux.z == 1u) {
            let start = node.aux.x;
            let leaf_count = node.aux.y;
            var k = 0u;
            loop {
                if (k >= leaf_count) {
                    break;
                }
                let tri_index = start + k;
                if (tri_index < tri_count) {
                    let tri = bvh_triangles[tri_index];
                    let face_id = tri.face.x;
                    // Lower-bound reject: a triangle farther than the
                    // squared epsilon band cannot contribute; the closest
                    // normal is recovered by the table fallback when needed.
                    let tri_aabb_dist = bvh_triangle_aabb_distance_sq(sample, tri);
                    if (tri_aabb_dist > 2.0e-6) {
                        k = k + 1u;
                        continue;
                    }
                    let surface = closest_point_on_triangle(
                        sample, tri.a.xyz, tri.b.xyz, tri.c.xyz, z
                    );
                    let dist_sq = surface.dist_sq;
                    let is_closest = face_id == closest_face;
                    if (dist_sq < SIGNED_NORMAL_EPSILON_SQ || is_closest) {
                        let normal = signed_unit_normal(
                            tri.a.xyz, tri.b.xyz, tri.c.xyz, z
                        );
                        if (is_closest) {
                            closest_seen = 1u;
                            closest_valid = normal.valid;
                            closest_normal = normal.normal;
                        }
                        if (dist_sq < SIGNED_NORMAL_EPSILON_SQ
                            && normal.valid == 1u) {
                            sum = bvh_add3(sum, normal.normal, z);
                            count = count + 1u;
                            if (is_closest) {
                                closest_included = 1u;
                            }
                        }
                    }
                }
                k = k + 1u;
            }
        } else {
            let left_index = node.aux.x;
            let right_index = node.aux.y;
            if (sp < BVH_MAX_STACK) {
                stack[sp] = right_index;
                sp = sp + 1u;
            }
            if (sp < BVH_MAX_STACK) {
                stack[sp] = left_index;
                sp = sp + 1u;
            }
        }
    }

    return SignedNormalAccum(
        sum, count, closest_normal, closest_valid, closest_included,
        closest_seen
    );
}

// Unsigned distance from a squared closest distance, matching the unsigned
// query shader.
fn signed_distance_from_sq(dist_sq: f32, z: u32) -> f32 {
    var distance = 0.0;
    if (dist_sq > 0.0) {
        distance = bvh_sqrt(dist_sq, z);
    }
    return distance;
}

fn signed_watertight_value(
    point: vec3<f32>,
    surface_point: vec3<f32>,
    closest_face: u32,
    distance: f32,
    z: u32,
) -> f32 {
    let accum = signed_normal_accumulation(surface_point, closest_face, z);
    var sum = accum.sum;
    var count = accum.count;
    var closest_normal = accum.closest_normal;
    var closest_valid = accum.closest_valid;
    // Rounding can place the reconstructed sample point outside the closest
    // leaf's AABB at large coordinates, pruning the traversal before the
    // closest face is seen. Resolve its normal from the triangle table then.
    if (accum.closest_seen == 0u) {
        let tri_count = arrayLength(&bvh_triangles);
        var tri_index = 0u;
        loop {
            if (tri_index >= tri_count) {
                break;
            }
            let tri = bvh_triangles[tri_index];
            if (tri.face.x == closest_face) {
                let normal = signed_unit_normal(
                    tri.a.xyz, tri.b.xyz, tri.c.xyz, z
                );
                closest_valid = normal.valid;
                closest_normal = normal.normal;
                break;
            }
            tri_index = tri_index + 1u;
        }
    }
    if (closest_valid == 1u && accum.closest_included == 0u) {
        sum = bvh_add3(sum, closest_normal, z);
        count = count + 1u;
    }

    var normal = vec3<f32>(0.0, 0.0, 0.0);
    var has_normal = 0u;
    if (count > 0u) {
        let inverse = bvh_reciprocal(f32(count), z);
        let average = bvh_scale3(sum, inverse, z);
        if (bvh_finite(average.x) && bvh_finite(average.y)
            && bvh_finite(average.z)) {
            normal = average;
            has_normal = 1u;
        }
    }
    if (has_normal == 0u && closest_valid == 1u) {
        normal = closest_normal;
        has_normal = 1u;
    }
    if (has_normal == 0u) {
        return distance;
    }
    let side = bvh_dot3(
        normal, bvh_sub3(point, surface_point, z), z
    );
    return copy_sign(distance, side);
}

struct SignedRayHit {
    t: f32,
    face_id: u32,
};

// Nearest hit for a stab ray using the same exact tie/slab predicates and
// 1000 cap as the ray-trace kernel.
fn signed_ray_nearest_hit(
    origin: vec3<f32>,
    direction: vec3<f32>,
    z: u32,
) -> SignedRayHit {
    let root = bvh_nodes[0];
    if (bvh_node_is_empty(root.min, root.max, root.aux)) {
        return SignedRayHit(SIGNED_MAX_DISTANCE, SIGNED_MISS_FACE);
    }
    let root_slab = ray_slab_entry(
        origin, direction, root.min.xyz, root.max.xyz, z
    );
    var best_t = SIGNED_MAX_DISTANCE;
    var best_face = SIGNED_MISS_FACE;
    if (!root_slab.valid
        || bvh_clear_above(root_slab.entry, best_t, z)) {
        return SignedRayHit(best_t, best_face);
    }
    var sp = 1u;
    signed_traversal_stack[0] = 0u;
    signed_traversal_entry[0] = root_slab.entry;
    let tri_count = arrayLength(&bvh_triangles);

    loop {
        if (sp == 0u) {
            break;
        }
        sp = sp - 1u;
        let node_index = signed_traversal_stack[sp];
        let entry = signed_traversal_entry[sp];
        let node = bvh_nodes[node_index];
        if (bvh_node_is_empty(node.min, node.max, node.aux)) {
            continue;
        }
        if (bvh_clear_above(entry, best_t, z)) {
            continue;
        }
        if (node.aux.z == 1u) {
            let start = node.aux.x;
            let count = node.aux.y;
            var k = 0u;
            loop {
                if (k >= count) {
                    break;
                }
                let tri_index = start + k;
                if (tri_index < tri_count) {
                    let tri = bvh_triangles[tri_index];
                    let face_id = tri.face.x;
                    let t = ray_triangle_t(
                        origin, direction, tri.a.xyz, tri.b.xyz, tri.c.xyz, z
                    );
                    if (t < SIGNED_MAX_DISTANCE
                        && (t < best_t || (t == best_t && face_id < best_face))) {
                        best_t = t;
                        best_face = face_id;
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
            let left_slab = ray_slab_entry(
                origin, direction, left_node.min.xyz, left_node.max.xyz, z
            );
            let right_slab = ray_slab_entry(
                origin, direction, right_node.min.xyz, right_node.max.xyz, z
            );
            if (!right_empty && right_slab.valid
                && !bvh_clear_above(right_slab.entry, best_t, z)) {
                if (sp < BVH_MAX_STACK) {
                    signed_traversal_stack[sp] = right_index;
                    signed_traversal_entry[sp] = right_slab.entry;
                    sp = sp + 1u;
                }
            }
            if (!left_empty && left_slab.valid
                && !bvh_clear_above(left_slab.entry, best_t, z)) {
                if (sp < BVH_MAX_STACK) {
                    signed_traversal_stack[sp] = left_index;
                    signed_traversal_entry[sp] = left_slab.entry;
                    sp = sp + 1u;
                }
            }
        }
    }

    return SignedRayHit(best_t, best_face);
}

fn signed_raystab_value(point: vec3<f32>, distance: f32, z: u32) -> f32 {
    let offset = signed_point_offset(point, z);
    var misses = 0u;
    for (var index = 0u; index < 2u * SIGNED_STAB_RAYS; index = index + 1u) {
        let ray_index = index >> 1u;
        let base = fibonacci_direction(ray_index, offset, z);
        var direction = base;
        if ((index & 1u) == 1u) {
            direction = vec3<f32>(
                xm_bneg(base.x), xm_bneg(base.y), xm_bneg(base.z)
            );
        }
        let hit = signed_ray_nearest_hit(point, direction, z);
        if (hit.face_id == SIGNED_MISS_FACE) {
            misses = misses + 1u;
        }
    }
    if (misses == 0u) {
        return xm_bneg(distance);
    }
    return distance;
}

@compute @workgroup_size(64)
fn signed_watertight(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.point_count) {
        return;
    }
    let z = bitcast<u32>(params.zero);
    let point = points[index].xyz;
    let hit = bvh_closest_hit(point, z);
    let distance = signed_distance_from_sq(hit.dist_sq, z);
    out_distances[index] = signed_watertight_value(
        point, hit.position, hit.face_id, distance, z
    );
    out_face_ids[index] = hit.face_id;
    out_uvw[index] = vec4<f32>(hit.uvw, 0.0);
}

@compute @workgroup_size(64)
fn signed_raystab(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.point_count) {
        return;
    }
    let z = bitcast<u32>(params.zero);
    let point = points[index].xyz;
    let hit = bvh_closest_hit(point, z);
    let distance = signed_distance_from_sq(hit.dist_sq, z);
    out_distances[index] = signed_raystab_value(point, distance, z);
    out_face_ids[index] = hit.face_id;
    out_uvw[index] = vec4<f32>(hit.uvw, 0.0);
}
