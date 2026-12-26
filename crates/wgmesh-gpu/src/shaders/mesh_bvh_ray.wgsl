// GPU ray-trace query over the built LBVH.
//
// Concatenated after `mesh_exact_math.wgsl` and `mesh_bvh_common.wgsl`;
// declares the module-scope `bvh_nodes`/`bvh_triangles` storage bindings read
// by the common helpers. Two-sided Möller intersection with the shared
// reciprocal and `ray_triangle_t` formulas, strict `t < 1000.0` hit cap,
// lexicographic `(t, face_id)` tie with the lower original face id winning,
// conservative child slab pruning, and the explicit `direction == 0.0` slab
// branch from `ray_slab_entry`.

struct RayTraceParams {
    ray_count: u32,
    zero: f32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: RayTraceParams;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> bvh_triangles: array<BvhTriangle>;
@group(0) @binding(3) var<storage, read> ray_origins: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> ray_directions: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_positions: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out_face_ids: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_depths: array<f32>;

const RAY_MAX_DISTANCE: f32 = 1000.0;
const RAY_MISS_DEPTH: f32 = 1000.0;
const RAY_MISS_FACE: u32 = 0xffffffffu;

struct RayNearestHit {
    t: f32,
    face_id: u32,
};

// Nearest hit `(t, face_id)` for an already-validated ray. Children are pushed
// far then near so the nearer slab is visited first, while slabs are pruned
// only when they are provably beyond `best_t`; equal-`t` ties select the lower
// original face id, so traversal order cannot change the result.
fn ray_nearest_hit(
    origin: vec3<f32>,
    direction: vec3<f32>,
    z: u32,
) -> RayNearestHit {
    var stack: array<u32, 64>;
    var stack_entry: array<f32, 64>;
    let root = bvh_nodes[0];
    if (bvh_node_is_empty(root.min, root.max, root.aux)) {
        return RayNearestHit(RAY_MAX_DISTANCE, RAY_MISS_FACE);
    }
    let root_slab = ray_slab_entry(
        origin, direction, root.min.xyz, root.max.xyz, z
    );
    var best_t = RAY_MAX_DISTANCE;
    var best_face = RAY_MISS_FACE;
    if (!root_slab.valid
        || bvh_clear_above(root_slab.entry, best_t, z)) {
        return RayNearestHit(best_t, best_face);
    }
    var sp = 1u;
    stack[0] = 0u;
    stack_entry[0] = root_slab.entry;
    let tri_count = arrayLength(&bvh_triangles);

    loop {
        if (sp == 0u) {
            break;
        }
        sp = sp - 1u;
        let node_index = stack[sp];
        let entry = stack_entry[sp];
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
                    if (t < RAY_MAX_DISTANCE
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
            let left_ok = !left_empty && left_slab.valid
                && !bvh_clear_above(left_slab.entry, best_t, z);
            let right_ok = !right_empty && right_slab.valid
                && !bvh_clear_above(right_slab.entry, best_t, z);
            if (left_slab.entry <= right_slab.entry) {
                if (right_ok && sp < BVH_MAX_STACK) {
                    stack[sp] = right_index;
                    stack_entry[sp] = right_slab.entry;
                    sp = sp + 1u;
                }
                if (left_ok && sp < BVH_MAX_STACK) {
                    stack[sp] = left_index;
                    stack_entry[sp] = left_slab.entry;
                    sp = sp + 1u;
                }
            } else {
                if (left_ok && sp < BVH_MAX_STACK) {
                    stack[sp] = left_index;
                    stack_entry[sp] = left_slab.entry;
                    sp = sp + 1u;
                }
                if (right_ok && sp < BVH_MAX_STACK) {
                    stack[sp] = right_index;
                    stack_entry[sp] = right_slab.entry;
                    sp = sp + 1u;
                }
            }
        }
    }

    return RayNearestHit(best_t, best_face);
}

@compute @workgroup_size(64)
fn ray_trace(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.ray_count) {
        return;
    }
    let z = bitcast<u32>(params.zero);
    let origin = ray_origins[index].xyz;
    let direction = ray_directions[index].xyz;
    let hit = ray_nearest_hit(origin, direction, z);
    if (hit.face_id == RAY_MISS_FACE) {
        let miss_position = bvh_add3(
            origin, bvh_scale3(direction, RAY_MISS_DEPTH, z), z
        );
        out_positions[index] = vec4<f32>(miss_position, 0.0);
        out_face_ids[index] = RAY_MISS_FACE;
        out_depths[index] = RAY_MISS_DEPTH;
    } else {
        let hit_position = bvh_add3(
            origin, bvh_scale3(direction, hit.t, z), z
        );
        out_positions[index] = vec4<f32>(hit_position, 0.0);
        out_face_ids[index] = hit.face_id;
        out_depths[index] = hit.t;
    }
}
