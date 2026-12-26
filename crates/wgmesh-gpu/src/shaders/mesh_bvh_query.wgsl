// GPU unsigned-distance and UVW query over the built LBVH.
//
// Concatenated after `mesh_exact_math.wgsl` and `mesh_bvh_common.wgsl`;
// declares the module-scope `bvh_nodes`/`bvh_triangles` storage bindings read
// by the common traversal. No distance cap (unbounded closest search),
// lexicographic `(dist_sq, face_id)` tie with lower face id winning,
// conservative node pruning, and the Ericson region UVW from the common
// closest-point helper.

struct UnsignedDistanceParams {
    point_count: u32,
    zero: f32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: UnsignedDistanceParams;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> bvh_triangles: array<BvhTriangle>;
@group(0) @binding(3) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_distances: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_face_ids: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_uvw: array<vec4<f32>>;

@compute @workgroup_size(64)
fn unsigned_distance(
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
    let dist_sq = hit.dist_sq;
    var distance = 0.0;
    if (dist_sq > 0.0) {
        distance = xm_sqrt(dist_sq, z);
    }
    out_distances[index] = distance;
    out_face_ids[index] = hit.face_id;
    out_uvw[index] = vec4<f32>(hit.uvw, 0.0);
}
