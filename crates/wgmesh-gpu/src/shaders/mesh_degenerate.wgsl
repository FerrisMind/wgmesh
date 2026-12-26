// Degenerate-face keep flags matching the CPU reference arithmetic order.
//
// A face is dropped when it repeats a vertex index or when its area is
// strictly below `min(rel_thresh * max_edge_len_sq, abs_thresh)`; equality is
// kept. Edge vectors, cross product, area and maximum squared edge length use
// the same operation order as `wgmesh-cpu` `remove_degenerate_faces`.

struct DegenerateParams {
    vertex_count: u32,
    face_count: u32,
    abs_thresh: f32,
    rel_thresh: f32,
};

@group(0) @binding(0) var<uniform> params: DegenerateParams;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> keep_flags: array<u32>;

fn mesh_dist_sq(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}

@compute @workgroup_size(64)
fn face_keep_flags(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.face_count) {
        return;
    }
    let face = faces[face_id];
    var keep = 0u;
    if (face.x != face.y && face.y != face.z && face.x != face.z) {
        let v0 = positions[face.x].xyz;
        let v1 = positions[face.y].xyz;
        let v2 = positions[face.z].xyz;
        let e0 = vec3<f32>(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z);
        let e1 = vec3<f32>(v2.x - v1.x, v2.y - v1.y, v2.z - v1.z);
        let cross = vec3<f32>(
            e0.y * e1.z - e0.z * e1.y,
            e0.z * e1.x - e0.x * e1.z,
            e0.x * e1.y - e0.y * e1.x
        );
        let area = 0.5 * sqrt(cross.x * cross.x + cross.y * cross.y + cross.z * cross.z);
        let max_edge_len_sq = max(max(mesh_dist_sq(v0, v1), mesh_dist_sq(v1, v2)), mesh_dist_sq(v2, v0));
        let thresh = min(params.rel_thresh * max_edge_len_sq, params.abs_thresh);
        var drop = false;
        if (area < thresh) {
            drop = true;
        }
        if (!drop) {
            keep = 1u;
        }
    }
    keep_flags[face_id] = keep;
}
