// Stable face-mask compaction for canonical triangle meshes.
//
// `keep_flags[f] != 0` keeps face `f`; surviving faces preserve input order.
// Kept faces mark their referenced vertices, surviving vertices are compacted
// in ascending old-index order and face indices are remapped to the new vertex
// ids. Prefix sums (inclusive) supply both destinations (`prefix[i] - 1`) and
// the final face/vertex counts.

struct MeshCompactParams {
    vertex_count: u32,
    face_count: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: MeshCompactParams;

@group(0) @binding(1) var<storage, read> keep_flags: array<u32>;
@group(0) @binding(2) var<storage, read> faces: array<vec4<u32>>;

@group(0) @binding(3) var<storage, read_write> referenced_atomic: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> referenced_flags: array<u32>;

@group(0) @binding(5) var<storage, read> vertex_prefix: array<u32>;
@group(0) @binding(6) var<storage, read> face_prefix: array<u32>;

@group(0) @binding(7) var<storage, read> positions_in: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> positions_out: array<vec4<f32>>;

@group(0) @binding(9) var<storage, read_write> old_to_new: array<u32>;
@group(0) @binding(10) var<storage, read> old_to_new_in: array<u32>;

@group(0) @binding(11) var<storage, read_write> faces_out: array<vec4<u32>>;

@compute @workgroup_size(64)
fn clear_referenced(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.vertex_count) {
        return;
    }
    atomicStore(&referenced_atomic[vertex], 0u);
}

@compute @workgroup_size(64)
fn mark_referenced(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.face_count) {
        return;
    }
    if (keep_flags[face_id] == 0u) {
        return;
    }
    let face = faces[face_id];
    atomicOr(&referenced_atomic[face.x], 1u);
    atomicOr(&referenced_atomic[face.y], 1u);
    atomicOr(&referenced_atomic[face.z], 1u);
}

@compute @workgroup_size(64)
fn scatter_positions(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.vertex_count) {
        return;
    }
    if (referenced_flags[vertex] != 0u) {
        let destination = vertex_prefix[vertex] - 1u;
        positions_out[destination] = positions_in[vertex];
        old_to_new[vertex] = destination;
    } else {
        old_to_new[vertex] = 0xffffffffu;
    }
}

@compute @workgroup_size(64)
fn scatter_faces(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.face_count) {
        return;
    }
    if (keep_flags[face_id] == 0u) {
        return;
    }
    let destination = face_prefix[face_id] - 1u;
    let face = faces[face_id];
    faces_out[destination] = vec4<u32>(
        old_to_new_in[face.x],
        old_to_new_in[face.y],
        old_to_new_in[face.z],
        0u
    );
}
