// Valid-face masks for canonical triangle meshes.
//
// A face is valid when every index is below `vertex_count` and the three
// indices are distinct. Connectivity-based cleanup operations drop repeated-index
// faces before building edges, matching the CPU reference.

struct MeshFaceMaskParams {
    vertex_count: u32,
    face_count: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: MeshFaceMaskParams;
@group(0) @binding(1) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> valid_flags: array<u32>;

@compute @workgroup_size(64)
fn valid_face_mask(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.face_count) {
        return;
    }
    let face = faces[face_id];
    var valid = 0u;
    if (face.x < params.vertex_count
        && face.y < params.vertex_count
        && face.z < params.vertex_count
        && face.x != face.y
        && face.y != face.z
        && face.x != face.z) {
        valid = 1u;
    }
    valid_flags[face_id] = valid;
}
