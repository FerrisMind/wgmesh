// Small connected-component keep flags.
//
// Operates on the valid-face mesh. Component ids come from manifold face
// connectivity (edges used by exactly two faces). To match the CPU reference's
// deterministic `f32` summation order, each face accumulates its component's
// total area by scanning faces in ascending face-id order. Components with
// total area `>= min_area` are kept; equality is kept.

struct SmallComponentParams {
    face_count: u32,
    _pad0: u32,
    min_area: f32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: SmallComponentParams;
@group(0) @binding(1) var<storage, read> component_ids: array<u32>;
@group(0) @binding(2) var<storage, read> face_areas: array<f32>;
@group(0) @binding(3) var<storage, read_write> keep_flags: array<u32>;

@compute @workgroup_size(64)
fn small_component_keep(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let face_id = global_id.x;
    if (face_id >= params.face_count) {
        return;
    }
    let component = component_ids[face_id];
    var total = 0.0;
    var index = 0u;
    loop {
        if (index >= params.face_count) {
            break;
        }
        if (component_ids[index] == component) {
            total = total + face_areas[index];
        }
        index = index + 1u;
    }
    var keep = 0u;
    if (total >= params.min_area) {
        keep = 1u;
    }
    keep_flags[face_id] = keep;
}
