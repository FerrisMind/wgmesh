// Small connected-component keep flags in O(F) work.
//
// Operates on the valid-face mesh. Component ids come from manifold face
// connectivity (edges used by exactly two faces) and are compressed to
// contiguous ids `0..C-1` in ascending root (minimum face id) order. Faces are
// stably sorted by component id, so within each component faces stay in
// ascending face-id order. One invocation per component sums its contiguous
// faces sequentially in that order, matching the CPU reference's deterministic
// `f32` summation order without the previous O(F^2) all-face scan. Components
// with total area `>= min_area` are kept; equality is kept.

struct SmallComponentParams {
    face_count: u32,
    _pad0: u32,
    min_area: f32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: SmallComponentParams;
@group(0) @binding(2) var<storage, read> face_areas: array<f32>;
@group(0) @binding(3) var<storage, read_write> keep_flags: array<u32>;
@group(0) @binding(4) var<storage, read> sorted_keys: array<u32>;
@group(0) @binding(5) var<storage, read> sorted_face_ids: array<u32>;
@group(0) @binding(6) var<storage, read_write> component_offsets: array<u32>;
@group(0) @binding(7) var<storage, read_write> component_keep: array<u32>;
@group(0) @binding(8) var<storage, read_write> face_ids_init: array<u32>;

@compute @workgroup_size(64)
fn init_face_ids(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.face_count) {
        return;
    }
    face_ids_init[face_id] = face_id;
}

@compute @workgroup_size(64)
fn component_run_offsets(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.face_count) {
        return;
    }
    let key = sorted_keys[index];
    if (index == 0u || sorted_keys[index - 1u] != key) {
        component_offsets[key] = index;
    }
}

@compute @workgroup_size(64)
fn component_keep_flags(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let component = global_id.x + global_id.y * grid.x * 64u;
    if (component >= params.face_count) {
        return;
    }
    let component_count = sorted_keys[params.face_count - 1u] + 1u;
    if (component >= component_count) {
        return;
    }
    let start = component_offsets[component];
    var end = params.face_count;
    if (component + 1u < component_count) {
        end = component_offsets[component + 1u];
    }
    var total = 0.0;
    var index = start;
    loop {
        if (index >= end) {
            break;
        }
        total = total + face_areas[sorted_face_ids[index]];
        index = index + 1u;
    }
    var keep = 0u;
    if (total >= params.min_area) {
        keep = 1u;
    }
    component_keep[component] = keep;
}

@compute @workgroup_size(64)
fn emit_face_keep(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.face_count) {
        return;
    }
    let face_id = sorted_face_ids[index];
    keep_flags[face_id] = component_keep[sorted_keys[index]];
}
