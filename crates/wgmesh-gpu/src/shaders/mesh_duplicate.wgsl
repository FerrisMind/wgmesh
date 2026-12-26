// Duplicate-face detection by unordered vertex triple.
//
// Each face writes its ascending vertex triple as three separate `u32` key
// arrays and its original face id. Three stable LSD radix sorts (highest key
// first, then middle, then lowest) order faces by `(min, mid, max, face_id)`
// without `u64` keys. A face is kept iff it is the first element of its sorted
// key run; run flags are written back to the original face id so compaction
// preserves input order and first-occurrence winding.

struct DuplicateParams {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: DuplicateParams;

@group(0) @binding(1) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> key_min: array<u32>;
@group(0) @binding(3) var<storage, read_write> key_mid: array<u32>;
@group(0) @binding(4) var<storage, read_write> key_max: array<u32>;
@group(0) @binding(5) var<storage, read_write> face_ids: array<u32>;

@group(0) @binding(6) var<storage, read> gather_src: array<u32>;
@group(0) @binding(7) var<storage, read> gather_order: array<u32>;
@group(0) @binding(8) var<storage, read_write> gather_dst: array<u32>;

@group(0) @binding(9) var<storage, read> sorted_min: array<u32>;
@group(0) @binding(10) var<storage, read> sorted_mid: array<u32>;
@group(0) @binding(11) var<storage, read> sorted_max: array<u32>;
@group(0) @binding(12) var<storage, read> final_order: array<u32>;
@group(0) @binding(13) var<storage, read_write> keep_flags: array<u32>;

@compute @workgroup_size(64)
fn face_sorted_keys(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.n) {
        return;
    }
    let face = faces[face_id];
    var a = face.x;
    var b = face.y;
    var c = face.z;
    if (a > b) {
        let swap = a;
        a = b;
        b = swap;
    }
    if (b > c) {
        let swap = b;
        b = c;
        c = swap;
    }
    if (a > b) {
        let swap = a;
        a = b;
        b = swap;
    }
    key_min[face_id] = a;
    key_mid[face_id] = b;
    key_max[face_id] = c;
    face_ids[face_id] = face_id;
}

@compute @workgroup_size(64)
fn gather_by_order(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    gather_dst[index] = gather_src[gather_order[index]];
}

@compute @workgroup_size(64)
fn mark_duplicate_keep(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    var keep = 1u;
    if (index > 0u) {
        let current_min = sorted_min[index];
        let current_mid = sorted_mid[index];
        let current_max = sorted_max[index];
        let previous_min = sorted_min[index - 1u];
        let previous_mid = sorted_mid[index - 1u];
        let previous_max = sorted_max[index - 1u];
        if (current_min == previous_min
            && current_mid == previous_mid
            && current_max == previous_max) {
            keep = 0u;
        }
    }
    keep_flags[final_order[index]] = keep;
}
