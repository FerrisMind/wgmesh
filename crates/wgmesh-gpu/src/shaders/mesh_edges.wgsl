// Canonical undirected edge pipeline for triangle meshes.
//
// Every face expands into three directed corner-pair edges:
//   slot 3*f + 0 -> (a, b), slot 3*f + 1 -> (b, c), slot 3*f + 2 -> (c, a).
// Each edge key is canonicalized to `(min, max)` and stored as two `u32` words:
// compare `min` first and `max` second. The lexicographic sort is performed by
// two stable LSD radix sorts (max first, then min) carrying the original slot id
// as payload, so equal edge keys keep original slot order.
//
// Run starts are prefix-summed with an inclusive scan; the inclusive prefix of
// a run start equals `unique_edge_id + 1` for every slot in that run. The total
// unique edge count is the final inclusive prefix value.

struct EdgeParams {
    n: u32,
    slots: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: EdgeParams;

// expand_edges bindings
@group(0) @binding(1) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> raw_min: array<u32>;
@group(0) @binding(3) var<storage, read_write> raw_max: array<u32>;
@group(0) @binding(4) var<storage, read_write> slot_ids: array<u32>;

// gather_by_order bindings: params.n = count, params.slots = count
@group(0) @binding(5) var<storage, read> gather_src: array<u32>;
@group(0) @binding(6) var<storage, read> gather_order: array<u32>;
@group(0) @binding(7) var<storage, read_write> gather_dst: array<u32>;

// run flag / finalize bindings
@group(0) @binding(8) var<storage, read> sorted_min: array<u32>;
@group(0) @binding(9) var<storage, read> sorted_max: array<u32>;
@group(0) @binding(10) var<storage, read_write> run_flags: array<u32>;
@group(0) @binding(11) var<storage, read> final_order: array<u32>;
@group(0) @binding(12) var<storage, read> run_prefix: array<u32>;
@group(0) @binding(13) var<storage, read_write> face2edge: array<u32>;
@group(0) @binding(14) var<storage, read_write> edge_endpoints: array<u32>;
@group(0) @binding(15) var<storage, read_write> counts: array<u32>;

@compute @workgroup_size(64)
fn expand_edges(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let slot = global_id.x + global_id.y * grid.x * 64u;
    if (slot >= params.n) {
        return;
    }
    let face_id = slot / 3u;
    let corner = slot % 3u;
    let face = faces[face_id];
    var start = face.x;
    var end = face.y;
    if (corner == 1u) {
        start = face.y;
        end = face.z;
    } else if (corner == 2u) {
        start = face.z;
        end = face.x;
    }
    let lo = min(start, end);
    let hi = max(start, end);
    raw_min[slot] = lo;
    raw_max[slot] = hi;
    slot_ids[slot] = slot;
}

@compute @workgroup_size(64)
fn gather_by_order(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    gather_dst[index] = gather_src[gather_order[index]];
}

@compute @workgroup_size(64)
fn edge_run_flags(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    if (index == 0u) {
        run_flags[index] = 1u;
        return;
    }
    let previous_min = sorted_min[index - 1u];
    let previous_max = sorted_max[index - 1u];
    let current_min = sorted_min[index];
    let current_max = sorted_max[index];
    if (current_min != previous_min || current_max != previous_max) {
        run_flags[index] = 1u;
    } else {
        run_flags[index] = 0u;
    }
}

@compute @workgroup_size(64)
fn edge_finalize(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    if (index == 0u) {
        counts[0u] = run_prefix[params.n - 1u];
    }
    let ordinal = run_prefix[index] - 1u;
    let slot = final_order[index];
    face2edge[slot] = ordinal;
    if (run_flags[index] != 0u) {
        edge_endpoints[ordinal * 2u] = sorted_min[index];
        edge_endpoints[ordinal * 2u + 1u] = sorted_max[index];
    }
}
