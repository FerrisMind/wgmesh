// Deterministic boundary loop extraction matching the CPU reference.
//
// A boundary component is a loop iff every boundary edge in the component has
// a sibling boundary ordinal with the same component id at each endpoint
// (found through the vertex-to-boundary CSR row). Loop runs are ordered by
// ascending component id; within a loop, boundary edge ids are ascending
// because boundary ordinals follow ascending edge ids. Boundary edges are
// stably sorted by component id and filtered with a scan mask to preserve that
// order without any `u64` packed keys.

struct BoundaryLoopParams {
    n: u32,
    max_components: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: BoundaryLoopParams;
@group(0) @binding(1) var<storage, read> counts_gpu: array<u32>;
@group(0) @binding(2) var<storage, read> boundary_components: array<u32>;
@group(0) @binding(3) var<storage, read_write> is_loop: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> component_sizes: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> boundaries: array<u32>;
@group(0) @binding(6) var<storage, read> edge_endpoints: array<u32>;
@group(0) @binding(7) var<storage, read> vert_bound_offsets: array<u32>;
@group(0) @binding(8) var<storage, read> vert_bound_indices: array<u32>;
@group(0) @binding(9) var<storage, read_write> loop_flags: array<u32>;
@group(0) @binding(10) var<storage, read_write> loop_contrib: array<u32>;
@group(0) @binding(11) var<storage, read> loop_prefix: array<u32>;
@group(0) @binding(12) var<storage, read> size_prefix: array<u32>;
@group(0) @binding(13) var<storage, read_write> loop_offsets: array<u32>;
@group(0) @binding(14) var<storage, read_write> sort_keys: array<u32>;
@group(0) @binding(15) var<storage, read_write> sort_values: array<u32>;
@group(0) @binding(16) var<storage, read> sorted_keys: array<u32>;
@group(0) @binding(17) var<storage, read> sorted_edges: array<u32>;
@group(0) @binding(18) var<storage, read_write> loop_mask: array<u32>;
@group(0) @binding(19) var<storage, read> loop_mask_prefix: array<u32>;
@group(0) @binding(20) var<storage, read_write> loop_edges: array<u32>;

@compute @workgroup_size(64)
fn init_loop_state(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    if (index >= counts_gpu[3u]) {
        return;
    }
    atomicStore(&is_loop[index], 1u);
    atomicStore(&component_sizes[index], 0u);
}

@compute @workgroup_size(64)
fn check_boundary_loops(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let ordinal = global_id.x + global_id.y * grid.x * 64u;
    if (ordinal >= params.n) {
        return;
    }
    if (ordinal >= counts_gpu[1u]) {
        return;
    }
    let self_component = boundary_components[ordinal];
    let edge_id = boundaries[ordinal];
    let start = edge_endpoints[edge_id * 2u];
    let end = edge_endpoints[edge_id * 2u + 1u];
    for (var endpoint_index = 0u; endpoint_index < 2u; endpoint_index = endpoint_index + 1u) {
        var endpoint = start;
        if (endpoint_index == 1u) {
            endpoint = end;
        }
        let row_start = vert_bound_offsets[endpoint];
        let row_end = vert_bound_offsets[endpoint + 1u];
        var has_sibling = false;
        var cursor = row_start;
        loop {
            if (cursor >= row_end) {
                break;
            }
            let other = vert_bound_indices[cursor];
            if (other != ordinal && boundary_components[other] == self_component) {
                has_sibling = true;
                break;
            }
            cursor = cursor + 1u;
        }
        if (!has_sibling) {
            atomicMin(&is_loop[self_component], 0u);
        }
    }
}

@compute @workgroup_size(64)
fn count_boundary_component_sizes(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let ordinal = global_id.x + global_id.y * grid.x * 64u;
    if (ordinal >= params.n) {
        return;
    }
    if (ordinal >= counts_gpu[1u]) {
        return;
    }
    atomicAdd(&component_sizes[boundary_components[ordinal]], 1u);
}

@compute @workgroup_size(64)
fn loop_component_flags(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let component = global_id.x + global_id.y * grid.x * 64u;
    if (component >= params.n) {
        return;
    }
    if (component < counts_gpu[3u]) {
        let flag = atomicLoad(&is_loop[component]);
        loop_flags[component] = flag;
        if (flag != 0u) {
            loop_contrib[component] = atomicLoad(&component_sizes[component]);
        } else {
            loop_contrib[component] = 0u;
        }
    } else {
        loop_flags[component] = 0u;
        loop_contrib[component] = 0u;
    }
}

@compute @workgroup_size(64)
fn write_loop_offsets(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let component = global_id.x + global_id.y * grid.x * 64u;
    if (component >= params.n) {
        return;
    }
    if (component >= counts_gpu[3u]) {
        return;
    }
    if (loop_flags[component] == 0u) {
        return;
    }
    let ordinal = loop_prefix[component] - 1u;
    let start = size_prefix[component] - loop_contrib[component];
    loop_offsets[ordinal] = start;
}

@compute @workgroup_size(64)
fn write_loop_sentinel(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if (global_id.x != 0u) {
        return;
    }
    let loop_count = counts_gpu[4u];
    let edge_count = counts_gpu[5u];
    loop_offsets[loop_count] = edge_count;
}

@compute @workgroup_size(64)
fn loop_sort_entries(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let ordinal = global_id.x + global_id.y * grid.x * 64u;
    if (ordinal >= params.n) {
        return;
    }
    if (ordinal < counts_gpu[1u]) {
        sort_keys[ordinal] = boundary_components[ordinal];
        sort_values[ordinal] = boundaries[ordinal];
    } else {
        sort_keys[ordinal] = 0xffffffffu;
        sort_values[ordinal] = 0xffffffffu;
    }
}

@compute @workgroup_size(64)
fn loop_sort_mask(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    let component = sorted_keys[index];
    var flag = 0u;
    if (component < counts_gpu[3u]) {
        flag = atomicLoad(&is_loop[component]);
    }
    loop_mask[index] = flag;
}

@compute @workgroup_size(64)
fn scatter_loop_edges(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    if (loop_mask[index] != 0u) {
        let position = loop_mask_prefix[index];
        loop_edges[position] = sorted_edges[index];
    }
}
