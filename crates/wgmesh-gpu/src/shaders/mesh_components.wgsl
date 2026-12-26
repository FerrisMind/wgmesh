// Deterministic GPU connected components for undirected edge pairs.
//
// Each round is fully synchronous across dispatches:
//   1. work is initialized as a copy of the current flattened root mapping;
//   2. hook links each edge's current roots `a != b` with
//      `atomicMin(work[max(a,b)], min(a,b))`, so root ids only decrease;
//   3. compress resolves every node by walking `work` to a fixed point and
//      writes the resulting root mapping into the next flat buffer.
//
// After a bounded logarithmic number of rounds every node maps to the minimum
// id of its connected component, independent of atomic scheduling order.
// Component ids are then compressed by ascending root id: the inclusive scan
// of `root == self` flags gives `rank + 1`, so the id of a node is
// `root_prefix[root] - 1`.

struct ComponentParams {
    n: u32,
    pair_max: u32,
    pair_count_slot: u32,
    real_count_slot: u32,
};

@group(0) @binding(0) var<uniform> params: ComponentParams;
@group(0) @binding(1) var<storage, read> counts_gpu: array<u32>;
@group(0) @binding(2) var<storage, read> pairs: array<u32>;
@group(0) @binding(3) var<storage, read> roots_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> work_roots: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> roots_out: array<u32>;
@group(0) @binding(6) var<storage, read> root_prefix: array<u32>;
@group(0) @binding(7) var<storage, read_write> ids_out: array<u32>;

@compute @workgroup_size(64)
fn init_identity(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    roots_out[index] = index;
}

@compute @workgroup_size(64)
fn hook_roots(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let pair_index = global_id.x + global_id.y * grid.x * 64u;
    if (pair_index >= params.pair_max) {
        return;
    }
    if (pair_index >= counts_gpu[params.pair_count_slot]) {
        return;
    }
    let u = pairs[pair_index * 2u];
    let v = pairs[pair_index * 2u + 1u];
    let a = roots_in[u];
    let b = roots_in[v];
    if (a == b) {
        return;
    }
    let hi = max(a, b);
    let lo = min(a, b);
    atomicMin(&work_roots[hi], lo);
}

@compute @workgroup_size(64)
fn compress_roots(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.n) {
        return;
    }
    var root = atomicLoad(&work_roots[vertex]);
    loop {
        let parent = atomicLoad(&work_roots[root]);
        if (parent == root) {
            break;
        }
        root = parent;
    }
    roots_out[vertex] = root;
}

@compute @workgroup_size(64)
fn root_flags(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.n) {
        return;
    }
    let real_count = counts_gpu[params.real_count_slot];
    var flag = 0u;
    if (vertex < real_count && roots_in[vertex] == vertex) {
        flag = 1u;
    }
    ids_out[vertex] = flag;
}

@compute @workgroup_size(64)
fn component_ids(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.n) {
        return;
    }
    let real_count = counts_gpu[params.real_count_slot];
    var id = 0u;
    if (vertex < real_count) {
        let root = roots_in[vertex];
        id = root_prefix[root] - 1u;
    }
    ids_out[vertex] = id;
}
