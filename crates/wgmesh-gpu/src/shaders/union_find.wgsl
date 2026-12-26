// Union-find for undirected u32 edges in two passes:
//   1. hook     - repeatedly link the larger root to the smaller root via atomicMin
//   2. compress - resolve every vertex to the root of its component

struct UnionFindParams {
    num_vertices: u32,
    num_edges: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: UnionFindParams;

// hook bindings
@group(0) @binding(1) var<storage, read> edges: array<u32>;
@group(0) @binding(2) var<storage, read_write> hook_parent: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> changed: array<atomic<u32>>;

// compress bindings
@group(0) @binding(1) var<storage, read> compress_parent: array<u32>;
@group(0) @binding(2) var<storage, read_write> roots: array<u32>;

@compute @workgroup_size(64)
fn hook(@builtin(workgroup_id) workgroup_id: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>) {
    let eid = (workgroup_id.x + workgroup_id.y * grid.x) * 64u + local_id.x;
    if (eid >= params.num_edges) {
        return;
    }
    var a = edges[eid * 2u];
    var b = edges[eid * 2u + 1u];
    loop {
        let p = atomicLoad(&hook_parent[a]);
        if (p == a) {
            break;
        }
        a = p;
    }
    loop {
        let p = atomicLoad(&hook_parent[b]);
        if (p == b) {
            break;
        }
        b = p;
    }
    if (a == b) {
        return;
    }
    let hi = max(a, b);
    let lo = min(a, b);
    let old = atomicMin(&hook_parent[hi], lo);
    if (old != lo) {
        atomicStore(&changed[0], 1u);
    }
}

@compute @workgroup_size(64)
fn compress(@builtin(workgroup_id) workgroup_id: vec3<u32>,
            @builtin(local_invocation_id) local_id: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>) {
    let v = (workgroup_id.x + workgroup_id.y * grid.x) * 64u + local_id.x;
    if (v >= params.num_vertices) {
        return;
    }
    var r = v;
    loop {
        let p = compress_parent[r];
        if (p == r) {
            break;
        }
        r = p;
    }
    roots[v] = r;
}
