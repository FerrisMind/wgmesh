// GPU-resident gather helpers for the shared pair-sort helpers.
//
// Entries are concatenated with the radix sort primitives by `mesh/sort.rs`:
// `iota` fills an ascending 0..n-1 permutation, `gather_single` reorders one
// u32 array and `gather_pair` reorders two u32 arrays by an index array.

struct SortParams {
    n: u32,
    blocks: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: SortParams;
@group(0) @binding(1) var<storage, read> src_a: array<u32>;
@group(0) @binding(2) var<storage, read> src_b: array<u32>;
@group(0) @binding(3) var<storage, read> index: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_a: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_b: array<u32>;

@compute @workgroup_size(64)
fn iota(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let i = global_id.x + global_id.y * grid.x * 64u;
    if (i >= params.n) {
        return;
    }
    out_a[i] = i;
}

@compute @workgroup_size(64)
fn gather_single(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let i = global_id.x + global_id.y * grid.x * 64u;
    if (i >= params.n) {
        return;
    }
    out_a[i] = src_a[index[i]];
}

@compute @workgroup_size(64)
fn gather_pair(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let i = global_id.x + global_id.y * grid.x * 64u;
    if (i >= params.n) {
        return;
    }
    let source = index[i];
    out_a[i] = src_a[source];
    out_b[i] = src_b[source];
}
