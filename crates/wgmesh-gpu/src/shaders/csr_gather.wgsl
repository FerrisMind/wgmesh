// CSR gather pass.
// `order` holds input element indices sorted stably by row; gathering values through `order`
// produces the row-grouped data array while preserving original order within each row.

struct CsrGatherParams {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: CsrGatherParams;
@group(0) @binding(1) var<storage, read> order: array<u32>;
@group(0) @binding(2) var<storage, read> values: array<u32>;
@group(0) @binding(3) var<storage, read_write> data: array<u32>;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let gid = global_id.x + global_id.y * grid.x * 64u;
    if (gid < params.n) {
        data[gid] = values[order[gid]];
    }
}
