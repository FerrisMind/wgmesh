// CSR row count pass.
// Each element contributes one to the count of its row, so counts[row] ends up holding the
// number of input elements assigned to that row.

struct CsrCountParams {
    m: u32,
    n_rows: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: CsrCountParams;
@group(0) @binding(1) var<storage, read> rows: array<u32>;
@group(0) @binding(2) var<storage, read_write> counts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let gid = global_id.x + global_id.y * grid.x * 64u;
    if (gid < params.m) {
        atomicAdd(&counts[rows[gid]], 1u);
    }
}
