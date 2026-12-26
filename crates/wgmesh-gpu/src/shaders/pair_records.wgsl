// Gather full `(hi, lo, value)` records in the order produced by the stable radix sorts.

struct PairParams {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: PairParams;
@group(0) @binding(1) var<storage, read> hi_src: array<u32>;
@group(0) @binding(2) var<storage, read> lo_src: array<u32>;
@group(0) @binding(3) var<storage, read> val_src: array<u32>;
@group(0) @binding(4) var<storage, read> order: array<u32>;
@group(0) @binding(5) var<storage, read_write> hi_dst: array<u32>;
@group(0) @binding(6) var<storage, read_write> lo_dst: array<u32>;
@group(0) @binding(7) var<storage, read_write> val_dst: array<u32>;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let gid = global_id.x + global_id.y * grid.x * 64u;
    if (gid < params.n) {
        let idx = order[gid];
        hi_dst[gid] = hi_src[idx];
        lo_dst[gid] = lo_src[idx];
        val_dst[gid] = val_src[idx];
    }
}
