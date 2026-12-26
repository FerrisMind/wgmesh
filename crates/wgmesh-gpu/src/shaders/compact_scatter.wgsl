// Stable compaction scatter pass.
// For every index whose mask is non-zero, writes values[gid] to output[prefix[gid]].
// `prefix` holds the exclusive prefix sum of the 0/1 mask flags, so input order is preserved
// and offsets are unique.

struct CompactParams {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: CompactParams;
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read> prefix: array<u32>;
@group(0) @binding(3) var<storage, read> values: array<u32>;
@group(0) @binding(4) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let gid = global_id.x + global_id.y * grid.x * 64u;
    if (gid < params.n && mask[gid] != 0u) {
        output[prefix[gid]] = values[gid];
    }
}
