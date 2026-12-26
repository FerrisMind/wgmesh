// Stable scatter of (key, value) pairs by the 8-bit digit at params.shift.
// Each workgroup ranks its active lanes by digit using an O(64) shared-memory comparison scan,
// then writes to its block's precomputed per-bin offset. No atomics are used.

struct RadixParams {
    n: u32,
    blocks: u32,
    shift: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: RadixParams;
@group(0) @binding(1) var<storage, read> keys_in: array<u32>;
@group(0) @binding(2) var<storage, read> values_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> values_out: array<u32>;
@group(0) @binding(5) var<storage, read> hist_offsets: array<u32>;

var<workgroup> digits: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>,
        @builtin(workgroup_id) workgroup_id: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>) {
    let lane = local_id.x;
    let block = workgroup_id.x + workgroup_id.y * grid.x;
    if (block >= params.blocks) {
        return;
    }
    let gid = global_id.x + global_id.y * grid.x * 64u;
    let in_range = gid < params.n;

    var k = 0u;
    var d = 0xFFFFFFFFu;
    if (in_range) {
        k = keys_in[gid];
        d = (k >> params.shift) & 255u;
    }
    digits[lane] = d;
    workgroupBarrier();

    if (in_range) {
        var rank = 0u;
        var i = 0u;
        loop {
            if (i >= lane) {
                break;
            }
            if (digits[i] == d) {
                rank = rank + 1u;
            }
            i = i + 1u;
        }
        let pos = hist_offsets[d * params.blocks + block] + rank;
        keys_out[pos] = k;
        values_out[pos] = values_in[gid];
    }
}
