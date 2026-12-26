// Per-workgroup histogram of the 8-bit digit at params.shift.
// Each workgroup counts the digits of its 64 elements into a 256-bin local histogram
// using shared atomics, then writes its block's slice of the bin-major `hist`
// (`hist[bin * blocks + block]`).

struct RadixParams {
    n: u32,
    blocks: u32,
    shift: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: RadixParams;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> hist: array<u32>;

var<workgroup> local_hist: array<atomic<u32>, 256>;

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

    var b = lane;
    loop {
        if (b >= 256u) {
            break;
        }
        atomicStore(&local_hist[b], 0u);
        b = b + 64u;
    }
    workgroupBarrier();

    if (gid < params.n) {
        atomicAdd(&local_hist[(keys[gid] >> params.shift) & 255u], 1u);
    }
    workgroupBarrier();

    b = lane;
    loop {
        if (b >= 256u) {
            break;
        }
        hist[b * params.blocks + block] = atomicLoad(&local_hist[b]);
        b = b + 64u;
    }
}
