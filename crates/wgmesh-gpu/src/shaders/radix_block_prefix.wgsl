// Per-bin exclusive prefix sum over workgroup histograms.
// One invocation per bin walks blocks in ascending order, starting from the global bin offset.

struct RadixParams {
    n: u32,
    blocks: u32,
    shift: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: RadixParams;
@group(0) @binding(1) var<storage, read> hist: array<u32>;
@group(0) @binding(2) var<storage, read> bin_offsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> hist_offsets: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) local_id: vec3<u32>,
        @builtin(workgroup_id) workgroup_id: vec3<u32>) {
    let lane = local_id.x;
    let bin = workgroup_id.x * 64u + lane;
    if (bin < 256u) {
        var running = bin_offsets[bin];
        var b = 0u;
        loop {
            if (b >= params.blocks) {
                break;
            }
            hist_offsets[b * 256u + bin] = running;
            running = running + hist[b * 256u + bin];
            b = b + 1u;
        }
    }
}
