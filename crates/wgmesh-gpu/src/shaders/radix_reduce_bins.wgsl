// Reduce per-block histograms into one total per digit bin.
// One invocation per bin sums `hist[b * 256 + bin]` for blocks `b` in ascending order,
// which keeps the summation deterministic for a fixed input.

struct RadixParams {
    n: u32,
    blocks: u32,
    shift: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: RadixParams;
@group(0) @binding(1) var<storage, read> hist: array<u32>;
@group(0) @binding(2) var<storage, read_write> bin_totals: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) local_id: vec3<u32>,
        @builtin(workgroup_id) workgroup_id: vec3<u32>) {
    let lane = local_id.x;
    let bin = workgroup_id.x * 64u + lane;
    if (bin < 256u) {
        var sum = 0u;
        var b = 0u;
        loop {
            if (b >= params.blocks) {
                break;
            }
            sum = sum + hist[b * 256u + bin];
            b = b + 1u;
        }
        bin_totals[bin] = sum;
    }
}
