// Reduce per-block histograms into one total per digit bin.
// One workgroup per bin sums the bin's contiguous row `hist[bin * blocks .. +blocks]` with a
// strided lane loop, then a shared-memory Hillis-Steele reduction writes the total. Integer
// addition is associative, so the total equals the former serial sum.

struct RadixParams {
    n: u32,
    blocks: u32,
    shift: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: RadixParams;
@group(0) @binding(1) var<storage, read> hist: array<u32>;
@group(0) @binding(2) var<storage, read_write> bin_totals: array<u32>;

var<workgroup> partials: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) local_id: vec3<u32>,
        @builtin(workgroup_id) workgroup_id: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>) {
    let lane = local_id.x;
    let bin = workgroup_id.x + workgroup_id.y * grid.x;
    if (bin >= 256u) {
        return;
    }
    let row = bin * params.blocks;

    var sum = 0u;
    var b = lane;
    loop {
        if (b >= params.blocks) {
            break;
        }
        sum = sum + hist[row + b];
        b = b + 64u;
    }
    partials[lane] = sum;
    workgroupBarrier();

    var offset = 1u;
    loop {
        if (offset >= 64u) {
            break;
        }
        var add = 0u;
        if (lane >= offset) {
            add = partials[lane - offset];
        }
        workgroupBarrier();
        partials[lane] = partials[lane] + add;
        workgroupBarrier();
        offset = offset * 2u;
    }
    if (lane == 63u) {
        bin_totals[bin] = partials[63];
    }
}
