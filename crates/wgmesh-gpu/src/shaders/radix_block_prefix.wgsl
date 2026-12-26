// Per-bin exclusive prefix over workgroup histograms, starting from the bin offset.
// One workgroup per bin sums the lower bin totals for its global offset, then scans the
// bin's contiguous row in chunks of 64 with a Hillis-Steele scan and a running carry.

struct RadixParams {
    n: u32,
    blocks: u32,
    shift: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: RadixParams;
@group(0) @binding(1) var<storage, read> hist: array<u32>;
@group(0) @binding(2) var<storage, read> bin_totals: array<u32>;
@group(0) @binding(3) var<storage, read_write> bin_offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> hist_offsets: array<u32>;

var<workgroup> tile: array<u32, 64>;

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

    var bin_offset = 0u;
    var lower = 0u;
    loop {
        if (lower >= bin) {
            break;
        }
        bin_offset = bin_offset + bin_totals[lower];
        lower = lower + 1u;
    }
    if (lane == 0u) {
        bin_offsets[bin] = bin_offset;
    }

    var chunk = 0u;
    loop {
        if (chunk * 64u >= params.blocks) {
            break;
        }
        let block = chunk * 64u + lane;
        let in_range = block < params.blocks;
        var value = 0u;
        if (in_range) {
            value = hist[row + block];
        }
        tile[lane] = value;
        workgroupBarrier();

        var offset = 1u;
        loop {
            if (offset >= 64u) {
                break;
            }
            var add = 0u;
            if (lane >= offset) {
                add = tile[lane - offset];
            }
            workgroupBarrier();
            tile[lane] = tile[lane] + add;
            workgroupBarrier();
            offset = offset * 2u;
        }

        if (in_range) {
            hist_offsets[row + block] = bin_offset + tile[lane] - value;
        }
        workgroupBarrier();
        bin_offset = bin_offset + tile[63];
        workgroupBarrier();
        chunk = chunk + 1u;
    }
}
