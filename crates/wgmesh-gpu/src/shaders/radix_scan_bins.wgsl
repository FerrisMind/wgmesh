// Exclusive prefix sum over the 256 digit bin totals.
// A single workgroup scans the bins in four chunks of 64 using a Hillis-Steele scan and a
// running carry across chunks.

struct RadixParams {
    n: u32,
    blocks: u32,
    shift: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: RadixParams;
@group(0) @binding(1) var<storage, read> bin_totals: array<u32>;
@group(0) @binding(2) var<storage, read_write> bin_offsets: array<u32>;

var<workgroup> tile: array<u32, 64>;
var<workgroup> carry: u32;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lane = local_id.x;
    if (lane == 0u) {
        carry = 0u;
    }
    workgroupBarrier();

    var chunk = 0u;
    loop {
        if (chunk >= 4u) {
            break;
        }
        let idx = chunk * 64u + lane;
        let in_range = idx < 256u;

        var v = 0u;
        if (in_range) {
            v = bin_totals[idx];
        }
        tile[lane] = v;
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
            bin_offsets[idx] = tile[lane] - v + carry;
        }
        workgroupBarrier();
        if (lane == 0u) {
            carry = carry + tile[63];
        }
        workgroupBarrier();
        chunk = chunk + 1u;
    }
}
