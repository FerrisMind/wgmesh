// Deterministic segmented sum of u32 values: one workgroup per segment.
// Each lane accumulates a strided partial sequentially in shared memory, then a
// fixed binary tree (strides 32..1) reduces the tile so the addition order is stable.

struct SegReduceParams {
    num_segments: u32,
    values_len: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: SegReduceParams;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> values: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;

var<workgroup> tile: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) workgroup_id: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>) {
    let seg = workgroup_id.x + workgroup_id.y * grid.x;
    let lane = local_id.x;
    if (seg >= params.num_segments) {
        return;
    }
    let start = offsets[seg];
    let end = offsets[seg + 1u];
    var acc = 0u;
    var i = start + lane;
    loop {
        if (i >= end) {
            break;
        }
        acc = acc + values[i];
        i = i + 64u;
    }
    tile[lane] = acc;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            tile[lane] = tile[lane] + tile[lane + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lane == 0u) {
        output[seg] = tile[0];
    }
}
