// Prefix sum (scan) of u32 values in three compute passes:
//   1. block_scan     - per-workgroup local exclusive scan and block totals
//   2. scan_block_sums - exclusive scan over the block totals (single workgroup)
//   3. add_offsets    - add block offsets and, for inclusive scans, the original value

struct ScanParams {
    n: u32,
    blocks: u32,
    inclusive: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: ScanParams;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(3) var<storage, read_write> block_offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> output: array<u32>;

var<workgroup> block_tile: array<u32, 64>;
var<workgroup> sums_tile: array<u32, 64>;
var<workgroup> sums_carry: u32;

@compute @workgroup_size(64)
fn block_scan(@builtin(global_invocation_id) global_id: vec3<u32>,
              @builtin(local_invocation_id) local_id: vec3<u32>,
              @builtin(num_workgroups) grid: vec3<u32>) {
    let lane = local_id.x;
    let block = (global_id.x + global_id.y * grid.x * 64u) / 64u;
    if (block >= params.blocks) {
        return;
    }
    let gid = block * 64u + lane;
    let in_range = gid < params.n;

    var v = 0u;
    if (in_range) {
        v = input[gid];
    }
    block_tile[lane] = v;
    workgroupBarrier();

    var offset = 1u;
    loop {
        if (offset >= 64u) {
            break;
        }
        var add = 0u;
        if (lane >= offset) {
            add = block_tile[lane - offset];
        }
        workgroupBarrier();
        block_tile[lane] = block_tile[lane] + add;
        workgroupBarrier();
        offset = offset * 2u;
    }

    if (in_range) {
        output[gid] = block_tile[lane] - v;
    }
    if (lane == 0u) {
        block_sums[block] = block_tile[63];
    }
}

@compute @workgroup_size(64)
fn scan_block_sums(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lane = local_id.x;
    if (lane == 0u) {
        sums_carry = 0u;
    }

    var chunk = 0u;
    let chunks = (params.blocks + 63u) / 64u;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let idx = chunk * 64u + lane;
        let in_range = idx < params.blocks;

        var v = 0u;
        if (in_range) {
            v = block_sums[idx];
        }
        sums_tile[lane] = v;
        workgroupBarrier();

        var offset = 1u;
        loop {
            if (offset >= 64u) {
                break;
            }
            var add = 0u;
            if (lane >= offset) {
                add = sums_tile[lane - offset];
            }
            workgroupBarrier();
            sums_tile[lane] = sums_tile[lane] + add;
            workgroupBarrier();
            offset = offset * 2u;
        }

        if (in_range) {
            block_offsets[idx] = sums_tile[lane] - v + sums_carry;
        }
        workgroupBarrier();
        if (lane == 0u) {
            sums_carry = sums_carry + sums_tile[63];
        }
        workgroupBarrier();
        chunk = chunk + 1u;
    }
}

@compute @workgroup_size(64)
fn add_offsets(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let gid = global_id.x + global_id.y * grid.x * 64u;
    if (gid < params.n) {
        var extra = 0u;
        if (params.inclusive != 0u) {
            extra = input[gid];
        }
        output[gid] = output[gid] + block_offsets[gid / 64u] + extra;
    }
}
