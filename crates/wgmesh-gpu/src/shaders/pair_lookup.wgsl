// Binary search of unique sorted `(hi, lo)` records for each query key.

struct PairParams {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct PairKey {
    hi: u32,
    lo: u32,
};

@group(0) @binding(0) var<uniform> params: PairParams;
@group(0) @binding(1) var<storage, read> uniq_hi: array<u32>;
@group(0) @binding(2) var<storage, read> uniq_lo: array<u32>;
@group(0) @binding(3) var<storage, read> uniq_val: array<u32>;
@group(0) @binding(4) var<storage, read> lookup_meta: array<u32>;
@group(0) @binding(5) var<storage, read> queries: array<PairKey>;
@group(0) @binding(6) var<storage, read_write> out_values: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_found: array<u32>;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let gid = global_id.x + global_id.y * grid.x * 64u;
    if (gid >= params.n) {
        return;
    }
    let q = queries[gid];
    let count = lookup_meta[0];
    var left = 0u;
    var right = count;
    loop {
        if (left >= right) {
            break;
        }
        let mid = left + (right - left) / 2u;
        let h = uniq_hi[mid];
        let l = uniq_lo[mid];
        if (h < q.hi || (h == q.hi && l < q.lo)) {
            left = mid + 1u;
        } else {
            right = mid;
        }
    }
    var found = 0u;
    var value = 0u;
    if (left < count) {
        if (uniq_hi[left] == q.hi && uniq_lo[left] == q.lo) {
            found = 1u;
            value = uniq_val[left];
        }
    }
    out_found[gid] = found;
    out_values[gid] = value;
}
