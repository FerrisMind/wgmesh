// Deduplicate sorted `(hi, lo)` records on a single invocation, keeping the minimum value.
// Writes the unique record count into `dedup_meta[0]`.

struct PairParams {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: PairParams;
@group(0) @binding(1) var<storage, read> hi: array<u32>;
@group(0) @binding(2) var<storage, read> lo: array<u32>;
@group(0) @binding(3) var<storage, read> val: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_hi: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_lo: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_val: array<u32>;
@group(0) @binding(7) var<storage, read_write> dedup_meta: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if (global_id.x != 0u) {
        return;
    }
    var count = 0u;
    var i = 0u;
    loop {
        if (i >= params.n) {
            break;
        }
        let h = hi[i];
        let l = lo[i];
        let v = val[i];
        if (i == 0u || h != hi[i - 1u] || l != lo[i - 1u]) {
            out_hi[count] = h;
            out_lo[count] = l;
            out_val[count] = v;
            count = count + 1u;
        } else {
            out_val[count - 1u] = min(out_val[count - 1u], v);
        }
        i = i + 1u;
    }
    dedup_meta[0] = count;
}
