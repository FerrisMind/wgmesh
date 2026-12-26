// Open-addressed u32 -> u32 hash table in three entry points:
//   1. init   - fill table keys and values with the empty-slot sentinel
//   2. insert - linear-probe insert; duplicate keys keep the minimum value
//   3. lookup - linear-probe lookup writing one found flag and value per query

struct HashParams {
    table_size: u32,
    n: u32,
    _pad0: u32,
    _pad1: u32,
};

const EMPTY_KEY: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> params: HashParams;

// init bindings
@group(0) @binding(1) var<storage, read_write> init_keys: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> init_values: array<atomic<u32>>;

// insert bindings
@group(0) @binding(1) var<storage, read> in_keys: array<u32>;
@group(0) @binding(2) var<storage, read> in_values: array<u32>;
@group(0) @binding(3) var<storage, read_write> insert_keys: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> insert_values: array<atomic<u32>>;

// lookup bindings
@group(0) @binding(1) var<storage, read_write> lookup_keys: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> lookup_values: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> queries: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_values: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_found: array<u32>;

fn hash_u32(x: u32) -> u32 {
    var h = x;
    h = h ^ (h >> 16u);
    h = h * 0x85ebca6bu;
    h = h ^ (h >> 13u);
    h = h * 0xc2b2ae35u;
    h = h ^ (h >> 16u);
    return h;
}

@compute @workgroup_size(64)
fn init(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let gid = global_id.x + global_id.y * grid.x * 64u;
    if (gid < params.table_size) {
        atomicStore(&init_keys[gid], EMPTY_KEY);
        atomicStore(&init_values[gid], EMPTY_KEY);
    }
}

@compute @workgroup_size(64)
fn insert(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let gid = global_id.x + global_id.y * grid.x * 64u;
    if (gid >= params.n) {
        return;
    }
    let key = in_keys[gid];
    let val = in_values[gid];
    let mask = params.table_size - 1u;
    var slot = hash_u32(key) & mask;
    loop {
        let cmp = atomicCompareExchangeWeak(&insert_keys[slot], EMPTY_KEY, key);
        if (cmp.exchanged) {
            atomicMin(&insert_values[slot], val);
            break;
        }
        if (cmp.old_value == key) {
            atomicMin(&insert_values[slot], val);
            break;
        }
        if (cmp.old_value == EMPTY_KEY) {
            // Spurious weak-CAS failure on an empty slot: retry the same slot.
            continue;
        }
        slot = (slot + 1u) & mask;
    }
}

@compute @workgroup_size(64)
fn lookup(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let gid = global_id.x + global_id.y * grid.x * 64u;
    if (gid >= params.n) {
        return;
    }
    let key = queries[gid];
    let mask = params.table_size - 1u;
    var slot = hash_u32(key) & mask;
    var found = 0u;
    var value = 0u;
    var probes = 0u;
    loop {
        if (probes >= params.table_size) {
            break;
        }
        let k = atomicLoad(&lookup_keys[slot]);
        if (k == EMPTY_KEY) {
            break;
        }
        if (k == key) {
            found = 1u;
            value = atomicLoad(&lookup_values[slot]);
            break;
        }
        slot = (slot + 1u) & mask;
        probes = probes + 1u;
    }
    out_found[gid] = found;
    out_values[gid] = value;
}
