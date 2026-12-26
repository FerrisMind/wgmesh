// GPU narrow-band dual-contouring remesh kernels.
//
// Concatenated after `mesh_exact_math.wgsl` and `mesh_bvh_common.wgsl`;
// declares the module-scope `bvh_nodes`/`bvh_triangles` bindings read by the
// shared closest traversal. All floating-point arithmetic routes through the
// shared exact `xm_` helpers with the runtime zero word `params.zero`, so
// results match the non-fused IEEE-754 round-to-nearest-even CPU reference.
// Every entry uses 64-wide workgroups, bounds guards, and at most seven
// storage bindings plus one shared uniform parameter block. Two-word keys
// `(hi, lo)` are used throughout instead of packed 64-bit integers.

struct RemeshParams {
    count: u32,
    aux0: u32,
    aux1: u32,
    aux2: u32,
    resolution: f32,
    eps: f32,
    threshold: f32,
    scale: f32,
    project_back: f32,
    zero: f32,
    _pad1: f32,
    _pad2: f32,
    center: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: RemeshParams;

@group(0) @binding(1) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> bvh_triangles: array<BvhTriangle>;

@group(0) @binding(3) var<storage, read> coords_in: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> coords_out: array<vec4<u32>>;

@group(0) @binding(5) var<storage, read_write> flags_arr: array<u32>;

@group(0) @binding(6) var<storage, read_write> hi_arr: array<u32>;
@group(0) @binding(7) var<storage, read_write> lo_arr: array<u32>;
@group(0) @binding(8) var<storage, read_write> payload_arr: array<u32>;

@group(0) @binding(9) var<storage, read_write> unique_hi_arr: array<u32>;
@group(0) @binding(10) var<storage, read_write> unique_lo_arr: array<u32>;
@group(0) @binding(11) var<storage, read_write> values_arr: array<f32>;
@group(0) @binding(12) var<storage, read_write> dual_arr: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read_write> intersected_arr: array<vec4<i32>>;

@group(0) @binding(14) var<storage, read_write> quads_arr: array<vec4<u32>>;
@group(0) @binding(15) var<storage, read_write> dirs_arr: array<i32>;
@group(0) @binding(16) var<storage, read_write> quads_out_arr: array<vec4<u32>>;
@group(0) @binding(17) var<storage, read_write> dirs_out_arr: array<i32>;

@group(0) @binding(18) var<storage, read> prefix_arr: array<u32>;
@group(0) @binding(19) var<storage, read_write> voxel_to_new_arr: array<u32>;
@group(0) @binding(20) var<storage, read_write> vertices_arr: array<vec4<f32>>;
@group(0) @binding(21) var<storage, read_write> faces_out_arr: array<vec4<u32>>;

@group(0) @binding(22) var<storage, read_write> used_bits: array<atomic<u32>>;

const REMESH_INVALID: u32 = 0xffffffffu;

fn remesh_edges_cross(val1: f32, val2: f32) -> bool {
    return (val1 < 0.0 && val2 >= 0.0) || (val1 >= 0.0 && val2 < 0.0);
}

fn remesh_edge_sign(val1: f32, val2: f32) -> i32 {
    if (val1 < 0.0 && val2 >= 0.0) {
        return 1;
    }
    if (val1 >= 0.0 && val2 < 0.0) {
        return -1;
    }
    return 0;
}

fn remesh_unsigned_distance(point: vec3<f32>, z: u32) -> f32 {
    let hit = bvh_closest_hit(point, z);
    var distance = 0.0;
    if (hit.dist_sq > 0.0) {
        distance = xm_sqrt(hit.dist_sq, z);
    }
    return distance;
}

fn remesh_find_unique_corner(hi: u32, lo: u32, n: u32) -> u32 {
    var left = 0u;
    var right = n;
    loop {
        if (left >= right) {
            break;
        }
        let mid = left + (right - left) / 2u;
        let mhi = unique_hi_arr[mid];
        let mlo = unique_lo_arr[mid];
        if (mhi < hi || (mhi == hi && mlo < lo)) {
            left = mid + 1u;
        } else {
            right = mid;
        }
    }
    if (left < n) {
        if (unique_hi_arr[left] == hi && unique_lo_arr[left] == lo) {
            return left;
        }
    }
    return REMESH_INVALID;
}

fn remesh_find_voxel_key(hi: u32, lo: u32, n: u32) -> u32 {
    var left = 0u;
    var right = n;
    loop {
        if (left >= right) {
            break;
        }
        let mid = left + (right - left) / 2u;
        let mhi = hi_arr[mid];
        let mlo = lo_arr[mid];
        if (mhi < hi || (mhi == hi && mlo < lo)) {
            left = mid + 1u;
        } else {
            right = mid;
        }
    }
    if (left < n) {
        if (hi_arr[left] == hi && lo_arr[left] == lo) {
            return left;
        }
    }
    return REMESH_INVALID;
}

// CPU/reference alignment metric uses the first four entries of the pattern
// (`triangles[0..4]`), not the quad's four corners directly.
fn remesh_alignment(t0: u32, t1: u32, t2: u32, t3: u32, z: u32) -> f32 {
    let p0 = vertices_arr[t0].xyz;
    let p1 = vertices_arr[t1].xyz;
    let p2 = vertices_arr[t2].xyz;
    let p3 = vertices_arr[t3].xyz;
    let normals0 = bvh_cross3(
        bvh_sub3(p1, p0, z), bvh_sub3(p2, p0, z), z
    );
    let normals1 = bvh_cross3(
        bvh_sub3(p2, p1, z), bvh_sub3(p3, p1, z), z
    );
    return xm_babs(bvh_dot3(normals0, normals1, z));
}

fn remesh_split_index(direction: i32, split: u32, k: u32) -> u32 {
    if (split == 0u) {
        if (direction == 1) {
            // split1 p: [0, 2, 1, 0, 3, 2]
            if (k == 0u || k == 3u) { return 0u; }
            if (k == 1u || k == 5u) { return 2u; }
            if (k == 2u) { return 1u; }
            return 3u;
        }
        // split1 n: [0, 1, 2, 0, 2, 3]
        if (k == 0u || k == 3u) { return 0u; }
        if (k == 1u) { return 1u; }
        if (k == 2u || k == 4u) { return 2u; }
        return 3u;
    }
    if (direction == 1) {
        // split2 p: [0, 3, 1, 3, 2, 1]
        if (k == 0u) { return 0u; }
        if (k == 1u || k == 3u) { return 3u; }
        if (k == 2u || k == 5u) { return 1u; }
        return 2u;
    }
    // split2 n: [0, 1, 3, 3, 1, 2]
    if (k == 0u) { return 0u; }
    if (k == 1u || k == 4u) { return 1u; }
    if (k == 2u || k == 3u) { return 3u; }
    return 2u;
}

fn remesh_mark_bit(voxel: u32, active_count: u32, words: u32) {
    if (voxel >= active_count) {
        return;
    }
    let word = voxel >> 5u;
    if (word >= words) {
        return;
    }
    atomicOr(&used_bits[word], 1u << (voxel & 31u));
}

@compute @workgroup_size(64)
fn init_grid(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    let base = params.aux0;
    if (base == 0u) {
        return;
    }
    let plane = base * base;
    let x = index / plane;
    let rem = index % plane;
    let y = rem / base;
    let z = rem % base;
    coords_out[index] = vec4<u32>(x, y, z, 0u);
}

@compute @workgroup_size(64)
fn filter_cells(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    let z = bitcast<u32>(params.zero);
    let coord = coords_in[index];
    let res = params.resolution;
    let point = vec3<f32>(
        bvh_add(
            bvh_mul(
                bvh_sub(
                    bvh_div(bvh_add(f32(coord.x), 0.5, z), res, z), 0.5, z
                ),
                params.scale,
                z
            ),
            params.center.x,
            z
        ),
        bvh_add(
            bvh_mul(
                bvh_sub(
                    bvh_div(bvh_add(f32(coord.y), 0.5, z), res, z), 0.5, z
                ),
                params.scale,
                z
            ),
            params.center.y,
            z
        ),
        bvh_add(
            bvh_mul(
                bvh_sub(
                    bvh_div(bvh_add(f32(coord.z), 0.5, z), res, z), 0.5, z
                ),
                params.scale,
                z
            ),
            params.center.z,
            z
        )
    );
    let udf = remesh_unsigned_distance(point, z);
    var keep = 0u;
    if (xm_babs(bvh_sub(udf, params.eps, z)) < params.threshold) {
        keep = 1u;
    }
    flags_arr[index] = keep;
}

@compute @workgroup_size(64)
fn compact_coords(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    if (flags_arr[index] == 0u) {
        return;
    }
    let destination = prefix_arr[index] - 1u;
    if (destination < arrayLength(&coords_out)) {
        coords_out[destination] = coords_in[index];
    }
}

@compute @workgroup_size(64)
fn expand_children(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    let coord = coords_in[index];
    for (var local = 0u; local < 8u; local = local + 1u) {
        let ox = local & 1u;
        let oy = (local >> 1u) & 1u;
        let oz = (local >> 2u) & 1u;
        let out = index * 8u + local;
        if (out < arrayLength(&coords_out)) {
            coords_out[out] = vec4<u32>(
                coord.x * 2u + ox,
                coord.y * 2u + oy,
                coord.z * 2u + oz,
                0u
            );
        }
    }
}

@compute @workgroup_size(64)
fn corner_keys(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    let voxel_index = index / 8u;
    let local = index % 8u;
    let voxel = coords_in[voxel_index];
    let cx = voxel.x + (local & 1u);
    let cy = voxel.y + ((local >> 1u) & 1u);
    let cz = voxel.z + ((local >> 2u) & 1u);
    hi_arr[index] = cx * params.aux0 + cy;
    lo_arr[index] = cz;
    payload_arr[index] = index;
}

@compute @workgroup_size(64)
fn corner_unique_flags(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    var unique = 1u;
    if (index > 0u) {
        let previous = index - 1u;
        if (hi_arr[index] == hi_arr[previous] && lo_arr[index] == lo_arr[previous]) {
            unique = 0u;
        }
    }
    flags_arr[index] = unique;
}

@compute @workgroup_size(64)
fn corner_scatter_unique(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    if (flags_arr[index] == 0u) {
        return;
    }
    let destination = prefix_arr[index] - 1u;
    if (destination < arrayLength(&unique_hi_arr) && destination < arrayLength(&unique_lo_arr)) {
        unique_hi_arr[destination] = hi_arr[index];
        unique_lo_arr[destination] = lo_arr[index];
    }
}

@compute @workgroup_size(64)
fn corner_values(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    let z = bitcast<u32>(params.zero);
    let hi = unique_hi_arr[index];
    let lo = unique_lo_arr[index];
    let side = params.aux0;
    let cx = hi / side;
    let cy = hi % side;
    let cz = lo;
    let res = params.resolution;
    let point = vec3<f32>(
        bvh_add(
            bvh_mul(
                bvh_sub(bvh_div(f32(cx), res, z), 0.5, z),
                params.scale,
                z
            ),
            params.center.x,
            z
        ),
        bvh_add(
            bvh_mul(
                bvh_sub(bvh_div(f32(cy), res, z), 0.5, z),
                params.scale,
                z
            ),
            params.center.y,
            z
        ),
        bvh_add(
            bvh_mul(
                bvh_sub(bvh_div(f32(cz), res, z), 0.5, z),
                params.scale,
                z
            ),
            params.center.z,
            z
        )
    );
    values_arr[index] = bvh_sub(remesh_unsigned_distance(point, z), params.eps, z);
}

@compute @workgroup_size(64)
fn dual_contour(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    let z = bitcast<u32>(params.zero);
    let voxel = coords_in[index];
    let unique_count = params.aux0;
    let side = params.aux1;
    var values: array<f32, 8>;
    for (var local = 0u; local < 8u; local = local + 1u) {
        let cx = voxel.x + (local & 1u);
        let cy = voxel.y + ((local >> 1u) & 1u);
        let cz = voxel.z + ((local >> 2u) & 1u);
        let hi = cx * side + cy;
        let lo = cz;
        let found = remesh_find_unique_corner(hi, lo, unique_count);
        if (found < unique_count) {
            values[local] = values_arr[found];
        } else {
            values[local] = 0.0;
        }
    }

    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var count = 0u;
    var signs = vec3<i32>(0, 0, 0);

    // X edges: low = (u << 1) | (v << 2), high = low | 1.
    for (var u = 0u; u <= 1u; u = u + 1u) {
        for (var v = 0u; v <= 1u; v = v + 1u) {
            let low = (u << 1u) | (v << 2u);
            let high = low | 1u;
            let val1 = values[low];
            let val2 = values[high];
            if (remesh_edges_cross(val1, val2)) {
                let t = bvh_div(
                    xm_bneg(val1), bvh_sub(val2, val1, z), z
                );
                let sx = bvh_add(f32(voxel.x), t, z);
                sum.x = bvh_add(sum.x, sx, z);
                sum.y = bvh_add(sum.y, f32(voxel.y + u), z);
                sum.z = bvh_add(sum.z, f32(voxel.z + v), z);
                count = count + 1u;
            }
            if (u == 1u && v == 1u) {
                signs.x = remesh_edge_sign(val1, val2);
            }
        }
    }

    // Y edges: low = u | (v << 2), high = low | 2.
    for (var u = 0u; u <= 1u; u = u + 1u) {
        for (var v = 0u; v <= 1u; v = v + 1u) {
            let low = u | (v << 2u);
            let high = low | 2u;
            let val1 = values[low];
            let val2 = values[high];
            if (remesh_edges_cross(val1, val2)) {
                let t = bvh_div(
                    xm_bneg(val1), bvh_sub(val2, val1, z), z
                );
                let sy = bvh_add(f32(voxel.y), t, z);
                sum.x = bvh_add(sum.x, f32(voxel.x + u), z);
                sum.y = bvh_add(sum.y, sy, z);
                sum.z = bvh_add(sum.z, f32(voxel.z + v), z);
                count = count + 1u;
            }
            if (u == 1u && v == 1u) {
                signs.y = remesh_edge_sign(val1, val2);
            }
        }
    }

    // Z edges: low = u | (v << 1), high = low | 4.
    for (var u = 0u; u <= 1u; u = u + 1u) {
        for (var v = 0u; v <= 1u; v = v + 1u) {
            let low = u | (v << 1u);
            let high = low | 4u;
            let val1 = values[low];
            let val2 = values[high];
            if (remesh_edges_cross(val1, val2)) {
                let t = bvh_div(
                    xm_bneg(val1), bvh_sub(val2, val1, z), z
                );
                let sz = bvh_add(f32(voxel.z), t, z);
                sum.x = bvh_add(sum.x, f32(voxel.x + u), z);
                sum.y = bvh_add(sum.y, f32(voxel.y + v), z);
                sum.z = bvh_add(sum.z, sz, z);
                count = count + 1u;
            }
            if (u == 1u && v == 1u) {
                signs.z = remesh_edge_sign(val1, val2);
            }
        }
    }

    var position = vec3<f32>(0.0, 0.0, 0.0);
    if (count > 0u) {
        let divisor = f32(count);
        position = vec3<f32>(
            bvh_div(sum.x, divisor, z),
            bvh_div(sum.y, divisor, z),
            bvh_div(sum.z, divisor, z)
        );
    } else {
        position = vec3<f32>(
            bvh_add(f32(voxel.x), 0.5, z),
            bvh_add(f32(voxel.y), 0.5, z),
            bvh_add(f32(voxel.z), 0.5, z)
        );
    }
    dual_arr[index] = vec4<f32>(position.x, position.y, position.z, 0.0);
    intersected_arr[index] = vec4<i32>(signs.x, signs.y, signs.z, 0);
}

@compute @workgroup_size(64)
fn voxel_keys(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    let voxel = coords_in[index];
    let side = params.aux0;
    hi_arr[index] = voxel.x * side + voxel.y;
    lo_arr[index] = voxel.z;
}

@compute @workgroup_size(64)
fn iota(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    payload_arr[index] = index;
}

@compute @workgroup_size(64)
fn quad_candidates(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let candidate = global_id.x + global_id.y * grid.x * 64u;
    if (candidate >= params.count) {
        return;
    }
    let active_count = params.aux0;
    let side = params.aux1;
    let resolution = params.aux2;
    let voxel_index = candidate / 3u;
    let axis = candidate % 3u;
    if (voxel_index >= active_count) {
        return;
    }
    let voxel = coords_in[voxel_index];
    let signs = intersected_arr[voxel_index];
    var direction = 0i;
    if (axis == 0u) {
        direction = signs.x;
    } else if (axis == 1u) {
        direction = signs.y;
    } else {
        direction = signs.z;
    }
    if (direction == 0) {
        quads_arr[candidate] = vec4<u32>(REMESH_INVALID, REMESH_INVALID, REMESH_INVALID, REMESH_INVALID);
        dirs_arr[candidate] = 0;
        return;
    }

    var offsets: array<vec3<i32>, 4>;
    if (axis == 0u) {
        offsets[0] = vec3<i32>(0, 0, 0);
        offsets[1] = vec3<i32>(0, 0, 1);
        offsets[2] = vec3<i32>(0, 1, 1);
        offsets[3] = vec3<i32>(0, 1, 0);
    } else if (axis == 1u) {
        offsets[0] = vec3<i32>(0, 0, 0);
        offsets[1] = vec3<i32>(1, 0, 0);
        offsets[2] = vec3<i32>(1, 0, 1);
        offsets[3] = vec3<i32>(0, 0, 1);
    } else {
        offsets[0] = vec3<i32>(0, 0, 0);
        offsets[1] = vec3<i32>(0, 1, 0);
        offsets[2] = vec3<i32>(1, 1, 0);
        offsets[3] = vec3<i32>(1, 0, 0);
    }

    var quad = array<u32, 4>(0u, 0u, 0u, 0u);
    var complete = true;
    for (var slot = 0u; slot < 4u; slot = slot + 1u) {
        let neighbor_x = i32(voxel.x) + offsets[slot].x;
        let neighbor_y = i32(voxel.y) + offsets[slot].y;
        let neighbor_z = i32(voxel.z) + offsets[slot].z;
        if (neighbor_x < 0 || neighbor_y < 0 || neighbor_z < 0
            || neighbor_x >= i32(resolution)
            || neighbor_y >= i32(resolution)
            || neighbor_z >= i32(resolution)) {
            complete = false;
            break;
        }
        let nx = u32(neighbor_x);
        let ny = u32(neighbor_y);
        let nz = u32(neighbor_z);
        let key_hi = nx * side + ny;
        let key_lo = nz;
        let found = remesh_find_voxel_key(key_hi, key_lo, active_count);
        if (found >= active_count || found >= arrayLength(&payload_arr)) {
            complete = false;
            break;
        }
        quad[slot] = payload_arr[found];
    }
    if (!complete) {
        quads_arr[candidate] = vec4<u32>(REMESH_INVALID, REMESH_INVALID, REMESH_INVALID, REMESH_INVALID);
        dirs_arr[candidate] = 0;
        return;
    }
    quads_arr[candidate] = vec4<u32>(quad[0], quad[1], quad[2], quad[3]);
    dirs_arr[candidate] = direction;
}

@compute @workgroup_size(64)
fn quad_flags(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    let quad = quads_arr[index];
    var valid = 1u;
    if (quad.x == REMESH_INVALID || quad.y == REMESH_INVALID
        || quad.z == REMESH_INVALID || quad.w == REMESH_INVALID) {
        valid = 0u;
    }
    flags_arr[index] = valid;
}

@compute @workgroup_size(64)
fn compact_quads(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    if (flags_arr[index] == 0u) {
        return;
    }
    let destination = prefix_arr[index] - 1u;
    if (destination < arrayLength(&quads_out_arr) && destination < arrayLength(&dirs_out_arr)) {
        quads_out_arr[destination] = quads_arr[index];
        dirs_out_arr[destination] = dirs_arr[index];
    }
}

@compute @workgroup_size(64)
fn clear_used(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    atomicStore(&used_bits[index], 0u);
}

@compute @workgroup_size(64)
fn mark_used(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    let quad = quads_arr[index];
    remesh_mark_bit(quad.x, params.aux0, params.aux1);
    remesh_mark_bit(quad.y, params.aux0, params.aux1);
    remesh_mark_bit(quad.z, params.aux0, params.aux1);
    remesh_mark_bit(quad.w, params.aux0, params.aux1);
}

@compute @workgroup_size(64)
fn used_to_u32(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    let word = index >> 5u;
    var used = 0u;
    if (word < params.aux0) {
        let bits = atomicLoad(&used_bits[word]);
        if ((bits & (1u << (index & 31u))) != 0u) {
            used = 1u;
        }
    }
    flags_arr[index] = used;
}

@compute @workgroup_size(64)
fn used_positions(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    if (flags_arr[index] != 0u) {
        let z = bitcast<u32>(params.zero);
        let destination = prefix_arr[index] - 1u;
        let dual = dual_arr[index];
        let res = params.resolution;
        let position = vec3<f32>(
            bvh_add(
                bvh_mul(
                    bvh_sub(bvh_div(dual.x, res, z), 0.5, z),
                    params.scale,
                    z
                ),
                params.center.x,
                z
            ),
            bvh_add(
                bvh_mul(
                    bvh_sub(bvh_div(dual.y, res, z), 0.5, z),
                    params.scale,
                    z
                ),
                params.center.y,
                z
            ),
            bvh_add(
                bvh_mul(
                    bvh_sub(bvh_div(dual.z, res, z), 0.5, z),
                    params.scale,
                    z
                ),
                params.center.z,
                z
            )
        );
        if (destination < arrayLength(&vertices_arr)) {
            vertices_arr[destination] = vec4<f32>(position.x, position.y, position.z, 0.0);
        }
        voxel_to_new_arr[index] = destination;
    } else {
        voxel_to_new_arr[index] = REMESH_INVALID;
    }
}

@compute @workgroup_size(64)
fn triangulate(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    let face_base = index * 2u;
    if (face_base + 1u >= arrayLength(&faces_out_arr)) {
        return;
    }
    let active_count = params.aux1;
    let vertex_count = params.aux0;
    let z = bitcast<u32>(params.zero);
    let quad = quads_arr[index];
    let direction = dirs_arr[index];
    if (quad.x >= active_count || quad.y >= active_count
        || quad.z >= active_count || quad.w >= active_count) {
        faces_out_arr[face_base] = vec4<u32>(0u, 0u, 0u, 0u);
        faces_out_arr[face_base + 1u] = vec4<u32>(0u, 0u, 0u, 0u);
        return;
    }
    let mapped = array<u32, 4>(
        voxel_to_new_arr[quad.x],
        voxel_to_new_arr[quad.y],
        voxel_to_new_arr[quad.z],
        voxel_to_new_arr[quad.w]
    );
    var valid = true;
    for (var k = 0u; k < 4u; k = k + 1u) {
        if (mapped[k] >= vertex_count) {
            valid = false;
        }
    }
    if (!valid) {
        faces_out_arr[face_base] = vec4<u32>(0u, 0u, 0u, 0u);
        faces_out_arr[face_base + 1u] = vec4<u32>(0u, 0u, 0u, 0u);
        return;
    }
    var tri1: array<u32, 6>;
    var tri2: array<u32, 6>;
    for (var k = 0u; k < 6u; k = k + 1u) {
        tri1[k] = mapped[remesh_split_index(direction, 0u, k)];
        tri2[k] = mapped[remesh_split_index(direction, 1u, k)];
    }
    let align1 = remesh_alignment(tri1[0], tri1[1], tri1[2], tri1[3], z);
    let align2 = remesh_alignment(tri2[0], tri2[1], tri2[2], tri2[3], z);
    var chosen: array<u32, 6>;
    if (align1 > align2) {
        chosen = tri1;
    } else {
        chosen = tri2;
    }
    faces_out_arr[face_base] = vec4<u32>(chosen[0], chosen[1], chosen[2], 0u);
    faces_out_arr[face_base + 1u] = vec4<u32>(chosen[3], chosen[4], chosen[5], 0u);
}

@compute @workgroup_size(64)
fn project_back(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count || index >= arrayLength(&vertices_arr)) {
        return;
    }
    let z = bitcast<u32>(params.zero);
    let point = vertices_arr[index].xyz;
    let hit = bvh_closest_hit(point, z);
    // `hit.position` is the UVW interpolation `u*a + v*b + w*c` of the
    // closest triangle's original vertices from `bvh_triangles`, matching the
    // CPU closest-point reconstruction.
    let projected = hit.position;
    let factor = params.project_back;
    vertices_arr[index] = vec4<f32>(
        bvh_sub(
            point.x,
            bvh_mul(
                factor, bvh_sub(point.x, projected.x, z), z
            ),
            z
        ),
        bvh_sub(
            point.y,
            bvh_mul(
                factor, bvh_sub(point.y, projected.y, z), z
            ),
            z
        ),
        bvh_sub(
            point.z,
            bvh_mul(
                factor, bvh_sub(point.z, projected.z, z), z
            ),
            z
        ),
        0.0
    );
}
