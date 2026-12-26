// GPU LBVH build kernels: vertex AABB reduction, triangle bounds/centroids,
// Morton codes, sorted triangle gather, guarded leaf nodes and bottom-up
// internal node union.
//
// All entries use 64 invocations per workgroup and read/write only GPU
// buffers. Leaf arithmetic is guarded: `start = 4 * leaf_slot`; when
// `start >= face_count` the leaf is a canonical empty node with
// `aux = (face_count, 0, 1, 0)` and the empty-AABB sentinel min = +inf,
// max = -inf, which internal unions ignore. WGSL member `aux` maps to Rust
// `BvhNode.meta` at byte offset 32 (48-byte layout).

struct BvhNode {
    min: vec4<f32>,
    max: vec4<f32>,
    aux: vec4<u32>,
};

struct BvhTriangle {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    face: vec4<u32>,
};

struct AabbInitParams {
    vertex_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct AabbReduceParams {
    block_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct TriangleBoundsParams {
    face_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct MortonParams {
    face_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    aabb_min: vec4<f32>,
    aabb_extent: vec4<f32>,
};

struct GatherParams {
    face_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct LeafParams {
    face_count: u32,
    leaf_base: u32,
    leaf_count: u32,
    _pad0: u32,
};

struct InternalParams {
    first_index: u32,
    node_count: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> partials: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> aabb_out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> tri_bounds: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> morton_keys: array<u32>;
@group(0) @binding(7) var<storage, read_write> morton_ids: array<u32>;
@group(0) @binding(8) var<storage, read> sorted_ids: array<u32>;
@group(0) @binding(9) var<storage, read_write> triangles: array<BvhTriangle>;
@group(0) @binding(10) var<storage, read_write> nodes: array<BvhNode>;

@group(0) @binding(12) var<uniform> aabb_init_params: AabbInitParams;
@group(0) @binding(13) var<uniform> aabb_reduce_params: AabbReduceParams;
@group(0) @binding(14) var<uniform> triangle_bounds_params: TriangleBoundsParams;
@group(0) @binding(15) var<uniform> morton_params: MortonParams;
@group(0) @binding(16) var<uniform> gather_params: GatherParams;
@group(0) @binding(17) var<uniform> leaf_params: LeafParams;
@group(0) @binding(18) var<uniform> internal_params: InternalParams;

var<workgroup> bvh_wg_min: array<vec3<f32>, 64>;
var<workgroup> bvh_wg_max: array<vec3<f32>, 64>;

fn bvh_min3(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z));
}

fn bvh_max3(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z));
}

@compute @workgroup_size(64)
fn aabb_init(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let lane = local_id.x;
    let block = workgroup_id.x + workgroup_id.y * grid.x;
    if (aabb_init_params.vertex_count == 0u) {
        return;
    }
    let blocks = (aabb_init_params.vertex_count - 1u) / 64u + 1u;
    if (block >= blocks) {
        return;
    }
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    let inf = bitcast<f32>(0x7f800000u);
    var mn = vec3<f32>(inf, inf, inf);
    var mx = vec3<f32>(-inf, -inf, -inf);
    if (vertex < aabb_init_params.vertex_count) {
        let p = positions[vertex].xyz;
        mn = p;
        mx = p;
    }
    bvh_wg_min[lane] = mn;
    bvh_wg_max[lane] = mx;
    workgroupBarrier();

    var stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            bvh_wg_min[lane] = bvh_min3(bvh_wg_min[lane], bvh_wg_min[lane + stride]);
            bvh_wg_max[lane] = bvh_max3(bvh_wg_max[lane], bvh_wg_max[lane + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lane == 0u) {
        partials[block * 2u] = vec4<f32>(bvh_wg_min[0], 0.0);
        partials[block * 2u + 1u] = vec4<f32>(bvh_wg_max[0], 0.0);
    }
}

@compute @workgroup_size(64)
fn aabb_reduce(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lane = local_id.x;
    let inf = bitcast<f32>(0x7f800000u);
    var mn = vec3<f32>(inf, inf, inf);
    var mx = vec3<f32>(-inf, -inf, -inf);
    let block_count = aabb_reduce_params.block_count;
    var index = lane;
    loop {
        if (index >= block_count) {
            break;
        }
        let pmin = partials[index * 2u].xyz;
        let pmax = partials[index * 2u + 1u].xyz;
        mn = bvh_min3(mn, pmin);
        mx = bvh_max3(mx, pmax);
        index = index + 64u;
    }
    bvh_wg_min[lane] = mn;
    bvh_wg_max[lane] = mx;
    workgroupBarrier();

    var stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            bvh_wg_min[lane] = bvh_min3(bvh_wg_min[lane], bvh_wg_min[lane + stride]);
            bvh_wg_max[lane] = bvh_max3(bvh_wg_max[lane], bvh_wg_max[lane + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lane == 0u) {
        aabb_out[0] = vec4<f32>(bvh_wg_min[0], 0.0);
        aabb_out[1] = vec4<f32>(bvh_wg_max[0], 0.0);
    }
}

@compute @workgroup_size(64)
fn triangle_bounds(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_index = global_id.x + global_id.y * grid.x * 64u;
    if (face_index >= triangle_bounds_params.face_count) {
        return;
    }
    let face = faces[face_index];
    let pa = positions[face.x].xyz;
    let pb = positions[face.y].xyz;
    let pc = positions[face.z].xyz;

    let mn = bvh_min3(bvh_min3(pa, pb), pc);
    let mx = bvh_max3(bvh_max3(pa, pb), pc);
    let centroid = vec3<f32>(
        (pa.x + pb.x + pc.x) / 3.0,
        (pa.y + pb.y + pc.y) / 3.0,
        (pa.z + pb.z + pc.z) / 3.0
    );

    let base = face_index * 3u;
    tri_bounds[base] = vec4<f32>(mn, 0.0);
    tri_bounds[base + 1u] = vec4<f32>(mx, 0.0);
    tri_bounds[base + 2u] = vec4<f32>(centroid, 0.0);
}

fn bvh_quantize(value: f32, lower: f32, extent: f32) -> u32 {
    if (extent <= 0.0) {
        return 0u;
    }
    let t = (value - lower) / extent;
    let clamped = clamp(t, 0.0, 1.0);
    let q = u32(clamped * 1023.0);
    return min(q, 1023u);
}

fn bvh_morton3(x: u32, y: u32, z: u32) -> u32 {
    var key = 0u;
    var bit = 0u;
    loop {
        if (bit >= 10u) {
            break;
        }
        let shift = bit * 3u;
        key = key | (((x >> bit) & 1u) << shift);
        key = key | (((y >> bit) & 1u) << (shift + 1u));
        key = key | (((z >> bit) & 1u) << (shift + 2u));
        bit = bit + 1u;
    }
    return key;
}

@compute @workgroup_size(64)
fn morton_codes(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_index = global_id.x + global_id.y * grid.x * 64u;
    if (face_index >= morton_params.face_count) {
        return;
    }
    let centroid = tri_bounds[face_index * 3u + 2u].xyz;
    let qx = bvh_quantize(
        centroid.x, morton_params.aabb_min.x, morton_params.aabb_extent.x
    );
    let qy = bvh_quantize(
        centroid.y, morton_params.aabb_min.y, morton_params.aabb_extent.y
    );
    let qz = bvh_quantize(
        centroid.z, morton_params.aabb_min.z, morton_params.aabb_extent.z
    );
    morton_keys[face_index] = bvh_morton3(qx, qy, qz);
    morton_ids[face_index] = face_index;
}

@compute @workgroup_size(64)
fn gather_triangles(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let slot = global_id.x + global_id.y * grid.x * 64u;
    if (slot >= gather_params.face_count) {
        return;
    }
    let face_index = sorted_ids[slot];
    let face = faces[face_index];
    let pa = positions[face.x];
    let pb = positions[face.y];
    let pc = positions[face.z];
    triangles[slot] = BvhTriangle(
        vec4<f32>(pa.x, pa.y, pa.z, 0.0),
        vec4<f32>(pb.x, pb.y, pb.z, 0.0),
        vec4<f32>(pc.x, pc.y, pc.z, 0.0),
        vec4<u32>(face_index, 0u, 0u, 0u)
    );
}

@compute @workgroup_size(64)
fn leaf_nodes(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let slot = global_id.x + global_id.y * grid.x * 64u;
    if (slot >= leaf_params.leaf_count) {
        return;
    }
    let node_index = leaf_params.leaf_base + slot;
    let start = slot * 4u;
    let face_count = leaf_params.face_count;
    if (start >= face_count) {
        let inf = bitcast<f32>(0x7f800000u);
        nodes[node_index] = BvhNode(
            vec4<f32>(inf, inf, inf, 0.0),
            vec4<f32>(-inf, -inf, -inf, 0.0),
            vec4<u32>(face_count, 0u, 1u, 0u)
        );
        return;
    }
    let count = min(4u, face_count - start);
    let inf = bitcast<f32>(0x7f800000u);
    var mn = vec3<f32>(inf, inf, inf);
    var mx = vec3<f32>(-inf, -inf, -inf);
    var k = 0u;
    loop {
        if (k >= count) {
            break;
        }
        let tri = triangles[start + k];
        mn = bvh_min3(mn, tri.a.xyz);
        mn = bvh_min3(mn, tri.b.xyz);
        mn = bvh_min3(mn, tri.c.xyz);
        mx = bvh_max3(mx, tri.a.xyz);
        mx = bvh_max3(mx, tri.b.xyz);
        mx = bvh_max3(mx, tri.c.xyz);
        k = k + 1u;
    }
    nodes[node_index] = BvhNode(
        vec4<f32>(mn, 0.0),
        vec4<f32>(mx, 0.0),
        vec4<u32>(start, count, 1u, 0u)
    );
}

@compute @workgroup_size(64)
fn internal_level(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let offset = global_id.x + global_id.y * grid.x * 64u;
    if (offset >= internal_params.node_count) {
        return;
    }
    let node_index = internal_params.first_index + offset;
    let left_index = node_index * 2u + 1u;
    let right_index = node_index * 2u + 2u;
    let left = nodes[left_index];
    let right = nodes[right_index];
    let left_empty = (left.aux.z == 1u && left.aux.y == 0u) || left.min.x > left.max.x;
    let right_empty = (right.aux.z == 1u && right.aux.y == 0u) || right.min.x > right.max.x;

    let inf = bitcast<f32>(0x7f800000u);
    var mn = vec3<f32>(inf, inf, inf);
    var mx = vec3<f32>(-inf, -inf, -inf);
    if (!left_empty) {
        mn = bvh_min3(mn, left.min.xyz);
        mx = bvh_max3(mx, left.max.xyz);
    }
    if (!right_empty) {
        mn = bvh_min3(mn, right.min.xyz);
        mx = bvh_max3(mx, right.max.xyz);
    }
    nodes[node_index] = BvhNode(
        vec4<f32>(mn, 0.0),
        vec4<f32>(mx, 0.0),
        vec4<u32>(left_index, right_index, 0u, 0u)
    );
}
