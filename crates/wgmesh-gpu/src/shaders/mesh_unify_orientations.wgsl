// GPU orientation unification (the reference `unify_face_orientations`).
//
// Valid faces (in-range, distinct indices) are compacted in input order. For
// every manifold edge (used by exactly two faces) the constraint
// `flipped[f0] ^ flipped[f1] == same_dir` is derived from the two faces'
// traversal directions across the edge. Constraints are resolved with
// synchronous hook + compress rounds:
// - state per face is `(root, parity)` where `root` is the minimum face id in
//   the connected component and `parity` is the flip bit relative to `root`;
// - `hook_roots` attaches the larger of two roots under the smaller one and
//   records the relative parity in the packed value `(target << 1) | parity`;
//   `atomicMin` makes competing hook candidates deterministic (minimum root,
//   then minimum parity);
// - `compress_roots` follows the packed work chain accumulating parity.
//
// On orientable components the parity relative to the minimum-index anchor is
// unique, so the resulting flip bits match the deterministic CPU BFS parity
// exactly. Non-orientable components (for example a Möbius strip) admit
// conflicting constraints: the reference behavior is authoritative, so this
// shader keeps the reference deterministic hook/compress tie-break (minimum
// root, then
// minimum parity) even though it can differ from the CPU BFS first-wins
// assignment. Faces keep input order; vertices are not compacted.

struct CleanupParams {
    n: u32,
    vertex_count: u32,
    valid_count: u32,
    max_perimeter: f32,
};

@group(0) @binding(0) var<uniform> params: CleanupParams;
@group(0) @binding(1) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> valid_flags: array<u32>;
@group(0) @binding(3) var<storage, read> valid_prefix: array<u32>;
@group(0) @binding(4) var<storage, read_write> kept_faces: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> manifold_face_prefix: array<u32>;
@group(0) @binding(7) var<storage, read> e2f_offsets: array<u32>;
@group(0) @binding(8) var<storage, read> e2f_indices: array<u32>;
@group(0) @binding(9) var<storage, read> edge_endpoints: array<u32>;
@group(0) @binding(10) var<storage, read_write> same_dir: array<u32>;
@group(0) @binding(11) var<storage, read> manifold_pairs: array<u32>;
@group(0) @binding(12) var<storage, read> roots_in: array<u32>;
@group(0) @binding(13) var<storage, read> parity_in: array<u32>;
@group(0) @binding(14) var<storage, read_write> work_packed: array<atomic<u32>>;
@group(0) @binding(15) var<storage, read_write> roots_out: array<u32>;
@group(0) @binding(16) var<storage, read_write> parity_out: array<u32>;
@group(0) @binding(17) var<storage, read_write> out_faces: array<vec4<u32>>;

fn mesh_winds_lo_to_hi(face: vec4<u32>, lo: u32, hi: u32) -> bool {
    return (face.x == lo && face.y == hi)
        || (face.y == lo && face.z == hi)
        || (face.z == lo && face.x == hi);
}

@compute @workgroup_size(64)
fn mark_valid_faces(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    let face = faces[index];
    let in_range = face.x < params.vertex_count
        && face.y < params.vertex_count
        && face.z < params.vertex_count;
    let distinct = face.x != face.y && face.y != face.z && face.x != face.z;
    if (in_range && distinct) {
        valid_flags[index] = 1u;
    } else {
        valid_flags[index] = 0u;
    }
}

@compute @workgroup_size(64)
fn scatter_valid_faces(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    if (valid_flags[index] != 0u) {
        let face = faces[index];
        kept_faces[valid_prefix[index] - 1u] = vec4<u32>(face.x, face.y, face.z, 0u);
    }
}

// Compute the traversal-agreement flag of every manifold edge pair.
@compute @workgroup_size(64)
fn compute_same_dir(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let edge_id = global_id.x + global_id.y * grid.x * 64u;
    if (edge_id >= params.n) {
        return;
    }
    let row_start = e2f_offsets[edge_id];
    let row_end = e2f_offsets[edge_id + 1u];
    if (row_end - row_start != 2u) {
        return;
    }
    let ordinal = manifold_face_prefix[edge_id] - 1u;
    let face_a = e2f_indices[row_start];
    let face_b = e2f_indices[row_start + 1u];
    let lo = edge_endpoints[edge_id * 2u];
    let hi = edge_endpoints[edge_id * 2u + 1u];
    let dir_a = mesh_winds_lo_to_hi(kept_faces[face_a], lo, hi);
    let dir_b = mesh_winds_lo_to_hi(kept_faces[face_b], lo, hi);
    if (dir_a == dir_b) {
        same_dir[ordinal] = 1u;
    } else {
        same_dir[ordinal] = 0u;
    }
}

@compute @workgroup_size(64)
fn init_state(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    roots_out[index] = index;
    parity_out[index] = 0u;
}

@compute @workgroup_size(64)
fn init_work(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    atomicStore(&work_packed[index], index << 1u);
}

@compute @workgroup_size(64)
fn hook_roots(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let pair_index = global_id.x + global_id.y * grid.x * 64u;
    if (pair_index >= params.n) {
        return;
    }
    let face_a = manifold_pairs[pair_index * 2u];
    let face_b = manifold_pairs[pair_index * 2u + 1u];
    let same = same_dir[pair_index] & 1u;
    let root_a = roots_in[face_a];
    let root_b = roots_in[face_b];
    if (root_a == root_b) {
        return;
    }
    let relative = parity_in[face_a] ^ parity_in[face_b] ^ same;
    var attach_to = root_a;
    var larger = root_b;
    if (root_a > root_b) {
        attach_to = root_b;
        larger = root_a;
    }
    atomicMin(&work_packed[larger], (attach_to << 1u) | relative);
}

@compute @workgroup_size(64)
fn compress_roots(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face = global_id.x + global_id.y * grid.x * 64u;
    if (face >= params.n) {
        return;
    }
    var root = roots_in[face];
    var parity = parity_in[face];
    loop {
        let packed = atomicLoad(&work_packed[root]);
        let next_root = packed >> 1u;
        if (next_root == root) {
            break;
        }
        parity = parity ^ (packed & 1u);
        root = next_root;
    }
    roots_out[face] = root;
    parity_out[face] = parity;
}

@compute @workgroup_size(64)
fn flip_faces(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_index = global_id.x + global_id.y * grid.x * 64u;
    if (face_index >= params.n) {
        return;
    }
    let face = kept_faces[face_index];
    if (parity_in[face_index] != 0u) {
        out_faces[face_index] = vec4<u32>(face.x, face.z, face.y, 0u);
    } else {
        out_faces[face_index] = vec4<u32>(face.x, face.y, face.z, 0u);
    }
}
