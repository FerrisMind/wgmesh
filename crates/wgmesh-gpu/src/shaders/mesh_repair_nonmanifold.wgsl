// GPU non-manifold edge repair (the reference `repair_non_manifold_edges`).
//
// Valid faces (in-range, distinct indices) are compacted in input order. For
// every edge used by exactly two valid faces, the two shared endpoint corners
// are unioned across faces; the GPU union-find in `mesh_components.wgsl`
// resolves roots to the minimum corner index and compresses component ids in
// ascending root order. That id order equals the CPU `compress_ids` order,
// because the first corner encountered while scanning faces/corners is always
// the minimum corner (root) of its group. New vertices take the position of
// their group's minimum corner; output faces keep input order with remapped
// corner ids and zero padding.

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
@group(0) @binding(5) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> manifold_face_prefix: array<u32>;
@group(0) @binding(8) var<storage, read> e2f_offsets: array<u32>;
@group(0) @binding(9) var<storage, read> e2f_indices: array<u32>;
@group(0) @binding(10) var<storage, read> edge_endpoints: array<u32>;
@group(0) @binding(11) var<storage, read_write> corner_pairs: array<u32>;
@group(0) @binding(12) var<storage, read> component_ids: array<u32>;
@group(0) @binding(13) var<storage, read_write> first_corner: array<atomic<u32>>;
@group(0) @binding(14) var<storage, read_write> out_positions: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read_write> out_faces: array<vec4<u32>>;

fn mesh_local_corner(face: vec4<u32>, vertex: u32) -> u32 {
    if (face.x == vertex) {
        return 0u;
    }
    if (face.y == vertex) {
        return 1u;
    }
    return 2u;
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

// Emit two corner-union pairs per manifold edge, in ascending edge order.
@compute @workgroup_size(64)
fn build_corner_pairs(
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
    let kept_a = kept_faces[face_a];
    let kept_b = kept_faces[face_b];
    let a_lo = face_a * 3u + mesh_local_corner(kept_a, lo);
    let b_lo = face_b * 3u + mesh_local_corner(kept_b, lo);
    let a_hi = face_a * 3u + mesh_local_corner(kept_a, hi);
    let b_hi = face_b * 3u + mesh_local_corner(kept_b, hi);
    let base = ordinal * 4u;
    corner_pairs[base] = a_lo;
    corner_pairs[base + 1u] = b_lo;
    corner_pairs[base + 2u] = a_hi;
    corner_pairs[base + 3u] = b_hi;
}

@compute @workgroup_size(64)
fn fill_max_first_corner(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    atomicStore(&first_corner[index], 0xffffffffu);
}

@compute @workgroup_size(64)
fn scatter_first_corner(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let corner = global_id.x + global_id.y * grid.x * 64u;
    if (corner >= params.n) {
        return;
    }
    let new_vertex = component_ids[corner];
    atomicMin(&first_corner[new_vertex], corner);
}

@compute @workgroup_size(64)
fn gather_repair_vertices(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let new_vertex = global_id.x + global_id.y * grid.x * 64u;
    if (new_vertex >= params.n) {
        return;
    }
    let root_corner = atomicLoad(&first_corner[new_vertex]);
    let face = kept_faces[root_corner / 3u];
    let local = root_corner % 3u;
    var original = face.x;
    if (local == 1u) {
        original = face.y;
    } else if (local == 2u) {
        original = face.z;
    }
    let position = positions[original];
    out_positions[new_vertex] = vec4<f32>(position.x, position.y, position.z, 0.0);
}

@compute @workgroup_size(64)
fn remap_faces(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face = global_id.x + global_id.y * grid.x * 64u;
    if (face >= params.n) {
        return;
    }
    let base = face * 3u;
    out_faces[face] = vec4<u32>(
        component_ids[base],
        component_ids[base + 1u],
        component_ids[base + 2u],
        0u,
    );
}
