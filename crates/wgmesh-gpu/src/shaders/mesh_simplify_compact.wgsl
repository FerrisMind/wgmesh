// Deterministic face filtering, vertex/face compaction and final unreferenced
// vertex removal for the GPU simplifier.
//
// Per-pass compaction mirrors `wgmesh-cpu::qem::simplify_pass`:
// - kept vertices are written in ascending old vertex id order;
// - removed vertices redirect to the kept minimum endpoint of their collapsed
//   edge (which always has a smaller old id);
// - faces keep input order and drop triangles that become degenerate after
//   remapping.
//
// Final compaction drops vertices unreferenced by remaining faces while
// preserving ascending old id order, matching the CPU post-loop cleanup.
//
// Inclusive prefix scans are encoded by the host into `vertex_prefix` /
// `prefix_faces`; scatter kernels use `prefix - 1` as the destination slot.

struct SimplifyParams {
    n: u32,
    vertex_count: u32,
    face_count: u32,
    target_faces: u32,
    lambda_edge_length: f32,
    lambda_skinny: f32,
    threshold: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: SimplifyParams;

@group(0) @binding(1) var<storage, read_write> removed_vertices: array<u32>;
@group(0) @binding(2) var<storage, read> redirect_vertices: array<u32>;
@group(0) @binding(3) var<storage, read> moved_vertices: array<u32>;
@group(0) @binding(4) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> updated_positions: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out_positions: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> vertex_prefix: array<u32>;
@group(0) @binding(8) var<storage, read_write> vertex_new_id: array<u32>;
@group(0) @binding(9) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(10) var<storage, read_write> out_faces: array<vec4<u32>>;
@group(0) @binding(11) var<storage, read_write> flags: array<u32>;
@group(0) @binding(12) var<storage, read_write> face_prefix: array<u32>;
@group(0) @binding(13) var<storage, read> used_flags: array<u32>;
@group(0) @binding(14) var<storage, read_write> used_flags_atomic: array<atomic<u32>>;
@group(0) @binding(15) var<storage, read_write> clear_target: array<u32>;

@compute @workgroup_size(64)
fn clear_u32(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    clear_target[index] = 0u;
}

// CPU valid-face filter: reject repeated-index triangles (indices are already
// bounds-checked by mesh upload).
@compute @workgroup_size(64)
fn face_valid_flags(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.face_count) {
        return;
    }
    let f = faces[face_id];
    let in_bounds = f.x < params.vertex_count && f.y < params.vertex_count && f.z < params.vertex_count;
    let distinct = f.x != f.y && f.y != f.z && f.x != f.z;
    flags[face_id] = select(0u, 1u, in_bounds && distinct);
}

@compute @workgroup_size(64)
fn scatter_valid_faces(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.face_count) {
        return;
    }
    if (flags[face_id] == 0u) {
        return;
    }
    let dst = face_prefix[face_id] - 1u;
    out_faces[dst] = faces[face_id];
}

@compute @workgroup_size(64)
fn vertex_keep_flags(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.n) {
        return;
    }
    var keep = 1u;
    if (removed_vertices[vertex] != 0u) {
        keep = 0u;
    }
    flags[vertex] = keep;
}

@compute @workgroup_size(64)
fn compute_vertex_new_id(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.n) {
        return;
    }
    if (removed_vertices[vertex] == 0u) {
        vertex_new_id[vertex] = vertex_prefix[vertex] - 1u;
    } else {
        let kept_vertex = redirect_vertices[vertex];
        vertex_new_id[vertex] = vertex_prefix[kept_vertex] - 1u;
    }
}

@compute @workgroup_size(64)
fn vertex_scatter(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.n) {
        return;
    }
    if (removed_vertices[vertex] != 0u) {
        return;
    }
    let dst = vertex_prefix[vertex] - 1u;
    var pos = positions[vertex];
    if (moved_vertices[vertex] != 0u) {
        pos = updated_positions[vertex];
    }
    out_positions[dst] = vec4<f32>(pos.x, pos.y, pos.z, 0.0);
}

@compute @workgroup_size(64)
fn face_keep_flags(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.n) {
        return;
    }
    let f = faces[face_id];
    let a = vertex_new_id[f.x];
    let b = vertex_new_id[f.y];
    let c = vertex_new_id[f.z];
    let keep = a != b && b != c && a != c;
    flags[face_id] = select(0u, 1u, keep);
}

@compute @workgroup_size(64)
fn face_scatter(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.n) {
        return;
    }
    let f = faces[face_id];
    let a = vertex_new_id[f.x];
    let b = vertex_new_id[f.y];
    let c = vertex_new_id[f.z];
    if (a == b || b == c || a == c) {
        return;
    }
    let dst = face_prefix[face_id] - 1u;
    out_faces[dst] = vec4<u32>(a, b, c, 0u);
}

@compute @workgroup_size(64)
fn mark_referenced(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.face_count) {
        return;
    }
    let f = faces[face_id];
    atomicMax(&used_flags_atomic[f.x], 1u);
    atomicMax(&used_flags_atomic[f.y], 1u);
    atomicMax(&used_flags_atomic[f.z], 1u);
}

@compute @workgroup_size(64)
fn final_keep_flags(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.vertex_count) {
        return;
    }
    flags[vertex] = select(0u, 1u, used_flags[vertex] != 0u);
}

@compute @workgroup_size(64)
fn final_new_id(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.vertex_count) {
        return;
    }
    var new_id = 0u;
    if (flags[vertex] != 0u) {
        new_id = vertex_prefix[vertex] - 1u;
    }
    vertex_new_id[vertex] = new_id;
}

@compute @workgroup_size(64)
fn final_vertex_scatter(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.vertex_count) {
        return;
    }
    if (flags[vertex] == 0u) {
        return;
    }
    let dst = vertex_prefix[vertex] - 1u;
    let pos = positions[vertex];
    out_positions[dst] = vec4<f32>(pos.x, pos.y, pos.z, 0.0);
}

@compute @workgroup_size(64)
fn final_face_remap(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.face_count) {
        return;
    }
    let f = faces[face_id];
    out_faces[face_id] = vec4<u32>(
        vertex_new_id[f.x],
        vertex_new_id[f.y],
        vertex_new_id[f.z],
        0u
    );
}
