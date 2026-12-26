// CSR adjacency, boundary flag and manifold adjacency kernels shared by the
// GPU connectivity pipeline. All rows are produced in ascending id order by
// stable radix sorts over the row key with original slot order as tie-break.
//
// `MeshCsrParams` carries a dispatch item count `n` and three generic scalar
// fields used by individual entries (for example a target face-incidence count
// for edge flag kernels or a counts-buffer slot in a uniform when needed).

struct MeshCsrParams {
    n: u32,
    a: u32,
    b: u32,
    c: u32,
};

@group(0) @binding(0) var<uniform> params: MeshCsrParams;

// clear / default vertex flags
@group(0) @binding(1) var<storage, read_write> clear_out: array<u32>;

// vertex slot tables
@group(0) @binding(2) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> slot_vertices: array<u32>;
@group(0) @binding(4) var<storage, read_write> slot_faces: array<u32>;
@group(0) @binding(5) var<storage, read_write> slot_face_ids_out: array<u32>;

// count histograms
@group(0) @binding(6) var<storage, read> histogram_keys: array<u32>;
@group(0) @binding(7) var<storage, read_write> histogram_counts: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> edge_counts: array<u32>;
@group(0) @binding(9) var<storage, read_write> edge_flags: array<u32>;

// CSR values / edge adjacency inputs
@group(0) @binding(10) var<storage, read> slot_edge: array<u32>;
@group(0) @binding(11) var<storage, read> csr_offsets: array<u32>;
@group(0) @binding(12) var<storage, read> csr_indices: array<u32>;
@group(0) @binding(13) var<storage, read_write> manifold_pairs: array<u32>;

// edge endpoints and count scalars
@group(0) @binding(14) var<storage, read> counts_gpu: array<u32>;
@group(0) @binding(15) var<storage, read> edge_endpoints: array<u32>;
@group(0) @binding(16) var<storage, read_write> entry_keys: array<u32>;
@group(0) @binding(17) var<storage, read_write> entry_values: array<u32>;

// boundaries and vertex-boundary CSR
@group(0) @binding(18) var<storage, read> boundaries: array<u32>;
@group(0) @binding(19) var<storage, read_write> vertex_bound_counts: array<atomic<u32>>;

// vertex flag inputs/outputs
@group(0) @binding(20) var<storage, read> vert_edge_offsets: array<u32>;
@group(0) @binding(21) var<storage, read> vert_edge_indices: array<u32>;
@group(0) @binding(22) var<storage, read_write> vert_flag_out: array<u32>;
@group(0) @binding(23) var<storage, read> vert_is_manifold_in: array<u32>;
@group(0) @binding(24) var<storage, read> vert_bound_offsets: array<u32>;
@group(0) @binding(25) var<storage, read> vert_bound_indices: array<u32>;
@group(0) @binding(26) var<storage, read_write> vert_bound_flags: array<u32>;
@group(0) @binding(27) var<storage, read> prefix_in: array<u32>;

@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    clear_out[index] = 0u;
}

@compute @workgroup_size(64)
fn fill_value(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    clear_out[index] = params.a;
}

@compute @workgroup_size(64)
fn vert_slots(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let slot = global_id.x + global_id.y * grid.x * 64u;
    if (slot >= params.n) {
        return;
    }
    let face_id = slot / 3u;
    let corner = slot % 3u;
    let face = faces[face_id];
    var vertex = face.x;
    if (corner == 1u) {
        vertex = face.y;
    } else if (corner == 2u) {
        vertex = face.z;
    }
    slot_vertices[slot] = vertex;
    slot_faces[slot] = face_id;
}

@compute @workgroup_size(64)
fn slot_face_ids(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let slot = global_id.x + global_id.y * grid.x * 64u;
    if (slot >= params.n) {
        return;
    }
    slot_face_ids_out[slot] = slot / 3u;
}

@compute @workgroup_size(64)
fn count_vert_face(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let slot = global_id.x + global_id.y * grid.x * 64u;
    if (slot >= params.n) {
        return;
    }
    let vertex = histogram_keys[slot];
    atomicAdd(&histogram_counts[vertex], 1u);
}

@compute @workgroup_size(64)
fn count_edge_faces(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let slot = global_id.x + global_id.y * grid.x * 64u;
    if (slot >= params.n) {
        return;
    }
    let edge_id = slot_edge[slot];
    atomicAdd(&histogram_counts[edge_id], 1u);
}

@compute @workgroup_size(64)
fn edge_target_flags(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    var flag = 0u;
    if (edge_counts[index] == params.a) {
        flag = 1u;
    }
    edge_flags[index] = flag;
}

@compute @workgroup_size(64)
fn edge_target_flags_limited(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    var flag = 0u;
    if (index < counts_gpu[params.b] && edge_counts[index] == params.a) {
        flag = 1u;
    }
    edge_flags[index] = flag;
}

// Scatter flagged edge ids into their compact ordinal slot.
@compute @workgroup_size(64)
fn scatter_flagged_edges(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    if (edge_flags[index] != 0u) {
        let ordinal = prefix_in[index] - 1u;
        clear_out[ordinal] = index;
    }
}

@compute @workgroup_size(64)
fn manifold_face_pairs(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let edge_id = global_id.x + global_id.y * grid.x * 64u;
    if (edge_id >= params.n) {
        return;
    }
    if (edge_counts[edge_id] != 2u) {
        return;
    }
    let ordinal = prefix_in[edge_id] - 1u;
    let start = csr_offsets[edge_id];
    manifold_pairs[ordinal * 2u] = csr_indices[start];
    manifold_pairs[ordinal * 2u + 1u] = csr_indices[start + 1u];
}

@compute @workgroup_size(64)
fn vert_edge_entries(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let slot = global_id.x + global_id.y * grid.x * 64u;
    if (slot >= params.n) {
        return;
    }
    let edge_id = slot / 2u;
    let edge_count = counts_gpu[params.a];
    if (edge_id < edge_count) {
        entry_keys[slot] = edge_endpoints[edge_id * 2u + (slot % 2u)];
        entry_values[slot] = edge_id;
    } else {
        entry_keys[slot] = 0xffffffffu;
        entry_values[slot] = 0xffffffffu;
    }
}

@compute @workgroup_size(64)
fn vert_edge_counts(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let edge_id = global_id.x + global_id.y * grid.x * 64u;
    if (edge_id >= params.n) {
        return;
    }
    let edge_count = counts_gpu[params.a];
    if (edge_id >= edge_count) {
        return;
    }
    let start = edge_endpoints[edge_id * 2u];
    let end = edge_endpoints[edge_id * 2u + 1u];
    atomicAdd(&vertex_bound_counts[start], 1u);
    atomicAdd(&vertex_bound_counts[end], 1u);
}

@compute @workgroup_size(64)
fn vert_bound_entries(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let slot = global_id.x + global_id.y * grid.x * 64u;
    if (slot >= params.n) {
        return;
    }
    let ordinal = slot / 2u;
    let boundary_count = counts_gpu[params.a];
    if (ordinal < boundary_count) {
        let edge_id = boundaries[ordinal];
        entry_keys[slot] = edge_endpoints[edge_id * 2u + (slot % 2u)];
        entry_values[slot] = ordinal;
    } else {
        entry_keys[slot] = 0xffffffffu;
        entry_values[slot] = 0xffffffffu;
    }
}

@compute @workgroup_size(64)
fn vert_bound_counts(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let ordinal = global_id.x + global_id.y * grid.x * 64u;
    if (ordinal >= params.n) {
        return;
    }
    let boundary_count = counts_gpu[params.a];
    if (ordinal >= boundary_count) {
        return;
    }
    let edge_id = boundaries[ordinal];
    let start = edge_endpoints[edge_id * 2u];
    let end = edge_endpoints[edge_id * 2u + 1u];
    atomicAdd(&vertex_bound_counts[start], 1u);
    atomicAdd(&vertex_bound_counts[end], 1u);
}

@compute @workgroup_size(64)
fn vert_is_manifold(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.n) {
        return;
    }
    let start = vert_edge_offsets[vertex];
    let end = vert_edge_offsets[vertex + 1u];
    var boundary_incidences = 0u;
    var is_manifold = true;
    var index = start;
    loop {
        if (index >= end) {
            break;
        }
        let edge_id = vert_edge_indices[index];
        let face_count = edge_counts[edge_id];
        if (face_count == 1u) {
            boundary_incidences = boundary_incidences + 1u;
            if (boundary_incidences > 2u) {
                is_manifold = false;
                break;
            }
        } else if (face_count > 2u) {
            is_manifold = false;
            break;
        }
        index = index + 1u;
    }
    vert_flag_out[vertex] = select(0u, 1u, is_manifold);
}

@compute @workgroup_size(64)
fn vert_is_boundary(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.n) {
        return;
    }
    if (vert_bound_offsets[vertex + 1u] > vert_bound_offsets[vertex]) {
        vert_flag_out[vertex] = 1u;
    } else {
        vert_flag_out[vertex] = 0u;
    }
}

@compute @workgroup_size(64)
fn manifold_bound_flags(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.n) {
        return;
    }
    let row_len = vert_bound_offsets[vertex + 1u] - vert_bound_offsets[vertex];
    var flag = 0u;
    if (vert_is_manifold_in[vertex] != 0u && row_len == 2u) {
        flag = 1u;
    }
    vert_bound_flags[vertex] = flag;
}

@compute @workgroup_size(64)
fn manifold_bound_pairs(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.n) {
        return;
    }
    if (vert_bound_flags[vertex] == 0u) {
        return;
    }
    let ordinal = prefix_in[vertex] - 1u;
    let start = vert_bound_offsets[vertex];
    let b0 = vert_bound_indices[start];
    let b1 = vert_bound_indices[start + 1u];
    let first = min(b0, b1);
    let second = max(b0, b1);
    manifold_pairs[ordinal * 2u] = first;
    manifold_pairs[ordinal * 2u + 1u] = second;
}
