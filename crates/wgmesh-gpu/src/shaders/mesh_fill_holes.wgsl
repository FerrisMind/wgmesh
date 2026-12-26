// GPU hole filling: valid-face compaction, deterministic per-loop perimeter
// and centroid reductions, GPU loop selection and centroid fan emission.
//
// Ordering matches the CPU reference:
// - valid faces (in-range, distinct indices) keep input order; malformed faces
//   are dropped from the output face list while every input vertex survives;
// - boundary loops come from the connectivity pipeline ordered by ascending
//   boundary component id, and their edges are ascending boundary edge ids
//   (the same order as the CPU sorted packed `(min, max)` edge list);
// - each selected loop with perimeter `< max_hole_perimeter` appends one
//   centroid vertex (`mean` of boundary edge midpoints) and emits one
//   triangle per boundary edge in ascending edge order as `{max, min,
//   centroid}`, matching the reference `fill_holes`.
//
// Loop perimeter/centroid sums use a fixed strided-lane + binary-tree
// workgroup reduction (one workgroup per loop), so results are deterministic
// across runs and free of floating-point atomics.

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
@group(0) @binding(6) var<storage, read> loop_offsets: array<u32>;
@group(0) @binding(7) var<storage, read> loop_edges: array<u32>;
@group(0) @binding(8) var<storage, read> edge_endpoints: array<u32>;
@group(0) @binding(9) var<storage, read_write> loop_perimeter: array<f32>;
@group(0) @binding(10) var<storage, read_write> loop_centroid_sum: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> loop_selected: array<u32>;
@group(0) @binding(12) var<storage, read_write> loop_contrib: array<u32>;
@group(0) @binding(13) var<storage, read> loop_selected_prefix: array<u32>;
@group(0) @binding(14) var<storage, read> loop_face_prefix: array<u32>;
@group(0) @binding(15) var<storage, read_write> out_positions: array<vec4<f32>>;
@group(0) @binding(16) var<storage, read_write> out_faces: array<vec4<u32>>;

var<workgroup> tile: array<vec4<f32>, 64>;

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

@compute @workgroup_size(64)
fn loop_sums(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let loop_index = workgroup_id.x + workgroup_id.y * grid.x;
    let lane = local_id.x;
    if (loop_index >= params.n) {
        return;
    }
    let start = loop_offsets[loop_index];
    let end = loop_offsets[loop_index + 1u];
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var cursor = start + lane;
    loop {
        if (cursor >= end) {
            break;
        }
        let edge_id = loop_edges[cursor];
        let a = positions[edge_endpoints[edge_id * 2u]].xyz;
        let b = positions[edge_endpoints[edge_id * 2u + 1u]].xyz;
        let delta = a - b;
        let midpoint = (a + b) * 0.5;
        acc.x = acc.x + length(delta);
        acc.y = acc.y + midpoint.x;
        acc.z = acc.z + midpoint.y;
        acc.w = acc.w + midpoint.z;
        cursor = cursor + 64u;
    }
    tile[lane] = acc;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            tile[lane] = tile[lane] + tile[lane + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lane == 0u) {
        let total = tile[0];
        loop_perimeter[loop_index] = total.x;
        loop_centroid_sum[loop_index] = vec4<f32>(total.y, total.z, total.w, 0.0);
    }
}

@compute @workgroup_size(64)
fn loop_select(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let loop_index = global_id.x + global_id.y * grid.x * 64u;
    if (loop_index >= params.n) {
        return;
    }
    let perimeter = loop_perimeter[loop_index];
    let is_nan = perimeter != perimeter;
    let fill = !is_nan && perimeter < params.max_perimeter;
    let start = loop_offsets[loop_index];
    let end = loop_offsets[loop_index + 1u];
    if (fill) {
        loop_selected[loop_index] = 1u;
        loop_contrib[loop_index] = end - start;
    } else {
        loop_selected[loop_index] = 0u;
        loop_contrib[loop_index] = 0u;
    }
}

@compute @workgroup_size(64)
fn emit_centroids(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let loop_index = global_id.x + global_id.y * grid.x * 64u;
    if (loop_index >= params.n) {
        return;
    }
    if (loop_selected[loop_index] == 0u) {
        return;
    }
    let count = loop_offsets[loop_index + 1u] - loop_offsets[loop_index];
    if (count == 0u) {
        return;
    }
    let count_f = f32(count);
    let sum = loop_centroid_sum[loop_index];
    let centroid_index = params.vertex_count + loop_selected_prefix[loop_index] - 1u;
    out_positions[centroid_index] = vec4<f32>(
        sum.x / count_f,
        sum.y / count_f,
        sum.z / count_f,
        0.0,
    );
}

@compute @workgroup_size(64)
fn emit_fan_faces(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let loop_index = global_id.x + global_id.y * grid.x * 64u;
    if (loop_index >= params.n) {
        return;
    }
    if (loop_selected[loop_index] == 0u) {
        return;
    }
    let start = loop_offsets[loop_index];
    let end = loop_offsets[loop_index + 1u];
    let centroid_index = params.vertex_count + loop_selected_prefix[loop_index] - 1u;
    let base = params.valid_count + loop_face_prefix[loop_index] - loop_contrib[loop_index];
    var cursor = start;
    loop {
        if (cursor >= end) {
            break;
        }
        let edge_id = loop_edges[cursor];
        let lo = edge_endpoints[edge_id * 2u];
        let hi = edge_endpoints[edge_id * 2u + 1u];
        out_faces[base + (cursor - start)] = vec4<u32>(hi, lo, centroid_index, 0u);
        cursor = cursor + 1u;
    }
}
