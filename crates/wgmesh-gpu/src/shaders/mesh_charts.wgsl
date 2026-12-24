// Compute entry points for the deterministic chart pipeline.
//
// Every entry uses workgroup size 64, guards all indexing, returns early on
// empty ranges, and statically references at most eight storage buffers. Only
// `reset_control`, `collapse_edges`, `dsu_hook`, `dsu_compress` and
// `assign_roots` touch integer atomics, and no entry uses float atomics.

@compute @workgroup_size(64)
fn init_iota(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.n) {
        return;
    }
    chart_ids_out[index] = index;
}

@compute @workgroup_size(64)
fn reset_control(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if (global_id.x != 0u) {
        return;
    }
    if (params.n >= 4u) {
        return;
    }
    atomicStore(&control[params.n], params.a);
}

@compute @workgroup_size(64)
fn chart_adj_init(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.n) {
        return;
    }
    let face0_id = manifold_adj[index * 2u];
    let face1_id = manifold_adj[index * 2u + 1u];
    if (face0_id >= params.a || face1_id >= params.a) {
        adj_key_hi[index] = 0xffffffffu;
        adj_key_lo[index] = 0xffffffffu;
        adj_len[index] = 0u;
        return;
    }
    let chart0 = chart_ids[face0_id];
    let chart1 = chart_ids[face1_id];
    if (chart0 == chart1) {
        adj_key_hi[index] = 0xffffffffu;
        adj_key_lo[index] = 0xffffffffu;
        adj_len[index] = 0u;
        return;
    }
    adj_key_hi[index] = min(chart0, chart1);
    adj_key_lo[index] = max(chart0, chart1);
    let length = chart_common_edge_length(faces[face0_id], faces[face1_id], params.b);
    adj_len[index] = bitcast<u32>(length);
}

@compute @workgroup_size(64)
fn run_flags_lex(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.n) {
        return;
    }
    var flag = 0u;
    if (index == 0u) {
        flag = 1u;
    } else if (sorted_hi[index] != sorted_hi[index - 1u] || sorted_lo[index] != sorted_lo[index - 1u]) {
        flag = 1u;
    }
    flags[index] = flag;
}

@compute @workgroup_size(64)
fn run_flags_u32(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.n) {
        return;
    }
    var flag = 0u;
    if (index == params.n - 1u || map_sorted_keys[index] != map_sorted_keys[index + 1u]) {
        flag = 1u;
    }
    flags[index] = flag;
}

@compute @workgroup_size(64)
fn map_run_flags(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.n) {
        return;
    }
    var flag = 0u;
    if (index == params.n - 1u || map_sorted_keys[index] != map_sorted_keys[index + 1u]) {
        flag = 1u;
    }
    flags[index] = flag;
}

@compute @workgroup_size(64)
fn face_id_run_flags(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.n) {
        return;
    }
    var flag = 0u;
    if (index == params.n - 1u || sorted_face_charts[index] != sorted_face_charts[index + 1u]) {
        flag = 1u;
    }
    flags[index] = flag;
}

@compute @workgroup_size(64)
fn compact_run_starts(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.n) {
        return;
    }
    if (flags[index] != 0u) {
        let rank = prefix[index] - 1u;
        if (rank < params.a) {
            starts[rank] = index;
        }
    }
}

@compute @workgroup_size(64)
fn segment_adj_sum(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let group = global_id.x;
    if (group >= params.n) {
        return;
    }
    if (group >= params.a) {
        unique_hi[group] = 0xffffffffu;
        unique_lo[group] = 0xffffffffu;
        unique_len[group] = 0u;
        return;
    }
    let start = starts[group];
    var end = params.a;
    if (group + 1u < params.n) {
        end = starts[group + 1u];
    }
    if (start >= end || start >= params.a || end > params.a) {
        unique_hi[group] = 0xffffffffu;
        unique_lo[group] = 0xffffffffu;
        unique_len[group] = 0u;
        return;
    }
    var sum = 0.0;
    for (var i = start; i < end; i = i + 1u) {
        sum = sum + bitcast<f32>(sorted_payload[i]);
    }
    unique_hi[group] = sorted_hi[start];
    unique_lo[group] = sorted_lo[start];
    unique_len[group] = bitcast<u32>(sum);
}

@compute @workgroup_size(64)
fn edge_slots(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let edge = global_id.x;
    if (edge >= params.n) {
        return;
    }
    let base = edge * 2u;
    slot_raw_chart[base] = unique_hi[edge];
    slot_raw_chart[base + 1u] = unique_lo[edge];
    slot_raw_edge[base] = edge;
    slot_raw_edge[base + 1u] = edge;
}

@compute @workgroup_size(64)
fn chart_edge_offsets(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let chart = global_id.x;
    if (chart >= params.n) {
        return;
    }
    var lo = 0u;
    var hi = params.a;
    loop {
        if (lo >= hi) {
            break;
        }
        let mid = lo + (hi - lo) / 2u;
        let value = sorted_hi[mid];
        if (value < chart) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    chart_row_offsets[chart] = lo;
}

@compute @workgroup_size(64)
fn chart_face_offsets(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let chart = global_id.x;
    if (chart >= params.n) {
        return;
    }
    var lo = 0u;
    var hi = params.a;
    loop {
        if (lo >= hi) {
            break;
        }
        let mid = lo + (hi - lo) / 2u;
        let value = sorted_face_charts[mid];
        if (value < chart) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    face_chart_offsets[chart] = lo;
}

@compute @workgroup_size(64)
fn chart_vertex_offsets(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let chart = global_id.x;
    if (chart >= params.n) {
        return;
    }
    var lo = 0u;
    var hi = params.a;
    loop {
        if (lo >= hi) {
            break;
        }
        let mid = lo + (hi - lo) / 2u;
        let value = unique_chart[mid];
        if (value < chart) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    vertex_chart_offsets[chart] = lo;
}

@compute @workgroup_size(64)
fn chart_perims(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let chart = global_id.x;
    if (chart >= params.n) {
        return;
    }
    let start = chart_row_offsets[chart];
    let end = chart_row_offsets[chart + 1u];
    if (start > end || end > params.a) {
        chart_perimeters[chart] = 0.0;
        return;
    }
    var sum = 0.0;
    for (var i = start; i < end; i = i + 1u) {
        let edge = sorted_lo[i];
        if (edge < params.b) {
            sum = sum + bitcast<f32>(unique_len[edge]);
        }
    }
    chart_perimeters[chart] = sum;
}

@compute @workgroup_size(64)
fn chart_cones(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let chart = global_id.x;
    if (chart >= params.n) {
        return;
    }
    let start = face_chart_offsets[chart];
    let end = face_chart_offsets[chart + 1u];
    var sum_area = 0.0;
    var sum_normal = vec3<f32>(0.0, 0.0, 0.0);
    if (start <= end && end <= params.a) {
        for (var i = start; i < end; i = i + 1u) {
            let face = sorted_face_ids[i];
            if (face < params.a) {
                sum_area = sum_area + face_areas[face];
                let normal = face_normals[face].xyz;
                sum_normal = vec3<f32>(
                    sum_normal.x + normal.x,
                    sum_normal.y + normal.y,
                    sum_normal.z + normal.z,
                );
            }
        }
    }
    let axis = chart_normalize_div(sum_normal);
    var half_angle = 0.0;
    if (start <= end && end <= params.a) {
        for (var i = start; i < end; i = i + 1u) {
            let face = sorted_face_ids[i];
            if (face < params.a) {
                let deviation = chart_acos_clamped(chart_dot3(axis, face_normals[face].xyz));
                if (deviation > half_angle) {
                    half_angle = deviation;
                }
            }
        }
    }
    chart_areas[chart] = sum_area;
    cone_data[chart] = vec4<f32>(axis.x, axis.y, axis.z, half_angle);
}

@compute @workgroup_size(64)
fn chart_edge_costs(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let edge = global_id.x;
    if (edge >= params.n) {
        return;
    }
    let chart0 = unique_hi[edge];
    let chart1 = unique_lo[edge];
    if (chart0 >= params.a || chart1 >= params.a) {
        edge_costs[edge] = bitcast<f32>(0x7f7fffffu);
        return;
    }
    let length = bitcast<f32>(unique_len[edge]);
    let cone0 = cone_data[chart0];
    let cone1 = cone_data[chart1];
    let axis0 = cone0.xyz;
    let axis1 = cone1.xyz;
    let half0 = cone0.w;
    let half1 = cone1.w;
    let cos_angle = chart_dot3(axis0, axis1);
    let angle = chart_acos_clamped(cos_angle);
    let low = min(-half0, angle - half1);
    let high = max(half0, angle + half1);
    let half = (high - low) * 0.5;
    let new_area = chart_areas[chart0] + chart_areas[chart1];
    let new_perimeter = (chart_perimeters[chart0] + chart_perimeters[chart1]) - 2.0 * length;
    var cost = half;
    cost = cost + params.f0 * new_area;
    var ratio = 0.0;
    if (chart_finite(new_area) && new_area > 0.0) {
        ratio = chart_div(new_perimeter * new_perimeter, new_area);
    }
    cost = cost + params.f1 * ratio;
    edge_costs[edge] = cost;
}

@compute @workgroup_size(64)
fn propagate_cost(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let chart = global_id.x;
    if (chart >= params.n) {
        return;
    }
    let start = chart_row_offsets[chart];
    let end = chart_row_offsets[chart + 1u];
    var min_cost = bitcast<f32>(0x7f7fffffu);
    var min_eid = -1i;
    if (start <= end && end <= params.a) {
        for (var i = start; i < end; i = i + 1u) {
            let edge = sorted_lo[i];
            if (edge < params.b) {
                let cost = edge_costs[edge];
                let signed_eid = bitcast<i32>(edge);
                if (cost < min_cost || (cost == min_cost && signed_eid < min_eid)) {
                    min_cost = cost;
                    min_eid = signed_eid;
                }
            }
        }
    }
    propagated[chart] = vec2<u32>(bitcast<u32>(min_cost), bitcast<u32>(min_eid));
}

@compute @workgroup_size(64)
fn collapse_edges(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let edge = global_id.x;
    if (edge >= params.n) {
        return;
    }
    let cost = edge_costs[edge];
    if (cost > params.f0) {
        return;
    }
    let chart0 = unique_hi[edge];
    let chart1 = unique_lo[edge];
    if (chart0 >= params.a || chart1 >= params.a) {
        return;
    }
    let cost_bits = bitcast<u32>(cost);
    let propagated0 = propagated[chart0];
    let propagated1 = propagated[chart1];
    if (chart_pair_less(propagated0.x, propagated0.y, cost_bits, edge)
        || chart_pair_less(propagated1.x, propagated1.y, cost_bits, edge)) {
        return;
    }
    chart_map[chart1] = chart0;
    let cone0 = cone_data[chart0];
    let cone1 = cone_data[chart1];
    let axis0 = cone0.xyz;
    let axis1 = cone1.xyz;
    let half0 = cone0.w;
    let half1 = cone1.w;
    let cos_angle = chart_dot3(axis0, axis1);
    let angle = chart_acos_clamped(cos_angle);
    let low = min(-half0, angle - half1);
    let high = max(half0, angle + half1);
    let new_half = (high - low) * 0.5;
    var new_axis = axis0;
    if (!(angle < 1.0e-3)) {
        let new_angle = (high + low) * 0.5;
        let dir_raw = vec3<f32>(
            axis1.x - axis0.x * cos_angle,
            axis1.y - axis0.y * cos_angle,
            axis1.z - axis0.z * cos_angle,
        );
        let dir = chart_normalize_div(dir_raw);
        let cos_new = cos(new_angle);
        let sin_new = sin(new_angle);
        let combined = vec3<f32>(
            axis0.x * cos_new + dir.x * sin_new,
            axis0.y * cos_new + dir.y * sin_new,
            axis0.z * cos_new + dir.z * sin_new,
        );
        new_axis = chart_normalize_div(combined);
    }
    cone_data[chart0] = vec4<f32>(new_axis.x, new_axis.y, new_axis.z, new_half);
    atomicAnd(&control[0], 0u);
}

@compute @workgroup_size(64)
fn map_scatter(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.n) {
        return;
    }
    let destination = map_perm[index];
    if (destination < params.a) {
        chart_map[destination] = prefix[index];
    }
}

@compute @workgroup_size(64)
fn face_id_scatter(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.n) {
        return;
    }
    let destination = map_perm[index];
    if (destination < params.a) {
        chart_ids_out[destination] = prefix[index];
    }
}

@compute @workgroup_size(64)
fn remap_faces(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let face = global_id.x;
    if (face >= params.n) {
        return;
    }
    let old_chart = chart_ids[face];
    if (old_chart < params.a) {
        chart_ids_out[face] = chart_map[old_chart];
    } else {
        chart_ids_out[face] = old_chart;
    }
}

@compute @workgroup_size(64)
fn refine_candidates(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let face = global_id.x;
    if (face >= params.n) {
        return;
    }
    let current_chart = chart_ids[face];
    var candidates = array<u32, 4>(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
    var scores = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    candidates[0] = current_chart;
    var candidate_count = 1u;
    for (var slot = 0u; slot < 3u; slot = slot + 1u) {
        let edge = face2edge[face * 3u + slot];
        if (edge >= params.a) {
            continue;
        }
        let base = edge * 2u;
        let vertex0 = edge_endpoints[base];
        let vertex1 = edge_endpoints[base + 1u];
        if (vertex0 >= params.b || vertex1 >= params.b) {
            continue;
        }
        let p0 = positions[vertex0].xyz;
        let p1 = positions[vertex1].xyz;
        let edge_length = chart_length3(vec3<f32>(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z));
        let row_start = edge2face_offsets[edge];
        let row_end = edge2face_offsets[edge + 1u];
        if (row_start > row_end || row_end > params.c) {
            continue;
        }
        for (var row_index = row_start; row_index < row_end; row_index = row_index + 1u) {
            let neighbor = edge2face_indices[row_index];
            if (neighbor >= params.n || neighbor == face) {
                continue;
            }
            let neighbor_chart = chart_ids[neighbor];
            var found = 0xffffffffu;
            var candidate_index = 0u;
            loop {
                if (candidate_index >= candidate_count) {
                    break;
                }
                if (candidates[candidate_index] == neighbor_chart) {
                    found = candidate_index;
                    break;
                }
                candidate_index = candidate_index + 1u;
            }
            if (found == 0xffffffffu && candidate_count < 4u) {
                found = candidate_count;
                candidates[found] = neighbor_chart;
                scores[found] = 0.0;
                candidate_count = candidate_count + 1u;
            }
            if (found != 0xffffffffu) {
                scores[found] = scores[found] + edge_length;
            }
        }
    }
    refine_candidate_data[face] = vec4<u32>(candidates[0], candidates[1], candidates[2], candidates[3]);
    refine_scores[face] = vec4<f32>(scores[0], scores[1], scores[2], scores[3]);
}

@compute @workgroup_size(64)
fn refine_choose(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let face = global_id.x;
    if (face >= params.n) {
        return;
    }
    let current_chart = chart_ids[face];
    let normal = face_normals[face].xyz;
    let candidates = refine_candidate_data[face];
    let scores = refine_scores[face];
    var best_chart = current_chart;
    var best_total = -1.0e9;
    for (var index = 0u; index < 4u; index = index + 1u) {
        let candidate = candidates[index];
        let score = scores[index];
        if (candidate == 0xffffffffu || candidate >= params.a) {
            continue;
        }
        let axis = cone_data[candidate].xyz;
        let geo_similarity = chart_dot3(axis, normal);
        if (geo_similarity <= 0.0) {
            continue;
        }
        let smooth_similarity = score * params.f0;
        let total = geo_similarity + smooth_similarity;
        if (candidate == current_chart && best_total == -1.0e9) {
            best_total = total;
            best_chart = candidate;
        }
        let diff = total - best_total;
        let epsilon = 1.0e-5;
        if (diff > epsilon || (abs(diff) <= epsilon && candidate < best_chart)) {
            best_total = total;
            best_chart = candidate;
        }
    }
    chart_ids_out[face] = best_chart;
}

@compute @workgroup_size(64)
fn dsu_hook(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let pair = global_id.x;
    if (pair >= params.n) {
        return;
    }
    let face0 = manifold_adj[pair * 2u];
    let face1 = manifold_adj[pair * 2u + 1u];
    if (face0 >= params.a || face1 >= params.a) {
        return;
    }
    if (chart_ids[face0] != chart_ids[face1]) {
        return;
    }
    let root0 = chart_dsu_root(face0, params.a);
    let root1 = chart_dsu_root(face1, params.a);
    if (root0 == root1) {
        return;
    }
    let low = min(root0, root1);
    let high = max(root0, root1);
    let previous = atomicMin(&dsu_parent[high], low);
    if (previous > low) {
        atomicStore(&control[1], 1u);
    }
}

@compute @workgroup_size(64)
fn dsu_compress(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let face = global_id.x;
    if (face >= params.n) {
        return;
    }
    let root = chart_dsu_root(face, params.n);
    if (root < params.n) {
        atomicStore(&dsu_parent[face], root);
    }
}

@compute @workgroup_size(64)
fn assign_roots(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let face = global_id.x;
    if (face >= params.n) {
        return;
    }
    let parent = atomicLoad(&dsu_parent[face]);
    chart_ids_out[face] = parent;
}

@compute @workgroup_size(64)
fn expand_chart_keys(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let sorted_position = global_id.x;
    if (sorted_position >= params.n) {
        return;
    }
    let face_id = sorted_face_ids[sorted_position];
    if (face_id >= params.a) {
        return;
    }
    let chart = sorted_face_charts[sorted_position];
    let face = faces[face_id];
    let base = sorted_position * 3u;
    key_chart[base] = chart;
    key_vertex[base] = face.x;
    key_slot[base] = base;
    key_chart[base + 1u] = chart;
    key_vertex[base + 1u] = face.y;
    key_slot[base + 1u] = base + 1u;
    key_chart[base + 2u] = chart;
    key_vertex[base + 2u] = face.z;
    key_slot[base + 2u] = base + 2u;
}

@compute @workgroup_size(64)
fn unique_chart_keys(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.n) {
        return;
    }
    let rank = prefix[index] - 1u;
    if (rank >= params.a) {
        return;
    }
    let slot = key_sorted_slot[index];
    if (slot < params.n) {
        chart_faces[slot] = rank;
    }
    if (flags[index] != 0u) {
        vertex_map[rank] = sorted_lo[index];
        unique_chart[rank] = sorted_hi[index];
    }
}

// Shared declarations for the deterministic chart pipeline.
//
// All arithmetic follows the locked CPU reference in `wgmesh-cpu/src/charts.rs`:
// `dot3` and `length3` in fixed operation order, `normalize_div` using division
// with a finite/positive guard, `acos_clamped` mapping NaN and out-of-range
// inputs, no FMA and sequential canonical reductions. WGSL/naga has no
// `isNan`/`isInf`; finiteness uses the project bitcast exponent check.

struct ChartsParams {
    n: u32,
    a: u32,
    b: u32,
    c: u32,
    f0: f32,
    f1: f32,
    f2: f32,
    f3: f32,
};

@group(0) @binding(0) var<uniform> params: ChartsParams;

// Mesh inputs and canonical connectivity/geometry outputs.
@group(0) @binding(1) var<storage, read_write> faces: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> positions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> face_normals: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> face_areas: array<f32>;
@group(0) @binding(5) var<storage, read_write> edge_endpoints: array<u32>;
@group(0) @binding(6) var<storage, read_write> face2edge: array<u32>;
@group(0) @binding(7) var<storage, read_write> edge2face_offsets: array<u32>;
@group(0) @binding(8) var<storage, read_write> edge2face_indices: array<u32>;
@group(0) @binding(9) var<storage, read_write> manifold_adj: array<u32>;

// Chart ids and generic output/id buffers.
@group(0) @binding(10) var<storage, read_write> chart_ids: array<u32>;
@group(0) @binding(11) var<storage, read_write> chart_ids_out: array<u32>;

// Chart adjacency pairs, sorted keys/payload and run structures.
@group(0) @binding(12) var<storage, read_write> adj_key_hi: array<u32>;
@group(0) @binding(13) var<storage, read_write> adj_key_lo: array<u32>;
@group(0) @binding(14) var<storage, read_write> adj_len: array<u32>;
@group(0) @binding(15) var<storage, read_write> sorted_hi: array<u32>;
@group(0) @binding(16) var<storage, read_write> sorted_lo: array<u32>;
@group(0) @binding(17) var<storage, read_write> sorted_payload: array<u32>;
@group(0) @binding(18) var<storage, read_write> flags: array<u32>;
@group(0) @binding(19) var<storage, read_write> prefix: array<u32>;
@group(0) @binding(20) var<storage, read_write> starts: array<u32>;

// Unique chart-pair edges.
@group(0) @binding(21) var<storage, read_write> unique_hi: array<u32>;
@group(0) @binding(22) var<storage, read_write> unique_lo: array<u32>;
@group(0) @binding(23) var<storage, read_write> unique_len: array<u32>;

// Chart-edge slots and CSR.
@group(0) @binding(24) var<storage, read_write> slot_raw_chart: array<u32>;
@group(0) @binding(25) var<storage, read_write> slot_raw_edge: array<u32>;
@group(0) @binding(26) var<storage, read_write> slot_raw_id: array<u32>;
@group(0) @binding(27) var<storage, read_write> chart_row_offsets: array<u32>;
@group(0) @binding(28) var<storage, read_write> chart_perimeters: array<f32>;

// Sorted faces and chart cones.
@group(0) @binding(29) var<storage, read_write> sorted_face_charts: array<u32>;
@group(0) @binding(30) var<storage, read_write> sorted_face_ids: array<u32>;
@group(0) @binding(31) var<storage, read_write> face_chart_offsets: array<u32>;
@group(0) @binding(32) var<storage, read_write> chart_areas: array<f32>;
@group(0) @binding(33) var<storage, read_write> cone_data: array<vec4<f32>>;

// Costs, propagation, control and compression.
@group(0) @binding(34) var<storage, read_write> edge_costs: array<f32>;
@group(0) @binding(35) var<storage, read_write> propagated: array<vec2<u32>>;
@group(0) @binding(36) var<storage, read_write> control: array<atomic<u32>>;
@group(0) @binding(37) var<storage, read_write> chart_map: array<u32>;
@group(0) @binding(38) var<storage, read_write> map_sorted_keys: array<u32>;
@group(0) @binding(39) var<storage, read_write> map_perm: array<u32>;

// Refinement scratch.
@group(0) @binding(40) var<storage, read_write> refine_candidate_data: array<vec4<u32>>;
@group(0) @binding(41) var<storage, read_write> refine_scores: array<vec4<f32>>;

// Disjoint-set parent.
@group(0) @binding(42) var<storage, read_write> dsu_parent: array<atomic<u32>>;

// Final chart-mesh key arrays.
@group(0) @binding(43) var<storage, read_write> key_chart: array<u32>;
@group(0) @binding(44) var<storage, read_write> key_vertex: array<u32>;
@group(0) @binding(45) var<storage, read_write> key_slot: array<u32>;
@group(0) @binding(46) var<storage, read_write> key_sorted_slot: array<u32>;
@group(0) @binding(47) var<storage, read_write> unique_chart: array<u32>;
@group(0) @binding(48) var<storage, read_write> chart_faces: array<u32>;
@group(0) @binding(49) var<storage, read_write> vertex_map: array<u32>;
@group(0) @binding(50) var<storage, read_write> vertex_chart_offsets: array<u32>;

fn chart_finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

// Exact f32 helpers (double-float) so device sqrt/division round to nearest
// exactly like the CPU reference. Device sqrt and division can be off by an
// ULP; small unit-normal roundoff otherwise flips near-1 acos decisions.
fn chart_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    return vec2<f32>(s, err);
}

fn chart_split(a: f32) -> vec2<f32> {
    let c = 4097.0 * a;
    let hi = c - (c - a);
    return vec2<f32>(hi, a - hi);
}

fn chart_two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let sa = chart_split(a);
    let sb = chart_split(b);
    let err = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
    return vec2<f32>(p, err);
}

fn chart_df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = chart_two_sum(a.x, b.x);
    let t = chart_two_sum(a.y, b.y);
    let c = chart_two_sum(s.y, t.x);
    let v = chart_two_sum(s.x, c.x);
    let low = chart_two_sum(c.y, t.y);
    let w = chart_two_sum(v.y, low.x);
    let total = chart_two_sum(w.x, low.y);
    return chart_two_sum(v.x, total.x + total.y);
}

fn chart_df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return chart_df_add(a, vec2<f32>(-b.x, -b.y));
}

fn chart_df_gt(a: vec2<f32>, b: vec2<f32>) -> bool {
    let d = chart_df_sub(a, b);
    return d.x > 0.0 || (d.x == 0.0 && d.y > 0.0);
}

fn chart_next_up_positive(v: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) + 1u);
}

fn chart_next_down_positive(v: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) - 1u);
}

fn chart_midpoint_sq(a: f32, b: f32) -> vec2<f32> {
    let h = (b - a) * 0.5;
    let prod = chart_two_prod(a, b);
    return chart_df_add(prod, vec2<f32>(h * h, 0.0));
}

fn chart_sqrt_corrected(x: f32) -> f32 {
    if (!chart_finite(x)) {
        return sqrt(x);
    }
    if (x <= 0.0) {
        return 0.0;
    }
    var scaled_x = x;
    var exp_adj = 0i;
    let bits = bitcast<u32>(scaled_x);
    if ((bits & 0x7f800000u) == 0u) {
        scaled_x = scaled_x * 16777216.0;
        exp_adj = -12i;
    }
    let norm_bits = bitcast<u32>(scaled_x);
    let e = i32((norm_bits >> 23u) & 0xffu) - 127i;
    let odd = e & 1i;
    let k = (e - odd) / 2i;
    let scale_exp = odd - e;
    let scale_bits = u32(scale_exp + 127i) << 23u;
    let scaled = scaled_x * bitcast<f32>(scale_bits);
    let scaled_df = vec2<f32>(scaled, 0.0);

    var s = sqrt(scaled);
    let square = chart_two_prod(s, s);
    let residual = chart_df_sub(scaled_df, square);
    s = s + residual.x / (2.0 * s);

    for (var iter = 0u; iter < 4u; iter = iter + 1u) {
        let up = chart_next_up_positive(s);
        if (chart_df_gt(scaled_df, chart_midpoint_sq(s, up))) {
            s = up;
            continue;
        }
        let down = chart_next_down_positive(s);
        if (chart_df_gt(chart_midpoint_sq(down, s), scaled_df)) {
            s = down;
            continue;
        }
        break;
    }

    let total_exp = k + exp_adj;
    let out_scale_bits = u32(total_exp + 127i) << 23u;
    return s * bitcast<f32>(out_scale_bits);
}

fn chart_div_positive(a: f32, b: f32) -> f32 {
    var q = a / b;
    if (!(q > 0.0) || !chart_finite(q)) {
        return q;
    }
    let lhs = vec2<f32>(a, 0.0);
    for (var iter = 0u; iter < 4u; iter = iter + 1u) {
        let up = chart_next_up_positive(q);
        let up_half = (up - q) * 0.5;
        let mid_up = chart_df_add(vec2<f32>(q, 0.0), vec2<f32>(up_half, 0.0));
        let up_prod = chart_df_add(chart_two_prod(b, mid_up.x), vec2<f32>(b * mid_up.y, 0.0));
        if (chart_df_gt(lhs, up_prod)) {
            q = up;
            continue;
        }
        let down = chart_next_down_positive(q);
        let down_half = (q - down) * 0.5;
        let mid_down = chart_df_sub(vec2<f32>(q, 0.0), vec2<f32>(down_half, 0.0));
        let down_prod = chart_df_add(chart_two_prod(b, mid_down.x), vec2<f32>(b * mid_down.y, 0.0));
        if (chart_df_gt(down_prod, lhs)) {
            q = down;
            continue;
        }
        break;
    }
    return q;
}

fn chart_div(a: f32, b: f32) -> f32 {
    if (a == 0.0) {
        return a;
    }
    if (!chart_finite(a) || !chart_finite(b) || b == 0.0) {
        return a / b;
    }
    if (b > 0.0) {
        if (a > 0.0) {
            return chart_div_positive(a, b);
        }
        return -chart_div_positive(-a, b);
    }
    if (a > 0.0) {
        return -chart_div_positive(a, -b);
    }
    return chart_div_positive(-a, -b);
}

fn chart_dot3(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let xy = a.x * b.x + a.y * b.y;
    return xy + a.z * b.z;
}

fn chart_length3(delta: vec3<f32>) -> f32 {
    let sum = (delta.x * delta.x + delta.y * delta.y) + delta.z * delta.z;
    return chart_sqrt_corrected(sum);
}

fn chart_normalize_div(value: vec3<f32>) -> vec3<f32> {
    let len_sq = (value.x * value.x + value.y * value.y) + value.z * value.z;
    let norm = chart_sqrt_corrected(len_sq);
    if (chart_finite(norm) && norm > 0.0) {
        return vec3<f32>(
            chart_div(value.x, norm),
            chart_div(value.y, norm),
            chart_div(value.z, norm),
        );
    }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn chart_acos_clamped(value: f32) -> f32 {
    var clamped = value;
    if (value != value || value >= 1.0) {
        clamped = 1.0;
    } else if (value <= -1.0) {
        clamped = -1.0;
    }
    return acos(clamped);
}

fn chart_pair_less(a0: u32, a1: u32, b0: u32, b1: u32) -> bool {
    if (a0 != b0) {
        return a0 < b0;
    }
    return a1 < b1;
}

fn chart_common_edge_length(face0: vec4<u32>, face1: vec4<u32>, vertex_count: u32) -> f32 {
    var found0 = 0u;
    var found1 = 0u;
    var found_count = 0u;
    for (var k = 0u; k < 3u; k = k + 1u) {
        var vertex = face0.x;
        if (k == 1u) {
            vertex = face0.y;
        } else if (k == 2u) {
            vertex = face0.z;
        }
        if (vertex == face1.x || vertex == face1.y || vertex == face1.z) {
            if (found_count < 2u) {
                if (found_count == 0u) {
                    found0 = vertex;
                } else {
                    found1 = vertex;
                }
            }
            found_count = found_count + 1u;
        }
    }
    if (found_count >= 2u && found0 < vertex_count && found1 < vertex_count) {
        let p0 = positions[found0].xyz;
        let p1 = positions[found1].xyz;
        return chart_length3(vec3<f32>(p0.x - p1.x, p0.y - p1.y, p0.z - p1.z));
    }
    return 0.0;
}

fn chart_dsu_root(element: u32, face_count: u32) -> u32 {
    var root = element;
    var guard = 0u;
    loop {
        if (root >= face_count) {
            return root;
        }
        let parent = atomicLoad(&dsu_parent[root]);
        if (parent == root) {
            return root;
        }
        if (parent >= face_count) {
            return root;
        }
        root = parent;
        guard = guard + 1u;
        if (guard > face_count) {
            return root;
        }
    }
    return root;
}
