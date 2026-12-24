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
        let reduced = chart_cub_segmented_reduce(start, end - start);
        sum_normal = reduced.xyz;
        sum_area = reduced.w;
    }
    let axis = chart_normalize_div(sum_normal);
    var half_angle = 0.0;
    if (start <= end && end <= params.a) {
        for (var i = start; i < end; i = i + 1u) {
            let face = sorted_face_ids[i];
            if (face < params.a) {
                let deviation = chart_acos_cu(chart_dot3(axis, face_normals[face].xyz));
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
    let angle = chart_acos_cu(cos_angle);
    let low = chart_fmin(-half0, angle - half1);
    let high = chart_fmax(half0, angle + half1);
    let new_area = chart_areas[chart0] + chart_areas[chart1];
    let doubled_length = 2.0 * length;
    let new_perimeter = (chart_perimeters[chart0] + chart_perimeters[chart1]) - doubled_length;
    var ratio = 0.0;
    if (chart_finite(new_area) && new_area > 0.0) {
        let numerator = new_perimeter * new_perimeter;
        ratio = chart_div(numerator, new_area);
    }
    let area_term = new_area * params.f0;
    let high_minus_low = high - low;
    let cost0 = chart_fma(high_minus_low, 0.5, area_term);
    edge_costs[edge] = chart_fma(ratio, params.f1, cost0);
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
    let angle = chart_acos_cu(cos_angle);
    let low = chart_fmin(-half0, angle - half1);
    let high = chart_fmax(half0, angle + half1);
    let new_half = (high - low) * 0.5;
    var new_axis = axis0;
    if (!(angle < 1.0e-3)) {
        let new_angle = (high + low) * 0.5;
        let neg_cos_angle = -cos_angle;
        let dir_raw = vec3<f32>(
            chart_fma(axis0.x, neg_cos_angle, axis1.x),
            chart_fma(axis0.y, neg_cos_angle, axis1.y),
            chart_fma(axis0.z, neg_cos_angle, axis1.z),
        );
        let dir = chart_normalize_rsqrt(dir_raw);
        let sines = chart_sincos_cu(new_angle);
        let sin_new = sines.x;
        let cos_new = sines.y;
        let combined = vec3<f32>(
            chart_fma(dir.x, sin_new, axis0.x * cos_new),
            chart_fma(dir.y, sin_new, axis0.y * cos_new),
            chart_fma(dir.z, sin_new, axis0.z * cos_new),
        );
        new_axis = chart_normalize_rsqrt(combined);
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
        let total = chart_fma(score, params.f0, geo_similarity);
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
// Arithmetic follows the reference operation order: explicit fused
// multiply-add order, exact Cody-Waite sin/cos, the polynomial acos sequence
// using the reciprocal-square-root table model, correctly rounded
// sqrt/division, robust finite/zero guards and segmented-reduction summation
// order. WGSL/naga has no `isNan`/`isInf` or `u64`; finiteness/NaN use
// bitcast bit checks and the approximation arithmetic uses explicit u32
// hi/lo limbs.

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

const CHART_RSQ_EVEN: array<vec4<u32>, 64> = array<vec4<u32>, 64>(
    vec4<u32>(4294950910u, 255u, 65531u, 3016u),
    vec4<u32>(99336188u, 254u, 64024u, 2900u),
    vec4<u32>(392445951u, 252u, 62575u, 2792u),
    vec4<u32>(871972863u, 250u, 61179u, 2688u),
    vec4<u32>(1531084798u, 248u, 59835u, 2592u),
    vec4<u32>(2363211775u, 246u, 58539u, 2500u),
    vec4<u32>(3362177023u, 244u, 57289u, 2412u),
    vec4<u32>(227131391u, 243u, 56083u, 2328u),
    vec4<u32>(1542406143u, 241u, 54919u, 2248u),
    vec4<u32>(3007643646u, 239u, 53794u, 2172u),
    vec4<u32>(322797564u, 238u, 52708u, 2104u),
    vec4<u32>(2073051135u, 236u, 51657u, 2032u),
    vec4<u32>(3958702079u, 234u, 50641u, 1968u),
    vec4<u32>(1680474110u, 233u, 49658u, 1904u),
    vec4<u32>(3823976446u, 231u, 48706u, 1844u),
    vec4<u32>(1795325944u, 230u, 47784u, 1784u),
    vec4<u32>(4180541439u, 228u, 46891u, 1732u),
    vec4<u32>(2386116606u, 227u, 46026u, 1680u),
    vec4<u32>(703365118u, 226u, 45186u, 1628u),
    vec4<u32>(3423977468u, 224u, 44372u, 1580u),
    vec4<u32>(1954742270u, 223u, 43582u, 1532u),
    vec4<u32>(587513855u, 222u, 42815u, 1488u),
    vec4<u32>(3614294015u, 220u, 42071u, 1448u),
    vec4<u32>(2442313724u, 219u, 41348u, 1408u),
    vec4<u32>(1363787775u, 218u, 40645u, 1368u),
    vec4<u32>(376127486u, 217u, 39962u, 1328u),
    vec4<u32>(3771678718u, 215u, 39298u, 1292u),
    vec4<u32>(2958131196u, 214u, 38652u, 1256u),
    vec4<u32>(2228092927u, 213u, 38023u, 1220u),
    vec4<u32>(1579319292u, 212u, 37412u, 1192u),
    vec4<u32>(1009614840u, 211u, 36816u, 1160u),
    vec4<u32>(516980735u, 210u, 36237u, 1132u),
    vec4<u32>(99352572u, 209u, 35672u, 1100u),
    vec4<u32>(4049747966u, 207u, 35122u, 1072u),
    vec4<u32>(3776315390u, 206u, 34586u, 1048u),
    vec4<u32>(3572334591u, 205u, 34063u, 1020u),
    vec4<u32>(3436003326u, 204u, 33553u, 992u),
    vec4<u32>(3365634040u, 203u, 33056u, 968u),
    vec4<u32>(3359637503u, 202u, 32571u, 944u),
    vec4<u32>(3416375294u, 201u, 32098u, 924u),
    vec4<u32>(3534454780u, 200u, 31636u, 900u),
    vec4<u32>(3712286719u, 199u, 31185u, 880u),
    vec4<u32>(3948560383u, 198u, 30745u, 860u),
    vec4<u32>(4241866751u, 197u, 30315u, 840u),
    vec4<u32>(295911423u, 197u, 29895u, 820u),
    vec4<u32>(699334655u, 196u, 29485u, 804u),
    vec4<u32>(1155989500u, 195u, 29084u, 784u),
    vec4<u32>(1664581631u, 194u, 28691u, 764u),
    vec4<u32>(2224029692u, 193u, 28308u, 748u),
    vec4<u32>(2833137663u, 192u, 27933u, 732u),
    vec4<u32>(3490856958u, 191u, 27566u, 716u),
    vec4<u32>(4196139000u, 190u, 27208u, 704u),
    vec4<u32>(652984317u, 190u, 26857u, 688u),
    vec4<u32>(1450295295u, 189u, 26513u, 672u),
    vec4<u32>(2292170751u, 188u, 26177u, 660u),
    vec4<u32>(3177644024u, 187u, 25848u, 648u),
    vec4<u32>(4105863167u, 186u, 25525u, 632u),
    vec4<u32>(780943359u, 186u, 25209u, 616u),
    vec4<u32>(1791950844u, 185u, 24900u, 604u),
    vec4<u32>(2843066367u, 184u, 24597u, 592u),
    vec4<u32>(3933503484u, 183u, 24300u, 580u),
    vec4<u32>(767459327u, 183u, 24009u, 572u),
    vec4<u32>(1934229500u, 182u, 23724u, 560u),
    vec4<u32>(3137978364u, 181u, 23444u, 548u),
);
const CHART_RSQ_ODD: array<vec4<u32>, 64> = array<vec4<u32>, 64>(
    vec4<u32>(83017727u, 181u, 46337u, 2132u),
    vec4<u32>(2669215740u, 179u, 45272u, 2052u),
    vec4<u32>(1097465855u, 178u, 44247u, 1972u),
    vec4<u32>(3952459772u, 176u, 43260u, 1900u),
    vec4<u32>(2639462398u, 175u, 42310u, 1836u),
    vec4<u32>(1448837119u, 174u, 41393u, 1768u),
    vec4<u32>(376225790u, 173u, 40510u, 1708u),
    vec4<u32>(3712319487u, 171u, 39657u, 1648u),
    vec4<u32>(2863333374u, 170u, 38834u, 1592u),
    vec4<u32>(2120368126u, 169u, 38038u, 1536u),
    vec4<u32>(1479917566u, 168u, 37270u, 1484u),
    vec4<u32>(938459135u, 167u, 36527u, 1436u),
    vec4<u32>(492814335u, 166u, 35809u, 1392u),
    vec4<u32>(139788287u, 165u, 35113u, 1344u),
    vec4<u32>(4171382776u, 163u, 34440u, 1304u),
    vec4<u32>(3994927103u, 162u, 33789u, 1264u),
    vec4<u32>(3902488575u, 161u, 33157u, 1224u),
    vec4<u32>(3891576831u, 160u, 32545u, 1188u),
    vec4<u32>(3959717872u, 159u, 31952u, 1152u),
    vec4<u32>(4104437756u, 158u, 31376u, 1116u),
    vec4<u32>(28491775u, 158u, 30817u, 1084u),
    vec4<u32>(319700991u, 157u, 30275u, 1052u),
    vec4<u32>(680935423u, 156u, 29749u, 1024u),
    vec4<u32>(1110196223u, 155u, 29237u, 992u),
    vec4<u32>(1605517308u, 154u, 28740u, 964u),
    vec4<u32>(2165047295u, 153u, 28257u, 940u),
    vec4<u32>(2787033084u, 152u, 27788u, 916u),
    vec4<u32>(3469770751u, 151u, 27331u, 888u),
    vec4<u32>(4211490815u, 150u, 26887u, 868u),
    vec4<u32>(715784190u, 150u, 26454u, 840u),
    vec4<u32>(1570914303u, 149u, 26033u, 820u),
    vec4<u32>(2480553983u, 148u, 25623u, 796u),
    vec4<u32>(3443146748u, 147u, 25224u, 780u),
    vec4<u32>(162496511u, 147u, 24835u, 760u),
    vec4<u32>(1227177980u, 146u, 24456u, 740u),
    vec4<u32>(2340880382u, 145u, 24086u, 720u),
    vec4<u32>(3502440446u, 144u, 23726u, 704u),
    vec4<u32>(415678462u, 144u, 23374u, 684u),
    vec4<u32>(1669398527u, 143u, 23031u, 668u),
    vec4<u32>(2967535615u, 142u, 22697u, 652u),
    vec4<u32>(13991934u, 142u, 22370u, 636u),
    vec4<u32>(1397735423u, 141u, 22051u, 620u),
    vec4<u32>(2822750204u, 140u, 21740u, 608u),
    vec4<u32>(4288135164u, 139u, 21436u, 592u),
    vec4<u32>(1497890815u, 139u, 21139u, 580u),
    vec4<u32>(3041132543u, 138u, 20849u, 568u),
    vec4<u32>(327041023u, 138u, 20565u, 552u),
    vec4<u32>(1944600544u, 137u, 20288u, 544u),
    vec4<u32>(3598139391u, 136u, 20017u, 532u),
    vec4<u32>(991870968u, 136u, 19752u, 520u),
    vec4<u32>(2714959868u, 135u, 19492u, 504u),
    vec4<u32>(176668671u, 135u, 19239u, 496u),
    vec4<u32>(1966211071u, 134u, 18991u, 488u),
    vec4<u32>(3787997180u, 133u, 18748u, 476u),
    vec4<u32>(1346240510u, 133u, 18510u, 468u),
    vec4<u32>(3230367743u, 132u, 18277u, 456u),
    vec4<u32>(849690623u, 132u, 18049u, 448u),
    vec4<u32>(2793570302u, 131u, 17826u, 440u),
    vec4<u32>(471482367u, 131u, 17607u, 428u),
    vec4<u32>(2472706046u, 130u, 17393u, 420u),
    vec4<u32>(206766079u, 130u, 17183u, 412u),
    vec4<u32>(2263007231u, 129u, 16977u, 404u),
    vec4<u32>(51003391u, 129u, 16775u, 396u),
    vec4<u32>(2160214014u, 128u, 16578u, 388u),
);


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
    return chart_two_sum(v.x, total.x);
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
    let bits = bitcast<u32>(x);
    if ((bits & 0x80000000u) != 0u || (bits & 0x7fffffffu) == 0u) {
        return 0.0;
    }
    var scaled_x = x;
    var exp_adj = 0i;
    if ((bits & 0x7f800000u) == 0u) {
        scaled_x = bitcast<f32>(chart_scale_subnormal_bits(bits));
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

fn chart_is_nan(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u;
}

fn chart_fmin(a: f32, b: f32) -> f32 {
    if (chart_is_nan(a)) {
        return b;
    }
    if (chart_is_nan(b)) {
        return a;
    }
    return min(a, b);
}

fn chart_fmax(a: f32, b: f32) -> f32 {
    if (chart_is_nan(a)) {
        return b;
    }
    if (chart_is_nan(b)) {
        return a;
    }
    return max(a, b);
}

fn chart_fma(a: f32, b: f32, c: f32) -> f32 {
    // The target backend lowers WGSL `fma` to a non-fused multiply-add, so
    // compute the exact product residual and round the exact sum once.
    // Reserved params.f3 is always +0.0; XORing its runtime bits keeps the
    // driver from constant-folding the double-float error terms when callers
    // pass literal constants (e.g. polynomial coefficients).
    let zero_bits = bitcast<u32>(params.f3);
    let oa = bitcast<f32>(bitcast<u32>(a) ^ zero_bits);
    let ob = bitcast<f32>(bitcast<u32>(b) ^ zero_bits);
    let oc = bitcast<f32>(bitcast<u32>(c) ^ zero_bits);
    if (!chart_finite(oa) || !chart_finite(ob) || !chart_finite(oc)) {
        return oa * ob + oc;
    }
    let product = oa * ob;
    if (!chart_finite(product)) {
        return product + oc;
    }
    let prod = chart_two_prod(oa, ob);
    let sum = chart_df_add(vec2<f32>(prod.x, prod.y), vec2<f32>(oc, 0.0));
    return chart_df_to_f32(sum);
}

fn chart_next_up(value: f32) -> f32 {
    let bits = bitcast<u32>(value);
    if ((bits & 0x7fffffffu) == 0u) {
        return bitcast<f32>(0x00000001u);
    }
    if ((bits & 0x80000000u) != 0u) {
        return bitcast<f32>(bits - 1u);
    }
    return bitcast<f32>(bits + 1u);
}

fn chart_next_down(value: f32) -> f32 {
    let bits = bitcast<u32>(value);
    if ((bits & 0x7fffffffu) == 0u) {
        return bitcast<f32>(0x80000001u);
    }
    if ((bits & 0x80000000u) != 0u) {
        return bitcast<f32>(bits + 1u);
    }
    return bitcast<f32>(bits - 1u);
}

fn chart_df_to_f32(value: vec2<f32>) -> f32 {
    let hi = value.x;
    let lo = value.y;
    if (!chart_finite(hi)) {
        return hi;
    }
    if (lo == 0.0) {
        return hi;
    }
    if (hi == 0.0) {
        return lo;
    }
    if (lo > 0.0) {
        let up = chart_next_up(hi);
        let half_step = (up - hi) * 0.5;
        let mid = chart_df_add(vec2<f32>(hi, 0.0), vec2<f32>(half_step, 0.0));
        let diff = chart_df_sub(value, mid);
        if (diff.x > 0.0 || (diff.x == 0.0 && diff.y > 0.0)) {
            return up;
        }
        if (diff.x == 0.0 && diff.y == 0.0) {
            if ((bitcast<u32>(hi) & 1u) == 0u) {
                return hi;
            }
            return up;
        }
        return hi;
    }
    let down = chart_next_down(hi);
    let half_step = (hi - down) * 0.5;
    let mid = chart_df_sub(vec2<f32>(hi, 0.0), vec2<f32>(half_step, 0.0));
    let diff = chart_df_sub(value, mid);
    if (diff.x < 0.0 || (diff.x == 0.0 && diff.y < 0.0)) {
        return down;
    }
    if (diff.x == 0.0 && diff.y == 0.0) {
        if ((bitcast<u32>(hi) & 1u) == 0u) {
            return hi;
        }
        return down;
    }
    return hi;
}

fn chart_square15(v: u32) -> u32 {
    var sum = 0u;
    for (var b = 0u; b < 15u; b = b + 1u) {
        if (((v >> b) & 1u) != 0u) {
            for (var m = 14u - b; m < 15u; m = m + 1u) {
                if (((v >> m) & 1u) != 0u) {
                    sum = sum + (1u << (b + m));
                }
            }
        }
    }
    return sum >> 15u;
}

fn chart_mufu_rsqrt_bits(bits: u32) -> u32 {
    let sign = bits & 0x80000000u;
    let exponent = (bits >> 23u) & 0xffu;
    let fraction = bits & 0x007fffffu;
    if (exponent == 0xffu && fraction != 0u) {
        return 0x7fffffffu;
    }
    if (exponent == 0u) {
        return sign | 0x7f800000u;
    }
    if (sign != 0u) {
        return 0x7fffffffu;
    }
    if (exponent == 0xffu) {
        return 0u;
    }

    let unbiased = i32(exponent) - 127i;
    let odd = (exponent & 1u) ^ 1u;
    let half = (unbiased - i32(odd)) / 2i;
    let index = (odd << 23u) | fraction;
    if (index == 0u) {
        return u32(127 - half) << 23u;
    }

    let segment = (index >> 17u) & 63u;
    let low = index & 0x1ffffu;
    let g = chart_square15(low >> 2u);
    var entry = CHART_RSQ_EVEN[segment];
    if (odd != 0u) {
        entry = CHART_RSQ_ODD[segment];
    }

    let cg = entry.w * g;
    let sum_lo = entry.x + cg;
    var carry = 0u;
    if (sum_lo < entry.x) {
        carry = 1u;
    }
    let sum_hi = entry.y + carry;
    let low0 = low & 0xffffu;
    let low1 = low >> 16u;
    let p0 = entry.z * low0;
    let mid = (p0 >> 16u) + entry.z * low1;
    let prod_lo = (p0 & 0xffffu) | ((mid & 0xffffu) << 16u);
    let prod_hi = mid >> 16u;

    let diff_lo = sum_lo - prod_lo;
    var borrow = 0u;
    if (sum_lo < prod_lo) {
        borrow = 1u;
    }
    let diff_hi = sum_hi - prod_hi - borrow;
    let y = (diff_lo >> 16u) | (diff_hi << 16u);

    if (y == (1u << 24u)) {
        return u32(127 - half) << 23u;
    }
    return (u32(126 - half) << 23u) | (y & 0x007fffffu);
}

fn chart_scale_subnormal_bits(bits: u32) -> u32 {
    let sign = bits & 0x80000000u;
    let mantissa = bits & 0x007fffffu;
    if (mantissa == 0u) {
        return sign;
    }
    var leading = 0u;
    for (var bit = 0u; bit < 23u; bit = bit + 1u) {
        if (((mantissa >> bit) & 1u) != 0u) {
            leading = bit;
        }
    }
    let fraction = (mantissa - (1u << leading)) << (23u - leading);
    let exponent = leading + 2u;
    return sign | (exponent << 23u) | fraction;
}

fn chart_rsqrt_cu(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    let magnitude = bits & 0x7fffffffu;
    if (magnitude < 0x00800000u) {
        let scaled_bits = chart_scale_subnormal_bits(bits);
        var root = bitcast<f32>(chart_mufu_rsqrt_bits(scaled_bits));
        root = root * 4096.0;
        if (chart_is_nan(root)) {
            root = bitcast<f32>(0x7fffffffu);
        }
        return root;
    }
    return bitcast<f32>(chart_mufu_rsqrt_bits(bits));
}

fn chart_dot3(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let yy = a.y * b.y;
    let p = chart_fma(a.x, b.x, yy);
    return chart_fma(a.z, b.z, p);
}

fn chart_length3(delta: vec3<f32>) -> f32 {
    let yy = delta.y * delta.y;
    let t = chart_fma(delta.x, delta.x, yy);
    let n2 = chart_fma(delta.z, delta.z, t);
    return chart_sqrt_corrected(n2);
}

fn chart_normalize_div(value: vec3<f32>) -> vec3<f32> {
    let yy = value.y * value.y;
    let t = chart_fma(value.x, value.x, yy);
    let len_sq = chart_fma(value.z, value.z, t);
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

fn chart_normalize_rsqrt(value: vec3<f32>) -> vec3<f32> {
    let yy = value.y * value.y;
    let t = chart_fma(value.x, value.x, yy);
    let n2 = chart_fma(value.z, value.z, t);
    if (chart_finite(n2) && n2 > 0.0) {
        let inv = chart_rsqrt_cu(n2);
        return vec3<f32>(value.x * inv, value.y * inv, value.z * inv);
    }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn chart_acos_cu(value: f32) -> f32 {
    let x = chart_fmax(chart_fmin(value, 1.0), -1.0);
    let ax = abs(x);
    let t = chart_fma(-ax, 0.5, 0.5);
    let r = chart_rsqrt_cu(t);
    let y = t * r;
    let rh = r * 0.5;
    var s = chart_fma(-y, rh, 0.5);
    s = chart_fma(y, s, y);

    let cutoff = bitcast<f32>(0x3f0f5c29u);
    var u = 0.0;
    if (ax != 1.0) {
        u = s;
    }
    if (!(ax > cutoff)) {
        u = ax;
    }
    let sign_bit = bitcast<u32>(x) & 0x80000000u;
    u = bitcast<f32>((bitcast<u32>(u) & 0x7fffffffu) | sign_bit);

    let z = u * u;
    var p = bitcast<f32>(0x3d10ecefu);
    p = chart_fma(z, p, bitcast<f32>(0x3c8b1abbu));
    p = chart_fma(z, p, bitcast<f32>(0x3cfc028cu));
    p = chart_fma(z, p, bitcast<f32>(0x3d372139u));
    p = chart_fma(z, p, bitcast<f32>(0x3d9993dbu));
    p = chart_fma(z, p, bitcast<f32>(0x3e2aaac6u));
    let zp = z * p;
    let phi = chart_fma(u, zp, u);

    var res = -phi;
    if (ax > cutoff) {
        res = phi;
    }
    if (!(x > cutoff)) {
        res = chart_fma(bitcast<f32>(0x3fd774ebu), bitcast<f32>(0x3f6ee581u), res);
    }
    if (ax > cutoff) {
        res = res + res;
    }
    return res;
}

fn chart_round_ties_even_i32(x: f32) -> i32 {
    let rounded_down = floor(x);
    let frac = x - rounded_down;
    var result = rounded_down;
    if (frac > 0.5) {
        result = rounded_down + 1.0;
    } else if (frac == 0.5) {
        let integer = i32(rounded_down);
        if ((integer & 1i) != 0i) {
            result = rounded_down + 1.0;
        }
    }
    return i32(result);
}

fn chart_sincos_poly(j: i32, r: f32, r2: f32) -> f32 {
    let odd = (j & 1i) != 0i;
    let neg = (j & 2i) != 0i;
    var out = 0.0;
    if (!odd) {
        var p = bitcast<f32>(0xb94d4153u);
        p = chart_fma(r2, p, bitcast<f32>(0x3c0885e4u));
        p = chart_fma(r2, p, bitcast<f32>(0xbe2aaaa8u));
        let r3 = r * r2;
        out = chart_fma(p, r3, r);
    } else {
        var p = chart_fma(r2, bitcast<f32>(0x37cbac00u), bitcast<f32>(0xbab607edu));
        p = chart_fma(r2, p, bitcast<f32>(0x3d2aaabbu));
        p = chart_fma(r2, p, bitcast<f32>(0xbeffffffu));
        out = chart_fma(p, r2, 1.0);
    }
    if (neg) {
        return -out;
    }
    return out;
}

fn chart_sincos_cu(x: f32) -> vec2<f32> {
    let scaled = x * bitcast<f32>(0x3f22f983u);
    let j = chart_round_ties_even_i32(scaled);
    let jf = f32(j);
    var r = chart_fma(jf, bitcast<f32>(0xbfc90fdau), x);
    r = chart_fma(jf, bitcast<f32>(0xb3a22168u), r);
    r = chart_fma(jf, bitcast<f32>(0xa7c234c5u), r);
    let r2 = r * r;
    let sin_val = chart_sincos_poly(j, r, r2);
    let cos_val = chart_sincos_poly(j + 1i, r, r2);
    return vec2<f32>(sin_val, cos_val);
}

fn chart_cub_acc(start: u32, count: u32, t: u32) -> vec4<f32> {
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var first = true;
    var k = t;
    loop {
        if (k >= count) {
            break;
        }
        let face = sorted_face_ids[start + k];
        if (face < params.a) {
            let normal = face_normals[face].xyz;
            let item = vec4<f32>(normal.x, normal.y, normal.z, face_areas[face]);
            if (first) {
                acc = item;
                first = false;
            } else {
                acc = acc + item;
            }
        }
        k = k + 256u;
    }
    return acc;
}

fn chart_cub_warp(start: u32, count: u32, base: u32, k_count: u32) -> vec4<f32> {
    var lanes: array<vec4<f32>, 32>;
    for (var lane = 0u; lane < 32u; lane = lane + 1u) {
        if (lane < k_count) {
            lanes[lane] = chart_cub_acc(start, count, base + lane);
        } else {
            lanes[lane] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
    }
    for (var offset = 1u; offset < 32u; offset = offset * 2u) {
        for (var lane = 0u; lane < k_count; lane = lane + 1u) {
            if (lane + offset < k_count) {
                lanes[lane] = lanes[lane] + lanes[lane + offset];
            }
        }
    }
    return lanes[0];
}

fn chart_cub_segmented_reduce(start: u32, count: u32) -> vec4<f32> {
    var result = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var have_warp = false;
    for (var warp = 0u; warp < 8u; warp = warp + 1u) {
        let base = 32u * warp;
        if (base >= count) {
            break;
        }
        var k_count = 32u;
        if (count - base < 32u) {
            k_count = count - base;
        }
        let aggregate = chart_cub_warp(start, count, base, k_count);
        if (!have_warp) {
            result = aggregate;
            have_warp = true;
        } else {
            result = result + aggregate;
        }
    }
    return result;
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
