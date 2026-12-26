// Compute entry points for the deterministic chart pipeline.
//
// Every entry uses workgroup size 64, guards all indexing, returns early on
// empty ranges, and statically references at most eight storage buffers. Only
// `reset_control`, `collapse_edges`, `dsu_hook`, `dsu_compress` and
// `assign_roots` touch integer atomics, and no entry uses float atomics.

@compute @workgroup_size(64)
fn init_iota(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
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
fn chart_adj_init(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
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
fn run_flags_lex(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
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
fn run_flags_u32(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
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
fn map_run_flags(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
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
fn face_id_run_flags(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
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
fn compact_run_starts(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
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
fn segment_adj_sum(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let group = global_id.x + global_id.y * grid.x * 64u;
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
    let z = chart_zero();
    var sum = 0.0;
    for (var i = start; i < end; i = i + 1u) {
        sum = xm_add(sum, bitcast<f32>(sorted_payload[i]), z);
    }
    unique_hi[group] = sorted_hi[start];
    unique_lo[group] = sorted_lo[start];
    unique_len[group] = bitcast<u32>(sum);
}

@compute @workgroup_size(64)
fn edge_slots(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let edge = global_id.x + global_id.y * grid.x * 64u;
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
fn chart_edge_offsets(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let chart = global_id.x + global_id.y * grid.x * 64u;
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
fn chart_face_offsets(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let chart = global_id.x + global_id.y * grid.x * 64u;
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
fn chart_vertex_offsets(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let chart = global_id.x + global_id.y * grid.x * 64u;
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
fn chart_perims(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let chart = global_id.x + global_id.y * grid.x * 64u;
    if (chart >= params.n) {
        return;
    }
    let start = chart_row_offsets[chart];
    let end = chart_row_offsets[chart + 1u];
    if (start > end || end > params.a) {
        chart_perimeters[chart] = 0.0;
        return;
    }
    let z = chart_zero();
    var sum = 0.0;
    for (var i = start; i < end; i = i + 1u) {
        let edge = sorted_lo[i];
        if (edge < params.b) {
            sum = xm_add(sum, bitcast<f32>(unique_len[edge]), z);
        }
    }
    chart_perimeters[chart] = sum;
}

@compute @workgroup_size(64)
fn chart_cones(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let chart = global_id.x + global_id.y * grid.x * 64u;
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
fn chart_edge_costs(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let edge = global_id.x + global_id.y * grid.x * 64u;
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
    let z = chart_zero();
    let cos_angle = chart_dot3(axis0, axis1);
    let angle = chart_acos_cu(cos_angle);
    let low = xm_fmin(xm_bneg(half0), xm_sub(angle, half1, z));
    let high = xm_fmax(half0, xm_add(angle, half1, z));
    let new_area = xm_add(chart_areas[chart0], chart_areas[chart1], z);
    let doubled_length = xm_mul(2.0, length, z);
    let new_perimeter = xm_sub(
        xm_add(chart_perimeters[chart0], chart_perimeters[chart1], z),
        doubled_length,
        z,
    );
    var ratio = 0.0;
    if (xm_is_finite(new_area) && new_area > 0.0) {
        let numerator = xm_mul(new_perimeter, new_perimeter, z);
        ratio = xm_div(numerator, new_area, z);
    }
    let area_term = xm_mul(new_area, params.f0, z);
    let high_minus_low = xm_sub(high, low, z);
    let cost0 = xm_fma(high_minus_low, 0.5, area_term, z);
    edge_costs[edge] = xm_fma(ratio, params.f1, cost0, z);
}

@compute @workgroup_size(64)
fn propagate_cost(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let chart = global_id.x + global_id.y * grid.x * 64u;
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
fn collapse_edges(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let edge = global_id.x + global_id.y * grid.x * 64u;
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
    let z = chart_zero();
    let cos_angle = chart_dot3(axis0, axis1);
    let angle = chart_acos_cu(cos_angle);
    let low = xm_fmin(xm_bneg(half0), xm_sub(angle, half1, z));
    let high = xm_fmax(half0, xm_add(angle, half1, z));
    let new_half = xm_mul(xm_sub(high, low, z), 0.5, z);
    var new_axis = axis0;
    if (!(angle < 1.0e-3)) {
        let new_angle = xm_mul(xm_add(high, low, z), 0.5, z);
        let neg_cos_angle = xm_bneg(cos_angle);
        let dir_raw = vec3<f32>(
            xm_fma(axis0.x, neg_cos_angle, axis1.x, z),
            xm_fma(axis0.y, neg_cos_angle, axis1.y, z),
            xm_fma(axis0.z, neg_cos_angle, axis1.z, z),
        );
        let dir = chart_normalize_rsqrt(dir_raw);
        let sines = chart_sincos_cu(new_angle);
        let sin_new = sines.x;
        let cos_new = sines.y;
        let combined = vec3<f32>(
            xm_fma(dir.x, sin_new, xm_mul(axis0.x, cos_new, z), z),
            xm_fma(dir.y, sin_new, xm_mul(axis0.y, cos_new, z), z),
            xm_fma(dir.z, sin_new, xm_mul(axis0.z, cos_new, z), z),
        );
        new_axis = chart_normalize_rsqrt(combined);
    }
    cone_data[chart0] = vec4<f32>(new_axis.x, new_axis.y, new_axis.z, new_half);
    atomicAnd(&control[0], 0u);
}

@compute @workgroup_size(64)
fn map_scatter(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    let destination = map_perm[index];
    if (destination < params.a) {
        chart_map[destination] = prefix[index];
    }
}

@compute @workgroup_size(64)
fn face_id_scatter(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.n) {
        return;
    }
    let destination = map_perm[index];
    if (destination < params.a) {
        chart_ids_out[destination] = prefix[index];
    }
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
    let old_chart = chart_ids[face];
    if (old_chart < params.a) {
        chart_ids_out[face] = chart_map[old_chart];
    } else {
        chart_ids_out[face] = old_chart;
    }
}

@compute @workgroup_size(64)
fn refine_candidates(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face = global_id.x + global_id.y * grid.x * 64u;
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
        let z = chart_zero();
        let edge_length = chart_length3(vec3<f32>(
            xm_sub(p1.x, p0.x, z),
            xm_sub(p1.y, p0.y, z),
            xm_sub(p1.z, p0.z, z),
        ));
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
                scores[found] = xm_add(scores[found], edge_length, chart_zero());
            }
        }
    }
    refine_candidate_data[face] = vec4<u32>(candidates[0], candidates[1], candidates[2], candidates[3]);
    refine_scores[face] = vec4<f32>(scores[0], scores[1], scores[2], scores[3]);
}

@compute @workgroup_size(64)
fn refine_choose(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face = global_id.x + global_id.y * grid.x * 64u;
    if (face >= params.n) {
        return;
    }
    let current_chart = chart_ids[face];
    let normal = face_normals[face].xyz;
    let candidates = refine_candidate_data[face];
    let scores = refine_scores[face];
    var best_chart = current_chart;
    var best_total = -1.0e9;
    let z = chart_zero();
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
        let total = xm_fma(score, params.f0, geo_similarity, z);
        if (candidate == current_chart && best_total == -1.0e9) {
            best_total = total;
            best_chart = candidate;
        }
        let diff = xm_sub(total, best_total, z);
        let epsilon = 1.0e-5;
        if (diff > epsilon || (xm_babs(diff) <= epsilon && candidate < best_chart)) {
            best_total = total;
            best_chart = candidate;
        }
    }
    chart_ids_out[face] = best_chart;
}

@compute @workgroup_size(64)
fn dsu_hook(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let pair = global_id.x + global_id.y * grid.x * 64u;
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
fn dsu_compress(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face = global_id.x + global_id.y * grid.x * 64u;
    if (face >= params.n) {
        return;
    }
    let root = chart_dsu_root(face, params.n);
    if (root < params.n) {
        atomicStore(&dsu_parent[face], root);
    }
}

@compute @workgroup_size(64)
fn assign_roots(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face = global_id.x + global_id.y * grid.x * 64u;
    if (face >= params.n) {
        return;
    }
    let parent = atomicLoad(&dsu_parent[face]);
    chart_ids_out[face] = parent;
}

@compute @workgroup_size(64)
fn expand_chart_keys(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let sorted_position = global_id.x + global_id.y * grid.x * 64u;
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
fn unique_chart_keys(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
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
// All floating-point operations that can affect chart costs, normals, areas,
// barriers or tie-breaking use the shared `xm_*` exact arithmetic fragment
// prepended by `charts::chart_source` with the runtime-loaded zero word
// `bitcast<u32>(params.f3)` (never a literal `0u`). The wrappers below follow
// the reference operation order: held multiply-add order, exact Cody-Waite
// sin/cos, the polynomial acos sequence using the reciprocal-square-root
// approximation model, correctly rounded sqrt/division, robust finite/zero
// guards and segmented-reduction summation order.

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

fn chart_zero() -> u32 {
    return bitcast<u32>(params.f3);
}

fn chart_finite(value: f32) -> bool {
    return xm_is_finite(value);
}

fn chart_dot3(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let z = chart_zero();
    let acc = xm_mul(a.y, b.y, z);
    let acc_x = xm_fma(a.x, b.x, acc, z);
    return xm_fma(a.z, b.z, acc_x, z);
}

fn chart_norm2(value: vec3<f32>) -> f32 {
    let z = chart_zero();
    let acc = xm_mul(value.y, value.y, z);
    let acc_x = xm_fma(value.x, value.x, acc, z);
    return xm_fma(value.z, value.z, acc_x, z);
}

fn chart_vec3_div(value: vec3<f32>, divisor: f32, z: u32) -> vec3<f32> {
    return vec3<f32>(
        xm_div(value.x, divisor, z),
        xm_div(value.y, divisor, z),
        xm_div(value.z, divisor, z)
    );
}

fn chart_vec3_scale(value: vec3<f32>, scale: f32, z: u32) -> vec3<f32> {
    return vec3<f32>(
        xm_mul(value.x, scale, z),
        xm_mul(value.y, scale, z),
        xm_mul(value.z, scale, z)
    );
}

fn chart_vec4_add(a: vec4<f32>, b: vec4<f32>, z: u32) -> vec4<f32> {
    return vec4<f32>(
        xm_add(a.x, b.x, z),
        xm_add(a.y, b.y, z),
        xm_add(a.z, b.z, z),
        xm_add(a.w, b.w, z)
    );
}

fn chart_length3(delta: vec3<f32>) -> f32 {
    return xm_sqrt(chart_norm2(delta), chart_zero());
}

fn chart_sqrt_corrected(x: f32) -> f32 {
    return xm_sqrt(x, chart_zero());
}

fn chart_div(a: f32, b: f32) -> f32 {
    return xm_div(a, b, chart_zero());
}

fn chart_fma(a: f32, b: f32, c: f32) -> f32 {
    return xm_fma(a, b, c, chart_zero());
}

fn chart_fmin(a: f32, b: f32) -> f32 {
    return xm_fmin(a, b);
}

fn chart_fmax(a: f32, b: f32) -> f32 {
    return xm_fmax(a, b);
}

fn chart_rsqrt_cu(x: f32) -> f32 {
    return xm_rsqrtf(x);
}

fn chart_normalize_div(value: vec3<f32>) -> vec3<f32> {
    let z = chart_zero();
    let len_sq = chart_norm2(value);
    let norm = xm_sqrt(len_sq, z);
    if (xm_is_finite(norm) && norm > 0.0) {
        return chart_vec3_div(value, norm, z);
    }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn chart_normalize_rsqrt(value: vec3<f32>) -> vec3<f32> {
    let z = chart_zero();
    let n2 = chart_norm2(value);
    if (xm_is_finite(n2) && n2 > 0.0) {
        let inv = xm_rsqrtf(n2);
        return chart_vec3_scale(value, inv, z);
    }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn chart_acos_poly_coeff(index: u32) -> f32 {
    if (index == 0u) {
        return bitcast<f32>(0x3c8b1abbu);
    }
    if (index == 1u) {
        return bitcast<f32>(0x3cfc028cu);
    }
    if (index == 2u) {
        return bitcast<f32>(0x3d372139u);
    }
    if (index == 3u) {
        return bitcast<f32>(0x3d9993dbu);
    }
    return bitcast<f32>(0x3e2aaac6u);
}

fn chart_acos_cu(value: f32) -> f32 {
    let z = chart_zero();
    let x = xm_fmax(xm_fmin(value, 1.0), -1.0);
    let ax = xm_babs(x);
    let t = xm_fma(xm_bneg(ax), 0.5, 0.5, z);
    let r = xm_rsqrtf(t);
    let y = xm_mul(t, r, z);
    let rh = xm_mul(r, 0.5, z);
    var s = xm_fma(xm_bneg(y), rh, 0.5, z);
    s = xm_fma(y, s, y, z);

    let cutoff = bitcast<f32>(0x3f0f5c29u);
    var u = 0.0;
    if (ax != 1.0) {
        u = s;
    }
    if (!(ax > cutoff)) {
        u = ax;
    }
    if ((bitcast<u32>(x) & 0x80000000u) != 0u) {
        u = xm_bneg(u);
    }

    let z2 = xm_mul(u, u, z);
    var p = bitcast<f32>(0x3d10ecefu);
    p = xm_fma(z2, p, chart_acos_poly_coeff(0u), z);
    p = xm_fma(z2, p, chart_acos_poly_coeff(1u), z);
    p = xm_fma(z2, p, chart_acos_poly_coeff(2u), z);
    p = xm_fma(z2, p, chart_acos_poly_coeff(3u), z);
    p = xm_fma(z2, p, chart_acos_poly_coeff(4u), z);
    let zp = xm_mul(z2, p, z);
    let phi = xm_fma(u, zp, u, z);

    var res = xm_bneg(phi);
    if (ax > cutoff) {
        res = phi;
    }
    if (x <= cutoff) {
        res = xm_fma(bitcast<f32>(0x3fd774ebu), bitcast<f32>(0x3f6ee581u), res, z);
    }
    if (ax > cutoff) {
        res = xm_add(res, res, z);
    }
    return res;
}

fn chart_round_ties_even_i32(x: f32) -> i32 {
    let z = chart_zero();
    let rounded_down = floor(x);
    let frac = xm_sub(x, rounded_down, z);
    var result = rounded_down;
    if (frac > 0.5) {
        result = xm_add(rounded_down, 1.0, z);
    } else if (frac == 0.5) {
        let integer = i32(rounded_down);
        if ((integer & 1i) != 0i) {
            result = xm_add(rounded_down, 1.0, z);
        }
    }
    return i32(result);
}

fn chart_sincos_poly_coeff(odd: bool, index: u32) -> f32 {
    if (odd) {
        if (index == 0u) {
            return bitcast<f32>(0xbab607edu);
        }
        if (index == 1u) {
            return bitcast<f32>(0x3d2aaabbu);
        }
        return bitcast<f32>(0xbeffffffu);
    }
    if (index == 0u) {
        return bitcast<f32>(0x3c0885e4u);
    }
    return bitcast<f32>(0xbe2aaaa8u);
}

fn chart_sincos_poly(j: i32, r: f32, r2: f32) -> f32 {
    let z = chart_zero();
    let odd = (j & 1i) != 0i;
    let neg = (j & 2i) != 0i;
    var p = bitcast<f32>(select(0xb94d4153u, 0x37cbac00u, odd));
    p = xm_fma(r2, p, chart_sincos_poly_coeff(odd, 0u), z);
    p = xm_fma(r2, p, chart_sincos_poly_coeff(odd, 1u), z);
    if (odd) {
        p = xm_fma(r2, p, chart_sincos_poly_coeff(odd, 2u), z);
    }
    let r3 = xm_mul(r, r2, z);
    let multiplier = select(r3, r2, odd);
    let base = select(r, 1.0, odd);
    let out = xm_fma(p, multiplier, base, z);
    if (neg) {
        return xm_bneg(out);
    }
    return out;
}

fn chart_sincos_cu(x: f32) -> vec2<f32> {
    let z = chart_zero();
    let scaled = xm_mul(x, bitcast<f32>(0x3f22f983u), z);
    let j = chart_round_ties_even_i32(scaled);
    let jf = f32(j);
    var r = xm_fma(jf, bitcast<f32>(0xbfc90fdau), x, z);
    r = xm_fma(jf, bitcast<f32>(0xb3a22168u), r, z);
    r = xm_fma(jf, bitcast<f32>(0xa7c234c5u), r, z);
    let r2 = xm_mul(r, r, z);
    return vec2<f32>(
        chart_sincos_poly(j, r, r2),
        chart_sincos_poly(j + 1i, r, r2)
    );
}

fn chart_cub_acc(start: u32, count: u32, t: u32) -> vec4<f32> {
    let z = chart_zero();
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
                acc = chart_vec4_add(acc, item, z);
            }
        }
        k = k + 256u;
    }
    return acc;
}

fn chart_cub_warp(start: u32, count: u32, base: u32, k_count: u32) -> vec4<f32> {
    let z = chart_zero();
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
                let rhs = lanes[lane + offset];
                lanes[lane] = chart_vec4_add(lanes[lane], rhs, z);
            }
        }
    }
    return lanes[0];
}

fn chart_cub_segmented_reduce(start: u32, count: u32) -> vec4<f32> {
    let z = chart_zero();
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
            result = chart_vec4_add(result, aggregate, z);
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
        let z = chart_zero();
        return chart_length3(vec3<f32>(
            xm_sub(p0.x, p1.x, z),
            xm_sub(p0.y, p1.y, z),
            xm_sub(p0.z, p1.z, z),
        ));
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
