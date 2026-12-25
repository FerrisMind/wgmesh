//! Deterministic CPU reference for chart computation.
//!
//! This module is the readable specification of the locked CPU/GPU chart
//! pipeline: chart-pair collapse driven by normal-cone costs, chart refinement
//! by smooth score, disconnected-chart reassignment with a union-find, and the
//! final chart-mesh construction. `f32` arithmetic follows the reference
//! operation order on finite normal geometry, including fused multiply-add
//! behavior, trigonometric approximations, raw `rsqrtf` normalization, and
//! segmented-reduction order for small segments.
//!
//! Determinism: chart adjacency pairs are built in manifold-pair order and
//! stable-sorted by ascending chart-pair key, chart-edge CSR rows are sorted
//! by `(chart, edge)`, chart cones are reduced over ascending face order with
//! a canonical segmented-reduction partial-tile tree, compressed ids are
//! ranked by ascending
//! unique value, and DSU roots hook the larger root to the smaller root. Two
//! calls with identical input therefore produce identical
//! [`wgmesh_core::ChartData`].
//!
//! Robust extensions relative to the reference: zero or non-finite sums normalize to
//! the zero vector, `acos` clamps out-of-range and NaN inputs, the ratio cost
//! term is skipped when `new_area` is not finite or not positive, and
//! propagation stores the signed `min_eid = -1` sentinel as `0xFFFF_FFFF`.

use rayon::prelude::*;
use wgmesh_core::cu_math::rsqrtf;
use wgmesh_core::{
    ChartData, ComputeChartsOptions, MeshData, Result, WgMeshError, connectivity, geometry,
};

/// Computes deterministic charts for `data` following the locked reference
/// chart semantics.
///
/// The mesh is validated, face areas and unit normals and connectivity caches
/// are taken from the core `geometry` and `connectivity` operations, and the
/// chart stages run in the locked order: chart-pair collapse loop, refinement
/// loop, disconnected-chart reassignment and chart-mesh construction.
///
/// `global_iterations == 0` skips the outer loop and builds the chart mesh
/// from face-per-chart ids. A mesh with no manifold face pairs takes the
/// equivalent face-per-chart shortcut and still builds the exact chart-mesh
/// ordering. Empty face lists return the empty chart representation
/// (`chart_count = 0`, both offsets `[0]`, all other vectors empty).
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] when `options` fails validation, and
/// propagates [`wgmesh_core::MeshData::validate`], connectivity, geometry and
/// chart-data construction errors.
pub fn compute_charts(data: &MeshData, options: &ComputeChartsOptions) -> Result<ChartData> {
    options.validate()?;
    data.validate()?;

    let faces = data.faces();
    let face_count = faces.len();
    if face_count == 0 {
        return empty_chart_data();
    }
    if data.positions().is_empty() {
        return Err(WgMeshError::invalid_input(
            "compute_charts requires vertex positions for non-empty faces",
        ));
    }

    let connectivity = connectivity::compute(data)?;
    let geometry = geometry::compute_with_connectivity(data, &connectivity)?;
    let positions = data.positions();
    let face_areas = geometry.face_areas();
    let face_normals = geometry.face_normals();
    let manifold_face_adj = connectivity.manifold_face_adj();

    let mut chart_ids: Vec<u32> = (0..face_count as u32).collect();
    let mut chart_count = face_count as u32;

    let run_pipeline = options.global_iterations() > 0 && !manifold_face_adj.is_empty();
    if run_pipeline {
        let threshold = options.threshold_cone_half_angle_rad();
        let smooth_strength = options.smooth_strength();
        let area_penalty_weight = options.area_penalty_weight();
        let perimeter_area_ratio_weight = options.perimeter_area_ratio_weight();

        for _ in 0..options.global_iterations() {
            while let Some(adjacency) =
                build_chart_adjacency(positions, faces, &chart_ids, chart_count, manifold_face_adj)
            {
                let mut cones =
                    compute_chart_cones(&chart_ids, chart_count, face_areas, face_normals);
                let costs = compute_costs(
                    &adjacency,
                    &cones,
                    area_penalty_weight,
                    perimeter_area_ratio_weight,
                );
                let propagated = propagate_costs(&adjacency, &costs, chart_count);
                let mut chart_map: Vec<u32> = (0..chart_count).collect();
                let collapsed = collapse_edges(
                    &adjacency,
                    &costs,
                    &propagated,
                    threshold,
                    &mut cones,
                    &mut chart_map,
                );
                if !collapsed {
                    break;
                }
                let next_count = compress_ranks(&mut chart_map);
                let next_chart_ids: Vec<u32> = chart_ids
                    .par_iter()
                    .map(|&old_chart| chart_map[old_chart as usize])
                    .collect();
                chart_ids = next_chart_ids;
                chart_count = next_count;
            }

            for _ in 0..options.refine_iterations() {
                let cones = compute_chart_cones(&chart_ids, chart_count, face_areas, face_normals);
                chart_ids = refine_charts(
                    positions,
                    face_normals,
                    &connectivity,
                    &chart_ids,
                    &cones,
                    smooth_strength,
                );
                chart_count = compress_ranks(&mut chart_ids);
            }

            chart_ids = reassign_chart_ids(manifold_face_adj, &chart_ids, &mut chart_count);
        }
    }

    construct_chart_mesh(faces, chart_ids, chart_count)
}

fn empty_chart_data() -> Result<ChartData> {
    ChartData::new(Vec::new(), Vec::new(), Vec::new(), vec![0], vec![0], 0)
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    // Reference dot order: y product, then fused x, then fused z.
    let p = a[1] * b[1];
    let p = a[0].mul_add(b[0], p);
    a[2].mul_add(b[2], p)
}

fn norm2_components(dx: f32, dy: f32, dz: f32) -> f32 {
    // Reference norm2 order: y product, then fused x, then fused z.
    let t = dy * dy;
    let t = dx.mul_add(dx, t);
    dz.mul_add(dz, t)
}

fn length3(dx: f32, dy: f32, dz: f32) -> f32 {
    norm2_components(dx, dy, dz).sqrt()
}

fn normalize_div(vector: [f32; 3]) -> [f32; 3] {
    // Reference normalization: sqrt then componentwise correctly rounded
    // division. The zero/non-finite fallback is a WgMesh robust extension.
    let len_sq = norm2_components(vector[0], vector[1], vector[2]);
    let norm = len_sq.sqrt();
    if norm.is_finite() && norm > 0.0 {
        [vector[0] / norm, vector[1] / norm, vector[2] / norm]
    } else {
        [0.0, 0.0, 0.0]
    }
}

fn normalize_rsqrt(vector: [f32; 3]) -> [f32; 3] {
    // Reference normalization: raw rsqrtf then componentwise multiply.
    // Invalid inputs fall back to zero instead of propagating NaN.
    let len_sq = norm2_components(vector[0], vector[1], vector[2]);
    if len_sq.is_finite() && len_sq > 0.0 {
        let inv = rsqrtf(len_sq);
        [vector[0] * inv, vector[1] * inv, vector[2] * inv]
    } else {
        [0.0, 0.0, 0.0]
    }
}

#[allow(clippy::manual_clamp)] // `clamp` propagates NaN; the reference maps NaN to 1.0.
fn acos_clamped(value: f32) -> f32 {
    // Reference clamp: fmaxf(fminf(value, 1), -1); NaN maps to 1.0.
    let x = value.min(1.0_f32).max(-1.0_f32);
    let ax = x.abs();
    let t = (-ax).mul_add(0.5_f32, 0.5_f32);
    let r = rsqrtf(t);
    let y = t * r;
    let rh = r * 0.5_f32;
    let s = (-y).mul_add(rh, 0.5_f32);
    let s = y.mul_add(s, y);
    let mut u = if ax != 1.0_f32 { s } else { 0.0_f32 };
    let cutoff = f32::from_bits(0x3f0f_5c29);
    if ax <= cutoff {
        u = ax;
    }
    u = if x.is_sign_negative() { -u } else { u };
    let z = u * u;
    let mut p = f32::from_bits(0x3d10_ecef);
    p = z.mul_add(p, f32::from_bits(0x3c8b_1abb));
    p = z.mul_add(p, f32::from_bits(0x3cfc_028c));
    p = z.mul_add(p, f32::from_bits(0x3d37_2139));
    p = z.mul_add(p, f32::from_bits(0x3d99_93db));
    p = z.mul_add(p, f32::from_bits(0x3e2a_aac6));
    let phi = u.mul_add(z * p, u);
    let mut res = if ax > cutoff { phi } else { -phi };
    if x <= cutoff {
        res = f32::from_bits(0x3fd7_74eb).mul_add(f32::from_bits(0x3f6e_e581), res);
    }
    if ax > cutoff {
        res = res + res;
    }
    res
}

fn sincos_cu(x: f32, want_cos: bool) -> f32 {
    // Reference fast path (valid for |x| < 105615): Cody-Waite reduction
    // and minimax polynomial. F2I converts the ties-to-even integer.
    let scaled = x * f32::from_bits(0x3f22_f983);
    let mut j = scaled.round_ties_even() as i64;
    let jf = j as f32;
    let mut r = jf.mul_add(f32::from_bits(0xbfc9_0fda), x);
    r = jf.mul_add(f32::from_bits(0xb3a2_2168), r);
    r = jf.mul_add(f32::from_bits(0xa7c2_34c5), r);
    let r2 = r * r;
    if want_cos {
        j += 1;
    }
    let odd = (j & 1) != 0;
    let neg = (j & 2) != 0;
    let out = if !odd {
        let mut p = f32::from_bits(0xb94d_4153);
        p = r2.mul_add(p, f32::from_bits(0x3c08_85e4));
        p = r2.mul_add(p, f32::from_bits(0xbe2a_aaa8));
        p.mul_add(r * r2, r)
    } else {
        let mut p = r2.mul_add(f32::from_bits(0x37cb_ac00), f32::from_bits(0xbab6_07ed));
        p = r2.mul_add(p, f32::from_bits(0x3d2a_aabb));
        p = r2.mul_add(p, f32::from_bits(0xbeff_ffff));
        p.mul_add(r2, 1.0_f32)
    };
    if neg { -out } else { out }
}

fn sin_cu(x: f32) -> f32 {
    sincos_cu(x, false)
}

fn cos_cu(x: f32) -> f32 {
    sincos_cu(x, true)
}

/// Number of threads in a segmented reduction block.
const CUB_BLOCK_THREADS: usize = 256;
/// Items loaded by each thread per full tile.
const CUB_ITEMS_PER_THREAD: usize = 16;
/// Full tile size of a segmented reduction.
const CUB_TILE_ITEMS: usize = CUB_BLOCK_THREADS * CUB_ITEMS_PER_THREAD;
/// Warps in one reduction block.
const CUB_WARPS: usize = CUB_BLOCK_THREADS / 32;

/// Componentwise addition used by the segmented reduction model.
trait CubAdd: Copy {
    /// Number of items per vectorized load; `1` disables vectorized full tiles.
    const VECTOR_LOAD_LENGTH: usize = 1;
    fn zero() -> Self;
    fn add(self, rhs: Self) -> Self;
}

impl CubAdd for f32 {
    const VECTOR_LOAD_LENGTH: usize = 4;

    fn zero() -> Self {
        0.0
    }

    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
}

impl CubAdd for [f32; 3] {
    fn zero() -> Self {
        [0.0, 0.0, 0.0]
    }

    fn add(self, rhs: Self) -> Self {
        [self[0] + rhs[0], self[1] + rhs[1], self[2] + rhs[2]]
    }
}

/// Block-wide reduction over the per-thread accumulators: five adjacent-lane
/// shuffle-down steps (`1, 2, 4, 8, 16`) inside each warp, then warp lane-0
/// aggregates combined left to right.
fn cub_block_reduce<T: CubAdd>(accumulators: &[T; CUB_BLOCK_THREADS], valid_items: usize) -> T {
    if valid_items == 0 {
        return T::zero();
    }
    let mut combined = T::zero();
    let mut has_warp = false;
    let mut warp = 0usize;
    while warp < CUB_WARPS && warp * 32 < valid_items {
        let base = warp * 32;
        let lane_count = (valid_items - base).min(32);
        let mut lanes = [T::zero(); 32];
        lanes[..lane_count].copy_from_slice(&accumulators[base..base + lane_count]);
        for offset in [1usize, 2, 4, 8, 16] {
            let previous = lanes;
            let mut next = previous;
            let mut lane = 0usize;
            while lane < lane_count {
                if lane + offset < lane_count {
                    next[lane] = T::add(previous[lane], previous[lane + offset]);
                }
                lane += 1;
            }
            lanes = next;
        }
        if has_warp {
            combined = T::add(combined, lanes[0]);
        } else {
            combined = lanes[0];
            has_warp = true;
        }
        warp += 1;
    }
    combined
}

/// Non-vectorized segmented accumulation: striped `thread + 256 * k` loads
/// with per-thread sequential accumulation. This is the exact order for
/// segments shorter than 4096 items and for types that are never vectorized
/// (such as `float3`, whose `Traits::PRIMITIVE` is false).
fn cub_segment_sum_scalar<T: CubAdd>(length: usize, value: impl Fn(usize) -> T) -> T {
    let mut accumulators = [T::zero(); CUB_BLOCK_THREADS];
    for (thread, slot) in accumulators.iter_mut().enumerate() {
        if thread < length {
            let mut sum = value(thread);
            let mut index = thread + CUB_BLOCK_THREADS;
            while index < length {
                sum = T::add(sum, value(index));
                index += CUB_BLOCK_THREADS;
            }
            *slot = sum;
        }
    }
    cub_block_reduce(&accumulators, length.min(CUB_BLOCK_THREADS))
}

/// One thread's share of a full vectorized segmented reduction tile: `ITEMS_PER_THREAD` items
/// loaded as `width` consecutive elements per vector, striped by block
/// threads, and reduced sequentially (`items[0]` seeds the first tile).
fn cub_vectorized_tile_thread<T: CubAdd>(
    value: &impl Fn(usize) -> T,
    block_offset: usize,
    thread: usize,
    seed: Option<T>,
) -> T {
    let width = T::VECTOR_LOAD_LENGTH;
    let mut items = [T::zero(); CUB_ITEMS_PER_THREAD];
    for (word, chunk) in items.chunks_exact_mut(width).enumerate() {
        let base = block_offset + thread * width + word * CUB_BLOCK_THREADS * width;
        for (component, slot) in chunk.iter_mut().enumerate() {
            *slot = value(base + component);
        }
    }
    let (mut sum, skip) = match seed {
        Some(seed) => (seed, 0usize),
        None => (items[0], 1usize),
    };
    for &item in &items[skip..] {
        sum = T::add(sum, item);
    }
    sum
}

/// Vectorized full-tile accumulation followed by the scalar
/// block-striped partial final tile.
fn cub_segment_sum_vectorized<T: CubAdd>(length: usize, value: impl Fn(usize) -> T) -> T {
    let mut accumulators = [T::zero(); CUB_BLOCK_THREADS];
    let full_tiles = length / CUB_TILE_ITEMS;
    for tile in 0..full_tiles {
        let block_offset = tile * CUB_TILE_ITEMS;
        for (thread, slot) in accumulators.iter_mut().enumerate() {
            let seed = (tile != 0).then_some(*slot);
            *slot = cub_vectorized_tile_thread(&value, block_offset, thread, seed);
        }
    }
    let block_offset = full_tiles * CUB_TILE_ITEMS;
    let valid_items = length - block_offset;
    if valid_items > 0 {
        for (thread, slot) in accumulators.iter_mut().enumerate() {
            let mut offset = thread;
            while offset < valid_items {
                *slot = T::add(*slot, value(block_offset + offset));
                offset += CUB_BLOCK_THREADS;
            }
        }
    }
    cub_block_reduce(&accumulators, CUB_BLOCK_THREADS)
}

/// Models the segmented reduction order for one segment at `segment_start`
/// in the source buffer. Segments shorter than 4096 elements use the
/// partial-tile path; longer segments load full tiles in vectorized blocks
/// when the type is vectorizable and the segment start is aligned to
/// `VECTOR_LOAD_LENGTH` elements (checking `d_in + segment_begin` against
/// the vector width). Non-vectorized types and misaligned segments keep
/// the striped scalar order for every length.
fn cub_segment_sum<T: CubAdd>(
    segment_start: usize,
    length: usize,
    value: impl Fn(usize) -> T,
) -> T {
    if length == 0 {
        return T::zero();
    }
    let vectorized = T::VECTOR_LOAD_LENGTH > 1
        && CUB_ITEMS_PER_THREAD.is_multiple_of(T::VECTOR_LOAD_LENGTH)
        && length >= CUB_TILE_ITEMS
        && segment_start.is_multiple_of(T::VECTOR_LOAD_LENGTH);
    if vectorized {
        cub_segment_sum_vectorized(length, value)
    } else {
        cub_segment_sum_scalar(length, value)
    }
}

/// Unique chart-pair edge with its summed adjacency length.
struct ChartPair {
    c0: u32,
    c1: u32,
    length: f32,
}

/// Chart-edge CSR adjacency in ascending `(chart, edge)` order.
struct ChartAdjacency {
    pairs: Vec<ChartPair>,
    row_offsets: Vec<u32>,
    row_edges: Vec<u32>,
    perimeters: Vec<f32>,
}

/// Normal-cone axis, half-angle and summed face area per chart.
struct ChartCones {
    axes: Vec<[f32; 3]>,
    half_angles: Vec<f32>,
    areas: Vec<f32>,
}

fn common_edge_length(positions: &[[f32; 3]], face0: [u32; 3], face1: [u32; 3]) -> f32 {
    let mut found = [0u32; 2];
    let mut found_count = 0usize;
    for &vertex in &face0 {
        if vertex == face1[0] || vertex == face1[1] || vertex == face1[2] {
            if found_count < 2 {
                found[found_count] = vertex;
            }
            found_count += 1;
        }
    }
    if found_count >= 2 {
        let p0 = positions[found[0] as usize];
        let p1 = positions[found[1] as usize];
        length3(p0[0] - p1[0], p0[1] - p1[1], p0[2] - p1[2])
    } else {
        0.0
    }
}

fn build_chart_adjacency(
    positions: &[[f32; 3]],
    faces: &[[u32; 3]],
    chart_ids: &[u32],
    chart_count: u32,
    manifold_face_adj: &[[u32; 2]],
) -> Option<ChartAdjacency> {
    let mut entries: Vec<(u32, u32, f32)> = manifold_face_adj
        .par_iter()
        .map(|&[f0, f1]| {
            let c0 = chart_ids[f0 as usize];
            let c1 = chart_ids[f1 as usize];
            if c0 == c1 {
                return (u32::MAX, u32::MAX, 0.0);
            }
            let (key0, key1) = if c0 < c1 { (c0, c1) } else { (c1, c0) };
            let length = common_edge_length(positions, faces[f0 as usize], faces[f1 as usize]);
            (key0, key1, length)
        })
        .collect();
    entries.sort_by_key(|&(key0, key1, _)| (key0, key1));

    let mut pairs = Vec::new();
    let mut index = 0usize;
    while index < entries.len() {
        let key0 = entries[index].0;
        let key1 = entries[index].1;
        let mut sum = 0.0_f32;
        let mut next = index;
        while next < entries.len() && entries[next].0 == key0 && entries[next].1 == key1 {
            sum += entries[next].2;
            next += 1;
        }
        pairs.push(ChartPair {
            c0: key0,
            c1: key1,
            length: sum,
        });
        index = next;
    }
    if pairs
        .last()
        .is_some_and(|pair| pair.c0 == u32::MAX && pair.c1 == u32::MAX)
    {
        pairs.pop();
    }
    if pairs.is_empty() {
        return None;
    }

    let chart_capacity = chart_count as usize;
    let mut incidences: Vec<(u32, u32)> = Vec::with_capacity(pairs.len() * 2);
    for (edge_id, pair) in pairs.iter().enumerate() {
        let edge_id = edge_id as u32;
        incidences.push((pair.c0, edge_id));
        incidences.push((pair.c1, edge_id));
    }
    incidences.sort_unstable_by_key(|&(chart, edge)| (chart, edge));

    let mut row_offsets = Vec::with_capacity(chart_capacity + 1);
    row_offsets.push(0u32);
    let mut row_edges = Vec::with_capacity(incidences.len());
    let mut cursor = 0usize;
    for chart in 0..chart_capacity {
        while cursor < incidences.len() && incidences[cursor].0 as usize == chart {
            row_edges.push(incidences[cursor].1);
            cursor += 1;
        }
        row_offsets.push(row_edges.len() as u32);
    }

    let mut perimeters = vec![0.0_f32; chart_capacity];
    perimeters
        .par_iter_mut()
        .enumerate()
        .for_each(|(chart, perimeter)| {
            let start = row_offsets[chart] as usize;
            let end = row_offsets[chart + 1] as usize;
            let mut sum = 0.0_f32;
            for &edge_id in &row_edges[start..end] {
                sum += pairs[edge_id as usize].length;
            }
            *perimeter = sum;
        });

    Some(ChartAdjacency {
        pairs,
        row_offsets,
        row_edges,
        perimeters,
    })
}

fn compute_chart_cones(
    chart_ids: &[u32],
    chart_count: u32,
    face_areas: &[f32],
    face_normals: &[[f32; 3]],
) -> ChartCones {
    let face_count = chart_ids.len();
    let chart_capacity = chart_count as usize;
    let mut face_order: Vec<u32> = (0..face_count as u32).collect();
    face_order.sort_by_key(|&face| chart_ids[face as usize]);

    let mut chart_face_offsets = vec![0usize; chart_capacity + 1];
    for &chart in chart_ids {
        chart_face_offsets[chart as usize + 1] += 1;
    }
    for chart in 0..chart_capacity {
        chart_face_offsets[chart + 1] += chart_face_offsets[chart];
    }

    let rows: Vec<([f32; 3], f32, f32)> = (0..chart_capacity)
        .into_par_iter()
        .map(|chart| {
            let start = chart_face_offsets[chart];
            let end = chart_face_offsets[chart + 1];
            let row_len = end - start;
            let sum_area = cub_segment_sum(start, row_len, |index| {
                face_areas[face_order[start + index] as usize]
            });
            let sum_normal = cub_segment_sum(start, row_len, |index| {
                face_normals[face_order[start + index] as usize]
            });
            let axis = normalize_div(sum_normal);
            let mut half_angle = 0.0_f32;
            for &face in &face_order[start..end] {
                let face = face as usize;
                let deviation = acos_clamped(dot3(axis, face_normals[face]));
                if deviation > half_angle {
                    half_angle = deviation;
                }
            }
            (axis, half_angle, sum_area)
        })
        .collect();
    let mut axes = Vec::with_capacity(chart_capacity);
    let mut half_angles = Vec::with_capacity(chart_capacity);
    let mut areas = Vec::with_capacity(chart_capacity);
    for (axis, half_angle, area) in rows {
        axes.push(axis);
        half_angles.push(half_angle);
        areas.push(area);
    }

    ChartCones {
        axes,
        half_angles,
        areas,
    }
}

fn compute_costs(
    adjacency: &ChartAdjacency,
    cones: &ChartCones,
    area_penalty_weight: f32,
    perimeter_area_ratio_weight: f32,
) -> Vec<f32> {
    adjacency
        .pairs
        .par_iter()
        .map(|pair| {
            let c0 = pair.c0 as usize;
            let c1 = pair.c1 as usize;
            let axis0 = cones.axes[c0];
            let axis1 = cones.axes[c1];
            let half0 = cones.half_angles[c0];
            let half1 = cones.half_angles[c1];
            let cos_angle = dot3(axis0, axis1);
            let angle = acos_clamped(cos_angle);
            let low = (-half0).min(angle - half1);
            let high = half0.max(angle + half1);
            let new_area = cones.areas[c0] + cones.areas[c1];
            let new_perimeter =
                (adjacency.perimeters[c0] + adjacency.perimeters[c1]) - 2.0_f32 * pair.length;
            let ratio = if new_area.is_finite() && new_area > 0.0 {
                (new_perimeter * new_perimeter) / new_area
            } else {
                0.0_f32
            };
            let area_term = new_area * area_penalty_weight;
            let cost0 = (high - low).mul_add(0.5_f32, area_term);
            ratio.mul_add(perimeter_area_ratio_weight, cost0)
        })
        .collect()
}

fn propagate_costs(adjacency: &ChartAdjacency, costs: &[f32], chart_count: u32) -> Vec<(u32, u32)> {
    let chart_capacity = chart_count as usize;
    let mut propagated = vec![(f32::MAX.to_bits(), u32::MAX); chart_capacity];
    propagated
        .par_iter_mut()
        .enumerate()
        .for_each(|(chart, slot)| {
            let start = adjacency.row_offsets[chart] as usize;
            let end = adjacency.row_offsets[chart + 1] as usize;
            let mut min_cost = f32::MAX;
            let mut min_eid = -1i32;
            for &edge_id in &adjacency.row_edges[start..end] {
                let cost = costs[edge_id as usize];
                let signed_eid = edge_id as i32;
                if cost < min_cost || (cost == min_cost && signed_eid < min_eid) {
                    min_cost = cost;
                    min_eid = signed_eid;
                }
            }
            *slot = (min_cost.to_bits(), min_eid as u32);
        });
    propagated
}

fn collapse_edges(
    adjacency: &ChartAdjacency,
    costs: &[f32],
    propagated: &[(u32, u32)],
    threshold: f32,
    cones: &mut ChartCones,
    chart_map: &mut [u32],
) -> bool {
    let old_axes = cones.axes.clone();
    let old_half_angles = cones.half_angles.clone();
    let mut collapsed = false;
    for (edge_id, pair) in adjacency.pairs.iter().enumerate() {
        let cost = costs[edge_id];
        if cost > threshold {
            continue;
        }
        let pack = (cost.to_bits(), edge_id as u32);
        let c0 = pair.c0 as usize;
        let c1 = pair.c1 as usize;
        if propagated[c0] < pack || propagated[c1] < pack {
            continue;
        }
        chart_map[c1] = pair.c0;
        let axis0 = old_axes[c0];
        let axis1 = old_axes[c1];
        let half0 = old_half_angles[c0];
        let half1 = old_half_angles[c1];
        let cos_angle = dot3(axis0, axis1);
        let angle = acos_clamped(cos_angle);
        let low = (-half0).min(angle - half1);
        let high = half0.max(angle + half1);
        let new_half = (high - low) * 0.5_f32;
        let new_axis = if angle < 1e-3_f32 {
            axis0
        } else {
            let new_angle = (high + low) * 0.5_f32;
            let neg_cos = -cos_angle;
            let dir_raw = [
                axis0[0].mul_add(neg_cos, axis1[0]),
                axis0[1].mul_add(neg_cos, axis1[1]),
                axis0[2].mul_add(neg_cos, axis1[2]),
            ];
            let dir = normalize_rsqrt(dir_raw);
            let cos_angle_new = cos_cu(new_angle);
            let sin_angle_new = sin_cu(new_angle);
            let combined = [
                dir[0].mul_add(sin_angle_new, axis0[0] * cos_angle_new),
                dir[1].mul_add(sin_angle_new, axis0[1] * cos_angle_new),
                dir[2].mul_add(sin_angle_new, axis0[2] * cos_angle_new),
            ];
            normalize_rsqrt(combined)
        };
        cones.axes[c0] = new_axis;
        cones.half_angles[c0] = new_half;
        collapsed = true;
    }
    collapsed
}

fn refine_charts(
    positions: &[[f32; 3]],
    face_normals: &[[f32; 3]],
    connectivity: &connectivity::Connectivity,
    chart_ids: &[u32],
    cones: &ChartCones,
    smooth_strength: f32,
) -> Vec<u32> {
    let face_count = chart_ids.len();
    let edges = connectivity.edges();
    let face2edge = connectivity.face2edge();
    let edge2face = connectivity.edge2face();
    (0..face_count)
        .into_par_iter()
        .map(|face| {
            let current_chart = chart_ids[face];
            let normal = face_normals[face];
            let mut candidates = [0u32; 4];
            let mut smooth_scores = [0.0_f32; 4];
            candidates[0] = current_chart;
            let mut candidate_count = 1usize;
            for &edge_id in &face2edge[face] {
                let [v0, v1] = edges[edge_id as usize];
                let p0 = positions[v0 as usize];
                let p1 = positions[v1 as usize];
                let edge_length = length3(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]);
                let Some(row) = edge2face.row(edge_id as usize) else {
                    continue;
                };
                for &neighbor in row {
                    let neighbor_face = neighbor as usize;
                    if neighbor_face == face {
                        continue;
                    }
                    let neighbor_chart = chart_ids[neighbor_face];
                    let mut slot = None;
                    for (candidate_index, &candidate) in
                        candidates[..candidate_count].iter().enumerate()
                    {
                        if candidate == neighbor_chart {
                            slot = Some(candidate_index);
                            break;
                        }
                    }
                    if slot.is_none() && candidate_count < 4 {
                        let new_slot = candidate_count;
                        candidate_count += 1;
                        candidates[new_slot] = neighbor_chart;
                        smooth_scores[new_slot] = 0.0_f32;
                        slot = Some(new_slot);
                    }
                    if let Some(candidate_index) = slot {
                        smooth_scores[candidate_index] += edge_length;
                    }
                }
            }

            let mut best_chart = current_chart;
            let mut best_total = -1e9_f32;
            for index in 0..candidate_count {
                let candidate = candidates[index];
                let axis = cones.axes[candidate as usize];
                let geo_similarity = dot3(axis, normal);
                if geo_similarity <= 0.0 {
                    continue;
                }
                let total = smooth_scores[index].mul_add(smooth_strength, geo_similarity);
                if candidate == current_chart && best_total == -1e9 {
                    best_total = total;
                    best_chart = candidate;
                }
                let diff = total - best_total;
                let epsilon = 1e-5_f32;
                if diff > epsilon || (diff.abs() <= epsilon && candidate < best_chart) {
                    best_total = total;
                    best_chart = candidate;
                }
            }
            best_chart
        })
        .collect()
}

fn find_root(parent: &[u32], element: u32) -> u32 {
    let mut root = parent[element as usize];
    while root != parent[root as usize] {
        root = parent[root as usize];
    }
    root
}

fn reassign_chart_ids(
    manifold_face_adj: &[[u32; 2]],
    chart_ids: &[u32],
    chart_count: &mut u32,
) -> Vec<u32> {
    let face_count = chart_ids.len();
    let mut parent: Vec<u32> = (0..face_count as u32).collect();
    loop {
        let mut changed = false;
        for &[f0, f1] in manifold_face_adj {
            if chart_ids[f0 as usize] != chart_ids[f1 as usize] {
                continue;
            }
            let root0 = find_root(&parent, f0);
            let root1 = find_root(&parent, f1);
            if root0 == root1 {
                continue;
            }
            let (low, high) = if root0 < root1 {
                (root0, root1)
            } else {
                (root1, root0)
            };
            if low < parent[high as usize] {
                parent[high as usize] = low;
                changed = true;
            }
        }
        for face in 0..face_count {
            parent[face] = find_root(&parent, face as u32);
        }
        if !changed {
            break;
        }
    }
    let mut assigned: Vec<u32> = parent;
    *chart_count = compress_ranks(&mut assigned);
    assigned
}

/// Compresses `values` in place to ascending ranks of their unique values.
///
/// Equivalent to the reference `compress_ids`: stable-sort `(value,
/// index)` by value, build forward-diff flags where `flag[j]` is set when
/// `j == N - 1` or `value[j] != value[j + 1]`, run an exclusive scan and
/// scatter the ranks back. This is the 0-based unique-run rank: `rank[0] = 0`
/// and the rank increments when the sorted value changes. Returns the number
/// of unique values (`0` for an empty slice).
fn compress_ranks(values: &mut [u32]) -> u32 {
    let count = values.len();
    if count == 0 {
        return 0;
    }
    let mut entries: Vec<(u32, u32)> = values
        .iter()
        .enumerate()
        .map(|(index, &value)| (value, index as u32))
        .collect();
    entries.sort_by_key(|&(value, _)| value);
    let mut rank = 0u32;
    let mut previous = entries[0].0;
    for (position, &(value, index)) in entries.iter().enumerate() {
        if position > 0 && value != previous {
            rank += 1;
            previous = value;
        }
        values[index as usize] = rank;
    }
    rank + 1
}

fn construct_chart_mesh(
    faces: &[[u32; 3]],
    chart_ids: Vec<u32>,
    chart_count: u32,
) -> Result<ChartData> {
    let face_count = faces.len();
    let chart_capacity = chart_count as usize;
    let mut face_counts = vec![0u32; chart_capacity];
    for &chart in &chart_ids {
        face_counts[chart as usize] += 1;
    }
    let mut chart_face_offset = Vec::with_capacity(chart_capacity + 1);
    chart_face_offset.push(0u32);
    let mut face_total = 0u32;
    for &face_count in &face_counts {
        face_total += face_count;
        chart_face_offset.push(face_total);
    }

    let mut face_order: Vec<u32> = (0..face_count as u32).collect();
    face_order.sort_by_key(|&face| chart_ids[face as usize]);

    let mut entries: Vec<(u32, u32, u32)> = Vec::with_capacity(face_count * 3);
    for (sorted_position, &face) in face_order.iter().enumerate() {
        let face_index = face as usize;
        let chart = chart_ids[face_index];
        let corners = faces[face_index];
        let base = sorted_position * 3;
        for (corner_offset, &vertex) in corners.iter().enumerate() {
            entries.push((chart, vertex, (base + corner_offset) as u32));
        }
    }
    entries.sort_by_key(|&(chart, vertex, _)| (chart, vertex));

    let mut chart_faces = vec![0u32; face_count * 3];
    let mut vertex_map: Vec<u32> = Vec::new();
    let mut chart_vertex_counts = vec![0u32; chart_capacity];
    let mut rank = 0u32;
    let mut has_previous = false;
    let mut previous = (0u32, 0u32);
    for &(chart, vertex, slot) in &entries {
        let key = (chart, vertex);
        if !has_previous || key != previous {
            if has_previous {
                rank += 1;
            }
            previous = key;
            has_previous = true;
            vertex_map.push(vertex);
            chart_vertex_counts[chart as usize] += 1;
        }
        chart_faces[slot as usize] = rank;
    }
    let mut chart_vertex_offset = Vec::with_capacity(chart_capacity + 1);
    chart_vertex_offset.push(0u32);
    let mut vertex_total = 0u32;
    for &vertex_count in &chart_vertex_counts {
        vertex_total += vertex_count;
        chart_vertex_offset.push(vertex_total);
    }

    ChartData::new(
        chart_ids,
        vertex_map,
        chart_faces,
        chart_vertex_offset,
        chart_face_offset,
        chart_count,
    )
}

#[cfg(test)]
mod tests;
