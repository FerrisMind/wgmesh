//! Narrow-band dual-contouring remesher.
//!
//! The implementation follows the reference narrow-band behavior for this
//! stage:
//!
//! * Sparse octree grid build, UDF sampling, topology construction, adaptive
//!   quad split and the optional project-back pass.
//! * The per-voxel dual vertex (mean of the 12 edge intersections) and the
//!   per-axis `intersected` signs.
//! * The entry-point contract and option semantics.
//!
//! Reference usage:
//!
//! ```text
//! center = aabb.mean(dim=0)
//! scale  = (aabb[1] - aabb[0]).max()
//! resolution = grid_size.max()
//! remesh_narrow_band_dc(vertices, faces,
//!     center = center,
//!     scale = (resolution + 3 * remesh_band) / resolution * scale,
//!     resolution = resolution,
//!     band = remesh_band,
//!     project_back = remesh_project,
//!     bvh = bvh)
//! ```
//!
//! # Algorithm
//!
//! 1. **Sparse grid.** `eps = band * scale / resolution` thickens the UDF so
//!    the extracted isosurface is `unsigned_distance - eps = 0`. The grid
//!    starts at `base_resolution = resolution`, repeatedly halved while it is
//!    greater than 32. All `base_resolution^3` cell
//!    centers `((coord + 0.5) / base - 0.5) * scale + center` are sampled
//!    against the BVH; a cell is kept when `|UDF - eps| < 0.87 * cell_size`
//!    (`0.87` is the reference constant, approximately `sqrt(3)/2`, covering
//!    the half cell diagonal). While `base_resolution < resolution` the
//!    survivors are doubled and expanded into their eight children, in the
//!    reference child order, and the filter runs again at the doubled
//!    resolution.
//! 2. **Corner values.** The unique integer corners of the active voxels are
//!    sampled once: `unsigned_distance(corner) - eps`
//!    with `corner_position = (corner / resolution - 0.5) * scale + center`.
//!    There is no ray parity, no inside/outside sign and no QEF: the sign is
//!    purely the side of the thickened isosurface.
//! 3. **Dual vertices.** For every active voxel the 12 edges are traversed
//!    following the reference edge traversal. A crossing is
//!    `(v1 < 0 && v2 >= 0) || (v1 >= 0 && v2 < 0)`, its position is
//!    `grid_low + t` with `t = -v1 / (v2 - v1)`, and the dual vertex is the
//!    mean of all crossing positions; a voxel without crossings falls back to
//!    its center. `intersected[axis]` is `+1` when the `(u = 1, v = 1)` edge
//!    of that axis goes from negative to non-negative, `-1` for the reverse
//!    and `0` otherwise.
//! 4. **Topology.** Every nonzero `intersected[axis]` of every voxel becomes
//!    one quad joining the dual vertices of the four voxels around that grid
//!    edge, with the reference edge-neighbor offsets. Quads whose four voxels
//!    are not all in the active set are dropped (the reference lookup miss),
//!    then unreferenced dual vertices are removed in ascending voxel-index
//!    order.
//! 5. **Triangles.** The remesher emits triangles directly: each quad is
//!    split with the reference `quad_split_1_{n,p}` / `quad_split_2_{n,p}`
//!    tables, the normal-alignment metric picks split 1 only when
//!    `align0 > align1` (strict, ties choose split 2), and the `p` variants
//!    are used for `intersected_dir == 1`. The
//!    winding points from the negative (inside the thickened band) to the
//!    positive side, i.e. outward for a closed input; it never depends on the
//!    input face orientation.
//! 6. **Project back.** After triangulation each output vertex moves by
//!    `v -= project_back * (v - closest_point_on_input)` when
//!    `project_back > 0`; `0` disables the pass.
//!
//! # Degenerate cases and assumptions
//!
//! * **Band.** `band = 0` removes the thickening: every corner value is an
//!   unsigned distance (`>= 0`), so the strict crossing tests never fire and
//!   the reference algorithm returns an empty mesh. Callers that need a
//!   surface must use `band > 0` (the shipped value is `1`).
//! * **Closedness and shells.** The UDF has no inside/outside classification,
//!   so open or inconsistently wound inputs are handled geometrically; the
//!   result can still be open where the thickened shell leaves the grid. For a
//!   closed input and `band >= 1` the extracted surface is closed: every voxel
//!   touching a sign-changing edge is within half a cell diagonal of the
//!   isosurface and therefore inside the `0.87 * cell_size` narrow band.
//!   Because the zero set is `unsigned_distance - eps`, a closed solid yields
//!   TWO disjoint closed components — the outer offset surface at distance
//!   `eps` (outward winding) and the inner offset surface at depth `eps`
//!   (inward winding). Their signed volumes cancel, leaving the shell volume;
//!   the reference remesh has the same output. Geometry thinner than
//!   `2 * eps` fills the interior with negative values and produces a single
//!   shell.
//! * **Sub-cell features.** Grid sampling cannot capture surface detail that
//!   does not flip a corner value across the band; the reference algorithm has
//!   the same limitation.
//! * **Input contract.** `bvh` must have been built over the same
//!   `(vertices, faces)` buffers; the buffers are validated here, but the
//!   tree is not re-derived. `resolution` must be in
//!   `2..=MAX_GRID_SIZE_PER_AXIS` and must halve evenly down to 32 (the
//!   reference input contract), `center` / `band` /
//!   `project_back` must be finite, `band >= 0`, `project_back >= 0`, and
//!   `scale > 0` with a finite grid cube. `project_back` is a raw lerp
//!   factor, so values above 1 extrapolate past the closest point, matching
//!   the reference call.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use wgmesh_core::{Result, WgMeshError};

const MAX_GRID_SIZE_PER_AXIS: u32 = 4096;
use crate::bvh::MeshBvh;

/// Reference narrow-band refinement factor: a cell is
/// kept when `|UDF - eps| < 0.87 * cell_size`. `0.87` is the reference
/// constant (approximately `sqrt(3) / 2`, the half cell diagonal).
const NARROW_BAND_FACTOR: f64 = 0.87;

/// Reference child offsets of the octree expansion,
/// in order: x fastest, then y, then z.
const OCTREE_CHILD_OFFSETS: [[i32; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

/// Voxel offsets of the four voxels around a grid edge, per edge axis.
const EDGE_NEIGHBOR_VOXEL_OFFSETS: [[[i32; 3]; 4]; 3] = [
    // x-axis edge: neighbors at (0,0,0), (0,0,1), (0,1,1), (0,1,0).
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
    // y-axis edge: neighbors at (0,0,0), (1,0,0), (1,0,1), (0,0,1).
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
    // z-axis edge: neighbors at (0,0,0), (0,1,0), (1,1,0), (1,0,0).
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
];

/// Reference quad split patterns, two triangles each.
/// `_n` is used for `intersected == -1`, `_p` for `intersected == +1`.
const QUAD_SPLIT_1_N: [usize; 6] = [0, 1, 2, 0, 2, 3];
const QUAD_SPLIT_1_P: [usize; 6] = [0, 2, 1, 0, 3, 2];
const QUAD_SPLIT_2_N: [usize; 6] = [0, 1, 3, 3, 1, 2];
const QUAD_SPLIT_2_P: [usize; 6] = [0, 3, 1, 3, 2, 1];

/// BVH queries are batched in chunks this large so the temporary closest-point
/// result vector stays bounded on high-resolution grids.
const QUERY_CHUNK: usize = 1 << 16;

/// Next representable positive f32 above `value`.
fn next_up_positive(value: f32) -> f32 {
    if !value.is_finite() || value <= 0.0 {
        return value;
    }
    f32::from_bits(value.to_bits() + 1)
}

/// Upper bound for the narrow-band BVH cutoff. The exact narrow-band edge is
/// `eps + threshold`, but the f32 cutoff also gets squared inside the BVH
/// distance comparison; rounding `eps + threshold` and that square (or the
/// distance square) in the wrong direction can prune a point whose queried
/// `unsigned_distance` still satisfies `|distance - eps| < threshold`. Round
/// the sum upward and add two ULPs of headroom. Non-finite sums saturate to
/// `f32::MAX`, which the BVH accepts as a finite cutoff.
fn narrow_band_cutoff(eps: f32, threshold: f32) -> f32 {
    let exact = eps as f64 + threshold as f64;
    if !exact.is_finite() || exact >= f32::MAX as f64 {
        return f32::MAX;
    }
    let mut cutoff = exact as f32;
    if (cutoff as f64) < exact {
        cutoff = next_up_positive(cutoff);
    }
    cutoff = next_up_positive(next_up_positive(cutoff));
    if cutoff.is_finite() { cutoff } else { f32::MAX }
}

/// Options for [`remesh_narrow_band_dc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemeshDcOptions {
    /// Grid-cube center (reference `aabb.mean(dim=0)`).
    pub center: [f32; 3],
    /// Grid-cube side length. This is the call site's already-expanded value
    /// `(resolution + 3 * band) / resolution * mesh_extent`
    /// [`narrow_band_grid_scale`] computes it.
    pub scale: f32,
    /// Cells per axis (reference `grid_size.max()`).
    pub resolution: u32,
    /// Narrow-band half-width in cells (reference `band`; shipped value `1`).
    pub band: f32,
    /// Project-back lerp factor (reference `project_back`; `0` disables).
    pub project_back: f32,
}

impl RemeshDcOptions {
    /// Builds options from the mesh AABB using the reference convention: the
    /// grid center is the AABB center and the grid side expands the largest
    /// AABB extent by `(resolution + 3 * band) / resolution`.
    pub fn from_aabb(aabb: [[f32; 3]; 2], resolution: u32, band: f32, project_back: f32) -> Self {
        let center = [
            (aabb[0][0] + aabb[1][0]) * 0.5,
            (aabb[0][1] + aabb[1][1]) * 0.5,
            (aabb[0][2] + aabb[1][2]) * 0.5,
        ];
        let extent = (aabb[1][0] - aabb[0][0])
            .max(aabb[1][1] - aabb[0][1])
            .max(aabb[1][2] - aabb[0][2]);
        Self {
            center,
            scale: narrow_band_grid_scale(extent, resolution, band),
            resolution,
            band,
            project_back,
        }
    }
}

/// Reference grid-cube side expansion:
/// `(resolution + 3 * band) / resolution * scale`.
///
/// `resolution` must be non-zero; [`remesh_narrow_band_dc`] validates the
/// final options.
pub fn narrow_band_grid_scale(scale: f32, resolution: u32, band: f32) -> f32 {
    (resolution as f32 + 3.0 * band) / resolution as f32 * scale
}

/// Remeshed mesh: triangle topology, world-space vertex positions.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RemeshDcMesh {
    /// Flat `[x, y, z, ...]` vertex positions (mean edge intersections,
    /// converted to world space and projected back when requested). Only
    /// dual vertices referenced by at least one emitted quad are kept.
    pub vertices: Vec<f32>,
    /// Flat triangle indices, three per face, wound outward (from the inside
    /// of the thickened narrow band toward the outside).
    pub faces: Vec<u32>,
}

/// Remeshes `(vertices, faces)` with the reference narrow-band dual
/// contouring algorithm.
///
/// * `vertices`: flat `[x, y, z, ...]` f32 positions.
/// * `faces`: flat `[F, 3]` zero-based triangle indices.
/// * `bvh`: triangle BVH built over the same `(vertices, faces)` buffers
///   (`MeshBvh::build`); the reference passes a pre-built BVH the same way.
/// * `options`: grid center/scale/resolution, band and project-back factor.
///
/// Returns a triangle mesh. See the module docs for the algorithm and the
/// documented degenerate-case assumptions.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] when `options` are invalid
/// (non-finite center, non-finite or non-positive scale, resolution outside
/// `2..=4096` or not evenly reducible to the base resolution, negative or
/// non-finite band or project-back factor, or a grid cube outside finite `f32`
/// range), when the mesh buffers have lengths that are not multiples of three
/// or are empty, when a face index is out of range, or when a vertex position
/// is non-finite.
pub fn remesh_narrow_band_dc<'mesh>(
    vertices: &'mesh [f32],
    faces: &'mesh [u32],
    bvh: &MeshBvh<'mesh>,
    options: &RemeshDcOptions,
) -> Result<RemeshDcMesh> {
    validate_options(options)?;
    validate_mesh(vertices, faces)?;
    validate_grid_bounds(options)?;

    let resolution = options.resolution;
    let resolution_f32 = resolution as f32;
    let scale = options.scale;
    let center = options.center;

    // Reference `eps = band * scale / resolution`. It is evaluated in double
    // precision and cast to f32 at the subtraction; mirror that.
    let eps = (options.band as f64 * scale as f64 / resolution as f64) as f32;
    if !eps.is_finite() {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring band epsilon is not finite",
        ));
    }

    let base_resolution = base_resolution(resolution)?;

    // ---- step 1: narrow-band sparse grid (reference octree expansion) -------
    let mut coords: Vec<[i32; 3]> = Vec::with_capacity((base_resolution as usize).pow(3));
    for x in 0..base_resolution as i32 {
        for y in 0..base_resolution as i32 {
            for z in 0..base_resolution as i32 {
                coords.push([x, y, z]);
            }
        }
    }

    let mut current_resolution = base_resolution;
    loop {
        let divisor = current_resolution as f32;
        // host computes `0.87 * (scale / base_resolution)` in double
        // precision and casts the comparison scalar to f32.
        let threshold = (NARROW_BAND_FACTOR * (scale as f64 / current_resolution as f64)) as f32;
        if !threshold.is_finite() {
            return Err(WgMeshError::invalid_input(
                "remesh narrow-band dual contouring band threshold is not finite",
            ));
        }
        // A cell survives only when `|UDF - eps| < threshold`, i.e. only when
        // its center is within `eps + threshold` of the input surface. Passing
        // that cutoff to the BVH prunes every node whose AABB lower bound is
        // already outside the narrow band, instead of walking the whole tree
        // for ambient grid cells far from the surface. The cutoff rounds up
        // with headroom so squared-distance comparisons in the BVH cannot
        // reject a point the exact strict filter below would keep.
        let cutoff = narrow_band_cutoff(eps, threshold);
        // The UDF queries are independent and `bvh.closest_points_within` is
        // `&self`; fan the chunks out across threads. `par_chunks` is an
        // indexed parallel iterator, so the collected `kept` order is serial.
        let kept: Vec<[i32; 3]> = coords
            .par_chunks(QUERY_CHUNK)
            .flat_map_iter(|chunk| {
                let points: Vec<[f32; 3]> = chunk
                    .iter()
                    .map(|&coord| cell_center_point(coord, divisor, scale, center))
                    .collect();
                let hits = bvh.closest_points_within(&points, cutoff);
                chunk.iter().zip(hits).filter_map(|(&coord, hit)| {
                    let hit = hit?;
                    // `abs(unsigned_distance - eps) < 0.87 * cell_size`.
                    ((hit.unsigned_distance - eps).abs() < threshold).then_some(coord)
                })
            })
            .collect();
        coords = kept;

        if current_resolution >= resolution {
            break;
        }
        // Reference `base_resolution *= 2` then 8-child expansion.
        current_resolution *= 2;
        let mut expanded: Vec<[i32; 3]> = Vec::with_capacity(coords.len() * 8);
        for coord in &coords {
            for offset in OCTREE_CHILD_OFFSETS {
                expanded.push([
                    coord[0] * 2 + offset[0],
                    coord[1] * 2 + offset[1],
                    coord[2] * 2 + offset[2],
                ]);
            }
        }
        coords = expanded;
    }

    // ---- step 2: unique corner values = unsigned distance - eps -----------
    // The reference corner collection dedups the corners
    // of the active voxels; the values are sampled once per unique corner.
    let mut corner_indices: FxHashMap<u64, u32> =
        FxHashMap::with_capacity_and_hasher(coords.len() * 2, Default::default());
    let mut corners: Vec<[u32; 3]> = Vec::with_capacity(coords.len() * 2);
    for voxel in &coords {
        for local in 0..8i32 {
            let corner = [
                (voxel[0] + (local & 1)) as u32,
                (voxel[1] + ((local >> 1) & 1)) as u32,
                (voxel[2] + ((local >> 2) & 1)) as u32,
            ];
            let key = corner_key(corner);
            if let std::collections::hash_map::Entry::Vacant(entry) = corner_indices.entry(key) {
                entry.insert(corners.len() as u32);
                corners.push(corner);
            }
        }
    }

    let corner_values: Vec<f32> = corners
        .par_chunks(QUERY_CHUNK)
        .flat_map_iter(|chunk| {
            let points: Vec<[f32; 3]> = chunk
                .iter()
                .map(|&corner| corner_point(corner, resolution_f32, scale, center))
                .collect();
            bvh.closest_points(&points)
                .into_iter()
                .map(|hit| hit.unsigned_distance - eps)
        })
        .collect();

    // ---- step 3: one dual vertex per active voxel --------------------------
    // Mirrors the reference behavior: mean of the 12 edge
    // intersections (grid coordinates) or the voxel center when no edge
    // crosses, plus the per-axis `intersected` sign of the (u=1, v=1) edge.
    let mut dual_vertices: Vec<[f32; 3]> = Vec::with_capacity(coords.len());
    let mut intersected: Vec<[i32; 3]> = Vec::with_capacity(coords.len());
    let mut values = [0.0f32; 8];

    for voxel in &coords {
        for (local, value) in values.iter_mut().enumerate() {
            let corner = [
                (voxel[0] + (local & 1) as i32) as u32,
                (voxel[1] + ((local >> 1) & 1) as i32) as u32,
                (voxel[2] + ((local >> 2) & 1) as i32) as u32,
            ];
            let index = corner_indices[&corner_key(corner)] as usize;
            *value = corner_values[index];
        }

        let mut sum = [0.0f32; 3];
        let mut count = 0u32;
        let mut signs = [0i32; 3];

        // X axis: val1 = (vx, vy+u, vz+v), val2 = (vx+1, vy+u, vz+v).
        for u in 0..=1i32 {
            for v in 0..=1i32 {
                let low = (u << 1 | v << 2) as usize;
                let high = low | 1;
                let val1 = values[low];
                let val2 = values[high];
                if edges_cross(val1, val2) {
                    let t = -val1 / (val2 - val1);
                    sum[0] += voxel[0] as f32 + t;
                    sum[1] += (voxel[1] + u) as f32;
                    sum[2] += (voxel[2] + v) as f32;
                    count += 1;
                }
                if u == 1 && v == 1 {
                    signs[0] = edge_sign(val1, val2);
                }
            }
        }

        // Y axis: val1 = (vx+u, vy, vz+v), val2 = (vx+u, vy+1, vz+v).
        for u in 0..=1i32 {
            for v in 0..=1i32 {
                let low = (u | v << 2) as usize;
                let high = low | 2;
                let val1 = values[low];
                let val2 = values[high];
                if edges_cross(val1, val2) {
                    let t = -val1 / (val2 - val1);
                    sum[0] += (voxel[0] + u) as f32;
                    sum[1] += voxel[1] as f32 + t;
                    sum[2] += (voxel[2] + v) as f32;
                    count += 1;
                }
                if u == 1 && v == 1 {
                    signs[1] = edge_sign(val1, val2);
                }
            }
        }

        // Z axis: val1 = (vx+u, vy+v, vz), val2 = (vx+u, vy+v, vz+1).
        for u in 0..=1i32 {
            for v in 0..=1i32 {
                let low = (u | v << 1) as usize;
                let high = low | 4;
                let val1 = values[low];
                let val2 = values[high];
                if edges_cross(val1, val2) {
                    let t = -val1 / (val2 - val1);
                    sum[0] += (voxel[0] + u) as f32;
                    sum[1] += (voxel[1] + v) as f32;
                    sum[2] += voxel[2] as f32 + t;
                    count += 1;
                }
                if u == 1 && v == 1 {
                    signs[2] = edge_sign(val1, val2);
                }
            }
        }

        let vertex = if count > 0 {
            let divisor = count as f32;
            [sum[0] / divisor, sum[1] / divisor, sum[2] / divisor]
        } else {
            [
                voxel[0] as f32 + 0.5,
                voxel[1] as f32 + 0.5,
                voxel[2] as f32 + 0.5,
            ]
        };
        dual_vertices.push(vertex);
        intersected.push(signs);
    }

    // ---- step 4: topology, exact reference quad construction ----------------
    let mut voxel_indices: FxHashMap<u64, u32> =
        FxHashMap::with_capacity_and_hasher(coords.len() * 2, Default::default());
    for (index, voxel) in coords.iter().enumerate() {
        voxel_indices.insert(voxel_key(*voxel), index as u32);
    }

    let mut quads: Vec<[u32; 4]> = Vec::new();
    let mut quad_directions: Vec<i32> = Vec::new();
    for (voxel_index, voxel) in coords.iter().enumerate() {
        for axis in 0..3usize {
            let direction = intersected[voxel_index][axis];
            if direction == 0 {
                continue;
            }
            let mut quad = [0u32; 4];
            let mut complete = true;
            for (slot, offset) in EDGE_NEIGHBOR_VOXEL_OFFSETS[axis].iter().enumerate() {
                let neighbor = [
                    voxel[0] + offset[0],
                    voxel[1] + offset[1],
                    voxel[2] + offset[2],
                ];
                match voxel_indices.get(&voxel_key(neighbor)) {
                    Some(&index) => quad[slot] = index,
                    None => {
                        complete = false;
                        break;
                    }
                }
            }
            if complete {
                quads.push(quad);
                quad_directions.push(direction);
            }
        }
    }

    // The reference unique pass keeps referenced dual vertices in ascending
    // voxel-index order.
    let mut used: Vec<u32> = quads.iter().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();

    let mut vertex_map = vec![u32::MAX; dual_vertices.len()];
    let mut output_vertices: Vec<f32> = Vec::with_capacity(used.len() * 3);
    for (new_index, &old_index) in used.iter().enumerate() {
        vertex_map[old_index as usize] = new_index as u32;
        let dual = dual_vertices[old_index as usize];
        output_vertices.push((dual[0] / resolution_f32 - 0.5) * scale + center[0]);
        output_vertices.push((dual[1] / resolution_f32 - 0.5) * scale + center[1]);
        output_vertices.push((dual[2] / resolution_f32 - 0.5) * scale + center[2]);
    }
    for quad in &mut quads {
        for index in quad.iter_mut() {
            *index = vertex_map[*index as usize];
        }
    }

    // ---- step 5: reference adaptive split into triangles -------------------
    let mut output_faces: Vec<u32> = Vec::with_capacity(quads.len() * 6);
    for (quad, &direction) in quads.iter().zip(quad_directions.iter()) {
        let chosen = triangulate_quad(&output_vertices, *quad, direction);
        output_faces.extend_from_slice(&chosen);
    }

    // ---- step 6: optional project-back to the input surface ---------------
    // Reference guard: `if project_back > 0`; `0`
    // disables and negative factors are rejected by validation.
    if options.project_back > 0.0 {
        for vertex in output_vertices.as_chunks_mut::<3>().0 {
            let point = [vertex[0], vertex[1], vertex[2]];
            let hit = bvh.closest_point(point);
            for axis in 0..3 {
                vertex[axis] -= options.project_back * (point[axis] - hit.position[axis]);
            }
        }
    }

    Ok(RemeshDcMesh {
        vertices: output_vertices,
        faces: output_faces,
    })
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

fn validate_options(options: &RemeshDcOptions) -> Result<()> {
    if options.center.iter().any(|value| !value.is_finite()) {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring requires a finite grid center",
        ));
    }
    if !options.scale.is_finite() || options.scale <= 0.0 {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring requires a finite positive grid scale",
        ));
    }
    if options.resolution < 2 || options.resolution > MAX_GRID_SIZE_PER_AXIS {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring requires 2 <= resolution <= 4096",
        ));
    }
    if !options.band.is_finite() || options.band < 0.0 {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring requires a finite non-negative band",
        ));
    }
    if !options.project_back.is_finite() || options.project_back < 0.0 {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring requires a finite non-negative project_back \
             factor (0 disables project-back)",
        ));
    }
    Ok(())
}

/// The grid cube must stay inside the finite f32 range: every sampled point
/// (cell center or corner) is `center ± scale / 2` at most, and
/// [`MeshBvh::closest_point`] requires finite query points.
fn validate_grid_bounds(options: &RemeshDcOptions) -> Result<()> {
    let half = options.scale as f64 * 0.5;
    let limit = f32::MAX as f64;
    for &coordinate in &options.center {
        let low = coordinate as f64 - half;
        let high = coordinate as f64 + half;
        if !low.is_finite() || !high.is_finite() || low.abs() > limit || high.abs() > limit {
            return Err(WgMeshError::invalid_input(
                "remesh narrow-band dual contouring grid cube is not finite",
            ));
        }
    }
    Ok(())
}

/// Reference base-resolution search: halve while
/// greater than 32, asserting evenness at every step.
fn base_resolution(resolution: u32) -> Result<u32> {
    let mut base = resolution;
    while base > 32 {
        if !base.is_multiple_of(2) {
            return Err(WgMeshError::invalid_input(
                "remesh narrow-band dual contouring requires a resolution that halves evenly \
                 down to 32 (official base-resolution loop)",
            ));
        }
        base /= 2;
    }
    Ok(base)
}

fn validate_mesh(vertices: &[f32], faces: &[u32]) -> Result<()> {
    if !vertices.len().is_multiple_of(3) {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring vertex buffer length must be a multiple of 3",
        ));
    }
    if !faces.len().is_multiple_of(3) {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring face buffer length must be a multiple of 3",
        ));
    }
    if vertices.is_empty() || faces.is_empty() {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring requires a non-empty mesh",
        ));
    }
    let vertex_count = vertices.len() / 3;
    if faces.iter().any(|&index| index as usize >= vertex_count) {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring face index outside the vertex buffer",
        ));
    }
    if vertices.iter().any(|value| !value.is_finite()) {
        return Err(WgMeshError::invalid_input(
            "remesh narrow-band dual contouring requires finite vertex positions",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Grid sampling and dual-contour edges
// ---------------------------------------------------------------------------

/// Reference cell-center sample point:
/// `((coord + 0.5) / base - 0.5) * scale + center`.
#[inline]
fn cell_center_point(coord: [i32; 3], base: f32, scale: f32, center: [f32; 3]) -> [f32; 3] {
    [
        ((coord[0] as f32 + 0.5) / base - 0.5) * scale + center[0],
        ((coord[1] as f32 + 0.5) / base - 0.5) * scale + center[1],
        ((coord[2] as f32 + 0.5) / base - 0.5) * scale + center[2],
    ]
}

/// Reference corner sample point:
/// `(corner / resolution - 0.5) * scale + center`.
#[inline]
fn corner_point(corner: [u32; 3], resolution: f32, scale: f32, center: [f32; 3]) -> [f32; 3] {
    [
        (corner[0] as f32 / resolution - 0.5) * scale + center[0],
        (corner[1] as f32 / resolution - 0.5) * scale + center[1],
        (corner[2] as f32 / resolution - 0.5) * scale + center[2],
    ]
}

/// Reference sign-change test: the second branch
/// is `val2 < 0` with `val1 >= 0`, so a zero corner belongs to the
/// non-negative side.
#[inline]
fn edges_cross(val1: f32, val2: f32) -> bool {
    (val1 < 0.0 && val2 >= 0.0) || (val1 >= 0.0 && val2 < 0.0)
}

/// Reference `intersected[axis]` sign.
#[inline]
fn edge_sign(val1: f32, val2: f32) -> i32 {
    if val1 < 0.0 && val2 >= 0.0 {
        1
    } else if val1 >= 0.0 && val2 < 0.0 {
        -1
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// Reference adaptive quad split
// ---------------------------------------------------------------------------

/// Picks the reference split of one quad and returns its two triangles.
///
/// `attempt_0` uses the split-1 pattern, `attempt_1` the split-2 pattern; the
/// `_p` variants are used for `direction == 1` and the `_n` variants
/// otherwise. `align0 > align1` is strict, so ties choose split 2 exactly like
/// the reference `torch.where`.
fn triangulate_quad(vertices: &[f32], quad: [u32; 4], direction: i32) -> [u32; 6] {
    let (attempt_0, attempt_1) = if direction == 1 {
        (QUAD_SPLIT_1_P, QUAD_SPLIT_2_P)
    } else {
        (QUAD_SPLIT_1_N, QUAD_SPLIT_2_N)
    };
    let triangles_0 = apply_pattern(quad, attempt_0);
    let triangles_1 = apply_pattern(quad, attempt_1);
    let align_0 = split_alignment(vertices, &triangles_0);
    let align_1 = split_alignment(vertices, &triangles_1);
    if align_0 > align_1 {
        triangles_0
    } else {
        triangles_1
    }
}

#[inline]
fn apply_pattern(quad: [u32; 4], pattern: [usize; 6]) -> [u32; 6] {
    [
        quad[pattern[0]],
        quad[pattern[1]],
        quad[pattern[2]],
        quad[pattern[3]],
        quad[pattern[4]],
        quad[pattern[5]],
    ]
}

/// Reference normal-alignment metric:
/// `normals0 = cross(v[t1] - v[t0], v[t2] - v[t0])`,
/// `normals1 = cross(v[t2] - v[t1], v[t3] - v[t1])`,
/// `align = abs(dot(normals0, normals1))`.
fn split_alignment(vertices: &[f32], triangles: &[u32; 6]) -> f32 {
    let position = |index: usize| -> [f32; 3] {
        let base = triangles[index] as usize * 3;
        [vertices[base], vertices[base + 1], vertices[base + 2]]
    };
    let normals_0 = cross_f32(
        sub_f32(position(1), position(0)),
        sub_f32(position(2), position(0)),
    );
    let normals_1 = cross_f32(
        sub_f32(position(2), position(1)),
        sub_f32(position(3), position(1)),
    );
    dot_f32(normals_0, normals_1).abs()
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

#[inline]
fn voxel_key(voxel: [i32; 3]) -> u64 {
    debug_assert!(voxel.iter().all(|&value| value >= 0));
    voxel[0] as u64 | (voxel[1] as u64) << 21 | (voxel[2] as u64) << 42
}

#[inline]
fn corner_key(corner: [u32; 3]) -> u64 {
    corner[0] as u64 | (corner[1] as u64) << 21 | (corner[2] as u64) << 42
}

#[inline]
fn sub_f32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross_f32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot_f32(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests;
