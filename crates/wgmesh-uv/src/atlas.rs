//! UV atlas generation for textured-GLB export.
//!
//! The reference pipeline unwraps the cleaned mesh with its default robust
//! chart options and then rebuilds the mesh vertices with the atlas
//! vertex map: the output mesh duplicates vertices at UV seams and
//! `vmaps[new]` points back at the original vertex. This module produces the
//! same product with `xatlas-rs-v2` (vendored xatlas):
//!
//! * `uv_unwrap_robust` returns [`UvAtlas`] — atlas UVs, the new->original vertex
//!   map (`vmapping`, the reference `vmaps`), the re-indexed triangle buffer
//!   and the atlas vertex positions (original positions gathered through
//!   `vmapping`, so consumers never need to re-index themselves).
//!   xatlas emits vertex UVs in ATLAS TEXEL units ( "Not
//!   normalized - values are in Atlas width and height range"); they are
//!   normalized by the packed atlas dimensions here so [`UvAtlas::uvs`] is
//!   in `[0, 1]^2` like the reference atlas UVs.
//! * Output is deterministic for identical input on this build: the
//!   cluster order and chart seeding are ordered, and repeated exports of the
//!   48k replay mesh are byte-identical (tested). xatlas itself is built with
//!   `XA_MULTITHREADED 1`, so determinism is an observed guarantee of this
//!   build, not a single-threading property.
//!
//! * Duplicate-position vertices are welded before charting: the reference
//!   postprocess runs `repair_non_manifold_edges`, which splits vertices
//!   along non-manifold edges and leaves several indices at the SAME
//!   position. xatlas treats those as disconnected islands, so a mesh with
//!   even a few thousand such splits explodes into thousands of one-triangle
//!   charts. Welding by position (relative epsilon `1e-6` of the bounding-box
//!   diagonal, same clustering as `geometry::mesh_ops::merge_close_vertices`)
//!   restores the shared topology; a merged duplicate can move by at most the
//!   weld epsilon (`1e-6 * bbox_diagonal`, exact duplicates do not move), and
//!   the atlas `vmapping` is composed with the weld map, so it still points at
//!   the ORIGINAL input vertex indices. Unlike that utility, welding here
//!   keeps EVERY face: corners that weld together simply make the face
//!   degenerate, which xatlas ignores while keeping its face slot aligned.
//!
//! * Normal-cone pre-clustering: after welding, the faces are merged
//!   bottom-up into normal-cone clusters by `geometry::normal_cones` (cone
//!   cost `merged_half_angle + 0.1*area + 1e-4*perimeter^2/area`, mutual
//!   argmin collapse, threshold `pi/2`, cap 256 rounds — the reference
//!   value). Each CHARTABLE cluster becomes its own `AddMesh` mesh with
//!   cluster-local positions/indices; xatlas charts every mesh and ONE
//!   stock `PackOptions` pass packs them together. Packing stays global, so
//!   the atlas is still a
//!   single `[0, 1]^2` frame. Cluster order is deterministic (ascending
//!   minimum input face id), hence so is the mesh/xatlas order.
//!
//! * Clusters with NO xatlas-acceptable face never cross the xatlas FFI
//!   boundary: a mesh whose faces are all discarded by `AddMesh` comes back
//!   with `chartCount == 0`, and the `xatlas-rs-v2` wrapper's `meshes()`
//!   builds a slice from the (then null) chart array — undefined behavior.
//!   The xatlas library discards a triangle when a consecutive index repeats,
//!   a position is NaN, an edge has zero length, or the 3D area
//!   `0.5*|cross(b-a, c-a)| <= FLT_EPSILON`. Such clusters — zero-area faces and
//!   positive-area faces inside that epsilon band — are emitted UV-collapsed
//!   here without being added to the atlas. Mixed clusters stay safe: one
//!   acceptable face guarantees a chart group, while xatlas returns the
//!   discarded faces in `InvalidMeshGeometry` at their original slots. A
//!   defensive `chart_count < chartable mesh count` check also skips
//!   `meshes()` entirely.
//!
//! * Per-mesh `xref` remap: every `AddMesh` mesh owns a CLUSTER-LOCAL vertex
//!   buffer, so xatlas' `xref` is a cluster-local index. It is remapped
//!   through the cluster's `local -> welded` table and then through the weld
//!   map to the ORIGINAL input vertex, both for positions and for
//!   [`UvAtlas::vmapping`]. Output triangle slots are slot-aligned with the
//!   cluster face list (xatlas writes chart and invalid-geometry faces back at
//!   their source slot), so `face_ids`/provenance stay exact.
//!
//! Option mapping from the reference behavior (it is not xatlas — its
//! options have no one-to-one xatlas counterpart, so the closest settings
//! are used and the deviations are documented here):
//!
//! * `threshold_cone_half_angle_rad = pi/2` (90 deg) — the most permissive
//!   normal cone; xatlas has no explicit cone threshold and grows charts by
//!   its combined cost model. The xatlas default weights
//!   (`normal_deviation_weight = 2`, `max_cost = 2`) are used unchanged.
//! * `refine_iterations = 0`, `global_iterations = 1` — xatlas
//!   `ChartOptions::max_iterations = 1` (one chart-grow/seed pass, no
//!   refinement).
//! * `smooth_strength = 1` — no xatlas counterpart; xatlas' internal LSCM /
//!   piecewise parameterization plays that role. Not mapped.
//! * Packing mirrors the reference: ONE stock
//!   `PackOptions` pass (`resolution = 0`, `texels_per_unit = 0`,
//!   `padding = 0`, `bilinear = true`, `block_align = false`) over ALL
//!   cluster meshes. xatlas grows
//!   a single atlas at its own density estimate (it targets a ~1024^2 atlas
//!   and keeps the tight used extents), and the texel-space UVs xatlas emits
//!   are divided by the final atlas width/height, so
//!   the charts always span the full `[0, 1]^2` frame regardless of the
//!   packer's internal resolution. Density/occupancy at the bake size come
//!   from that normalization, not from packing at the bake resolution. Seam
//!   gaps at padding 0 are filled by the TELEA-style inpaint of
//!   `geometry::pbr_bake` (radius 3, same as the reference `cv2.inpaint`
//!   pass). `texture_size` stays in the signature for API compatibility; it
//!   is only the fallback atlas size for a fully degenerate mesh (no charts)
//!   and no longer caps the packing resolution.
//!
//! * Every input face survives: [`UvAtlas::indices`] is EXACTLY `3 * input
//!   face count` long and slot-aligned with the input faces, with
//!   [`UvAtlas::face_ids`] recording which input face each output triangle
//!   came from (a permutation of `0..input_face_count`). Faces xatlas cannot
//!   parameterize (zero/sub-epsilon 3D area, collapsed by vertex welding, or
//!   a failed chart) are kept with their ORIGINAL POSITIONS but UV-COLLAPSED:
//!   three fresh atlas vertices at the face's original positions share one UV
//!   — a charted twin at the same position when one exists, `(0, 0)`
//!   otherwise — so they sample a single texel of a neighboring chart instead
//!   of painting atlas-spanning wedges (reference: "uncharted
//!   faces kept with point-collapsed UVs"; only the UV is collapsed here).
//!   Collapsing them in UV space is why they cannot be dropped: dropping
//!   opens welded-boundary cracks.
//!
//! Fallback detector: if a stock pack ever returns more than one atlas
//! (not expected with `resolution = 0`, which grows an uncapped single
//! atlas), the per-atlas UVs are merged vertically as before
//! (`v = (v + atlas_index) / atlas_count`) so the result stays a single
//! `[0, 1]^2` frame, [`UvAtlas::clusters_fell_back`] is set and a warning is
//! printed. The bake and GLB stages work on the merged frame unchanged.

use rustc_hash::FxHashMap;
use wgmesh_core::ErrorDetail;

use wgmesh_core::Result;
use wgmesh_core::WgMeshError;
use xatlas_rs_v2::{ChartOptions, ChartType, IndexData, MeshData, MeshDecl, PackOptions, Xatlas};

use wgmesh_cpu::normal_cones::{NormalConeOptions, normal_cone_clusters};

/// UV atlas product of [`uv_unwrap_robust`] (the reference
/// `out_vertices/out_faces/out_uvs/out_vmaps` quartet, plus face provenance).
///
/// # Invariants
///
/// * `indices.len() == face_ids.len() * 3 == 3 * input face count` and
///   `face_ids` is the identity permutation `0..input_face_count`.
/// * Every index in `indices` is in `0..vmapping.len()`, and
///   `uvs.len() == vmapping.len() == vertices.len()`.
/// * Every UV is finite and in `[0, 1]^2`.
/// * `atlas_count >= 1`; `clusters_fell_back` is true iff `atlas_count > 1`.
/// * `chart_count > 0` whenever at least one normal-cone cluster was
///   xatlas-chartable.
///
/// Construction is owned by this crate; fields are public for compatibility
/// with existing callers. The struct is `#[non_exhaustive]` so adding fields
/// is not a breaking change.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct UvAtlas {
    /// Atlas UVs per ATLAS vertex, flat `[A, 2]` rows in `[0, 1]`. Row order
    /// matches `vmapping` / `vertices`. These are the pre-flip atlas UVs the
    /// texture bake rasterizes (the GLB writer applies the reference V-flip
    /// `v = 1 - v` at export time).
    pub uvs: Vec<[f32; 2]>,
    /// Atlas vertex -> ORIGINAL input vertex index (`new vertex -> original`,
    /// the reference `vmaps`). Duplicated at UV seams.
    pub vmapping: Vec<u32>,
    /// Triangle indices into the ATLAS vertex array (flat `[F, 3]`).
    ///
    /// EXACTLY one output triangle per input face, in input face order:
    /// `indices.len() == 3 * input_face_count`. Input faces xatlas could not
    /// parameterize (no xatlas-acceptable face, zero/sub-epsilon 3D area,
    /// collapsed by welding, or a failed chart) keep their original positions
    /// but are UV-collapsed onto one UV (a charted twin at the same position
    /// when one exists, `(0, 0)` otherwise) instead of being dropped, so the
    /// mesh topology never loses faces (see the module docs).
    pub indices: Vec<u32>,
    /// Atlas vertex positions (flat `[A, 3]`, reference frame) — the
    /// original positions gathered through `vmapping`.
    pub vertices: Vec<[f32; 3]>,
    /// Number of charts xatlas produced (parity/stat, `> 0` whenever at least
    /// one cluster was xatlas-chartable).
    pub chart_count: u32,
    /// Output triangle slot -> input face index. `indices.len() / 3` entries,
    /// a permutation of `0..input_face_count` (IDENTITY here: triangles are
    /// assembled in input face order even though they are charted per
    /// cluster). Assets that carry per-face data (colors, material ids) ride
    /// through the atlas re-indexing with this map.
    pub face_ids: Vec<u32>,
    /// Number of input faces kept but UV-collapsed (no xatlas-acceptable
    /// face / invalid chart). They occupy real triangles in `indices` with
    /// zero UV area and their original 3D positions.
    pub uncharted_face_count: u32,
    /// Number of normal-cone clusters the atlas was built from, including
    /// clusters with no xatlas-acceptable face (those keep their positions,
    /// collapse their UVs, and never cross the FFI boundary). Chartable
    /// clusters map 1:1 to `AddMesh` meshes; a mesh with at least one
    /// acceptable face reports `>= 1`.
    pub cluster_count: u32,
    /// True iff the stock single-atlas pack returned more than one atlas and
    /// the per-atlas UVs were merged vertically. `false` on the normal path.
    pub clusters_fell_back: bool,
    /// Number of packed atlases: 1 for the stock single-atlas pack; `> 1`
    /// only on the `clusters_fell_back` fallback path.
    pub atlas_count: u32,
    /// Atlas edge length in texels (`max(width, height)` of the packed
    /// atlas). With the stock pack this is the density-estimated atlas size
    /// (roughly 1024 for a typical mesh), NOT `texture_size`.
    pub atlas_size: u32,
}

/// Weld distance as a fraction of the mesh bounding-box diagonal. Exact
/// duplicate positions produced by topology repair are at distance 0; the
/// relative epsilon also catches float noise and is far below any feature
/// scale (a 1536^3 reference grid cell is ~1e-3 of the diagonal).
const UV_WELD_RELATIVE_EPSILON: f32 = 1e-6;

/// Maximum absolute spatial-hash cell coordinate accepted by the bounded weld
/// grid. Well below `i64::MAX`, leaving room for the +/-1 neighborhood scan.
const WELD_CELL_LIMIT: f64 = 4.0e18;

/// Weld distance for `vertices` (absolute, world units).
///
/// The bounding-box diagonal is computed in `f64` so huge finite coordinates
/// (squared `f32` ranges overflow past ~`1.8e19`) still produce a
/// scale-proportional epsilon instead of collapsing to the `1e-9` floor.
fn weld_epsilon(vertices: &[[f32; 3]]) -> f32 {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for vertex in vertices {
        for axis in 0..3 {
            let value = vertex[axis] as f64;
            if value < min[axis] {
                min[axis] = value;
            }
            if value > max[axis] {
                max[axis] = value;
            }
        }
    }
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let dz = max[2] - min[2];
    let diagonal = (dx * dx + dy * dy + dz * dz).sqrt();
    let epsilon = diagonal * UV_WELD_RELATIVE_EPSILON as f64;
    if epsilon.is_finite() && epsilon > 0.0 {
        (epsilon.max(1e-9)) as f32
    } else {
        1e-9
    }
}

/// Spatial-hash cell of `point` (same grid as
/// `geometry::mesh_ops::merge_close_vertices`, which this weld mirrors).
fn weld_hash_cell(point: [f32; 3], cell_size: f32) -> [i64; 3] {
    [
        (point[0] / cell_size).floor() as i64,
        (point[1] / cell_size).floor() as i64,
        (point[2] / cell_size).floor() as i64,
    ]
}

fn weld_dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    dx * dx + dy * dy + dz * dz
}

/// Bounded spatial-hash grid for the position weld.
///
/// Normal-scale input keeps the legacy absolute `f32` cell grid (bit-for-bit
/// compatible with `merge_close_vertices`). When the epsilon or cell
/// coordinates would overflow / saturate `i64` (huge finite coordinates), the
/// grid rebases on the bounding-box minimum in `f64` with a `2 * epsilon`
/// cell and compares distances in `f64`; cell keys always stay within
/// `[-WELD_CELL_LIMIT, WELD_CELL_LIMIT]`.
struct WeldGrid {
    legacy_f32: bool,
    origin: [f64; 3],
    cell_size_f64: f64,
    epsilon_f32: f32,
    epsilon_f64: f64,
}

impl WeldGrid {
    fn new(vertices: &[[f32; 3]], epsilon_f32: f32) -> Self {
        let epsilon_f64 = epsilon_f32 as f64;
        let mut origin = [f64::INFINITY; 3];
        for vertex in vertices {
            for axis in 0..3 {
                let value = vertex[axis] as f64;
                if value < origin[axis] {
                    origin[axis] = value;
                }
            }
        }
        for value in &mut origin {
            if !value.is_finite() {
                *value = 0.0;
            }
        }
        let epsilon_sq = epsilon_f64 * epsilon_f64;
        let mut legacy_f32 = epsilon_f32.is_finite()
            && epsilon_f32 > 0.0
            && epsilon_sq.is_finite()
            && (epsilon_f32 * epsilon_f32).is_finite();
        if legacy_f32 {
            for vertex in vertices {
                if vertex.iter().any(|value| !value.is_finite()) {
                    continue;
                }
                if vertex.iter().any(|&value| {
                    let scaled = (value / epsilon_f32).floor() as f64;
                    !scaled.is_finite() || scaled.abs() > WELD_CELL_LIMIT
                }) {
                    legacy_f32 = false;
                    break;
                }
            }
        }
        let cell_size_f64 = (epsilon_f64 * 2.0).max(f64::MIN_POSITIVE);
        debug_assert!(cell_size_f64.is_finite() && cell_size_f64 > 0.0);
        Self {
            legacy_f32,
            origin,
            cell_size_f64,
            epsilon_f32,
            epsilon_f64,
        }
    }

    fn cell(&self, point: [f32; 3]) -> [i64; 3] {
        if self.legacy_f32 {
            return weld_hash_cell(point, self.epsilon_f32);
        }
        let mut key = [0_i64; 3];
        for axis in 0..3 {
            let relative = (point[axis] as f64 - self.origin[axis]) / self.cell_size_f64;
            let cell = relative.floor();
            key[axis] = if cell.is_finite() {
                cell.clamp(-WELD_CELL_LIMIT, WELD_CELL_LIMIT) as i64
            } else {
                0
            };
        }
        key
    }

    fn within_epsilon(&self, a: [f32; 3], b: [f32; 3]) -> bool {
        if self.legacy_f32 {
            let epsilon_sq = self.epsilon_f32 * self.epsilon_f32;
            return weld_dist_sq(a, b) <= epsilon_sq;
        }
        let (dx, dy, dz) = (
            a[0] as f64 - b[0] as f64,
            a[1] as f64 - b[1] as f64,
            a[2] as f64 - b[2] as f64,
        );
        dx * dx + dy * dy + dz * dz <= self.epsilon_f64 * self.epsilon_f64
    }
}

/// Weld duplicate positions for charting.
///
/// Clustering is identical to `geometry::mesh_ops::merge_close_vertices`
/// (input-index order, first representative within `epsilon` wins, spatial
/// hash with cell size `epsilon`), but *every face is kept*: the face buffer
/// is rewritten through the weld map without dropping corners that collapsed
/// onto the same representative. Those faces become degenerate and xatlas
/// ignores them while keeping their face slot aligned with the input, which
/// is what [`UvAtlas::face_ids`] relies on.
///
/// Returns `(welded_vertices, welded_faces, weld_origin)` where
/// `welded_faces.len() == faces.len()`,
/// `weld_origin[welded_index]` is the ORIGINAL input vertex index that
/// supplied the representative position (used to keep [`UvAtlas::vmapping`]
/// in the original index space).
fn weld_uv_input(vertices: &[[f32; 3]], faces: &[u32]) -> (Vec<[f32; 3]>, Vec<u32>, Vec<u32>) {
    let grid = WeldGrid::new(vertices, weld_epsilon(vertices));
    // Spatial hash: cell key -> kept representative indices (insertion order).
    let mut cells: FxHashMap<[i64; 3], Vec<u32>> = FxHashMap::default();
    let mut welded: Vec<[f32; 3]> = Vec::with_capacity(vertices.len());
    let mut weld_origin: Vec<u32> = Vec::with_capacity(vertices.len());
    // Original input vertex index -> welded representative index.
    let mut weld_of: Vec<u32> = Vec::with_capacity(vertices.len());
    for (index, &point) in vertices.iter().enumerate() {
        let finite = point.iter().all(|value| value.is_finite());
        let cell = if finite { grid.cell(point) } else { [0; 3] };
        // First kept representative within epsilon wins (index-order scan).
        let mut target: Option<u32> = None;
        if finite {
            'search: for dx in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dz in -1_i64..=1 {
                        let key = [
                            cell[0].saturating_add(dx),
                            cell[1].saturating_add(dy),
                            cell[2].saturating_add(dz),
                        ];
                        let Some(reps) = cells.get(&key) else {
                            continue;
                        };
                        for &rep in reps {
                            if grid.within_epsilon(point, welded[rep as usize]) {
                                target = Some(rep);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let target = match target {
            Some(target) => target,
            None => {
                let target = welded.len() as u32;
                welded.push(point);
                weld_origin.push(index as u32);
                if finite {
                    cells.entry(cell).or_default().push(target);
                }
                target
            }
        };
        weld_of.push(target);
    }
    let welded_faces: Vec<u32> = faces.iter().map(|&index| weld_of[index as usize]).collect();
    (welded, welded_faces, weld_origin)
}

/// One chartable normal-cone cluster prepared for xatlas: cluster-local
/// positions/indices plus the remap back to the welded vertex buffer.
struct ClusterMesh {
    /// Flat cluster-local positions `[Vc, 3]` handed to `AddMesh`.
    positions: Vec<f32>,
    /// Flat cluster-local triangle indices, slot-aligned with `face_ids`.
    indices: Vec<u32>,
    /// Cluster-local vertex -> welded vertex index (the xatlas `xref` remap).
    local_to_welded: Vec<u32>,
    /// Input face index per local face slot (xatlas output slot order).
    face_ids: Vec<u32>,
}

/// Build the cluster-local mesh for one normal-cone cluster, matching the
/// reference behavior. `local_of_welded` is scratch state shared across
/// clusters and is reset on exit.
fn build_cluster_mesh(
    cluster: &[u32],
    welded_vertices: &[[f32; 3]],
    welded_faces: &[u32],
    local_of_welded: &mut [u32],
) -> ClusterMesh {
    let mut mesh = ClusterMesh {
        positions: Vec::with_capacity(cluster.len() * 9),
        indices: Vec::with_capacity(cluster.len() * 3),
        local_to_welded: Vec::with_capacity(cluster.len() * 3),
        face_ids: cluster.to_vec(),
    };
    for &face in cluster {
        for corner in 0..3 {
            let welded = welded_faces[face as usize * 3 + corner] as usize;
            let local = local_of_welded[welded];
            let local = if local == u32::MAX {
                let local = mesh.local_to_welded.len() as u32;
                local_of_welded[welded] = local;
                mesh.local_to_welded.push(welded as u32);
                mesh.positions.extend_from_slice(&welded_vertices[welded]);
                local
            } else {
                local
            };
            mesh.indices.push(local);
        }
    }
    for &welded in &mesh.local_to_welded {
        local_of_welded[welded as usize] = u32::MAX;
    }
    mesh
}

/// Per-face acceptance test matching the xatlas `AddMesh` for a
/// positions-only triangle (no normals/UVs/ignore flags/material arrays).
///
/// The reference discards a face when
/// a consecutive index repeats (`:9107-9126`), an edge has zero length
/// (`:9118-9125`), a position is NaN (`:9127-9155`), or the triangle area
/// `0.5 * length(cross(b-a, c-a)) <= kAreaEpsilon` (`:9166-9180`), where
/// `kAreaEpsilon = FLT_EPSILON` (`:439`). The arithmetic below mirrors the
/// C++ f32 operation order (sub, cross, `x*x+y*y+z*z`, sqrt, `*0.5`) so the
/// epsilon decision uses the same predicate. `true` means `AddMesh` keeps the
/// face; at least one such face guarantees the mesh a non-empty chart group
/// and therefore `chartCount >= 1`.
fn xatlas_accepts_face(vertices: &[[f32; 3]], faces: &[u32], face: u32) -> bool {
    let base = face as usize * 3;
    let indices = [faces[base], faces[base + 1], faces[base + 2]];
    for corner in 0..3 {
        let p0 = vertices[indices[corner] as usize];
        let p1 = vertices[indices[(corner + 1) % 3] as usize];
        if indices[corner] == indices[(corner + 1) % 3]
            || p0.iter().chain(p1.iter()).any(|value| value.is_nan())
        {
            return false;
        }
        let edge = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        if (edge[0] * edge[0] + edge[1] * edge[1] + edge[2] * edge[2]).sqrt() <= 0.0 {
            return false;
        }
    }
    let a = vertices[indices[0] as usize];
    let b = vertices[indices[1] as usize];
    let c = vertices[indices[2] as usize];
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let area = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt() * 0.5;
    area > f32::EPSILON
}

/// Unwrap `vertices`/`faces` into ONE atlas with normal-cone pre-clustering
/// and stock xatlas packing. Returns the
/// atlas mesh with per-atlas-vertex UVs, the mapping back to the input
/// vertices, and the per-triangle input-face provenance (`face_ids`).
///
/// `texture_size` is kept for API compatibility: the atlas is packed at the
/// packer's own density estimate (`resolution = 0`) and the UVs are
/// normalized to `[0, 1]`, so the bake resolution does not influence the
/// unwrap. It is only used as the reported `atlas_size` when no cluster has an
/// xatlas-acceptable face at all (fully degenerate or sub-epsilon input).
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] for an empty face list, out-of-range
/// or non-finite input, an invalid `texture_size`, or an invalid normal-cone
/// partition, and [`WgMeshError::XatlasError`] for an xatlas indexing failure.
/// This function does not panic. Vertices must be in the reference
/// `[-0.5, 0.5]^3` frame (xatlas is frame-agnostic; the value only matters for
/// texel density, which is estimated against the atlas itself).
///
/// # Examples
///
/// ```
/// use wgmesh_uv::uv_unwrap_robust;
///
/// let vertices = [
///     [0.0, 0.0, 0.0],
///     [1.0, 0.0, 0.0],
///     [1.0, 1.0, 0.0],
///     [0.0, 1.0, 0.0],
/// ];
/// let faces = [0, 1, 2, 0, 2, 3];
/// let atlas = uv_unwrap_robust(&vertices, &faces, 1024)?;
/// assert_eq!(atlas.indices.len(), faces.len());
/// assert!(atlas.chart_count > 0);
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
pub fn uv_unwrap_robust(
    vertices: &[[f32; 3]],
    faces: &[u32],
    texture_size: u32,
) -> Result<UvAtlas> {
    if faces.is_empty() {
        return Err(WgMeshError::invalid_input(
            "UV unwrap requires at least one triangle",
        ));
    }
    if vertices.len() > u32::MAX as usize {
        return Err(WgMeshError::invalid_input(
            "UV unwrap supports at most u32::MAX vertices",
        ));
    }
    if !faces.len().is_multiple_of(3) {
        return Err(WgMeshError::invalid_input(
            "UV unwrap face buffer length must be a multiple of 3",
        ));
    }
    let vertex_count = vertices.len();
    for &index in faces {
        if index as usize >= vertex_count {
            return Err(WgMeshError::invalid_input(
                "UV unwrap rejected a face index outside the vertex buffer",
            ));
        }
    }
    if vertices.iter().any(|v| v.iter().any(|c| !c.is_finite())) {
        return Err(WgMeshError::invalid_input(
            "UV unwrap rejected a non-finite vertex",
        ));
    }
    if texture_size == 0 || texture_size > 8192 {
        return Err(WgMeshError::invalid_input(
            "UV unwrap texture_size must be in 1..=8192",
        ));
    }
    let stage_time = std::env::var_os("LUX3D_STAGE_TIME").is_some();
    let t_weld = std::time::Instant::now();

    // Weld duplicate-position vertices before charting (see the module docs):
    // postprocess `repair_non_manifold_edges` leaves several indices at the
    // same position, which xatlas would otherwise treat as separate islands.
    // Welding keeps every face (corners that weld together only make the face
    // degenerate, and xatlas ignores those in place), so welded face slots
    // stay 1:1 with the input faces.
    let (welded_vertices, welded_faces, weld_origin) = weld_uv_input(vertices, faces);
    let welded_vertex_count = welded_vertices.len();
    let input_face_count = faces.len() / 3;
    debug_assert_eq!(faces.len(), welded_faces.len());
    if stage_time {
        eprintln!(
            "[stage]       uv weld: {:.2}s ({} -> {} verts, {} faces)",
            t_weld.elapsed().as_secs_f64(),
            vertices.len(),
            welded_vertex_count,
            input_face_count
        );
    }
    let t_cluster = std::time::Instant::now();

    // Normal-cone pre-clustering on the WELDED topology (reference
    // the reference behavior): it sees the same connectivity xatlas charts.
    // Clusters are ordered by ascending minimum input face id and partition
    // the faces exactly once, so the FFI mesh order is deterministic.
    let partition = normal_cone_clusters(
        &welded_vertices,
        &welded_faces,
        &NormalConeOptions::default(),
    )?;
    let cluster_count = partition.clusters.len() as u32;
    if stage_time {
        eprintln!(
            "[stage]       uv precluster: {:.2}s ({} clusters, {} rounds)",
            t_cluster.elapsed().as_secs_f64(),
            cluster_count,
            partition.rounds
        );
    }
    let t_cluster_mesh = std::time::Instant::now();

    // One cluster-local mesh per cluster xatlas can chart (reference: each
    // merge cluster becomes its own xatlas mesh). A cluster is chartable when
    // at least one face passes the exact `AddMesh` acceptance predicate
    // (`xatlas_accepts_face`). Clusters where every face is discarded (zero
    // area, or positive area in the `(0, FLT_EPSILON]` band) are NOT added:
    // such a mesh comes back with chartCount == 0, and the xatlas-rs
    // `meshes()` wrapper would then form a slice from a null chart array (UB).
    // They are emitted UV-collapsed, with their original positions, instead.
    // Mixed clusters ARE added: the acceptable faces keep the chart group
    // non-empty while xatlas returns the discarded faces slot-aligned in
    // `InvalidMeshGeometry`.
    let mut local_of_welded = vec![u32::MAX; welded_vertex_count];
    let mut cluster_meshes: Vec<ClusterMesh> = Vec::new();
    let mut uncharted_clusters: Vec<&[u32]> = Vec::new();
    for cluster in &partition.clusters {
        if !cluster
            .iter()
            .any(|&face| xatlas_accepts_face(&welded_vertices, &welded_faces, face))
        {
            uncharted_clusters.push(cluster);
            continue;
        }
        cluster_meshes.push(build_cluster_mesh(
            cluster,
            &welded_vertices,
            &welded_faces,
            &mut local_of_welded,
        ));
    }
    debug_assert!(local_of_welded.iter().all(|&local| local == u32::MAX));
    if stage_time {
        eprintln!(
            "[stage]       uv cluster meshes: {:.2}s ({} chartable, {} uncharted clusters)",
            t_cluster_mesh.elapsed().as_secs_f64(),
            cluster_meshes.len(),
            uncharted_clusters.len()
        );
    }

    if cluster_meshes.is_empty() {
        // No xatlas-acceptable face at all (fully degenerate, sub-epsilon, or
        // a mix of both): nothing crosses the FFI boundary. Every face keeps
        // its original positions and collapses onto the texture corner.
        let mut out = UvAtlas {
            uvs: Vec::new(),
            vmapping: Vec::new(),
            indices: Vec::new(),
            vertices: Vec::new(),
            chart_count: 0,
            face_ids: Vec::with_capacity(input_face_count),
            uncharted_face_count: input_face_count as u32,
            cluster_count,
            clusters_fell_back: false,
            atlas_count: 1,
            atlas_size: texture_size,
        };
        for (face_index, face) in welded_faces.as_chunks::<3>().0.iter().enumerate() {
            for &welded in face {
                let welded = welded as usize;
                out.indices.push(out.uvs.len() as u32);
                out.uvs.push([0.0, 0.0]);
                out.vmapping.push(weld_origin[welded]);
                out.vertices.push(welded_vertices[welded]);
            }
            out.face_ids.push(face_index as u32);
        }
        validate_uv_atlas(&out, input_face_count)?;
        return Ok(out);
    }

    // The mesh declarations borrow the cluster buffers; they (and the cluster
    // meshes) are declared BEFORE the atlas handle, which the wrapper ties to
    // the declaration lifetimes.
    let decls: Vec<MeshDecl> = cluster_meshes
        .iter()
        .map(|cluster| MeshDecl {
            vertex_position_data: MeshData::Contiguous(&cluster.positions),
            index_data: Some(IndexData::U32(&cluster.indices)),
            face_count: (cluster.indices.len() / 3) as u32,
            ..MeshDecl::default()
        })
        .collect();
    let mut atlas = Xatlas::new();
    let mesh_count_hint = cluster_meshes.len() as u32;
    for decl in &decls {
        // Reference passes the cluster count as xatlas' mesh count hint
        //
        atlas
            .add_mesh_with_mesh_count_hint(decl, mesh_count_hint)
            .map_err(map_add_mesh_error)?;
    }
    atlas.add_mesh_join();
    let t_charts = std::time::Instant::now();

    // Reference mapping (see module docs): one chart-grow/seed iteration, no
    // refinement (xatlas' internal LSCM/piecewise parameterization plays the
    // role of the reference's `smooth_strength`).
    let chart_options = ChartOptions {
        max_iterations: 1,
        ..ChartOptions::default()
    };
    atlas.compute_charts(&chart_options);
    if stage_time {
        eprintln!(
            "[stage]       uv xatlas charts: {:.2}s",
            t_charts.elapsed().as_secs_f64()
        );
    }
    let t_pack = std::time::Instant::now();

    // Reference packing: ONE stock `PackOptions`
    // pass. With `resolution = 0` and `texels_per_unit = 0` xatlas grows a
    // single atlas at its own density estimate (targeting ~1024^2, limited
    // only by the charts' tight used extents), so `atlas_count` is 1 and the
    // atlas is never split across the bake resolution. The texel-space UVs
    // are normalized below, which is what makes the
    // charts span the full [0,1]^2 frame regardless of the packer size.
    atlas.pack_charts(&PackOptions {
        resolution: 0,
        texels_per_unit: 0.0,
        padding: 0,
        bilinear: true,
        block_align: false,
        ..PackOptions::default()
    });

    if stage_time {
        eprintln!(
            "[stage]       uv xatlas pack: {:.2}s ({} charts)",
            t_pack.elapsed().as_secs_f64(),
            atlas.chart_count()
        );
    }
    let t_assemble = std::time::Instant::now();
    let chart_count = atlas.chart_count();
    let packed_width = atlas.width();
    let packed_height = atlas.height();
    // An input with no chartable cluster never reaches the packer; if xatlas
    // still packs nothing, all faces are emitted UV-collapsed below and
    // `texture_size` is the reported atlas size.
    let atlas_size = if packed_width > 0 && packed_height > 0 {
        packed_width.max(packed_height)
    } else {
        texture_size
    };
    // Fallback detector: a multi-atlas result is not expected with the stock
    // pack. If it ever happens, keep the pre-Change-A behavior (vertical
    // merge of the per-atlas UV frames) and say so.
    let mut atlas_count = 1;
    let mut clusters_fell_back = false;
    if atlas.atlas_count() > 1 {
        atlas_count = atlas.atlas_count();
        clusters_fell_back = true;
        eprintln!(
            "uv_atlas: xatlas packed {atlas_count} atlases with stock PackOptions; \
             fell back to multi-atlas (vertical UV merge)"
        );
    }

    let mut out = UvAtlas {
        uvs: Vec::new(),
        vmapping: Vec::new(),
        indices: Vec::new(),
        vertices: Vec::new(),
        chart_count,
        face_ids: Vec::with_capacity(input_face_count),
        uncharted_face_count: 0,
        cluster_count,
        clusters_fell_back,
        atlas_count,
        atlas_size,
    };
    if chart_count < cluster_meshes.len() as u32 {
        // Defense-in-depth only. Safety rests on the per-cluster admission
        // predicate (`xatlas_accepts_face`): every admitted cluster has at
        // least one face xatlas keeps, so it contributes >= 1 chart.
        //
        // This aggregate check does NOT prove per-mesh >= 1: two meshes with
        // chart counts 2 and 0 also satisfy sum >= mesh count. It only catches
        // the subset where the TOTAL already contradicts the invariant. A
        // mesh with chartCount == 0 would make `meshes()` build a slice from a
        // null chart array (UB), so keep every face with its original
        // positions and collapse the UVs when this fires.
        for (face_index, face) in welded_faces.as_chunks::<3>().0.iter().enumerate() {
            for &welded in face {
                let welded = welded as usize;
                out.indices.push(out.uvs.len() as u32);
                out.uvs.push([0.0, 0.0]);
                out.vmapping.push(weld_origin[welded]);
                out.vertices.push(welded_vertices[welded]);
            }
            out.uncharted_face_count += 1;
            out.face_ids.push(face_index as u32);
        }
        validate_uv_atlas(&out, input_face_count)?;
        return Ok(out);
    }
    // xatlas emits vertex UVs in ATLAS TEXEL units ( "Not
    // normalized - values are in Atlas width and height range"), so they are
    // divided by the packed atlas dimensions here.
    let width_f = packed_width.max(1) as f32;
    let height_f = packed_height.max(1) as f32;
    let atlas_count_f = atlas_count.max(1) as f32;
    // Robust-extension contract: texel UVs are normalized to `[0, 1]^2` and
    // clamped on both axes; on the multi-atlas fallback the per-atlas frames
    // are stacked vertically (pre-Change-A behavior).
    let normalize = |uv: [f32; 2], atlas_index: u32| -> [f32; 2] {
        normalize_robust_uv(
            uv,
            atlas_index,
            width_f,
            height_f,
            atlas_count_f,
            clusters_fell_back,
        )
    };
    // Pre-call guard: the wrapper's `meshes()` builds per-mesh chart slices
    // with `from_raw_parts`, so the per-mesh admission predicate above (every
    // cluster has >= 1 AddMesh-accepted face) is what keeps every chart array
    // non-empty; this aggregate count check is defense-in-depth only.
    let mesh_count = atlas.mesh_count();
    if mesh_count != cluster_meshes.len() as u32 {
        return Err(WgMeshError::invalid_input(
            "UV unwrap expected one output mesh per chart cluster (xatlas join)",
        ));
    }
    // Safety of this call rests on ADMISSION, not on the aggregate guard:
    // every mesh in `cluster_meshes` has at least one AddMesh-acceptable face,
    // so its chart array is non-empty and both the chart-array and
    // vertex/index slices in the wrapper are non-null.
    //
    // Dependency limitation: xatlas-rs-v2 0.1.4's safe wrapper exposes no
    // per-mesh chart count before `meshes()`, so a corrupted per-mesh count
    // cannot be rejected in safe code. The xatlas build preserves
    // `chartCount >= 1` for admitted meshes (see xatlas_safe.rs docs).
    let meshes = atlas.meshes();
    if meshes.len() != cluster_meshes.len() {
        return Err(WgMeshError::invalid_input(
            "UV unwrap expected one output mesh per chart cluster (xatlas join)",
        ));
    }

    // One output triangle slot per input face, filled while walking the
    // cluster meshes and emitted in INPUT FACE ORDER below, so `face_ids` is
    // the identity permutation (deterministic provenance) even though charting
    // is per cluster.
    let mut face_slots: Vec<[u32; 3]> = vec![[u32::MAX; 3]; input_face_count];

    // Twin UV per WELDED position: the first charted copy across ALL meshes.
    // Uncharted faces collapse onto it so they sample a neighboring chart's
    // texel instead of the texture corner. Built before any collapsing so a
    // face in one cluster can borrow a UV from another cluster's chart.
    //
    // Deliberate divergence: the reference builds a per-mesh twin map;
    // this is global across clusters, which only
    // changes UVs of uncharted faces. The 48k replay has none;
    // `uv_unwrap_multi_mesh_with_mixed_degeneracy` covers the cross-cluster
    // twin behavior.
    let mut twin: FxHashMap<u32, [f32; 2]> = FxHashMap::default();
    for (mesh, cluster) in meshes.iter().zip(&cluster_meshes) {
        if mesh.chart_array.is_empty() {
            // Defense-in-depth: the admission predicate guarantees at least
            // one chart per admitted mesh; flag a contradiction explicitly.
            return Err(WgMeshError::invalid_input(
                "UV unwrap produced a chartless cluster mesh (xatlas)",
            ));
        }
        if !mesh.index_array.len().is_multiple_of(3)
            || mesh.index_array.len() / 3 != cluster.face_ids.len()
        {
            // xatlas writes chart and invalid-geometry faces back at their
            // source slot, so each cluster mesh must keep one output slot per
            // cluster face.
            return Err(WgMeshError::invalid_input(
                "UV unwrap changed the cluster triangle count (xatlas face slots are not aligned)",
            ));
        }
        for vertex in &mesh.vertex_array {
            let xref = vertex.xref as usize;
            if xref >= cluster.local_to_welded.len() {
                return Err(WgMeshError::invalid_input(
                    "UV unwrap produced a vertex map entry outside the cluster vertex buffer",
                ));
            }
            if vertex.atlas_index < 0 {
                continue;
            }
            let atlas_index = vertex.atlas_index as u32;
            if atlas_index >= atlas_count {
                return Err(WgMeshError::invalid_input(
                    "UV unwrap produced a vertex outside the packed atlas set",
                ));
            }
            twin.entry(cluster.local_to_welded[xref])
                .or_insert_with(|| normalize(vertex.uv, atlas_index));
        }
    }

    for (mesh, cluster) in meshes.iter().zip(&cluster_meshes) {
        let base = out.vmapping.len() as u32;
        // Cluster-local xref -> welded -> original input vertex.
        for vertex in &mesh.vertex_array {
            let xref = vertex.xref as usize;
            if xref >= cluster.local_to_welded.len() {
                return Err(WgMeshError::invalid_input(
                    "UV unwrap produced a vertex map entry outside the cluster vertex buffer",
                ));
            }
            let welded = cluster.local_to_welded[xref] as usize;
            // atlasIndex = -1 marks vertices of non-parameterizable faces and
            // failed charts; they stay aligned in the vertex array and their
            // faces are re-emitted point-collapsed below.
            let uv = if vertex.atlas_index >= 0 {
                normalize(vertex.uv, vertex.atlas_index as u32)
            } else {
                twin.get(&(welded as u32)).copied().unwrap_or([0.0, 0.0])
            };
            out.uvs.push(uv);
            out.vmapping.push(weld_origin[welded]);
            out.vertices.push(welded_vertices[welded]);
        }

        let face_count = cluster.face_ids.len();
        // Faces owned by a real (non-Invalid) chart are parameterized; every
        // other slot is a face xatlas ignored (zero area, degenerate or
        // zero-length edges) or put in a failed chart.
        let mut charted = vec![false; face_count];
        for chart in &mesh.chart_array {
            if matches!(chart.type_, ChartType::Invalid) {
                continue;
            }
            for &face in chart.face_array {
                if face as usize >= face_count {
                    return Err(WgMeshError::invalid_input(
                        "UV unwrap produced a chart face outside the cluster face buffer",
                    ));
                }
                charted[face as usize] = true;
            }
        }
        for (slot, &input_face) in cluster.face_ids.iter().enumerate() {
            let face = &mesh.index_array[slot * 3..slot * 3 + 3];
            if charted[slot] {
                face_slots[input_face as usize] = [base + face[0], base + face[1], base + face[2]];
                continue;
            }
            // Keep the face, UV-COLLAPSED onto one UV: a charted twin at the
            // same position when one exists, (0, 0) otherwise (reference
            // the reference behavior: "uncharted faces kept with point-collapsed UVs").
            // Fresh atlas vertices are emitted so the collapse cannot stretch
            // any chart's UVs.
            //
            // Resolve through `mesh.vertex_array[..].xref`: for a face ignored
            // by AddMesh the index array holds compacted INVALID-GEOMETRY
            // indices, not cluster-local indices (xatlas buildOutputMeshes
            // writes `InvalidMeshGeometry::indices` directly). Treating them as
            // cluster-local silently moves the face to unrelated vertices.
            let mut welded_corners = [0_usize; 3];
            for (corner, &output_vertex) in face.iter().enumerate() {
                let Some(vertex) = mesh.vertex_array.get(output_vertex as usize) else {
                    return Err(WgMeshError::invalid_input(
                        "UV unwrap produced an uncharted atlas index outside the vertex array",
                    ));
                };
                let xref = vertex.xref as usize;
                if xref >= cluster.local_to_welded.len() {
                    return Err(WgMeshError::invalid_input(
                        "UV unwrap produced a vertex map entry outside the cluster vertex buffer",
                    ));
                }
                welded_corners[corner] = cluster.local_to_welded[xref] as usize;
            }
            let mut collapsed = [0.0_f32, 0.0];
            for &welded in &welded_corners {
                if let Some(uv) = twin.get(&(welded as u32)) {
                    collapsed = *uv;
                    break;
                }
            }
            let mut collapsed_indices = [0_u32; 3];
            for (corner, welded) in welded_corners.into_iter().enumerate() {
                collapsed_indices[corner] = out.vmapping.len() as u32;
                out.uvs.push(collapsed);
                out.vmapping.push(weld_origin[welded]);
                out.vertices.push(welded_vertices[welded]);
            }
            face_slots[input_face as usize] = collapsed_indices;
            out.uncharted_face_count += 1;
        }
    }

    // Clusters without an xatlas-acceptable face were never added to xatlas;
    // emit every face with its original positions and a collapsed UV exactly
    // like an uncharted face (twin UV when a charted copy exists at the same
    // welded position, (0, 0) otherwise).
    for cluster in uncharted_clusters {
        for &input_face in cluster {
            let base_face = input_face as usize * 3;
            let mut collapsed = [0.0_f32, 0.0];
            for corner in 0..3 {
                let welded = welded_faces[base_face + corner];
                if let Some(uv) = twin.get(&welded) {
                    collapsed = *uv;
                    break;
                }
            }
            let mut collapsed_indices = [0_u32; 3];
            for corner in 0..3 {
                let welded = welded_faces[base_face + corner] as usize;
                collapsed_indices[corner] = out.vmapping.len() as u32;
                out.uvs.push(collapsed);
                out.vmapping.push(weld_origin[welded]);
                out.vertices.push(welded_vertices[welded]);
            }
            face_slots[input_face as usize] = collapsed_indices;
            out.uncharted_face_count += 1;
        }
    }

    // Assemble triangles in input face order (deterministic provenance) and
    // verify that the clusters covered every input face exactly once.
    out.indices.reserve(input_face_count * 3);
    for (face_index, slot) in face_slots.into_iter().enumerate() {
        if slot[0] == u32::MAX {
            return Err(WgMeshError::invalid_input(
                "UV unwrap lost an input face during cluster assembly",
            ));
        }
        out.indices.extend_from_slice(&slot);
        out.face_ids.push(face_index as u32);
    }

    validate_uv_atlas(&out, input_face_count)?;
    if stage_time {
        eprintln!(
            "[stage]       uv assemble: {:.2}s ({} atlas verts, {} triangles)",
            t_assemble.elapsed().as_secs_f64(),
            out.uvs.len(),
            out.indices.len() / 3
        );
    }
    Ok(out)
}

/// Maps an xatlas `AddMeshError` to an explicit `XatlasError` diagnostic.
///
/// `AddMeshError` does not implement `std::error::Error`, so the dependency
/// variant is translated into a stable backend message instead of inventing a
/// source chain; the returned error has no `source()`.
fn map_add_mesh_error(error: xatlas_rs_v2::AddMeshError) -> WgMeshError {
    // xatlas failures are backend errors, not caller validation:
    // preserve them as `XatlasError` (spec 4.4).
    WgMeshError::XatlasError(ErrorDetail::new(match error {
        xatlas_rs_v2::AddMeshError::IndexOutOfRange => {
            "UV unwrap rejected a face index outside the vertex buffer (xatlas)".to_owned()
        }
        xatlas_rs_v2::AddMeshError::InvalidIndexCount => {
            "UV unwrap needs a triangle index count divisible by 3 (xatlas)".to_owned()
        }
        xatlas_rs_v2::AddMeshError::InvalidFaceVertexCount => {
            "UV unwrap rejected an invalid face vertex count (xatlas)".to_owned()
        }
        xatlas_rs_v2::AddMeshError::Error => "xatlas failed to accept the mesh".to_owned(),
    }))
}

/// Normalize a robust-extension texel UV into the `[0, 1]^2` frame.
///
/// Unlike the reference-compatible `xatlas_safe::normalize_uv` (which divides by
/// positive atlas dimensions and never clamps), the robust path clamps both
/// axes to `[0, 1]` as part of its documented contract. On the multi-atlas
/// fallback the per-atlas frames are stacked vertically and the combined V is
/// clamped to `[0, 1]`.
fn normalize_robust_uv(
    uv: [f32; 2],
    atlas_index: u32,
    width_f: f32,
    height_f: f32,
    atlas_count_f: f32,
    clusters_fell_back: bool,
) -> [f32; 2] {
    let u = (uv[0] / width_f).clamp(0.0, 1.0);
    let v = (uv[1] / height_f).clamp(0.0, 1.0);
    if clusters_fell_back {
        [
            u,
            ((v + atlas_index as f32) / atlas_count_f).clamp(0.0, 1.0),
        ]
    } else {
        [u, v]
    }
}

/// Shared output invariants of [`uv_unwrap_robust`]: exactly one output triangle per
/// input face, indices in range, and finite UVs.
fn validate_uv_atlas(atlas: &UvAtlas, input_face_count: usize) -> Result<()> {
    if atlas.indices.len() != input_face_count * 3 || atlas.face_ids.len() != input_face_count {
        return Err(WgMeshError::invalid_input(
            "UV unwrap did not preserve the input face count",
        ));
    }
    for &index in &atlas.indices {
        if index as usize >= atlas.vmapping.len() {
            return Err(WgMeshError::invalid_input(
                "UV unwrap produced an atlas index outside the atlas vertex buffer",
            ));
        }
    }
    for uv in &atlas.uvs {
        if uv.iter().any(|c| !c.is_finite()) {
            return Err(WgMeshError::invalid_input(
                "UV unwrap produced a non-finite UV",
            ));
        }
    }
    Ok(())
}

/// Validate the shared index/vertex input of the vertex-normal helpers.
fn validate_vertex_normal_input(
    vertices: &[[f32; 3]],
    indices: &[u32],
    function_name: &str,
) -> Result<()> {
    if !indices.len().is_multiple_of(3) {
        return Err(WgMeshError::invalid_input(format!(
            "{function_name} requires an index count divisible by 3, got {}",
            indices.len()
        )));
    }
    if let Some(&index) = indices
        .iter()
        .find(|&&index| index as usize >= vertices.len())
    {
        return Err(WgMeshError::invalid_input(format!(
            "{function_name} rejected index {index} outside the {}-vertex buffer",
            vertices.len()
        )));
    }
    if let Some((vertex_index, _)) = vertices
        .iter()
        .enumerate()
        .find(|(_, vertex)| vertex.iter().any(|component| !component.is_finite()))
    {
        return Err(WgMeshError::invalid_input(format!(
            "{function_name} rejected non-finite vertex {vertex_index}"
        )));
    }
    Ok(())
}

/// Area-weighted vertex normals (reference `mesh.compute_vertex_normals()` +
/// `normals = mesh.read_vertex_normals()[vmaps]`):
/// each face accumulates its unnormalized cross-product normal
/// (`2 * area * face_normal`) onto its three vertices and the sums are
/// normalized. Degenerate faces contribute zero; a vertex touched only by
/// degenerate faces gets a zero normal. Deterministic (face order
/// summation, matching the reference accumulation order).
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] when `indices.len()` is not a
/// multiple of 3, an index is outside `vertices`, or a vertex component is
/// non-finite. Empty input (`vertices` and/or `indices` empty) is valid and
/// returns one zero normal per vertex.
///
/// # Examples
///
/// ```
/// use wgmesh_uv::area_weighted_vertex_normals;
///
/// let normals = area_weighted_vertex_normals(
///     &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
///     &[0, 1, 2],
/// )?;
/// assert_eq!(normals, [[0.0, 0.0, 1.0]; 3]);
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
pub fn area_weighted_vertex_normals(
    vertices: &[[f32; 3]],
    indices: &[u32],
) -> Result<Vec<[f32; 3]>> {
    validate_vertex_normal_input(vertices, indices, "area_weighted_vertex_normals")?;
    let mut normals = vec![[0.0_f32; 3]; vertices.len()];
    for face in indices.as_chunks::<3>().0 {
        let (a, b, c) = (
            vertices[face[0] as usize],
            vertices[face[1] as usize],
            vertices[face[2] as usize],
        );
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        for &vertex_index in face {
            let normal = &mut normals[vertex_index as usize];
            normal[0] += cross[0];
            normal[1] += cross[1];
            normal[2] += cross[2];
        }
    }
    for normal in &mut normals {
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if length > 0.0 && length.is_finite() {
            *normal = [normal[0] / length, normal[1] / length, normal[2] / length];
        } else {
            *normal = [0.0; 3];
        }
    }
    Ok(normals)
}

/// Area-weighted vertex normals computed on POSITION-WELDED topology, then
/// scattered back to every input vertex copy.
///
/// `area_weighted_vertex_normals` averages per input index. After
/// `repair_non_manifold_edges` the same position can exist as several index
/// copies belonging to different sheets; the atlas re-welds those positions
/// for charting (`UvAtlas::vmapping` maps every copy onto one representative),
/// so a per-copy normal would attach the representative copy's sheet normal
/// to every chart at that position. Welding first makes the normal a property
/// of the position, which is what the unwrapped atlas actually samples.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] when `indices.len()` is not a
/// multiple of 3, an index is outside `vertices`, or a vertex component is
/// non-finite. Empty input is valid and returns one zero normal per vertex.
///
/// # Examples
///
/// Duplicate positions share the normal of the welded position:
///
/// ```
/// use wgmesh_uv::welded_vertex_normals;
///
/// let vertices = [
///     [0.0, 0.0, 0.0],
///     [1.0, 0.0, 0.0],
///     [0.0, 1.0, 0.0],
///     [0.0, 0.0, 0.0],
/// ];
/// let normals = welded_vertex_normals(&vertices, &[0, 1, 2])?;
/// assert_eq!(normals, [[0.0, 0.0, 1.0]; 4]);
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
pub fn welded_vertex_normals(vertices: &[[f32; 3]], indices: &[u32]) -> Result<Vec<[f32; 3]>> {
    validate_vertex_normal_input(vertices, indices, "welded_vertex_normals")?;
    let mut position_to_weld: FxHashMap<[u32; 3], u32> = FxHashMap::default();
    let mut weld_of: Vec<u32> = Vec::with_capacity(vertices.len());
    let mut weld_positions: Vec<[f32; 3]> = Vec::new();
    for &vertex in vertices {
        let key = [
            vertex[0].to_bits(),
            vertex[1].to_bits(),
            vertex[2].to_bits(),
        ];
        let id = *position_to_weld.entry(key).or_insert_with(|| {
            let id = weld_positions.len() as u32;
            weld_positions.push(vertex);
            id
        });
        weld_of.push(id);
    }
    let mut weld_normals = vec![[0.0_f32; 3]; weld_positions.len()];
    for face in indices.as_chunks::<3>().0 {
        let (a, b, c) = (face[0] as usize, face[1] as usize, face[2] as usize);
        let wa = weld_of[a] as usize;
        let wb = weld_of[b] as usize;
        let wc = weld_of[c] as usize;
        let pa = weld_positions[wa];
        let pb = weld_positions[wb];
        let pc = weld_positions[wc];
        let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        for welded in [wa, wb, wc] {
            let normal = &mut weld_normals[welded];
            normal[0] += cross[0];
            normal[1] += cross[1];
            normal[2] += cross[2];
        }
    }
    for normal in &mut weld_normals {
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if length > 0.0 && length.is_finite() {
            *normal = [normal[0] / length, normal[1] / length, normal[2] / length];
        } else {
            *normal = [0.0; 3];
        }
    }
    Ok(weld_of
        .iter()
        .map(|&welded| weld_normals[welded as usize])
        .collect())
}

#[cfg(test)]
mod tests;
