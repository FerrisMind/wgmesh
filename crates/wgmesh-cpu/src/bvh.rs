//! CPU triangle BVH for closest-point queries (remesh/bake foundation).
//!
//! Reference behavior:
//!
//! * The reference pipeline builds a BVH over the cleaned
//!   `(vertices, faces)` mesh with the reference BVH right
//!   after `fill_holes` and before either post-process branch.
//! * It queries the tree with
//!   `bvh.unsigned_distance(valid_pos, return_uvw=True)`. The returned
//!   `(distance, face_id, uvw)` triple is consumed as
//!   `orig_tri_verts = vertices[faces[face_id.long()]]` followed by
//!   `valid_pos = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)`, i.e.
//!   `uvw` holds the barycentric weights of the hit triangle's vertices
//!   `(v0, v1, v2)` and sums to 1.
//!
//! This module provides that primitive on CPU for the TR0 foundation (used by
//! TR1 narrow-band remeshing and TR3 bake snap-back):
//!
//! * [`MeshBvh::build`] from the same flat `(vertices, faces)` buffers the
//!   rest of `geometry::mesh_ops` uses (zero-copy: the tree borrows them).
//! * [`MeshBvh::closest_point`] -> [`ClosestPoint`]
//!   (`tri_id`, `uvw`, `position`, `unsigned_distance`), plus the batched
//!   [`MeshBvh::closest_points`].
//!
//! Scope and locked design notes:
//!
//! * The closest-point distance is UNSIGNED, like the reference
//!   `unsigned_distance` call. The narrow-band remesher defines its
//!   isosurface sign as `unsigned_distance - eps`; the explicit queries
//!   live in the `signed` submodule and follow the reference instead.
//! * Build is a median split on the largest centroid extent (leaf size 8).
//!   SAH is not needed: the reference tree is opaque and only the
//!   nearest-triangle semantics are observable, so this is the smallest
//!   faithful BVH.
//! * Queries are deterministic: split ties order by triangle id and equal
//!   distances return the lowest triangle id.
//!
//! Ray, unsigned-distance, and signed-distance queries:
//!
//! * [`MeshBvh::ray_trace`], [`MeshBvh::unsigned_distance`], and
//!   [`MeshBvh::signed_distance`] reproduce the observable semantics of the
//!   reference BVH kernels with deterministic
//!   WgMesh extensions documented in the `ray` and `signed` modules.
//! * WgMesh extensions (locked): equal-distance/equal-depth ties select the
//!   lower original face id (the reference uses traversal order); distance
//!   queries are unbounded (the reference caps at 1000 and returns a
//!   zero sentinel);
//!   RayStab uses an order-independent hash of the query point's `f32` bits
//!   for its Fibonacci-lattice offset instead of default-constructed PCG32;
//!   Watertight signed distance falls back to the closest triangle's unit
//!   normal, then to a positive sign, when no valid nearby normal exists
//!   (the reference divides by a zero weight and returns NaN).
//! * Ray queries validate their finite `origin + 1000 * direction` output
//!   range before traversal so a missed ray always has a finite position.
//! * UVW output uses the existing region-based `triangle_uvw` algorithm,
//!   so it matches [`MeshBvh::closest_point`] exactly, including degenerate
//!   triangle edge fallbacks.
//!
//! Conventions:
//!
//! * Vertices are a flat `[x0, y0, z0, x1, ...]` `f32` buffer; faces are
//!   zero-based `u32` triangles, 3 per face (same contract as
//!   `geometry::mesh_ops`).
//! * Build rejects malformed input with [`WgMeshError::InvalidInput`] instead
//!   of panicking: buffers whose lengths are not multiples of 3, empty
//!   meshes, out-of-range face indices, non-finite vertex coordinates, and
//!   more triangles than `u32` can address.
//! * Zero-area (degenerate) triangles are accepted; their closest point is
//!   well defined on the triangle edges.
//! * Query points MUST be finite: [`MeshBvh::closest_point`] /
//!   [`MeshBvh::closest_points`] assert the contract in every build profile
//!   instead of returning the internal sentinel triangle id.
//! * Extreme finite coordinates use an overflow-safe f64 closest-point path
//!   instead of producing NaN/`inf` or panicking. Infallible closest-point
//!   APIs saturate an unrepresentable distance at `f32::MAX`; fallible
//!   distance APIs reject it with [`WgMeshError::InvalidInput`].

use std::borrow::Cow;
use std::cmp::Ordering;

use rayon::prelude::*;
use wgmesh_core::Result;
use wgmesh_core::WgMeshError;

mod ray;
mod signed;

pub use ray::RayHit;
pub use signed::DistanceHit;
pub use wgmesh_core::SignedDistanceMode;

/// Triangles per BVH leaf: median splits stop once a node holds this many
/// (or fewer) triangles.
const MAX_LEAF_TRIANGLES: usize = 8;

/// Relative slack on the node-pruning bound. The AABB lower bound is
/// conservative in exact arithmetic; the slack keeps f32 rounding from
/// pruning a node that holds the true minimum.
const PRUNE_RELATIVE_SLACK: f32 = 1e-5;

/// Absolute companion of [`PRUNE_RELATIVE_SLACK`] (handles a zero best
/// distance, e.g a query point lying exactly on the surface).
const PRUNE_ABSOLUTE_SLACK: f32 = 1e-9;

/// Largest coordinate magnitude for which the f32 closest-point arithmetic
/// cannot overflow its squared/triple products. Queries involving larger
/// finite coordinates use the f64 path instead.
const SAFE_F32_COORDINATE: f32 = 1e8;

/// Result of a closest-point query against a [`MeshBvh`].
///
/// Mirrors the reference `bvh.unsigned_distance(point, return_uvw=True)`
/// triple plus the reconstructed surface position from the reference
/// pipeline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosestPoint {
    /// Zero-based triangle (face) index of the closest triangle.
    pub tri_id: u32,
    /// Barycentric weights for the hit triangle's vertices `(v0, v1, v2)`
    /// (sum to 1). `position == uvw[0] * v0 + uvw[1] * v1 + uvw[2] * v2`.
    pub uvw: [f32; 3],
    /// Closest point on the mesh surface.
    pub position: [f32; 3],
    /// Unsigned distance from the query point to `position`.
    pub unsigned_distance: f32,
}

/// Internal closest-point result retaining an f64 distance so extreme finite
/// inputs can be converted or rejected without turning into `inf`.
#[derive(Debug, Clone, Copy)]
struct ClosestQuery {
    tri_id: u32,
    uvw: [f32; 3],
    position: [f32; 3],
    unsigned_distance: f64,
}

impl ClosestQuery {
    /// Converts to the public result, saturating an unrepresentable distance
    /// at `f32::MAX` for the infallible closest-point APIs.
    fn into_closest_point(self) -> ClosestPoint {
        let distance = if self.unsigned_distance.is_finite() {
            self.unsigned_distance.min(f64::from(f32::MAX)) as f32
        } else {
            f32::MAX
        };
        ClosestPoint {
            tri_id: self.tri_id,
            uvw: self.uvw,
            position: self.position,
            unsigned_distance: distance,
        }
    }

    /// Returns the unsigned distance when it fits the finite f32 range.
    fn finite_distance(&self) -> Option<f32> {
        if self.unsigned_distance.is_finite() && self.unsigned_distance <= f64::from(f32::MAX) {
            Some(self.unsigned_distance as f32)
        } else {
            None
        }
    }
}

/// One BVH node. `count > 0` marks a leaf whose triangles live at
/// `tri_order[left..left + count]`; otherwise `left` / `right` are child node
/// indices.
#[derive(Debug, Clone, Copy)]
struct BvhNode {
    min: [f32; 3],
    max: [f32; 3],
    left: u32,
    right: u32,
    count: u32,
}

/// Owned BVH topology independent of the mesh buffers.
///
/// Builds once from the same flat buffers [`MeshBvh::build`] accepts and can
/// be borrowed by any number of [`MeshBvh::from_topology`] queries without
/// rebuilding the tree.
#[derive(Debug, Clone)]
pub struct MeshBvhTopology {
    nodes: Vec<BvhNode>,
    /// Triangle ids grouped by leaf; leaves index contiguous ranges.
    tri_order: Vec<u32>,
    /// Largest absolute vertex coordinate, used to select the overflow-safe
    /// f64 query path for extreme finite meshes.
    max_coordinate: f32,
}

impl MeshBvhTopology {
    /// Validates the buffers and builds the tree (same rules as
    /// [`MeshBvh::build`]).
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] for malformed buffers: lengths
    /// that are not multiples of 3, empty meshes, out-of-range face indices,
    /// non-finite vertex coordinates, or more triangles than `u32` can
    /// address.
    pub fn build(vertices: &[f32], faces: &[u32]) -> Result<Self> {
        if !vertices.len().is_multiple_of(3) {
            return Err(WgMeshError::invalid_input(
                "mesh bvh vertex buffer length must be a multiple of 3",
            ));
        }
        if !faces.len().is_multiple_of(3) {
            return Err(WgMeshError::invalid_input(
                "mesh bvh face buffer length must be a multiple of 3",
            ));
        }
        if vertices.is_empty() || faces.is_empty() {
            return Err(WgMeshError::invalid_input(
                "mesh bvh requires a non-empty mesh",
            ));
        }
        let vertex_count = vertices.len() / 3;
        for &index in faces {
            if index as usize >= vertex_count {
                return Err(WgMeshError::invalid_input(
                    "mesh bvh face index outside the vertex buffer",
                ));
            }
        }
        if vertices.iter().any(|value| !value.is_finite()) {
            return Err(WgMeshError::invalid_input(
                "mesh bvh requires finite vertex positions",
            ));
        }
        let triangle_count = faces.len() / 3;
        if triangle_count > u32::MAX as usize {
            return Err(WgMeshError::invalid_input(
                "mesh bvh triangle count exceeds u32 addressing",
            ));
        }

        let max_coordinate = vertices
            .iter()
            .fold(0.0f32, |maximum, &value| maximum.max(value.abs()));

        let mut centroids = Vec::with_capacity(triangle_count);
        for triangle in faces.as_chunks::<3>().0 {
            let a = vertex(vertices, triangle[0] as usize);
            let b = vertex(vertices, triangle[1] as usize);
            let c = vertex(vertices, triangle[2] as usize);
            centroids.push([
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ]);
        }

        let mut order: Vec<u32> = (0..triangle_count as u32).collect();
        let mut nodes = Vec::with_capacity(2 * triangle_count.div_ceil(MAX_LEAF_TRIANGLES));
        build_node(&mut nodes, &mut order, 0, &centroids, vertices, faces);
        Ok(Self {
            nodes,
            tri_order: order,
            max_coordinate,
        })
    }
}

/// Median-split triangle BVH over borrowed mesh buffers.
///
/// The tree stores only the node hierarchy, the triangle permutation and its
/// bounds; vertex/face data stays in the caller's buffers (zero-copy).
#[derive(Debug, Clone)]
pub struct MeshBvh<'a> {
    vertices: &'a [f32],
    faces: &'a [u32],
    nodes: Cow<'a, [BvhNode]>,
    tri_order: Cow<'a, [u32]>,
    max_coordinate: f32,
}

impl<'a> MeshBvh<'a> {
    /// Build the BVH over a flat `[x, y, z, ...]` vertex buffer and `u32`
    /// triangle indices.
    ///
    /// Matches the reference BVH construction in what it observes:
    /// nearest-triangle ids and
    /// barycentric coordinates.
    ///
    /// Errors (never panics) on malformed buffers; see the module docs.
    pub fn build(vertices: &'a [f32], faces: &'a [u32]) -> Result<Self> {
        let topology = MeshBvhTopology::build(vertices, faces)?;
        Ok(Self {
            vertices,
            faces,
            nodes: Cow::Owned(topology.nodes),
            tri_order: Cow::Owned(topology.tri_order),
            max_coordinate: topology.max_coordinate,
        })
    }

    /// Borrows the tree from a cached topology without rebuilding it.
    ///
    /// The topology must have been built from the same `vertices` and `faces`
    /// slices; no validation or tree construction runs here. At query time the
    /// cached leaf ranges index `tri_order`, its triangle ids index `faces` as
    /// flat triples, and face entries index `vertices` as flat triples.
    /// Passing a topology built from different data whose buffers still cover
    /// those indices returns wrong query results without an error.
    ///
    /// # Panics
    ///
    /// Query methods panic when a cached index points outside the supplied
    /// slices: `faces` must cover every cached triangle id as a flat triple,
    /// and a face vertex index must lie within `vertices` (which must hold at
    /// least `3 * index + 3` coordinates).
    pub fn from_topology(
        vertices: &'a [f32],
        faces: &'a [u32],
        topology: &'a MeshBvhTopology,
    ) -> Self {
        debug_assert!(
            vertices.len().is_multiple_of(3),
            "MeshBvh::from_topology requires a flat vertex buffer length multiple of 3"
        );
        debug_assert!(
            faces.len().is_multiple_of(3),
            "MeshBvh::from_topology requires a flat face buffer length multiple of 3"
        );
        debug_assert!(
            faces.len() >= topology.tri_order.len() * 3,
            "MeshBvh::from_topology faces buffer is shorter than the cached topology"
        );
        debug_assert!(
            topology
                .tri_order
                .iter()
                .all(|&tri_id| (tri_id as usize) < faces.len() / 3),
            "MeshBvh::from_topology cached triangle id indexes past faces"
        );
        debug_assert!(
            faces
                .as_chunks::<3>()
                .0
                .iter()
                .take(topology.tri_order.len())
                .all(|face| face
                    .iter()
                    .all(|&index| (index as usize) < vertices.len() / 3)),
            "MeshBvh::from_topology face vertex index indexes past vertices"
        );
        Self {
            vertices,
            faces,
            nodes: Cow::Borrowed(&topology.nodes),
            tri_order: Cow::Borrowed(&topology.tri_order),
            max_coordinate: topology.max_coordinate,
        }
    }

    /// Closest point on the mesh to `point`.
    ///
    /// Returns the hit triangle id, its barycentric `uvw`, the surface
    /// position and the unsigned distance — the data the reference
    /// `unsigned_distance(..., return_uvw=True)` call exposes.
    ///
    /// # Contract
    ///
    /// `point` must be finite. The contract is enforced with an assertion in
    /// every build profile: a non-finite query has no meaningful nearest
    /// triangle and would otherwise return the internal sentinel triangle
    /// id. Every in-tree caller validates its positions (remesh checks the
    /// input vertices; the bake path interpolates validated atlas vertices).
    ///
    /// Extreme finite coordinates are evaluated in f64 instead of producing
    /// NaN or panicking. If the closest distance is larger than `f32::MAX`
    /// and therefore not representable, `unsigned_distance` saturates at
    /// `f32::MAX`; the fallible distance APIs report that case as
    /// [`WgMeshError::InvalidInput`] instead.
    ///
    /// # Panics
    ///
    /// Panics when `point` contains a non-finite component.
    pub fn closest_point(&self, point: [f32; 3]) -> ClosestPoint {
        let mut stack = Vec::with_capacity(64);
        self.query(point, None, &mut stack)
            .expect("unlimited query yields a hit")
            .into_closest_point()
    }

    /// Batched [`Self::closest_point`]: one result per input point, in input
    /// order. Every point must satisfy the same finite-input contract and
    /// extreme-coordinate saturation rule.
    ///
    /// # Panics
    ///
    /// Panics when any point contains a non-finite component.
    pub fn closest_points(&self, points: &[[f32; 3]]) -> Vec<ClosestPoint> {
        points
            .par_iter()
            .map_init(Vec::new, |stack, &point| {
                self.query(point, None, stack)
                    .expect("unlimited query yields a hit")
                    .into_closest_point()
            })
            .collect()
    }

    /// Batched closest-point query with an upper distance cutoff.
    ///
    /// Returns `Some(ClosestPoint)` with the exact nearest triangle when the
    /// nearest surface point lies within `max_distance` (inclusive), and
    /// `None` when no triangle is within that radius. Nodes whose AABB lower
    /// bound already exceeds the cutoff are pruned without descending; this
    /// makes narrow-band distance tests on ambient grid samples cheap.
    ///
    /// `max_distance` must be finite and non-negative; points must be finite.
    /// The cutoff and extreme finite coordinates are compared in f64, so a
    /// cutoff at or near `f32::MAX` remains meaningful.
    ///
    /// # Panics
    ///
    /// Panics when `max_distance` is negative or non-finite, or when any point
    /// contains a non-finite component.
    pub fn closest_points_within(
        &self,
        points: &[[f32; 3]],
        max_distance: f32,
    ) -> Vec<Option<ClosestPoint>> {
        assert!(
            max_distance.is_finite() && max_distance >= 0.0,
            "MeshBvh::closest_points_within requires a finite non-negative cutoff, got {max_distance}"
        );
        let max_distance = f64::from(max_distance);
        let cutoff_sq = max_distance * max_distance;
        points
            .par_iter()
            .map_init(Vec::new, |stack, &point| {
                self.query(point, Some(cutoff_sq), stack)
                    .map(ClosestQuery::into_closest_point)
            })
            .collect()
    }

    fn query(
        &self,
        point: [f32; 3],
        cutoff_sq: Option<f64>,
        stack: &mut Vec<u32>,
    ) -> Option<ClosestQuery> {
        assert!(
            point.iter().all(|value| value.is_finite()),
            "MeshBvh::closest_point requires a finite query point, got {point:?}"
        );
        let point_is_safe = point.iter().all(|value| value.abs() <= SAFE_F32_COORDINATE);
        if self.max_coordinate <= SAFE_F32_COORDINATE && point_is_safe {
            self.query_f32(point, cutoff_sq, stack)
        } else {
            self.query_f64(point, cutoff_sq, stack)
        }
    }

    fn query_f32(
        &self,
        point: [f32; 3],
        cutoff_sq: Option<f64>,
        stack: &mut Vec<u32>,
    ) -> Option<ClosestQuery> {
        stack.clear();
        stack.push(0);

        let mut best_distance_sq = f32::INFINITY;
        let mut best_tri_id = u32::MAX;
        let mut best_position = [0.0; 3];
        let mut best_uvw = [0.0; 3];

        let prune_limit_for = |best_distance_sq: f32| -> f32 {
            let mut limit = best_distance_sq * (1.0 + PRUNE_RELATIVE_SLACK) + PRUNE_ABSOLUTE_SLACK;
            if let Some(cutoff_sq) = cutoff_sq {
                let cutoff_limit = if cutoff_sq >= f64::from(f32::MAX) {
                    f32::INFINITY
                } else {
                    let cutoff_sq = cutoff_sq as f32;
                    cutoff_sq * (1.0 + PRUNE_RELATIVE_SLACK) + PRUNE_ABSOLUTE_SLACK
                };
                limit = limit.min(cutoff_limit);
            }
            limit
        };

        while let Some(node_index) = stack.pop() {
            let node = self.nodes[node_index as usize];
            let node_distance_sq = aabb_distance_sq(point, node.min, node.max);
            if node_distance_sq > prune_limit_for(best_distance_sq) {
                continue;
            }
            if node.count > 0 {
                let start = node.left as usize;
                let end = start + node.count as usize;
                for &tri_id in &self.tri_order[start..end] {
                    let base = tri_id as usize * 3;
                    let a = vertex(self.vertices, self.faces[base] as usize);
                    let b = vertex(self.vertices, self.faces[base + 1] as usize);
                    let c = vertex(self.vertices, self.faces[base + 2] as usize);
                    let (position, uvw) = closest_point_on_triangle(point, a, b, c);
                    let candidate_distance_sq = dist_sq(point, position);
                    if candidate_distance_sq < best_distance_sq
                        || (candidate_distance_sq == best_distance_sq && tri_id < best_tri_id)
                    {
                        best_distance_sq = candidate_distance_sq;
                        best_tri_id = tri_id;
                        best_position = position;
                        best_uvw = uvw;
                    }
                }
            } else {
                // Visit the nearer child first so `best_distance_sq` shrinks
                // early and the far child gets pruned. The query result is
                // order-independent: the distance/triangle-id tie-break still
                // selects the exact minimum.
                let left = node.left;
                let right = node.right;
                let left_node = self.nodes[left as usize];
                let right_node = self.nodes[right as usize];
                let left_distance_sq = aabb_distance_sq(point, left_node.min, left_node.max);
                let right_distance_sq = aabb_distance_sq(point, right_node.min, right_node.max);
                let limit = prune_limit_for(best_distance_sq);
                if left_distance_sq <= right_distance_sq {
                    if right_distance_sq <= limit {
                        stack.push(right);
                    }
                    if left_distance_sq <= limit {
                        stack.push(left);
                    }
                } else {
                    if left_distance_sq <= limit {
                        stack.push(left);
                    }
                    if right_distance_sq <= limit {
                        stack.push(right);
                    }
                }
            }
        }

        if best_tri_id == u32::MAX {
            return None;
        }
        if let Some(cutoff_sq) = cutoff_sq
            && f64::from(best_distance_sq) > cutoff_sq
        {
            return None;
        }
        debug_assert_ne!(best_tri_id, u32::MAX, "a built mesh bvh has a hit");
        let unsigned_distance = f64::from(best_distance_sq.sqrt());
        Some(ClosestQuery {
            tri_id: best_tri_id,
            uvw: best_uvw,
            position: best_position,
            unsigned_distance,
        })
    }

    /// Overflow-safe f64 traversal for extreme finite coordinates.
    fn query_f64(
        &self,
        point: [f32; 3],
        cutoff_sq: Option<f64>,
        stack: &mut Vec<u32>,
    ) -> Option<ClosestQuery> {
        stack.clear();
        stack.push(0);

        let query_point = f64_point(point);
        let mut best_distance_sq = f64::INFINITY;
        let mut best_tri_id = u32::MAX;
        let mut best_position = [0.0f64; 3];
        let mut best_uvw = [0.0f64; 3];

        let prune_limit_for = |best_distance_sq: f64| -> f64 {
            let mut limit = best_distance_sq * (1.0 + f64::from(PRUNE_RELATIVE_SLACK))
                + f64::from(PRUNE_ABSOLUTE_SLACK);
            if let Some(cutoff_sq) = cutoff_sq {
                limit = limit.min(
                    cutoff_sq * (1.0 + f64::from(PRUNE_RELATIVE_SLACK))
                        + f64::from(PRUNE_ABSOLUTE_SLACK),
                );
            }
            limit
        };

        while let Some(node_index) = stack.pop() {
            let node = self.nodes[node_index as usize];
            let node_distance_sq = aabb_distance_sq_f64(query_point, node.min, node.max);
            if node_distance_sq > prune_limit_for(best_distance_sq) {
                continue;
            }
            if node.count > 0 {
                let start = node.left as usize;
                let end = start + node.count as usize;
                for &tri_id in &self.tri_order[start..end] {
                    let base = tri_id as usize * 3;
                    let a = f64_point(vertex(self.vertices, self.faces[base] as usize));
                    let b = f64_point(vertex(self.vertices, self.faces[base + 1] as usize));
                    let c = f64_point(vertex(self.vertices, self.faces[base + 2] as usize));
                    let (position, uvw) = closest_point_on_triangle_f64(query_point, a, b, c);
                    let candidate_distance_sq = dist_sq_f64(query_point, position);
                    if candidate_distance_sq < best_distance_sq
                        || (candidate_distance_sq == best_distance_sq && tri_id < best_tri_id)
                    {
                        best_distance_sq = candidate_distance_sq;
                        best_tri_id = tri_id;
                        best_position = position;
                        best_uvw = uvw;
                    }
                }
            } else {
                let left = node.left;
                let right = node.right;
                let left_node = self.nodes[left as usize];
                let right_node = self.nodes[right as usize];
                let left_distance_sq =
                    aabb_distance_sq_f64(query_point, left_node.min, left_node.max);
                let right_distance_sq =
                    aabb_distance_sq_f64(query_point, right_node.min, right_node.max);
                let limit = prune_limit_for(best_distance_sq);
                if left_distance_sq <= right_distance_sq {
                    if right_distance_sq <= limit {
                        stack.push(right);
                    }
                    if left_distance_sq <= limit {
                        stack.push(left);
                    }
                } else {
                    if left_distance_sq <= limit {
                        stack.push(left);
                    }
                    if right_distance_sq <= limit {
                        stack.push(right);
                    }
                }
            }
        }

        if best_tri_id == u32::MAX {
            return None;
        }
        if let Some(cutoff_sq) = cutoff_sq
            && best_distance_sq > cutoff_sq
        {
            return None;
        }
        Some(ClosestQuery {
            tri_id: best_tri_id,
            uvw: best_uvw.map(finite_f32),
            position: best_position.map(finite_f32),
            unsigned_distance: best_distance_sq.sqrt(),
        })
    }
}

/// Recursively split `order[offset..offset + order.len()]` into a median-split
/// subtree and return the node index. `offset` is the slice's position in the
/// full triangle order, stored by leaves.
fn build_node(
    nodes: &mut Vec<BvhNode>,
    order: &mut [u32],
    offset: usize,
    centroids: &[[f32; 3]],
    vertices: &[f32],
    faces: &[u32],
) -> u32 {
    let count = order.len();

    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for &tri_id in order.iter() {
        let base = tri_id as usize * 3;
        for corner in 0..3 {
            let position = vertex(vertices, faces[base + corner] as usize);
            for axis in 0..3 {
                min[axis] = min[axis].min(position[axis]);
                max[axis] = max[axis].max(position[axis]);
            }
        }
    }

    let node_index = nodes.len() as u32;
    nodes.push(BvhNode {
        min,
        max,
        left: 0,
        right: 0,
        count: 0,
    });

    if count <= MAX_LEAF_TRIANGLES {
        let node = &mut nodes[node_index as usize];
        node.left = offset as u32;
        node.count = count as u32;
        return node_index;
    }

    let mut centroid_min = [f32::INFINITY; 3];
    let mut centroid_max = [f32::NEG_INFINITY; 3];
    for &tri_id in order.iter() {
        let centroid = centroids[tri_id as usize];
        for axis in 0..3 {
            centroid_min[axis] = centroid_min[axis].min(centroid[axis]);
            centroid_max[axis] = centroid_max[axis].max(centroid[axis]);
        }
    }
    let extent = [
        centroid_max[0] - centroid_min[0],
        centroid_max[1] - centroid_min[1],
        centroid_max[2] - centroid_min[2],
    ];
    // Largest centroid extent; stable x -> y -> z tie order.
    let axis = if extent[0] >= extent[1] && extent[0] >= extent[2] {
        0
    } else if extent[1] >= extent[2] {
        1
    } else {
        2
    };
    if extent[axis] <= 0.0 {
        // All centroids coincide: splitting cannot separate them, so stop.
        let node = &mut nodes[node_index as usize];
        node.left = offset as u32;
        node.count = count as u32;
        return node_index;
    }

    let mid = count / 2;
    order.select_nth_unstable_by(mid, |&a, &b| centroids_cmp(a, b, axis, centroids));
    let (left_order, right_order) = order.split_at_mut(mid);
    let left = build_node(nodes, left_order, offset, centroids, vertices, faces);
    let right = build_node(nodes, right_order, offset + mid, centroids, vertices, faces);

    let node = &mut nodes[node_index as usize];
    node.left = left;
    node.right = right;
    node_index
}

/// Total order on triangle centroids along `axis`: coordinate first, then
/// triangle id so the split is deterministic when centroids tie.
fn centroids_cmp(a: u32, b: u32, axis: usize, centroids: &[[f32; 3]]) -> Ordering {
    let left = centroids[a as usize][axis];
    let right = centroids[b as usize][axis];
    left.partial_cmp(&right)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.cmp(&b))
}

/// Squared distance from `point` to an axis-aligned box (0 inside).
fn aabb_distance_sq(point: [f32; 3], min: [f32; 3], max: [f32; 3]) -> f32 {
    let mut distance_sq = 0.0;
    for axis in 0..3 {
        let offset = if point[axis] < min[axis] {
            min[axis] - point[axis]
        } else if point[axis] > max[axis] {
            point[axis] - max[axis]
        } else {
            0.0
        };
        distance_sq += offset * offset;
    }
    distance_sq
}

/// Closest point on a triangle plus its barycentric weights for
/// `(a, b, c)`; the weights sum to 1 and reconstruct the returned position.
fn closest_point_on_triangle(
    point: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let uvw = triangle_uvw(point, a, b, c);
    let position = [
        uvw[0] * a[0] + uvw[1] * b[0] + uvw[2] * c[0],
        uvw[0] * a[1] + uvw[1] * b[1] + uvw[2] * c[1],
        uvw[0] * a[2] + uvw[1] * b[2] + uvw[2] * c[2],
    ];
    (position, uvw)
}

/// Barycentric weights of the closest point on triangle `(a, b, c)`.
///
/// Region-based closest-point-on-triangle test (vertex, edge, then interior
/// Voronoi regions), with the usual edge projection for zero-area triangles.
fn triangle_uvw(point: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(point, a);

    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }

    let bp = sub(point, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denominator = d1 - d3;
        let v = if denominator != 0.0 {
            d1 / denominator
        } else {
            0.0
        };
        return [1.0 - v, v, 0.0];
    }

    let cp = sub(point, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denominator = d2 - d6;
        let w = if denominator != 0.0 {
            d2 / denominator
        } else {
            0.0
        };
        return [1.0 - w, 0.0, w];
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denominator = (d4 - d3) + (d5 - d6);
        let w = if denominator != 0.0 {
            (d4 - d3) / denominator
        } else {
            0.0
        };
        return [0.0, 1.0 - w, w];
    }

    let denominator = va + vb + vc;
    if denominator > 0.0 && denominator.is_finite() {
        let inverse = 1.0 / denominator;
        let v = vb * inverse;
        let w = vc * inverse;
        return [1.0 - v - w, v, w];
    }

    // Degenerate (zero-area) triangle or overflow: fall back to its edges.
    degenerate_triangle_uvw(point, a, b, c)
}

/// Closest point over the three edges of a degenerate triangle.
fn degenerate_triangle_uvw(point: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let candidates = [
        edge_candidate(point, a, b, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        edge_candidate(point, b, c, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        edge_candidate(point, c, a, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ];
    let mut best = candidates[0];
    let mut best_distance_sq = dist_sq(point, best.0);
    for &candidate in &candidates[1..] {
        let candidate_distance_sq = dist_sq(point, candidate.0);
        if candidate_distance_sq < best_distance_sq {
            best = candidate;
            best_distance_sq = candidate_distance_sq;
        }
    }
    best.1
}

/// Closest point on segment `start..end` and the barycentric weights
/// interpolated between the segment's endpoint weights.
fn edge_candidate(
    point: [f32; 3],
    start: [f32; 3],
    end: [f32; 3],
    start_uvw: [f32; 3],
    end_uvw: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let direction = sub(end, start);
    let length_sq = dot(direction, direction);
    let t = if length_sq > 0.0 {
        (dot(sub(point, start), direction) / length_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let position = add(start, scale(direction, t));
    let uvw = [
        start_uvw[0] + (end_uvw[0] - start_uvw[0]) * t,
        start_uvw[1] + (end_uvw[1] - start_uvw[1]) * t,
        start_uvw[2] + (end_uvw[2] - start_uvw[2]) * t,
    ];
    (position, uvw)
}

/// Flat-buffer vertex accessor (`index` is a vertex index, not a coordinate
/// offset).
fn vertex(vertices: &[f32], index: usize) -> [f32; 3] {
    let base = index * 3;
    [vertices[base], vertices[base + 1], vertices[base + 2]]
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(vector: [f32; 3], factor: f32) -> [f32; 3] {
    [vector[0] * factor, vector[1] * factor, vector[2] * factor]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let difference = sub(a, b);
    dot(difference, difference)
}

fn f64_point(point: [f32; 3]) -> [f64; 3] {
    [
        f64::from(point[0]),
        f64::from(point[1]),
        f64::from(point[2]),
    ]
}

/// Converts an f64 result back to finite f32, saturating at the representable
/// range instead of producing `inf` or `NaN`.
fn finite_f32(value: f64) -> f32 {
    if value.is_nan() {
        return 0.0;
    }
    if value >= f64::from(f32::MAX) {
        f32::MAX
    } else if value <= f64::from(f32::MIN) {
        f32::MIN
    } else {
        value as f32
    }
}

/// Squared distance from a point to an axis-aligned box in f64.
fn aabb_distance_sq_f64(point: [f64; 3], min: [f32; 3], max: [f32; 3]) -> f64 {
    let mut distance_sq = 0.0;
    for axis in 0..3 {
        let minimum = f64::from(min[axis]);
        let maximum = f64::from(max[axis]);
        let offset = if point[axis] < minimum {
            minimum - point[axis]
        } else if point[axis] > maximum {
            point[axis] - maximum
        } else {
            0.0
        };
        distance_sq += offset * offset;
    }
    distance_sq
}

fn closest_point_on_triangle_f64(
    point: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let uvw = triangle_uvw_f64(point, a, b, c);
    let position = [
        uvw[0] * a[0] + uvw[1] * b[0] + uvw[2] * c[0],
        uvw[0] * a[1] + uvw[1] * b[1] + uvw[2] * c[1],
        uvw[0] * a[2] + uvw[1] * b[2] + uvw[2] * c[2],
    ];
    (position, uvw)
}

/// f64 mirror of [`triangle_uvw`]; f64 cannot overflow for any finite f32
/// input range.
fn triangle_uvw_f64(point: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let ab = sub_f64(b, a);
    let ac = sub_f64(c, a);
    let ap = sub_f64(point, a);

    let d1 = dot_f64(ab, ap);
    let d2 = dot_f64(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }

    let bp = sub_f64(point, b);
    let d3 = dot_f64(ab, bp);
    let d4 = dot_f64(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denominator = d1 - d3;
        let v = if denominator != 0.0 {
            d1 / denominator
        } else {
            0.0
        };
        return [1.0 - v, v, 0.0];
    }

    let cp = sub_f64(point, c);
    let d5 = dot_f64(ab, cp);
    let d6 = dot_f64(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denominator = d2 - d6;
        let w = if denominator != 0.0 {
            d2 / denominator
        } else {
            0.0
        };
        return [1.0 - w, 0.0, w];
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denominator = (d4 - d3) + (d5 - d6);
        let w = if denominator != 0.0 {
            (d4 - d3) / denominator
        } else {
            0.0
        };
        return [0.0, 1.0 - w, w];
    }

    let denominator = va + vb + vc;
    if denominator > 0.0 && denominator.is_finite() {
        let inverse = 1.0 / denominator;
        let v = vb * inverse;
        let w = vc * inverse;
        return [1.0 - v - w, v, w];
    }

    degenerate_triangle_uvw_f64(point, a, b, c)
}

fn degenerate_triangle_uvw_f64(point: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let candidates = [
        edge_candidate_f64(point, a, b, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        edge_candidate_f64(point, b, c, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        edge_candidate_f64(point, c, a, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ];
    let mut best = candidates[0];
    let mut best_distance_sq = dist_sq_f64(point, best.0);
    for &candidate in &candidates[1..] {
        let candidate_distance_sq = dist_sq_f64(point, candidate.0);
        if candidate_distance_sq < best_distance_sq {
            best = candidate;
            best_distance_sq = candidate_distance_sq;
        }
    }
    best.1
}

fn edge_candidate_f64(
    point: [f64; 3],
    start: [f64; 3],
    end: [f64; 3],
    start_uvw: [f64; 3],
    end_uvw: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let direction = sub_f64(end, start);
    let length_sq = dot_f64(direction, direction);
    let t = if length_sq > 0.0 && length_sq.is_finite() {
        (dot_f64(sub_f64(point, start), direction) / length_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let position = add_f64(start, scale_f64(direction, t));
    let uvw = [
        start_uvw[0] + (end_uvw[0] - start_uvw[0]) * t,
        start_uvw[1] + (end_uvw[1] - start_uvw[1]) * t,
        start_uvw[2] + (end_uvw[2] - start_uvw[2]) * t,
    ];
    (position, uvw)
}

fn add_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale_f64(vector: [f64; 3], factor: f64) -> [f64; 3] {
    [vector[0] * factor, vector[1] * factor, vector[2] * factor]
}

fn dot_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dist_sq_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    let difference = sub_f64(a, b);
    dot_f64(difference, difference)
}

#[cfg(test)]
mod tests;
