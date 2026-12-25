//! CPU ray tracing against the [`MeshBvh`] tree.
//!
//! Semantics follow the reference BVH behavior with the locked WgMesh
//! extensions:
//!
//! * Triangle intersection is two-sided Möller using `safe_divide` with
//!   epsilon `1e-6`; a rejected intersection carries the sentinel `t = 1e6`.
//! * A ray hits only when `0 <= t < 1000.0` (strict). Equal-`t` ties select
//!   the lower original face id, lexicographically `(t, face_id)`, even when
//!   that face is visited later. Traversal pushes both children in fixed
//!   order whenever their slab entry is `<= best_t` (equality allowed), so a
//!   node whose entry equals the current best hit is never pruned.
//! * The AABB slab test branches explicitly on `direction == 0.0` and
//!   requires the origin to lie inside that slab; it never forms `0 * inf`
//!   or a NaN interval.
//! * Misses return the reference sentinel: `face_id = None`, `depth = 1000.0`,
//!   `position = origin + 1000.0 * direction`.
//! * Inputs are validated before traversal: equal origin/direction lengths,
//!   finite origins and directions, non-zero directions, and a finite
//!   `origin + 1000 * direction` output range on every axis (checked in both
//!   `f64` and `f32` so hits and misses always produce finite positions).
//!
//! [`MeshBvh`]: super::MeshBvh

use rayon::prelude::*;
use wgmesh_core::{Result, WgMeshError};

use super::{MeshBvh, add, cross, dot, scale, sub, vertex};

/// Maximum distance (exclusive) of a hit; the reference limit.
pub(super) const MAX_RAY_DISTANCE: f32 = 1000.0;

/// Depth reported for a missed ray.
const RAY_MISS_DEPTH: f32 = MAX_RAY_DISTANCE;

/// `t` returned by the reference triangle test for a rejected intersection.
const REJECTED_RAY_T: f32 = 1e6;

/// Absolute `f64` bound on the `f32` expression
/// `abs(origin) + 1000 * abs(direction)`.
const MAX_OUTPUT_BOUND: f64 = f32::MAX as f64;

/// Result of a ray query against a [`MeshBvh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// Intersection position `origin + depth * direction`. On a miss this is
    /// the reference sentinel `origin + 1000.0 * direction`.
    pub position: [f32; 3],
    /// Original face id of the closest hit in `0 <= depth < 1000`, or `None`
    /// when the ray missed.
    pub face_id: Option<u32>,
    /// Hit distance along `direction` (not normalized), or `1000.0` on a
    /// miss.
    pub depth: f32,
}

impl<'a> MeshBvh<'a> {
    /// Trace rays from `origins` along `directions`, returning one
    /// [`RayHit`] per ray in input order.
    ///
    /// `origins` and `directions` must have equal lengths, every origin and
    /// direction must be finite, no direction may be zero, and every axis
    /// must satisfy the finite-output bound
    /// `abs(origin) + 1000 * abs(direction) <= f32::MAX`.
    ///
    /// An empty slice pair returns an empty `Vec` without error. Errors are
    /// reported as [`WgMeshError::InvalidInput`] before any ray is traced.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] for mismatched slice lengths,
    /// non-finite inputs, zero directions, or an origin/direction pair whose
    /// 1000-unit miss position (or any shorter hit position) would overflow
    /// the finite `f32` range.
    pub fn ray_trace(&self, origins: &[[f32; 3]], directions: &[[f32; 3]]) -> Result<Vec<RayHit>> {
        if origins.len() != directions.len() {
            return Err(WgMeshError::invalid_input(
                "ray origins and directions must have the same length",
            ));
        }
        for (&origin, &direction) in origins.iter().zip(directions.iter()) {
            validate_ray(origin, direction)?;
        }
        Ok(origins
            .par_iter()
            .zip(directions.par_iter())
            .map_init(
                || Vec::with_capacity(64),
                |stack, (&origin, &direction)| self.trace_validated_ray(origin, direction, stack),
            )
            .collect())
    }
}

impl<'a> MeshBvh<'a> {
    /// Trace one already-validated ray.
    fn trace_validated_ray(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        stack: &mut Vec<u32>,
    ) -> RayHit {
        match self.nearest_ray_hit(origin, direction, stack) {
            Some((depth, face_id)) => RayHit {
                position: add(origin, scale(direction, depth)),
                face_id: Some(face_id),
                depth,
            },
            None => RayHit {
                position: add(origin, scale(direction, RAY_MISS_DEPTH)),
                face_id: None,
                depth: RAY_MISS_DEPTH,
            },
        }
    }

    /// Nearest hit `(t, face_id)` for an already-validated ray, or `None`.
    ///
    /// Used by both the public ray query and RayStab signed distance so
    /// internal stab rays share the exact tie and slab predicates.
    pub(super) fn nearest_ray_hit(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        stack: &mut Vec<u32>,
    ) -> Option<(f32, u32)> {
        stack.clear();
        stack.push(0);

        let mut best_t = MAX_RAY_DISTANCE;
        let mut best_face = u32::MAX;

        while let Some(node_index) = stack.pop() {
            let node = self.nodes[node_index as usize];
            let entry = ray_aabb_entry(origin, direction, node.min, node.max);
            // Equality is retained: a node entered exactly at `best_t` can
            // still hold a face with the same `t` and a lower original id.
            if entry > best_t {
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
                    let t = ray_triangle_t(origin, direction, a, b, c);
                    if t < MAX_RAY_DISTANCE && (t < best_t || (t == best_t && tri_id < best_face)) {
                        best_t = t;
                        best_face = tri_id;
                    }
                }
            } else {
                // Fixed child order: right is pushed first so the left child
                // is popped first. Both entries are tested against the exact
                // current best (equality allowed).
                let left = node.left;
                let right = node.right;
                let left_node = self.nodes[left as usize];
                let right_node = self.nodes[right as usize];
                let left_entry = ray_aabb_entry(origin, direction, left_node.min, left_node.max);
                let right_entry = ray_aabb_entry(origin, direction, right_node.min, right_node.max);
                if right_entry <= best_t {
                    stack.push(right);
                }
                if left_entry <= best_t {
                    stack.push(left);
                }
            }
        }

        if best_face == u32::MAX {
            None
        } else {
            Some((best_t, best_face))
        }
    }
}

/// Validate one ray before traversal.
fn validate_ray(origin: [f32; 3], direction: [f32; 3]) -> Result<()> {
    if !origin.iter().all(|value| value.is_finite()) {
        return Err(WgMeshError::invalid_input("ray origin must be finite"));
    }
    if !direction.iter().all(|value| value.is_finite()) {
        return Err(WgMeshError::invalid_input("ray direction must be finite"));
    }
    if direction[0] == 0.0 && direction[1] == 0.0 && direction[2] == 0.0 {
        return Err(WgMeshError::invalid_input("ray direction must be non-zero"));
    }
    let max_distance = f64::from(MAX_RAY_DISTANCE);
    for axis in 0..3 {
        let origin_abs = f64::from(origin[axis]).abs();
        let direction_abs = f64::from(direction[axis]).abs();
        // Compare `origin_abs + 1000 * direction_abs <= MAX` without adding
        // in f64, where a tiny direction term would be rounded away next to a
        // near-`f32::MAX` origin.
        if origin_abs > MAX_OUTPUT_BOUND
            || direction_abs > (MAX_OUTPUT_BOUND - origin_abs) / max_distance
        {
            return Err(WgMeshError::invalid_input(
                "ray origin and direction exceed the finite output range",
            ));
        }
        let miss = origin[axis] + MAX_RAY_DISTANCE * direction[axis];
        if !miss.is_finite() {
            return Err(WgMeshError::invalid_input(
                "ray origin and direction exceed the finite output range",
            ));
        }
    }
    Ok(())
}

/// Reference epsilon-guarded division.
pub(super) fn safe_divide(numerator: f32, denominator: f32) -> f32 {
    const EPSILON: f32 = 1e-6;
    if denominator.abs() < EPSILON {
        if denominator <= 0.0 {
            -(numerator / EPSILON)
        } else {
            numerator / EPSILON
        }
    } else {
        numerator / denominator
    }
}

/// Two-sided Möller test matching the reference triangle intersection.
///
/// Uses the same single positive acceptance predicate as reference BVH:
/// `u >= 0 && u <= 1 && v >= 0 && u + v <= 1 && t >= 0`. It returns the hit
/// distance, or `1e6` when that predicate is false (including any NaN
/// component).
fn ray_triangle_t(
    origin: [f32; 3],
    direction: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> f32 {
    let v1v0 = sub(b, a);
    let v2v0 = sub(c, a);
    let rov0 = sub(origin, a);
    let n = cross(v1v0, v2v0);
    let q = cross(rov0, direction);
    let d = safe_divide(1.0, dot(direction, n));
    let u = d * -dot(q, v2v0);
    let v = d * dot(q, v1v0);
    let t = d * -dot(n, rov0);
    if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) && (u + v) <= 1.0 && t >= 0.0 {
        t
    } else {
        REJECTED_RAY_T
    }
}

/// Entry distance of a ray into an axis-aligned box, or `+inf` on a miss.
///
/// Branches explicitly on a zero direction component (the origin must lie
/// within that slab, with no `0 * inf` or NaN), rejects boxes entirely behind
/// the origin, and otherwise uses the slab entry `tmin`. Callers compare the
/// result with `<= best_t` so an entry equal to the current best is kept.
fn ray_aabb_entry(origin: [f32; 3], direction: [f32; 3], min: [f32; 3], max: [f32; 3]) -> f32 {
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        let component = direction[axis];
        if component == 0.0 {
            if origin[axis] < min[axis] || origin[axis] > max[axis] {
                return f32::INFINITY;
            }
            continue;
        }
        // Division (not multiplication by a reciprocal) keeps
        // `0 / tiny_subnormal == 0` instead of `0 * inf == NaN`.
        let first = (min[axis] - origin[axis]) / component;
        let second = (max[axis] - origin[axis]) / component;
        let (near, far) = if first <= second {
            (first, second)
        } else {
            (second, first)
        };
        if near > tmin {
            tmin = near;
        }
        if far < tmax {
            tmax = far;
        }
        if tmin > tmax {
            return f32::INFINITY;
        }
    }
    if tmax < 0.0 {
        return f32::INFINITY;
    }
    tmin
}

#[cfg(test)]
mod tests;
