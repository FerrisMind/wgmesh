//! CPU unsigned-distance and signed-distance queries against [`MeshBvh`].
//!
//! Semantics follow the reference BVH behavior with the locked WgMesh
//! extensions:
//!
//! * Closest-point queries are unbounded (the reference caps at 1000 and
//!   returns a zero sentinel when nothing lies within range). The search
//!   updates
//!   `(dist_sq, face_id)` lexicographically, so exact ties choose the lower
//!   original face id, and prunes only with the conservative limit
//!   `best_dist_sq * (1 + 1e-5) + 1e-9`. Equal-distance children are visited
//!   so a lower id in another leaf can still win.
//! * UVW comes from the existing region-based `triangle_uvw` algorithm and
//!   therefore matches [`MeshBvh::closest_point`] exactly, including the
//!   degenerate-triangle edge fallback.
//! * Watertight sign is the side of the average of **unit** normals of all
//!   triangles whose squared distance to the closest point is `< 1e-6`
//!   (the closest triangle is always included when its normal is valid).
//!   Triangles with zero or non-finite normals are skipped. If no averaged
//!   normal exists, the closest triangle's valid unit normal is used; if
//!   that is also unavailable, the unsigned distance is returned positive
//!   without a dot-product sign test, so even an all-negative point offset
//!   cannot produce a negative distance. The reference divides by a zero
//!   weight and returns NaN in that case (WgMesh extension).
//! * Signing uses Rust `f32::copysign(distance, dot(avg_normal, point -
//!   closest_point))`: the sign bit, including signed zero, is copied from
//!   the normal-side dot product. If the f32 side dot is non-finite on
//!   extreme finite inputs, the side is recomputed in f64 before taking its
//!   sign.
//! * Extreme finite meshes/query points use the overflow-safe f64
//!   closest-point path. Result-returning distance APIs reject distances that
//!   cannot be represented as finite `f32` with [`WgMeshError::InvalidInput`].
//! * RayStab casts the same 32 Fibonacci-lattice stab rays as the
//!   reference in both `-d` and `+d` directions using the ray module's
//!   exact predicates; any miss means positive, all 64 hits mean negative.
//!   The reference default-constructs
//!   a PCG32 and calls `rng.advance(i * 2)` rather than seeding by index;
//!   WgMesh intentionally uses a deterministic hash of the query point's
//!   `f32` bits for the lattice offset instead (WGSL lacks `u64`). The offset
//!   depends only on the point, never on the batch index.
//!
//! [`MeshBvh`]: super::MeshBvh
//! [`MeshBvh::closest_point`]: super::MeshBvh::closest_point

use rayon::prelude::*;
use wgmesh_core::ErrorDetail;
use wgmesh_core::{Result, SignedDistanceMode, WgMeshError};

use super::{
    MeshBvh, aabb_distance_sq, add, closest_point_on_triangle, cross, dist_sq, dot, dot_f64,
    f64_point, scale, sub, sub_f64, vertex,
};

/// Squared-distance threshold for triangles averaged into the Watertight
/// sign normal (reference normal-averaging threshold).
const NORMAL_AVERAGE_EPSILON_SQ: f32 = 1e-6;

/// Number of Fibonacci-lattice directions; each is cast in both signs.
const STAB_RAY_COUNT: u32 = 32;

/// Fibonacci-lattice epsilon for 24..176 directions (reference lattice).
const STAB_LATTICE_EPSILON: f32 = 1.33;

/// Golden ratio used by the Fibonacci lattice (the reference golden ratio,
/// whose `f32` value is `1.618_034`).
const STAB_GOLDEN_RATIO: f32 = std::f32::consts::GOLDEN_RATIO;

/// Result of an unsigned or signed distance query against a [`MeshBvh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistanceHit {
    /// Distance from the query point to the closest surface point: unsigned
    /// for [`MeshBvh::unsigned_distance`], signed for
    /// [`MeshBvh::signed_distance`].
    pub distance: f32,
    /// Original face id of the closest triangle.
    pub face_id: u32,
    /// Barycentric weights `(u, v, w)` of the closest point on the closest
    /// triangle's vertices `(v0, v1, v2)`; they sum to 1.
    pub uvw: [f32; 3],
}

impl<'a> MeshBvh<'a> {
    /// Unsigned distance, closest face id, and barycentric UVW for every
    /// query point, in input order.
    ///
    /// The distance is unbounded (no 1000 cap) and exact distance ties
    /// select the lower original face id. Degenerate triangles use the
    /// existing edge fallback and return a finite UVW.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] if any query point is
    /// non-finite or its closest distance exceeds the finite `f32` range. All
    /// points are validated before any query runs. Empty input returns an
    /// empty `Vec`.
    pub fn unsigned_distance(&self, points: &[[f32; 3]]) -> Result<Vec<DistanceHit>> {
        validate_points(points)?;
        let hits: Vec<Result<DistanceHit>> = points
            .par_iter()
            .map_init(
                || Vec::with_capacity(64),
                |stack, &point| {
                    let closest = self.closest_point_for_distance(point, stack)?;
                    let distance = closest.finite_distance().ok_or_else(|| {
                        WgMeshError::invalid_input("closest distance exceeds the finite f32 range")
                    })?;
                    Ok(DistanceHit {
                        distance,
                        face_id: closest.tri_id,
                        uvw: closest.uvw,
                    })
                },
            )
            .collect();
        hits.into_iter().collect()
    }

    /// Signed distance, closest face id, and barycentric UVW for every query
    /// point, in input order, using the requested [`SignedDistanceMode`].
    ///
    /// `Watertight` signs the unsigned distance by the averaged nearby unit
    /// normals (see the module docs for the no-normal fallback and signed-zero
    /// behavior). `RayStab` signs it by 32 Fibonacci-lattice rays cast in both
    /// directions with a deterministic point-bit-hash offset.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] if any query point is
    /// non-finite or its closest distance exceeds the finite `f32` range. All
    /// points are validated before any query runs. Empty input returns an
    /// empty `Vec`.
    pub fn signed_distance(
        &self,
        points: &[[f32; 3]],
        mode: SignedDistanceMode,
    ) -> Result<Vec<DistanceHit>> {
        validate_points(points)?;
        let hits: Vec<Result<DistanceHit>> = points
            .par_iter()
            .map_init(
                || Vec::with_capacity(64),
                |stack, &point| {
                    let closest = self.closest_point_for_distance(point, stack)?;
                    let unsigned = closest.finite_distance().ok_or_else(|| {
                        WgMeshError::invalid_input("closest distance exceeds the finite f32 range")
                    })?;
                    let distance = match mode {
                        SignedDistanceMode::Watertight => {
                            match self.watertight_sign_normal(closest.position, closest.tri_id) {
                                Some(normal) => {
                                    let side = watertight_side(normal, point, closest.position);
                                    f32::copysign(unsigned, side)
                                }
                                // No valid normal: positive distance directly so an
                                // all-negative offset cannot turn into `-0.0` side.
                                None => unsigned,
                            }
                        }
                        SignedDistanceMode::RayStab => {
                            self.raystab_signed_distance(point, unsigned)
                        }
                    };
                    Ok(DistanceHit {
                        distance,
                        face_id: closest.tri_id,
                        uvw: closest.uvw,
                    })
                },
            )
            .collect();
        hits.into_iter().collect()
    }

    /// Reuse the existing closest-point traversal, which already implements
    /// the conservative prune and lower-face-id tie policy.
    fn closest_point_for_distance(
        &self,
        point: [f32; 3],
        stack: &mut Vec<u32>,
    ) -> Result<super::ClosestQuery> {
        self.query(point, None, stack).ok_or_else(|| {
            WgMeshError::InternalError(ErrorDetail::new(
                "closest-point traversal found no triangle in a non-empty bvh".to_owned(),
            ))
        })
    }

    /// Unit sign normal for Watertight mode around `sample`.
    ///
    /// Traverses nodes in fixed order (left child first, leaf triangles in
    /// `tri_order`) and averages the unit normals of all triangles whose
    /// squared distance to `sample` is `< 1e-6`. The closest triangle's
    /// normal is included when valid (even if rounding placed its sampled
    /// distance at the threshold). If no valid averaged normal exists, the
    /// closest triangle's unit normal is used; if that is also invalid the
    /// result is `None`, which the caller turns into a positive unsigned
    /// distance without consulting a dot-product sign.
    fn watertight_sign_normal(&self, sample: [f32; 3], closest_face: u32) -> Option<[f32; 3]> {
        let closest_normal = self.face_unit_normal(closest_face);
        let mut sum = [0.0f32; 3];
        let mut count = 0u32;
        let mut closest_included = false;

        let mut stack = Vec::with_capacity(64);
        stack.push(0);
        while let Some(node_index) = stack.pop() {
            let node = self.nodes[node_index as usize];
            if aabb_distance_sq(sample, node.min, node.max) >= NORMAL_AVERAGE_EPSILON_SQ {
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
                    let (position, _) = closest_point_on_triangle(sample, a, b, c);
                    if dist_sq(sample, position) < NORMAL_AVERAGE_EPSILON_SQ
                        && let Some(normal) = triangle_unit_normal(a, b, c)
                    {
                        sum = add(sum, normal);
                        count += 1;
                        if tri_id == closest_face {
                            closest_included = true;
                        }
                    }
                }
            } else {
                // Fixed deterministic order: left subtree is visited first.
                stack.push(node.right);
                stack.push(node.left);
            }
        }

        if let Some(normal) = closest_normal
            && !closest_included
        {
            sum = add(sum, normal);
            count += 1;
        }

        choose_sign_normal(average_normal(sum, count), closest_normal)
    }

    /// Valid unit normal of an original face, or `None` when degenerate.
    fn face_unit_normal(&self, face_id: u32) -> Option<[f32; 3]> {
        let base = face_id as usize * 3;
        let a = vertex(self.vertices, self.faces[base] as usize);
        let b = vertex(self.vertices, self.faces[base + 1] as usize);
        let c = vertex(self.vertices, self.faces[base + 2] as usize);
        triangle_unit_normal(a, b, c)
    }

    /// RayStab signing: positive if any of the 64 stab rays misses the mesh,
    /// negative if all hit.
    fn raystab_signed_distance(&self, point: [f32; 3], distance: f32) -> f32 {
        let offset = point_offset(point);
        let mut stack = Vec::with_capacity(64);
        for index in 0..STAB_RAY_COUNT {
            let direction = fibonacci_direction(index, offset);
            let opposite = [-direction[0], -direction[1], -direction[2]];
            if self.nearest_ray_hit(point, opposite, &mut stack).is_none()
                || self.nearest_ray_hit(point, direction, &mut stack).is_none()
            {
                return distance;
            }
        }
        -distance
    }
}

/// Signing dot product with an f64 fallback when f32 subtraction or dot
/// multiplication overflows or produces NaN for extreme finite coordinates.
fn watertight_side(normal: [f32; 3], point: [f32; 3], closest: [f32; 3]) -> f32 {
    let side = dot(normal, sub(point, closest));
    if side.is_finite() {
        return side;
    }
    let side = dot_f64(
        f64_point(normal),
        sub_f64(f64_point(point), f64_point(closest)),
    );
    if side.is_nan() { 0.0 } else { side as f32 }
}

/// Validate all query points before traversal.
fn validate_points(points: &[[f32; 3]]) -> Result<()> {
    if points
        .iter()
        .any(|point| !point.iter().all(|value| value.is_finite()))
    {
        return Err(WgMeshError::invalid_input(
            "distance query points must be finite",
        ));
    }
    Ok(())
}

/// Unit normal for triangle `(a, b, c)`, or `None` for a zero-area or
/// overflowed (non-finite) normal.
fn triangle_unit_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Option<[f32; 3]> {
    let normal = cross(sub(b, a), sub(c, a));
    let length_sq = dot(normal, normal);
    if !length_sq.is_finite() || length_sq <= 0.0 {
        return None;
    }
    let length = length_sq.sqrt();
    if !length.is_finite() || length == 0.0 {
        return None;
    }
    let inverse = 1.0 / length;
    if !inverse.is_finite() {
        return None;
    }
    let unit = scale(normal, inverse);
    if unit.iter().all(|value| value.is_finite()) {
        Some(unit)
    } else {
        None
    }
}

/// Average of `count` accumulated unit normals, or `None` when there are
/// none or the result is not finite.
fn average_normal(sum: [f32; 3], count: u32) -> Option<[f32; 3]> {
    if count == 0 {
        return None;
    }
    let average = scale(sum, 1.0 / count as f32);
    if average.iter().all(|value| value.is_finite()) {
        Some(average)
    } else {
        None
    }
}

/// Normal fallback order: averaged nearby normals, then closest triangle
/// normal, then `None` (the caller uses the positive unsigned distance).
///
/// A real averaged normal that sums to zero stays `Some([0.0; 3])` and keeps
/// the `copysign` path; only a genuinely absent valid normal becomes `None`.
fn choose_sign_normal(average: Option<[f32; 3]>, closest: Option<[f32; 3]>) -> Option<[f32; 3]> {
    average.or(closest)
}

/// Documented WgMesh RayStab offset extension.
///
/// Hashes the query point's `f32` bits into a pair of 24-bit fractions. The
/// same hash and lattice are replicated by the GPU shader; it depends only
/// on the point bits, never on a batch index.
fn point_offset(point: [f32; 3]) -> [f32; 2] {
    let x = point[0].to_bits();
    let y = point[1].to_bits().rotate_left(13);
    let z = point[2].to_bits().rotate_left(23);
    let h = hash_mix(x ^ y ^ z);
    let h2 = hash_mix(h ^ 0x9e37_79b9);
    [
        (h >> 8) as f32 * (1.0 / 16_777_216.0),
        (h2 >> 8) as f32 * (1.0 / 16_777_216.0),
    ]
}

/// Order-independent integer hash used by [`point_offset`].
fn hash_mix(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^= v >> 16;
    v
}

/// Reference Fibonacci-lattice direction with the point-hash offset.
fn fibonacci_direction(index: u32, offset: [f32; 2]) -> [f32; 3] {
    let count = STAB_RAY_COUNT as f32;
    let epsilon = STAB_LATTICE_EPSILON;
    let px = fract((index as f32 + epsilon) / (count - 1.0 + 2.0 * epsilon) + offset[0]);
    let py = fract(index as f32 / STAB_GOLDEN_RATIO + offset[1]);
    let cos_theta = -2.0 * px + 1.0;
    let phi = 2.0 * std::f32::consts::PI * (py - 0.5);
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let (sin_phi, cos_phi) = phi.sin_cos();
    [sin_theta * cos_phi, sin_theta * sin_phi, cos_theta]
}

/// Fractional part `x - floor(x)` matching the reference behavior.
fn fract(x: f32) -> f32 {
    x - x.floor()
}

#[cfg(test)]
mod tests;
