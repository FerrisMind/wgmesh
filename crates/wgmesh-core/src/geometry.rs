//! Deterministic CPU reference for face and vertex geometry.
//!
//! Face areas and normals follow the reference operation order in `f32`.
//! Vertex normals sum unnormalized face cross products (area weighting) in
//! ascending incident face order.
//!
//! Robust extensions relative to the reference: zero or non-finite face crosses
//! produce zero normals instead of NaN, isolated vertices get zero normals,
//! and canceling or overflowed vertex-normal sums fall back to the raw
//! (unnormalized) first incident face cross exactly like the reference; when that
//! fallback cross is itself zero or non-finite the vertex normal is zero.

use crate::connectivity::{self, Connectivity};
use crate::cu_math::rsqrtf;
use crate::error::ErrorDetail;
use crate::error::{Result, WgMeshError};
use crate::mesh_data::MeshData;

/// Face and vertex geometry for a triangle mesh.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Geometry {
    face_areas: Vec<f32>,
    face_normals: Vec<[f32; 3]>,
    vertex_normals: Vec<[f32; 3]>,
}

impl Geometry {
    /// Creates geometry from backend-produced per-face areas/normals and per-vertex normals.
    ///
    /// This constructor exists for backends that compute geometry outside this module
    /// (for example GPU readback); public callers normally use [`compute`] or
    /// [`compute_with_connectivity`]. `face_areas` and `face_normals` must have the
    /// same length because both are indexed by face id. `vertex_normals` is indexed
    /// by vertex id.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when `face_areas.len()` and
    /// `face_normals.len()` differ.
    pub fn new(
        face_areas: Vec<f32>,
        face_normals: Vec<[f32; 3]>,
        vertex_normals: Vec<[f32; 3]>,
    ) -> Result<Self> {
        if face_areas.len() != face_normals.len() {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "face areas length {} does not match face normals length {}",
                face_areas.len(),
                face_normals.len()
            ))));
        }
        Ok(Self {
            face_areas,
            face_normals,
            vertex_normals,
        })
    }

    /// Returns the area of each face in the same order as the mesh faces.
    pub fn face_areas(&self) -> &[f32] {
        &self.face_areas
    }

    /// Returns the unit normal of each face in the same order as the mesh faces.
    pub fn face_normals(&self) -> &[[f32; 3]] {
        &self.face_normals
    }

    /// Returns the area-weighted normal of each vertex.
    ///
    /// The normal is a unit vector when the area-weighted face cross sum has a
    /// valid direction, zero for an isolated vertex or when both the sum and
    /// the first incident cross lack a valid direction, and otherwise the raw
    /// (unnormalized) first incident face cross.
    pub fn vertex_normals(&self) -> &[[f32; 3]] {
        &self.vertex_normals
    }
}

/// Computes geometry for `data`, building connectivity caches internally.
///
/// # Errors
///
/// Propagates errors from [`connectivity::compute`] and
/// [`compute_with_connectivity`].
pub fn compute(data: &MeshData) -> Result<Geometry> {
    let connectivity = connectivity::compute(data)?;
    compute_with_connectivity(data, &connectivity)
}

/// Computes geometry for `data` reusing already computed `connectivity`.
///
/// `connectivity` must belong to a mesh with the same vertices and faces as
/// `data`. Only the dimensions are checked; a connectivity cache built from a
/// different mesh with the same vertex and face counts produces unrelated
/// vertex normals.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] or [`WgMeshError::IndexOutOfBounds`]
/// if `data` violates the [`MeshData`] contract,
/// [`WgMeshError::LimitExceeded`] if a vertex or face count does not fit in
/// `u32`, and [`WgMeshError::InternalError`] if `connectivity` dimensions do
/// not match `data` or reference an out-of-range face.
pub fn compute_with_connectivity(data: &MeshData, connectivity: &Connectivity) -> Result<Geometry> {
    data.validate()?;

    let positions = data.positions();
    let faces = data.faces();
    let vertex_count = positions.len();
    let face_count = faces.len();

    if connectivity.vert2face().len() != vertex_count
        || connectivity.face2edge().len() != face_count
        || connectivity.vert2edge().len() != vertex_count
        || connectivity.vert2bound().len() != vertex_count
        || connectivity.vert_is_boundary().len() != vertex_count
        || connectivity.vert_is_manifold().len() != vertex_count
    {
        return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
            "connectivity dimensions do not match mesh: {} vertices, {} faces",
            vertex_count, face_count
        ))));
    }

    let mut face_areas = Vec::with_capacity(face_count);
    let mut face_normals = Vec::with_capacity(face_count);
    for face in faces {
        let cross = face_cross(positions, *face);
        face_areas.push(0.5_f32 * cross_norm(cross));
        face_normals.push(normalize(cross));
    }

    let mut vertex_normals = Vec::with_capacity(vertex_count);
    for vertex in 0..vertex_count {
        let mut sum = [0.0_f32; 3];
        let mut first_cross: Option<[f32; 3]> = None;
        if let Some(row) = connectivity.vert2face().row(vertex) {
            for &face_id in row {
                let Some(face) = faces.get(face_id as usize) else {
                    return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
                        "connectivity references face {face_id} outside {} faces",
                        face_count
                    ))));
                };
                let cross = face_cross(positions, *face);
                if first_cross.is_none() {
                    first_cross = Some(cross);
                }
                sum[0] += cross[0];
                sum[1] += cross[1];
                sum[2] += cross[2];
            }
        }

        let normal = if has_valid_direction(sum) {
            normalize(sum)
        } else if let Some(first_cross) = first_cross
            && has_valid_direction(first_cross)
        {
            // the reference assigns `first_face_normal` directly when
            // `normal.normalize()` produces NaN; preserve its raw area-scaled
            // magnitude rather than renormalizing it.
            first_cross
        } else {
            [0.0_f32; 3]
        };
        vertex_normals.push(normal);
    }

    Geometry::new(face_areas, face_normals, vertex_normals)
}

fn face_cross(positions: &[[f32; 3]], face: [u32; 3]) -> [f32; 3] {
    let v0 = positions[face[0] as usize];
    let v1 = positions[face[1] as usize];
    let v2 = positions[face[2] as usize];

    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];

    [
        e1[1].mul_add(e2[2], -(e1[2] * e2[1])),
        e1[2].mul_add(e2[0], -(e1[0] * e2[2])),
        e1[0].mul_add(e2[1], -(e1[1] * e2[0])),
    ]
}

fn norm2(vector: [f32; 3]) -> f32 {
    let [x, y, z] = vector;
    let t = y * y;
    let t = x.mul_add(x, t);
    z.mul_add(z, t)
}

fn cross_norm(vector: [f32; 3]) -> f32 {
    norm2(vector).sqrt()
}

fn has_valid_direction(vector: [f32; 3]) -> bool {
    if !vector.iter().all(|component| component.is_finite()) {
        return false;
    }
    let length_sq = norm2(vector);
    length_sq.is_finite() && length_sq > 0.0
}

fn normalize(vector: [f32; 3]) -> [f32; 3] {
    if !has_valid_direction(vector) {
        return [0.0; 3];
    }
    let [x, y, z] = vector;
    let inv_length = rsqrtf(norm2(vector));
    let normalized = [x * inv_length, y * inv_length, z * inv_length];
    if normalized.iter().all(|component| component.is_finite()) {
        normalized
    } else {
        [0.0; 3]
    }
}

#[cfg(test)]
mod tests;
