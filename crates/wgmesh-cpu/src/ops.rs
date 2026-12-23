//! CPU backend adapters over [`wgmesh_core::MeshData`].
//!
//! Each function validates the request, runs the reference-compatible CPU
//! implementation from [`crate::mesh_ops`] / [`crate::qem`], and returns a
//! freshly validated [`MeshData`]. Vertex compaction follows the reference
//! `_remove_faces`: surviving vertices are ordered by ascending old index and
//! surviving faces keep input order unless the operation documents otherwise.
//!
//! None of these functions panic on malformed or empty input; failures surface
//! as [`wgmesh_core::WgMeshError`].

use wgmesh_core::{
    FillHolesOptions, MeshData, RemoveDegenerateOptions, RemoveSmallComponentsOptions, Result,
    SimplifyOptions,
};

use super::mesh_ops;

/// Rebuilds validated [`MeshData`] from flat CPU buffers.
fn from_flat(vertices: &[f32], faces: &[u32]) -> Result<MeshData> {
    MeshData::from_flat(vertices, faces)
}

/// Drops faces selected by `face_mask` and compacts the surviving vertices.
///
/// `face_mask[i] == true` removes face `i`; faces with `face_mask[i] == false`
/// are kept in input order, and surviving vertices are renumbered by ascending
/// old index (reference `_remove_faces`).
///
/// This polarity matches the reference documented behavior ("which faces to
/// remove"). The reference runtime keeps `true` entries internally, so its
/// internal masks use `true = keep`; this API intentionally follows the
/// documented contract rather than that flag polarity.
///
/// # Errors
///
/// Returns [`wgmesh_core::WgMeshError::InvalidInput`] when `face_mask.len()` does not match
/// [`MeshData::num_faces`], and propagates validation errors from building the
/// output mesh.
pub fn remove_faces(data: &MeshData, face_mask: &[bool]) -> Result<MeshData> {
    let result = mesh_ops::remove_faces(data.as_flat_vertices(), data.as_flat_faces(), face_mask)?;
    from_flat(&result.vertices, &result.faces)
}

/// Drops vertices not referenced by any face, keeping ascending old-index
/// order and stable face order (the reference `remove_unreferenced_vertices`).
///
/// # Errors
///
/// Propagates validation errors from building the output mesh.
pub fn remove_unreferenced_vertices(data: &MeshData) -> Result<MeshData> {
    let result = mesh_ops::compact_mesh(data.as_flat_vertices(), data.as_flat_faces());
    from_flat(&result.vertices, &result.faces)
}

/// Drops duplicate faces by unordered index triple, keeping the first
/// occurrence and its winding, then compacts unreferenced vertices
/// (the reference `remove_duplicate_faces` followed by
/// `remove_unreferenced_vertices`).
///
/// # Errors
///
/// Propagates validation errors from building the output mesh.
pub fn remove_duplicate_faces(data: &MeshData) -> Result<MeshData> {
    let vertices = data.as_flat_vertices();
    let deduped = mesh_ops::remove_duplicate_faces(data.num_vertices(), data.as_flat_faces());
    let result = mesh_ops::compact_mesh(vertices, &deduped);
    from_flat(&result.vertices, &result.faces)
}

/// Drops repeated-index faces and faces below the reference degeneracy
/// thresholds (equality is kept); the result is compacted.
///
/// # Errors
///
/// Returns [`wgmesh_core::WgMeshError::InvalidInput`] when `options` fails validation, and
/// propagates validation errors from building the output mesh.
pub fn remove_degenerate_faces(
    data: &MeshData,
    options: &RemoveDegenerateOptions,
) -> Result<MeshData> {
    options.validate()?;
    let result = mesh_ops::remove_degenerate_faces(
        data.as_flat_vertices(),
        data.as_flat_faces(),
        options.abs_thresh(),
        options.rel_thresh(),
    );
    from_flat(&result.vertices, &result.faces)
}

/// Closes boundary loops whose perimeter is strictly below
/// `options.max_hole_perimeter()` with a centroid fan.
///
/// Centroid vertices are appended to the input vertex buffer; the result is
/// **not** compacted, matching the reference (which adds centroids and does not call
/// `remove_unreferenced_vertices`).
///
/// # Errors
///
/// Returns [`wgmesh_core::WgMeshError::InvalidInput`] when `options` fails validation, and
/// propagates validation errors from building the output mesh.
pub fn fill_holes(data: &MeshData, options: &FillHolesOptions) -> Result<MeshData> {
    options.validate()?;
    let (vertices, faces) = mesh_ops::fill_holes_with_centroids(
        data.as_flat_vertices(),
        data.as_flat_faces(),
        options.max_hole_perimeter(),
    );
    from_flat(&vertices, &faces)
}

/// Splits vertices to repair non-manifold edges, keeping every non-degenerate
/// face (the reference `repair_non_manifold_edges`).
///
/// Repeated-index faces are dropped by the underlying helper before repair and
/// do not appear in the output.
///
/// # Errors
///
/// Propagates validation errors from building the output mesh.
pub fn repair_non_manifold_edges(data: &MeshData) -> Result<MeshData> {
    let result = mesh_ops::repair_non_manifold_edges(data.as_flat_vertices(), data.as_flat_faces());
    from_flat(&result.vertices, &result.faces)
}

/// Drops faces beyond the first two per non-manifold edge and compacts the
/// surviving vertices (the reference `remove_non_manifold_faces`).
///
/// # Errors
///
/// Propagates validation errors from building the output mesh.
pub fn remove_non_manifold_faces(data: &MeshData) -> Result<MeshData> {
    let result = mesh_ops::remove_non_manifold_faces(data.as_flat_vertices(), data.as_flat_faces());
    from_flat(&result.vertices, &result.faces)
}

/// Drops manifold-connected components whose total triangle area is below
/// `options.min_area()`, then compacts the surviving vertices
/// (the reference `_remove_faces`).
///
/// # Errors
///
/// Returns [`wgmesh_core::WgMeshError::InvalidInput`] when `options` fails validation, and
/// propagates validation errors from building the output mesh.
pub fn remove_small_connected_components(
    data: &MeshData,
    options: &RemoveSmallComponentsOptions,
) -> Result<MeshData> {
    options.validate()?;
    let vertices = data.as_flat_vertices();
    let faces = mesh_ops::remove_small_connected_components(
        vertices,
        data.as_flat_faces(),
        options.min_area(),
    );
    let result = mesh_ops::compact_mesh(vertices, &faces);
    from_flat(&result.vertices, &result.faces)
}

/// Makes face winding consistent across manifold adjacency, anchored at each
/// component's minimum-index face (the reference `unify_face_orientations`).
///
/// Vertices are not compacted. Repeated-index faces are dropped by the
/// underlying helper.
///
/// # Errors
///
/// Propagates validation errors from building the output mesh.
pub fn unify_face_orientations(data: &MeshData) -> Result<MeshData> {
    let vertices = data.as_flat_vertices();
    let faces = mesh_ops::unify_face_orientations(vertices, data.as_flat_faces());
    from_flat(vertices, &faces)
}

/// Runs the reference QEM simplification toward `options.target_faces()`.
///
/// The default target (`usize::MAX`) is a no-op that preserves the original
/// vertex buffer, unreferenced vertices and face order, except that
/// repeated-index faces are dropped by the underlying helper before the
/// target check.
///
/// # Errors
///
/// Returns [`wgmesh_core::WgMeshError::InvalidInput`] when `options` fails validation
/// (`target_faces == 0` or a negative, NaN or infinite weight or threshold),
/// and propagates validation errors from building the output mesh.
pub fn simplify(data: &MeshData, options: &SimplifyOptions) -> Result<MeshData> {
    let result = mesh_ops::simplify_mesh_with_options(
        data.as_flat_vertices(),
        data.as_flat_faces(),
        options,
    )?;
    from_flat(&result.vertices, &result.faces)
}

#[cfg(test)]
mod tests;
