//! Safe boundary around the `xatlas-rs-v2` 0.1.4 charting and packing calls.
//!
//! `Xatlas::meshes()` builds slices with `slice::from_raw_parts` for every
//! mesh's chart, vertex and index arrays. A zero-length array backed by a null
//! or arbitrary pointer is undefined behaviour, so the wrapper never calls
//! `meshes()` (or `compute_charts`/`pack_charts`) unless the admission
//! invariant below guarantees every admitted mesh produced at least one chart.
//!
//! Admission invariant: before any FFI call every input is prevalidated and
//! every face is classified with the full xatlas `AddMesh` acceptance
//! predicate (repeated consecutive index, zero-length edge, NaN position /
//! normal / UV component, or triangle area `<= FLT_EPSILON`). A mesh is
//! admitted iff at least one face is accepted. Meshes with no accepted face
//! (including meshes with no faces) are not added to xatlas and their output
//! follows the same fallback shape as an empty xatlas chart:
//! unique referenced source vertices in first-occurrence
//! order, remapped indices at the original face slots, zero UVs,
//! `atlas_index = -1`, `chart_index = -1`, `xref = source vertex`, and
//! `chart_count = 0`. Admitted meshes are added with all faces so xatlas keeps
//! its normal invalid-face geometry handling.
//!
//! Prevalidation is deliberately stricter than xatlas for non-finite
//! attributes: xatlas only rejects NaN positions/normals/UVs, the wrapper
//! rejects NaN and infinite positions, normals and UVs with
//! [`WgMeshError::InvalidInput`] before crossing the FFI boundary. The face
//! predicate still includes the NaN checks so it structurally matches
//! `AddMesh`.
//!
//! `xatlas-rs-v2`'s `compute_charts`/`pack_charts` return `()`; only `add_mesh`
//! can report [`AddMeshError`], and output-invariant failures are mapped to
//! [`WgMeshError::XatlasError`]. UVs are normalized like the reference binding
//! (`uv / width`, `uv / height` when both dimensions are positive, `[0, 0]`
//! otherwise, no clamp).
//!
//! # Dependency FFI limitation (tested `xatlas-rs-v2 0.1.4`)
//!
//! The safe wrapper's `Xatlas` keeps its raw handle private and has no
//! per-mesh chart-count accessor; its `meshes()` unconditionally constructs
//! `slice::from_raw_parts(mesh.chartArray, mesh.chartCount as usize)`, plus
//! vertex/index slices, for every mesh. A zero-chart or zero-vertex output
//! mesh with a null array pointer is therefore undefined behaviour inside
//! `meshes()` before this crate can inspect it. Without unsafe code, vendoring
//! or patching the dependency, no local guard can make that call sound for an
//! arbitrary dependency build.
//!
//! The xatlas source does preserve
//! `chartCount >= 1` for every mesh admitted by the predicate above:
//! `AddMesh` (`:9107-9202`) drops faces with repeated consecutive indices,
//! zero-length edges, NaN attributes or area `<= kAreaEpsilon`, and only
//! records accepted faces in `MeshFaceGroups` (`:2855-2960`), which yields at
//! least one face group for a mesh with one accepted face; `Xatlas::ComputeCharts`
//! (`:7893-7990`) and `ClusteredCharts`/`ChartGroup` (`:5335-5520`,
//! `:7500-7710`) create at least one chart per non-empty group, replacing
//! invalid charts with piecewise charts under `XA_RECOMPUTE_CHARTS 1`
//! (`:6584+`); and `BuildOutputMeshes` (`:9653-9780`) sizes each mesh's chart
//! array from that chart count. The admission predicate above mirrors the
//! C++ `AddMesh` arithmetic, so on this exact tested build every admitted
//! mesh has non-empty chart/vertex/index arrays.
//!
//! Residual risk: any rounding or FMA mismatch between Rust and the compiled
//! C++ predicate could make Rust admit a face xatlas rejects; the global
//! `chart_count >= admitted_count` check is only defense-in-depth and cannot
//! detect a per-mesh zero chart (`2 + 0` sums to `2`). Dependency fixes needed
//! before dropping this caveat: make `meshes()`/`to_vec` use null-safe
//! zero-length slices (or skip empty arrays), or expose per-mesh chart/vertex
//! counts before `meshes()`; alternatively vendor xatlas with the guard
//! applied.

use wgmesh_core::ErrorDetail;
use wgmesh_core::{ChartOptions, PackOptions, Result, WgMeshError};
use xatlas_rs_v2::{
    AddMeshError, ChartOptions as XatlasChartOptions, IndexData, MeshData, MeshDecl,
    PackOptions as XatlasPackOptions, Xatlas,
};

/// xatlas C++ default `MeshDecl::epsilon` (used by the reference binding).
const XATLAS_EPSILON: f32 = 1.192_092_9e-7;

/// Input mesh handed to [`run_atlas`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct AtlasInput<'a> {
    /// Vertex positions, one `[x, y, z]` row per vertex.
    pub positions: &'a [[f32; 3]],
    /// Optional per-vertex normals; must have the same length as `positions`.
    pub normals: Option<&'a [[f32; 3]]>,
    /// Optional per-vertex UV hints; must have the same length as `positions`.
    pub uvs: Option<&'a [[f32; 2]]>,
    /// Triangle faces indexing into `positions`.
    pub faces: &'a [[u32; 3]],
}

/// One output vertex of a mesh returned by [`run_atlas`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AtlasVertex {
    /// Normalized UV in atlas texel fractions (or `[0, 0]` if the atlas has a
    /// zero width or height).
    pub uv: [f32; 2],
    /// Source vertex index in the corresponding input mesh.
    pub xref: u32,
    /// Sub-atlas index (`-1` for emulated invalid geometry).
    pub atlas_index: i32,
    /// Global xatlas chart index (`-1` for emulated invalid geometry).
    pub chart_index: i32,
}

/// Output of one input mesh, in input mesh order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AtlasMeshOutput {
    /// Output vertices in xatlas order (or emulated invalid-geometry order).
    pub vertices: Vec<AtlasVertex>,
    /// Output triangles, one per input face slot.
    pub faces: Vec<[u32; 3]>,
    /// Number of xatlas charts for this mesh (`0` for emulated meshes).
    pub chart_count: u32,
}

/// Output of [`run_atlas`] for all input meshes.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AtlasOutput {
    /// Per-input outputs in input order.
    pub meshes: Vec<AtlasMeshOutput>,
    /// Packed atlas width in texels (`0` when nothing was charted).
    pub atlas_width: u32,
    /// Packed atlas height in texels (`0` when nothing was charted).
    pub atlas_height: u32,
    /// Number of packed atlases (`0` when nothing was charted).
    pub atlas_count: u32,
    /// Total xatlas chart count across all admitted meshes.
    pub chart_count: u32,
}

/// Run xatlas chart computation and packing for `inputs` with the reference
/// single-atlas flow (`AddMesh*`, `AddMeshJoin`, one `ComputeCharts`, one
/// `PackCharts`, then read back every mesh).
///
/// Returns one output per input mesh in input order, including emulated
/// outputs for meshes with no accepted face. Empty input lists and inputs with
/// no admitted mesh return empty outputs with zero atlas dimensions and zero
/// chart count without touching xatlas.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] for invalid options, malformed
/// attribute lengths, out-of-range face indices, or non-finite attributes
/// (NaN or infinity). Returns [`WgMeshError::XatlasError`] when xatlas rejects
/// an admitted mesh or reports output invariants that violate the safe-read
/// preconditions.
pub(crate) fn run_atlas(
    inputs: &[AtlasInput<'_>],
    chart_options: &ChartOptions,
    pack_options: &PackOptions,
) -> Result<AtlasOutput> {
    chart_options.validate()?;
    pack_options.validate()?;
    for (mesh_index, input) in inputs.iter().enumerate() {
        validate_input(input, mesh_index)?;
    }

    // Admission invariant: classify every face with the full AddMesh
    // predicate; admit a mesh iff it has at least one accepted face.
    let admitted: Vec<bool> = inputs
        .iter()
        .map(|input| {
            input
                .faces
                .iter()
                .any(|&face| face_accepted(input.positions, input.normals, input.uvs, face))
        })
        .collect();
    let admitted_count = admitted.iter().filter(|&&is_admitted| is_admitted).count();

    if admitted_count == 0 {
        // Never call compute_charts, pack_charts or meshes() with zero
        // admitted meshes.
        return Ok(AtlasOutput {
            meshes: inputs.iter().map(emulate_invalid_mesh).collect(),
            atlas_width: 0,
            atlas_height: 0,
            atlas_count: 0,
            chart_count: 0,
        });
    }

    // Owned flattened buffers. Declared before the declarations and the
    // Xatlas handle so they outlive every FFI borrow.
    let owned: Vec<OwnedMesh> = inputs
        .iter()
        .zip(&admitted)
        .filter(|&(_, &is_admitted)| is_admitted)
        .map(|(input, _)| build_owned_mesh(input))
        .collect();
    debug_assert_eq!(owned.len(), admitted_count);

    let decls: Vec<MeshDecl<'_>> = owned
        .iter()
        .map(|mesh| MeshDecl {
            vertex_position_data: MeshData::Contiguous(&mesh.positions),
            vertex_normal_data: mesh.normals.as_deref().map(MeshData::Contiguous),
            vertex_uv_data: mesh.uvs.as_deref().map(MeshData::Contiguous),
            index_data: Some(IndexData::U32(&mesh.indices)),
            face_count: mesh.face_count as u32,
            epsilon: XATLAS_EPSILON,
            ..MeshDecl::default()
        })
        .collect();

    let mut atlas = Xatlas::new();
    let admitted_hint = admitted_count as u32;
    for decl in &decls {
        atlas
            .add_mesh_with_mesh_count_hint(decl, admitted_hint)
            .map_err(map_add_mesh_error)?;
    }
    atlas.add_mesh_join();
    atlas.compute_charts(&to_xatlas_chart_options(chart_options));
    atlas.pack_charts(&to_xatlas_pack_options(pack_options));

    // Pre-call guard: by the admission invariant every admitted mesh has at
    // least one chart, so a matching mesh count and a global chart count of
    // at least admitted_count are consistent with every per-mesh chart array
    // being non-empty. This aggregate check alone does not prove per-mesh
    // non-emptiness; see the module docs for the source argument and
    // the dependency `meshes()` limitation.
    let mesh_count = atlas.mesh_count();
    let chart_count = atlas.chart_count();
    if mesh_count != admitted_hint {
        return Err(xatlas_error(format!(
            "xatlas reported {mesh_count} output meshes for {admitted_count} admitted meshes"
        )));
    }
    if chart_count < admitted_hint {
        return Err(xatlas_error(format!(
            "xatlas reported {chart_count} charts for {admitted_count} admitted meshes; \
             refusing to read output meshes"
        )));
    }

    let atlas_width = atlas.width();
    let atlas_height = atlas.height();
    let atlas_count = atlas.atlas_count();

    // Safe to call on the tested build: admitted_hint > 0, mesh count matches,
    // chart_count is at least the number of admitted meshes, and each admitted
    // mesh has at least one AddMesh-accepted face so xatlas creates at least
    // one chart. See the module docs for the dependency limitation.
    let xatlas_meshes = atlas.meshes();
    if xatlas_meshes.len() != admitted_count {
        return Err(xatlas_error(format!(
            "xatlas returned {} output meshes for {admitted_count} admitted meshes",
            xatlas_meshes.len()
        )));
    }

    let mut admitted_outputs = Vec::with_capacity(admitted_count);
    for (mesh, mesh_input) in xatlas_meshes.iter().zip(&owned) {
        admitted_outputs.push(convert_mesh_output(
            mesh,
            mesh_input,
            atlas_width,
            atlas_height,
        )?);
    }

    let mut admitted_outputs = admitted_outputs.into_iter();
    let mut meshes = Vec::with_capacity(inputs.len());
    for (input, &is_admitted) in inputs.iter().zip(&admitted) {
        if is_admitted {
            let output = admitted_outputs.next().ok_or_else(|| {
                xatlas_error("xatlas returned fewer output meshes than admitted inputs")
            })?;
            meshes.push(output);
        } else {
            meshes.push(emulate_invalid_mesh(input));
        }
    }
    if admitted_outputs.next().is_some() {
        return Err(xatlas_error(
            "xatlas returned more output meshes than admitted inputs",
        ));
    }

    Ok(AtlasOutput {
        meshes,
        atlas_width,
        atlas_height,
        atlas_count,
        chart_count,
    })
}

/// Owned, flattened mesh arrays kept alive for the `MeshDecl` borrows.
struct OwnedMesh {
    positions: Vec<f32>,
    normals: Option<Vec<f32>>,
    uvs: Option<Vec<f32>>,
    indices: Vec<u32>,
    face_count: usize,
    vertex_count: usize,
}

fn build_owned_mesh(input: &AtlasInput<'_>) -> OwnedMesh {
    let mut positions = Vec::with_capacity(input.positions.len() * 3);
    for position in input.positions {
        positions.extend_from_slice(position);
    }
    let normals = input.normals.map(|normals| {
        let mut flat = Vec::with_capacity(normals.len() * 3);
        for normal in normals {
            flat.extend_from_slice(normal);
        }
        flat
    });
    let uvs = input.uvs.map(|uvs| {
        let mut flat = Vec::with_capacity(uvs.len() * 2);
        for uv in uvs {
            flat.extend_from_slice(uv);
        }
        flat
    });
    let mut indices = Vec::with_capacity(input.faces.len() * 3);
    for face in input.faces {
        indices.extend_from_slice(face);
    }
    OwnedMesh {
        positions,
        normals,
        uvs,
        indices,
        face_count: input.faces.len(),
        vertex_count: input.positions.len(),
    }
}

/// Pre-FFI validation of one input mesh. Stricter than xatlas for infinities.
fn validate_input(input: &AtlasInput<'_>, mesh_index: usize) -> Result<()> {
    let vertex_count = input.positions.len();
    if vertex_count > u32::MAX as usize {
        return Err(invalid_input(format!(
            "atlas input mesh {mesh_index} has {vertex_count} vertices; \
             xatlas supports at most {}",
            u32::MAX
        )));
    }
    if input.faces.len() > (u32::MAX / 3) as usize {
        return Err(invalid_input(format!(
            "atlas input mesh {mesh_index} has {} faces; xatlas supports at most {}",
            input.faces.len(),
            u32::MAX / 3
        )));
    }
    if let Some(normals) = input.normals
        && normals.len() != vertex_count
    {
        return Err(invalid_input(format!(
            "atlas input mesh {mesh_index} has {} normals for {vertex_count} positions",
            normals.len()
        )));
    }
    if let Some(uvs) = input.uvs
        && uvs.len() != vertex_count
    {
        return Err(invalid_input(format!(
            "atlas input mesh {mesh_index} has {} uvs for {vertex_count} positions",
            uvs.len()
        )));
    }
    for (vertex_index, position) in input.positions.iter().enumerate() {
        if position.iter().any(|component| !component.is_finite()) {
            return Err(invalid_input(format!(
                "atlas input mesh {mesh_index} position {vertex_index} is not finite"
            )));
        }
    }
    if let Some(normals) = input.normals {
        for (vertex_index, normal) in normals.iter().enumerate() {
            if normal.iter().any(|component| !component.is_finite()) {
                return Err(invalid_input(format!(
                    "atlas input mesh {mesh_index} normal {vertex_index} is not finite"
                )));
            }
        }
    }
    if let Some(uvs) = input.uvs {
        for (vertex_index, uv) in uvs.iter().enumerate() {
            if uv.iter().any(|component| !component.is_finite()) {
                return Err(invalid_input(format!(
                    "atlas input mesh {mesh_index} uv {vertex_index} is not finite"
                )));
            }
        }
    }
    for (face_index, face) in input.faces.iter().enumerate() {
        for &vertex in face {
            if vertex as usize >= vertex_count {
                return Err(invalid_input(format!(
                    "atlas input mesh {mesh_index} face {face_index} references vertex {vertex} \
                     but mesh has {vertex_count} vertices"
                )));
            }
        }
    }
    Ok(())
}

/// Full xatlas `AddMesh` acceptance predicate for a triangle.
///
/// Mirrors the C++ operation order: consecutive repeated index,
/// `sqrt(dx*dx + dy*dy + dz*dz) <= 0`, NaN position/normal/UV component, and
/// `sqrt(cross.x^2 + cross.y^2 + cross.z^2) * 0.5 <= FLT_EPSILON`.
fn face_accepted(
    positions: &[[f32; 3]],
    normals: Option<&[[f32; 3]]>,
    uvs: Option<&[[f32; 2]]>,
    face: [u32; 3],
) -> bool {
    for corner in 0..3 {
        let index1 = face[corner];
        let index2 = face[(corner + 1) % 3];
        if index1 == index2 {
            return false;
        }
        let p1 = positions[index1 as usize];
        let p2 = positions[index2 as usize];
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        let dz = p2[2] - p1[2];
        if (dx * dx + dy * dy + dz * dz).sqrt() <= 0.0 {
            return false;
        }
    }
    for &index in &face {
        let position = positions[index as usize];
        if position.iter().any(|component| component.is_nan()) {
            return false;
        }
        if let Some(normals) = normals {
            let normal = normals[index as usize];
            if normal.iter().any(|component| component.is_nan()) {
                return false;
            }
        }
        if let Some(uvs) = uvs {
            let uv = uvs[index as usize];
            if uv.iter().any(|component| component.is_nan()) {
                return false;
            }
        }
    }
    let a = positions[face[0] as usize];
    let b = positions[face[1] as usize];
    let c = positions[face[2] as usize];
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

/// Emulate xatlas `InvalidMeshGeometry::extract` + `BuildOutputMeshes` for a
/// mesh with no accepted face.
fn emulate_invalid_mesh(input: &AtlasInput<'_>) -> AtlasMeshOutput {
    let mut source_to_output: std::collections::BTreeMap<u32, u32> =
        std::collections::BTreeMap::new();
    let mut vertices: Vec<AtlasVertex> = Vec::new();
    let mut faces = Vec::with_capacity(input.faces.len());
    for face in input.faces {
        let mut remapped = [0_u32; 3];
        for (corner, &source) in face.iter().enumerate() {
            let output = match source_to_output.get(&source) {
                Some(&output) => output,
                None => {
                    let output = vertices.len() as u32;
                    source_to_output.insert(source, output);
                    vertices.push(AtlasVertex {
                        uv: [0.0, 0.0],
                        xref: source,
                        atlas_index: -1,
                        chart_index: -1,
                    });
                    output
                }
            };
            remapped[corner] = output;
        }
        faces.push(remapped);
    }
    AtlasMeshOutput {
        vertices,
        faces,
        chart_count: 0,
    }
}

/// Copy one xatlas output mesh into owned vectors with defense-in-depth
/// invariant checks (safe even if a future xatlas build breaks expectations).
fn convert_mesh_output(
    mesh: &xatlas_rs_v2::Mesh<'_>,
    input: &OwnedMesh,
    atlas_width: u32,
    atlas_height: u32,
) -> Result<AtlasMeshOutput> {
    let chart_count = mesh.chart_array.len();
    if chart_count == 0 {
        return Err(xatlas_error(
            "xatlas returned an admitted mesh with zero charts",
        ));
    }
    if mesh.vertex_array.is_empty() {
        return Err(xatlas_error(
            "xatlas returned an admitted mesh with no output vertices",
        ));
    }
    if mesh.index_array.is_empty() {
        return Err(xatlas_error(
            "xatlas returned an admitted mesh with no output indices",
        ));
    }
    let expected_index_count = input.face_count * 3;
    if mesh.index_array.len() != expected_index_count {
        return Err(xatlas_error(format!(
            "xatlas returned {} indices for {} input faces (expected {expected_index_count})",
            mesh.index_array.len(),
            input.face_count
        )));
    }

    let output_vertex_count = mesh.vertex_array.len();
    let mut vertices = Vec::with_capacity(output_vertex_count);
    for (vertex_index, vertex) in mesh.vertex_array.iter().enumerate() {
        if vertex.uv.iter().any(|component| !component.is_finite()) {
            return Err(xatlas_error(format!(
                "xatlas returned a non-finite uv at output vertex {vertex_index}"
            )));
        }
        let uv = normalize_uv(vertex.uv, atlas_width, atlas_height);
        if uv.iter().any(|component| !component.is_finite()) {
            return Err(xatlas_error(format!(
                "normalized uv at output vertex {vertex_index} is not finite"
            )));
        }
        if vertex.xref as usize >= input.vertex_count {
            return Err(xatlas_error(format!(
                "xatlas returned xref {} outside the {}-vertex input mesh",
                vertex.xref, input.vertex_count
            )));
        }
        vertices.push(AtlasVertex {
            uv,
            xref: vertex.xref,
            atlas_index: vertex.atlas_index,
            chart_index: vertex.chart_index,
        });
    }

    let (index_faces, remainder) = mesh.index_array.as_chunks::<3>();
    if !remainder.is_empty() {
        return Err(xatlas_error(format!(
            "xatlas returned an index count not divisible by 3 (remainder {})",
            remainder.len()
        )));
    }
    let mut faces = Vec::with_capacity(input.face_count);
    for chunk in index_faces {
        for &index in chunk {
            if index as usize >= output_vertex_count {
                return Err(xatlas_error(format!(
                    "xatlas returned index {index} outside {output_vertex_count} output vertices"
                )));
            }
        }
        faces.push(*chunk);
    }

    Ok(AtlasMeshOutput {
        vertices,
        faces,
        chart_count: chart_count as u32,
    })
}

/// Reference normalization: divide by the atlas dimensions
/// when both are positive, otherwise emit `[0, 0]`; never clamp.
fn normalize_uv(uv: [f32; 2], atlas_width: u32, atlas_height: u32) -> [f32; 2] {
    if atlas_width > 0 && atlas_height > 0 {
        [uv[0] / atlas_width as f32, uv[1] / atlas_height as f32]
    } else {
        [0.0, 0.0]
    }
}

fn map_add_mesh_error(error: AddMeshError) -> WgMeshError {
    WgMeshError::XatlasError(ErrorDetail::new(match error {
        AddMeshError::Error => "xatlas failed to accept the mesh".to_owned(),
        AddMeshError::IndexOutOfRange => {
            "xatlas rejected a face index outside the vertex buffer".to_owned()
        }
        AddMeshError::InvalidFaceVertexCount => {
            "xatlas rejected an invalid face vertex count".to_owned()
        }
        AddMeshError::InvalidIndexCount => {
            "xatlas rejected an index count not divisible by 3".to_owned()
        }
    }))
}

fn invalid_input(message: impl Into<String>) -> WgMeshError {
    WgMeshError::InvalidInput(ErrorDetail::new(message))
}

fn xatlas_error(message: impl Into<String>) -> WgMeshError {
    WgMeshError::XatlasError(ErrorDetail::new(message))
}

/// Convert core chart options into every xatlas field, leaving `param_func`
/// unset and xatlas defaults for nothing.
fn to_xatlas_chart_options(options: &ChartOptions) -> XatlasChartOptions {
    XatlasChartOptions {
        param_func: None,
        max_chart_area: options.max_chart_area(),
        max_boundary_length: options.max_boundary_length(),
        normal_deviation_weight: options.normal_deviation_weight(),
        roundness_weight: options.roundness_weight(),
        straightness_weight: options.straightness_weight(),
        normal_seam_weight: options.normal_seam_weight(),
        texture_seam_weight: options.texture_seam_weight(),
        max_cost: options.max_cost(),
        max_iterations: options.max_iterations(),
        use_input_mesh_uvs: options.use_input_mesh_uvs(),
        fix_winding: options.fix_winding(),
    }
}

/// Convert core pack options into every xatlas field; `create_image` is always
/// disabled because the wrapper does not expose atlas images.
fn to_xatlas_pack_options(options: &PackOptions) -> XatlasPackOptions {
    XatlasPackOptions {
        max_chart_size: options.max_chart_size(),
        padding: options.padding(),
        texels_per_unit: options.texels_per_unit(),
        resolution: options.resolution(),
        bilinear: options.bilinear(),
        block_align: options.block_align(),
        brute_force: options.brute_force(),
        create_image: false,
        rotate_charts_to_axis: options.rotate_charts_to_axis(),
        rotate_charts: options.rotate_charts(),
    }
}

#[cfg(test)]
mod tests;
