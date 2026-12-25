//! Default reference-compatible `uv_unwrap` host assembly over a chart
//! partition.
//!
//! The assembly follows the reference structure: every chart
//! becomes one xatlas input mesh in chart id order, all chart inputs are passed
//! to a single xatlas atlas, and the per-chart outputs are concatenated in the
//! same order with each chart's face indices shifted by the number of output
//! vertices gathered so far. UVs come from the safe wrapper already normalized
//! by the atlas dimensions (with the zero-dimension `[0, 0]` rule); this module
//! never clamps or re-normalizes them.
//!
//! Malformed options and malformed chart partitions return
//! [`WgMeshError::InvalidInput`] before xatlas runs. Output-invariant failures
//! from xatlas or the wrapper return [`WgMeshError::XatlasError`], and output
//! vertex/face counts that would exceed `u32` return
//! [`WgMeshError::LimitExceeded`].

use wgmesh_core::ErrorDetail;
use wgmesh_core::{ChartData, Result, UvUnwrapData, UvUnwrapOptions, WgMeshError};

use crate::xatlas_safe::{AtlasInput, AtlasOutput, run_atlas};

/// One chart's local xatlas input mesh plus its source-vertex map slice.
struct ChartMesh<'a> {
    positions: Vec<[f32; 3]>,
    faces: Vec<[u32; 3]>,
    vmap: &'a [u32],
}

/// Unwraps `faces` using the chart partition in `charts` and the reference default
/// xatlas flow.
///
/// Every chart in `charts` is added as one input mesh to a single xatlas atlas
/// in chart id order with `options.chart()` and `options.pack()`; no normals or
/// UV hints are supplied. The output vertices/UVs/faces are concatenated in
/// chart order following the reference behavior: each output vertex maps
/// through the chart's vertex map slice to a source vertex in `positions`, and
/// each chart's faces are shifted by the accumulated output vertex count.
///
/// Empty `faces` (with an empty chart partition) returns an empty
/// [`UvUnwrapData`] with `chart_count = 0`, zero atlas dimensions and
/// `vmapping = Some(Vec::new())` only when `options.return_vmaps()` is set;
/// xatlas is not called.
///
/// [`UvUnwrapData::chart_count`] is the number of charts in `charts`, including
/// charts whose faces are all rejected by xatlas (those contribute emulated
/// zero-UV geometry through the wrapper). Atlas dimensions are the wrapper's
/// packed dimensions.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] when `options` fails validation, when
/// `charts` is structurally inconsistent or does not match `faces`/`positions`,
/// when a chart face rank is outside its chart's local vertex range, when a
/// non-empty face list has a non-empty chart partition, or when vertex indices
/// in `faces` are out of range. Returns [`WgMeshError::XatlasError`] for xatlas
/// failures and wrapper output-invariant violations. Returns
/// [`WgMeshError::LimitExceeded`] when the assembled vertex or shifted face
/// index count cannot be represented in `u32`.
///
/// # Examples
///
/// ```
/// use wgmesh_core::{ChartData, UvUnwrapOptions};
/// use wgmesh_uv::uv_unwrap_with_charts;
///
/// let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
/// let faces = [[0, 1, 2]];
/// let charts = ChartData::new(
///     vec![0],
///     vec![0, 1, 2],
///     vec![0, 1, 2],
///     vec![0, 3],
///     vec![0, 1],
///     1,
/// )?;
/// let result = uv_unwrap_with_charts(
///     &positions,
///     &faces,
///     &charts,
///     &UvUnwrapOptions::default(),
/// )?;
/// assert_eq!(result.faces().len(), 1);
/// assert_eq!(result.chart_count(), 1);
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
pub fn uv_unwrap_with_charts(
    positions: &[[f32; 3]],
    faces: &[[u32; 3]],
    charts: &ChartData,
    options: &UvUnwrapOptions,
) -> Result<UvUnwrapData> {
    options.validate()?;
    validate_chart_data(positions.len(), faces, charts)?;

    if faces.is_empty() {
        if charts.chart_count() != 0 {
            return Err(invalid_input(format!(
                "empty faces require an empty chart partition, got {} charts",
                charts.chart_count()
            )));
        }
        return UvUnwrapData::new(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            options.return_vmaps().then(Vec::new),
            0,
            0,
            0,
        );
    }

    let chart_meshes = build_chart_meshes(positions, charts)?;
    let inputs: Vec<AtlasInput<'_>> = chart_meshes
        .iter()
        .map(|chart| AtlasInput {
            positions: &chart.positions,
            normals: None,
            uvs: None,
            faces: &chart.faces,
        })
        .collect();
    let chart_options = options.chart();
    let pack_options = options.pack();
    let atlas = run_atlas(&inputs, &chart_options, &pack_options)?;

    assemble_output(
        positions,
        &chart_meshes,
        &atlas,
        options.return_vmaps(),
        charts.chart_count(),
    )
}

/// Validates options-independent chart structure and index bounds.
fn validate_chart_data(vertex_count: usize, faces: &[[u32; 3]], charts: &ChartData) -> Result<()> {
    let chart_count = usize::try_from(charts.chart_count())
        .map_err(|_| invalid_input("chart count does not fit in usize"))?;
    let expected_offset_len = chart_count
        .checked_add(1)
        .ok_or_else(|| invalid_input("chart count overflows the offset length"))?;
    let vertex_offsets = charts.chart_vertex_offset();
    let face_offsets = charts.chart_face_offset();
    if vertex_offsets.len() != expected_offset_len || face_offsets.len() != expected_offset_len {
        return Err(invalid_input(format!(
            "chart offsets must have chart_count + 1 = {expected_offset_len} entries, got vertex \
             offset length {} and face offset length {}",
            vertex_offsets.len(),
            face_offsets.len()
        )));
    }
    if vertex_offsets[0] != 0 || face_offsets[0] != 0 {
        return Err(invalid_input("chart offsets must start at zero"));
    }
    if vertex_offsets.windows(2).any(|range| range[0] > range[1])
        || face_offsets.windows(2).any(|range| range[0] > range[1])
    {
        return Err(invalid_input("chart offsets must be non-decreasing"));
    }

    let chart_ids = charts.chart_ids();
    let vertex_map = charts.vertex_map();
    let chart_faces = charts.chart_faces();
    if chart_ids.len() != faces.len() {
        return Err(invalid_input(format!(
            "chart face count {} must match mesh face count {}",
            chart_ids.len(),
            faces.len()
        )));
    }
    if vertex_offsets.last().map(|&value| value as usize) != Some(vertex_map.len()) {
        return Err(invalid_input(format!(
            "chart vertex offset must end at vertex_map length {}, got {:?}",
            vertex_map.len(),
            vertex_offsets.last()
        )));
    }
    if face_offsets.last().map(|&value| value as usize) != Some(chart_ids.len()) {
        return Err(invalid_input(format!(
            "chart face offset must end at chart_ids length {}, got {:?}",
            chart_ids.len(),
            face_offsets.last()
        )));
    }
    let expected_chart_faces = chart_ids
        .len()
        .checked_mul(3)
        .ok_or_else(|| invalid_input("chart face count overflows three corners per face"))?;
    if chart_faces.len() != expected_chart_faces {
        return Err(invalid_input(format!(
            "chart_faces length {} must be three times chart_ids length {}",
            chart_faces.len(),
            chart_ids.len()
        )));
    }

    let mut chart_face_counts = vec![0usize; chart_count];
    for &chart_id in chart_ids {
        let count = chart_face_counts
            .get_mut(chart_id as usize)
            .ok_or_else(|| {
                invalid_input(format!(
                    "chart id {chart_id} must be smaller than chart_count {}",
                    charts.chart_count()
                ))
            })?;
        *count += 1;
    }
    for (chart, (vertex_range, face_range)) in vertex_offsets
        .windows(2)
        .zip(face_offsets.windows(2))
        .enumerate()
    {
        let expected_faces = (face_range[1] - face_range[0]) as usize;
        if chart_face_counts[chart] != expected_faces {
            return Err(invalid_input(format!(
                "chart {chart} has {} faces in chart_ids but {expected_faces} in chart_face_offset",
                chart_face_counts[chart]
            )));
        }
        let face_start = (face_range[0] as usize)
            .checked_mul(3)
            .ok_or_else(|| invalid_input(format!("chart {chart} face offset overflows")))?;
        let face_end = (face_range[1] as usize)
            .checked_mul(3)
            .ok_or_else(|| invalid_input(format!("chart {chart} face offset overflows")))?;
        let entries = chart_faces.get(face_start..face_end).ok_or_else(|| {
            invalid_input(format!(
                "chart {chart} face range {face_start}..{face_end} is outside {} chart faces",
                chart_faces.len()
            ))
        })?;
        for &rank in entries {
            if rank < vertex_range[0] || rank >= vertex_range[1] {
                return Err(invalid_input(format!(
                    "chart {chart} face vertex rank {rank} is outside chart vertex range {}..{}",
                    vertex_range[0], vertex_range[1]
                )));
            }
        }
    }

    for (rank, &source) in vertex_map.iter().enumerate() {
        if source as usize >= vertex_count {
            return Err(invalid_input(format!(
                "chart vertex map entry {rank} references source vertex {source} but mesh has \
                 {vertex_count} vertices"
            )));
        }
    }
    for (face_index, face) in faces.iter().enumerate() {
        for &index in face {
            if index as usize >= vertex_count {
                return Err(invalid_input(format!(
                    "face {face_index} references vertex {index} but mesh has {vertex_count} \
                     vertices"
                )));
            }
        }
    }
    Ok(())
}

/// Builds one local xatlas mesh per chart in chart id order.
fn build_chart_meshes<'a>(
    positions: &[[f32; 3]],
    charts: &'a ChartData,
) -> Result<Vec<ChartMesh<'a>>> {
    let chart_count = charts.chart_count() as usize;
    let vertex_offsets = charts.chart_vertex_offset();
    let face_offsets = charts.chart_face_offset();
    let vertex_map = charts.vertex_map();
    let chart_faces = charts.chart_faces();

    let mut chart_meshes = Vec::with_capacity(chart_count);
    for (chart, (vertex_range, face_range)) in vertex_offsets
        .windows(2)
        .zip(face_offsets.windows(2))
        .enumerate()
    {
        let vertex_start = vertex_range[0] as usize;
        let vertex_end = vertex_range[1] as usize;
        let vmap = vertex_map.get(vertex_start..vertex_end).ok_or_else(|| {
            invalid_input(format!(
                "chart {chart} vertex range {vertex_start}..{vertex_end} is outside {} chart \
                     vertices",
                vertex_map.len()
            ))
        })?;
        let mut local_positions = Vec::with_capacity(vmap.len());
        for &source in vmap {
            let position = positions.get(source as usize).copied().ok_or_else(|| {
                invalid_input(format!(
                    "chart {chart} vertex map references source vertex {source} but mesh has {} \
                     vertices",
                    positions.len()
                ))
            })?;
            local_positions.push(position);
        }

        let face_start = (face_range[0] as usize)
            .checked_mul(3)
            .ok_or_else(|| invalid_input(format!("chart {chart} face offset overflows")))?;
        let face_end = (face_range[1] as usize)
            .checked_mul(3)
            .ok_or_else(|| invalid_input(format!("chart {chart} face offset overflows")))?;
        let ranks = chart_faces.get(face_start..face_end).ok_or_else(|| {
            invalid_input(format!(
                "chart {chart} face range {face_start}..{face_end} is outside {} chart faces",
                chart_faces.len()
            ))
        })?;
        let (rank_faces, remainder) = ranks.as_chunks::<3>();
        if !remainder.is_empty() {
            return Err(invalid_input(format!(
                "chart {chart} has {} chart face corners, not a multiple of three",
                ranks.len()
            )));
        }
        let local_vertex_count = vmap.len();
        let mut local_faces = Vec::with_capacity(rank_faces.len());
        for (face_index, ranks_triple) in rank_faces.iter().enumerate() {
            let mut local_face = [0u32; 3];
            for (corner, &rank) in ranks_triple.iter().enumerate() {
                let local = rank.checked_sub(vertex_range[0]).ok_or_else(|| {
                    invalid_input(format!(
                        "chart {chart} face {face_index} corner {corner} rank {rank} is below \
                         chart vertex offset {}",
                        vertex_range[0]
                    ))
                })?;
                if local as usize >= local_vertex_count {
                    return Err(invalid_input(format!(
                        "chart {chart} face {face_index} corner {corner} local vertex {local} is \
                         outside {local_vertex_count} chart vertices"
                    )));
                }
                local_face[corner] = local;
            }
            local_faces.push(local_face);
        }

        chart_meshes.push(ChartMesh {
            positions: local_positions,
            faces: local_faces,
            vmap,
        });
    }
    Ok(chart_meshes)
}

/// Concatenates wrapper outputs in reference chart order.
fn assemble_output(
    positions: &[[f32; 3]],
    chart_meshes: &[ChartMesh<'_>],
    atlas: &AtlasOutput,
    return_vmaps: bool,
    chart_count: u32,
) -> Result<UvUnwrapData> {
    if atlas.meshes.len() != chart_meshes.len() {
        return Err(xatlas_error(format!(
            "xatlas returned {} chart outputs for {} chart inputs",
            atlas.meshes.len(),
            chart_meshes.len()
        )));
    }

    let mut vmaps: Vec<u32> = Vec::new();
    let mut result_faces: Vec<[u32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut vertex_count = 0u32;
    for (chart_index, (chart, output)) in chart_meshes.iter().zip(&atlas.meshes).enumerate() {
        for (vertex_index, vertex) in output.vertices.iter().enumerate() {
            let source = chart
                .vmap
                .get(vertex.xref as usize)
                .copied()
                .ok_or_else(|| {
                    xatlas_error(format!(
                        "xatlas output vertex {vertex_index} of chart {chart_index} has xref {} \
                     outside the {} chart vertices",
                        vertex.xref,
                        chart.vmap.len()
                    ))
                })?;
            vmaps.push(source);
            uvs.push(vertex.uv);
        }
        for (face_index, &face) in output.faces.iter().enumerate() {
            for &index in &face {
                if index as usize >= output.vertices.len() {
                    return Err(xatlas_error(format!(
                        "xatlas output face {face_index} of chart {chart_index} references vertex \
                         {index} outside {} chart output vertices",
                        output.vertices.len()
                    )));
                }
            }
            result_faces.push(shift_face(face, vertex_count)?);
        }
        let chart_vertices = u32::try_from(output.vertices.len()).map_err(|_| {
            limit_exceeded(format!(
                "chart {chart_index} output has {} vertices, exceeding u32",
                output.vertices.len()
            ))
        })?;
        vertex_count = vertex_count.checked_add(chart_vertices).ok_or_else(|| {
            limit_exceeded(format!(
                "assembled vertex count exceeds u32 at chart {chart_index}"
            ))
        })?;
    }

    let expected_faces: usize = chart_meshes.iter().map(|chart| chart.faces.len()).sum();
    if result_faces.len() != expected_faces {
        return Err(xatlas_error(format!(
            "assembled {} faces for {expected_faces} input chart faces",
            result_faces.len()
        )));
    }

    let mut vertices = Vec::with_capacity(vmaps.len());
    for &source in &vmaps {
        let position = positions.get(source as usize).copied().ok_or_else(|| {
            xatlas_error(format!(
                "assembled vertex map references source vertex {source} outside {} vertices",
                positions.len()
            ))
        })?;
        vertices.push(position);
    }

    let vmapping = return_vmaps.then_some(vmaps);
    UvUnwrapData::new(
        vertices,
        result_faces,
        uvs,
        vmapping,
        chart_count,
        atlas.atlas_width,
        atlas.atlas_height,
    )
}

/// Shifts one chart face by the accumulated output vertex count with checked
/// `u32` arithmetic.
fn shift_face(face: [u32; 3], offset: u32) -> Result<[u32; 3]> {
    let mut shifted = [0u32; 3];
    for (corner, &index) in face.iter().enumerate() {
        shifted[corner] = index.checked_add(offset).ok_or_else(|| {
            limit_exceeded(format!(
                "shifted face index {index} by offset {offset} overflows u32"
            ))
        })?;
    }
    Ok(shifted)
}

fn invalid_input(message: impl Into<String>) -> WgMeshError {
    WgMeshError::InvalidInput(ErrorDetail::new(message))
}

fn xatlas_error(message: impl Into<String>) -> WgMeshError {
    WgMeshError::XatlasError(ErrorDetail::new(message))
}

fn limit_exceeded(message: impl Into<String>) -> WgMeshError {
    WgMeshError::LimitExceeded(ErrorDetail::new(message))
}

#[cfg(test)]
mod tests;
