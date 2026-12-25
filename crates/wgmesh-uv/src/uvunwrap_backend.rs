//! Optional pure-Rust `uvunwrap` backend.
//!
//! This extension wraps `uvunwrap 0.3` behind the crate's `uvunwrap` feature.
//! It is not used by the default `uv_unwrap_with_charts` path, the robust
//! path, or any reference parity gate, and its UV convention is `uvunwrap`'s own.
//!
//! # Single-page contract
//!
//! [`wgmesh_core::UvUnwrapData`] has no per-vertex atlas page or chart field.
//! A successful result therefore always uses `vmapping = Some(...)` and
//! carries only single-page output: for non-empty input, `uvunwrap` must
//! report exactly one page. Zero pages for non-empty input is malformed output
//! and maps to [`wgmesh_core::WgMeshError::InternalError`]; more than one page,
//! or any output vertex with a page other than `None`/`Some(0)`, maps to
//! [`wgmesh_core::WgMeshError::InvalidInput`] and no partial output.
//! `uvunwrap::OutputVertex::chart` is not carried into the result.
//!
//! # Empty input
//!
//! An input with zero faces is valid for `uvunwrap` and yields an atlas with
//! `chart_count == 0` and `page_count == 0`. The result is empty vertices,
//! faces and UVs, `vmapping = Some(Vec::new())`, `chart_count = 0` and zero
//! atlas dimensions (the zero-page dimensions are normalized to zero).
//!
//! # Error mapping
//!
//! `uvunwrap` input and option validation errors (`InvalidIndexCount`,
//! `IndexOutOfRange`, `NonFinitePosition`, `NonFiniteUv`, `FaceDataLength`,
//! `MixedPolygon`, `UvCount`, `InvalidScale`, `InvalidOption`) map to
//! [`wgmesh_core::WgMeshError::InvalidInput`]. Atlas and chart size limits
//! (`AtlasTooLarge`, `ChartTooLarge`) map to
//! [`wgmesh_core::WgMeshError::LimitExceeded`]. `Cancelled`, malformed output
//! invariants (including non-zero pages for empty input and `page_count == 0`
//! for non-empty input) and unexpected `uvunwrap` errors map to
//! [`wgmesh_core::WgMeshError::InternalError`]. Multi-page rejection maps to
//! [`wgmesh_core::WgMeshError::InvalidInput`]. No error maps to
//! [`wgmesh_core::WgMeshError::XatlasError`]. Every error mapped from
//! `uvunwrap::Error` preserves the original error as the returned
//! [`std::error::Error::source`].

use wgmesh_core::{ErrorDetail, Result, UvUnwrapData, WgMeshError};

/// Crate-owned how-texel-density-and-page-size-are-chosen setting.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Density {
    /// The highest density at which everything fits one `page_size ×
    /// page_size` page, cropped to the rows actually used.
    Auto {
        /// Page width (and maximum height) in texels.
        page_size: u32,
    },
    /// A fixed texel density for consistent texel size across atlases.
    Fixed {
        /// Texels per world unit.
        texels_per_unit: f32,
        /// `None`: one page that grows to fit its content.
        /// `Some(size)`: as many `size × size` pages as needed.
        page_size: Option<u32>,
    },
}

impl Default for Density {
    fn default() -> Self {
        Self::Auto { page_size: 1024 }
    }
}

/// Crate-owned chart-packing algorithm setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Packing {
    /// Pack rasterized chart shapes so charts nest into concavities.
    #[default]
    Shape,
    /// Pack charts into rows sorted by height.
    Fast,
}

/// Crate-owned options for the optional `uvunwrap` backend.
///
/// Defaults and field meanings mirror the wrapped backend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Maximum angle in degrees between a face normal and its chart's average
    /// normal. Default `70`.
    pub max_chart_angle: f32,
    /// Maximum allowed ratio between relative UV area and relative surface
    /// area. Default `4`.
    pub max_area_distortion: f32,
    /// Largest chart surface area in world units (`0`: no limit). Default `0`.
    pub max_chart_area: f32,
    /// Largest chart boundary length in world units (`0`: no limit).
    /// Default `0`.
    pub max_boundary_length: f32,
    /// Texel density and page size. Default [`Density::Auto`] with a
    /// 1024-texel page.
    pub density: Density,
    /// Empty texels around each chart. Default `2`.
    pub padding: u32,
    /// Allow rotating charts by multiples of 90° during packing. Default
    /// `true`.
    pub allow_rotation: bool,
    /// Packing algorithm. Default [`Packing::Shape`].
    pub packing: Packing,
    /// Largest chart width or height in texels, excluding padding (`0`: no
    /// limit). Default `0`.
    pub max_chart_size: u32,
    /// Align charts to 4×4 texel blocks. Default `false`.
    pub block_align: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_chart_angle: 70.0,
            max_area_distortion: 4.0,
            max_chart_area: 0.0,
            max_boundary_length: 0.0,
            density: Density::default(),
            padding: 2,
            allow_rotation: true,
            packing: Packing::default(),
            max_chart_size: 0,
            block_align: false,
        }
    }
}

fn upstream_density(density: Density) -> uvunwrap::Density {
    match density {
        Density::Auto { page_size } => uvunwrap::Density::Auto { page_size },
        Density::Fixed {
            texels_per_unit,
            page_size,
        } => uvunwrap::Density::Fixed {
            texels_per_unit,
            page_size,
        },
    }
}

fn upstream_packing(packing: Packing) -> uvunwrap::Packing {
    match packing {
        Packing::Shape => uvunwrap::Packing::Shape,
        Packing::Fast => uvunwrap::Packing::Fast,
    }
}

fn upstream_options(options: Options) -> uvunwrap::Options {
    uvunwrap::Options {
        max_chart_angle: options.max_chart_angle,
        max_area_distortion: options.max_area_distortion,
        max_chart_area: options.max_chart_area,
        max_boundary_length: options.max_boundary_length,
        density: upstream_density(options.density),
        padding: options.padding,
        allow_rotation: options.allow_rotation,
        packing: upstream_packing(options.packing),
        max_chart_size: options.max_chart_size,
        block_align: options.block_align,
    }
}

/// Unwraps a single indexed triangle mesh with the optional `uvunwrap`
/// backend.
///
/// `faces` are flattened into the index list expected by `uvunwrap`, and
/// `uvunwrap::generate` is called with one input mesh. Output vertices are
/// rebuilt from the input positions using `OutputVertex::xref`, so
/// `vertices()[i] == vertices[vmapping()[i]]` and `vmapping` is always
/// present.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] for `uvunwrap` input or option
/// validation errors and for multi-page output, [`WgMeshError::LimitExceeded`]
/// for atlas or chart size limits, and [`WgMeshError::InternalError`] for
/// cancelled work or malformed output invariants (unexpected mesh count,
/// `page_count == 0` for non-empty input, non-triple index count, out-of-range
/// `xref`, non-finite UV, or an unexpected empty-atlas shape). See the module
/// documentation for the full mapping and the single-page and empty-input
/// contracts.
pub fn uv_unwrap_uvunwrap(
    vertices: &[[f32; 3]],
    faces: &[[u32; 3]],
    options: Options,
) -> Result<UvUnwrapData> {
    let mut flat_indices = Vec::with_capacity(faces.len().saturating_mul(3));
    for face in faces {
        flat_indices.extend_from_slice(face);
    }
    let input = uvunwrap::MeshInput::new(vertices, &flat_indices);
    let options = upstream_options(options);
    let atlas = uvunwrap::generate(&[input], &options).map_err(map_error)?;
    if atlas.meshes.len() != 1 {
        return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
            "uvunwrap returned {} output meshes for one input mesh",
            atlas.meshes.len()
        ))));
    }

    validate_page_contract(faces.is_empty(), atlas.chart_count, atlas.page_count)?;

    if faces.is_empty() {
        return UvUnwrapData::new(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Some(Vec::new()),
            0,
            0,
            0,
        );
    }

    let output = &atlas.meshes[0];
    if output.indices.len() % 3 != 0 {
        return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
            "uvunwrap output index count {} is not a multiple of 3",
            output.indices.len()
        ))));
    }
    if let Some(vertex) = output
        .vertices
        .iter()
        .find(|v| !matches!(v.page, None | Some(0)))
    {
        return Err(WgMeshError::invalid_input(format!(
            "uvunwrap output vertex uses atlas page {:?}; the single-page contract accepts only page 0",
            vertex.page
        )));
    }

    let mut out_vertices = Vec::with_capacity(output.vertices.len());
    let mut out_uvs = Vec::with_capacity(output.vertices.len());
    let mut vmapping = Vec::with_capacity(output.vertices.len());
    for vertex in &output.vertices {
        let xref = vertex.xref as usize;
        if xref >= vertices.len() {
            return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
                "uvunwrap output xref {xref} is out of bounds for {} input vertices",
                vertices.len()
            ))));
        }
        if vertex.uv.iter().any(|value| !value.is_finite()) {
            return Err(WgMeshError::InternalError(ErrorDetail::new(
                "uvunwrap output contains a non-finite UV".to_string(),
            )));
        }
        out_vertices.push(vertices[xref]);
        out_uvs.push(vertex.uv);
        vmapping.push(vertex.xref);
    }

    let mut out_faces = Vec::with_capacity(output.indices.len() / 3);
    for &face in output.indices.as_chunks::<3>().0 {
        if face
            .iter()
            .any(|&index| index as usize >= out_vertices.len())
        {
            return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
                "uvunwrap output face index is out of bounds for {} output vertices",
                out_vertices.len()
            ))));
        }
        out_faces.push(face);
    }

    UvUnwrapData::new(
        out_vertices,
        out_faces,
        out_uvs,
        Some(vmapping),
        atlas.chart_count,
        atlas.width,
        atlas.height,
    )
}

/// Enforce the single-page / empty-input output contract.
///
/// * Empty input must report zero charts and zero pages (otherwise malformed
///   backend output: `InternalError`).
/// * Non-empty input must report exactly one page. Zero pages is malformed
///   backend output (`InternalError`); more than one page violates the
///   single-page contract (`InvalidInput`).
fn validate_page_contract(faces_empty: bool, chart_count: u32, page_count: u32) -> Result<()> {
    if faces_empty {
        if chart_count != 0 || page_count != 0 {
            return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
                "uvunwrap empty input returned {chart_count} charts on {page_count} pages"
            ))));
        }
        return Ok(());
    }
    if page_count == 0 {
        return Err(WgMeshError::InternalError(ErrorDetail::new(format!(
            "uvunwrap non-empty input reported {chart_count} charts on 0 atlas pages"
        ))));
    }
    if page_count > 1 {
        return Err(WgMeshError::invalid_input(format!(
            "uvunwrap output uses {page_count} atlas pages; \
             the single-page contract accepts only one page"
        )));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum MappedCategory {
    InvalidInput,
    LimitExceeded,
    InternalError,
}

fn map_error(error: uvunwrap::Error) -> WgMeshError {
    let (category, prefix) = match &error {
        uvunwrap::Error::InvalidIndexCount { .. }
        | uvunwrap::Error::IndexOutOfRange { .. }
        | uvunwrap::Error::NonFinitePosition { .. }
        | uvunwrap::Error::NonFiniteUv { .. }
        | uvunwrap::Error::FaceDataLength { .. }
        | uvunwrap::Error::MixedPolygon { .. }
        | uvunwrap::Error::UvCount { .. }
        | uvunwrap::Error::InvalidScale { .. }
        | uvunwrap::Error::InvalidOption { .. } => {
            (MappedCategory::InvalidInput, "uvunwrap rejected input")
        }
        uvunwrap::Error::AtlasTooLarge { .. } | uvunwrap::Error::ChartTooLarge { .. } => {
            (MappedCategory::LimitExceeded, "uvunwrap limit exceeded")
        }
        uvunwrap::Error::Cancelled => (MappedCategory::InternalError, "uvunwrap cancelled"),
        _ => (MappedCategory::InternalError, "uvunwrap failed"),
    };
    let detail = ErrorDetail::with_source(format!("{prefix}: {error}"), error);
    match category {
        MappedCategory::InvalidInput => WgMeshError::InvalidInput(detail),
        MappedCategory::LimitExceeded => WgMeshError::LimitExceeded(detail),
        MappedCategory::InternalError => WgMeshError::InternalError(detail),
    }
}

#[cfg(test)]
mod tests;
