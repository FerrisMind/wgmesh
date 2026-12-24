//! Chart and UV value, option and result types.
//!
//! These types carry the GPU-free contract for UV chart computation and
//! unwrapping: option blocks with reference-compatible defaults, structural chart
//! data, unwrap output data and the combined result. Every constructor and
//! `validate` method reports malformed input as
//! [`WgMeshError::InvalidInput`].

use crate::error::ErrorDetail;
use crate::error::{Result, WgMeshError};
use crate::stats::OpStats;

/// Options for chart computation.
///
/// Defaults match the reference chart computation call site.
///
/// # Examples
///
/// ```
/// use wgmesh_core::ComputeChartsOptions;
///
/// let options = ComputeChartsOptions::default().with_refine_iterations(10);
/// assert_eq!(options.refine_iterations(), 10);
/// options.validate()?;
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComputeChartsOptions {
    threshold_cone_half_angle_rad: f32,
    refine_iterations: u32,
    global_iterations: u32,
    smooth_strength: f32,
    area_penalty_weight: f32,
    perimeter_area_ratio_weight: f32,
}

impl Default for ComputeChartsOptions {
    fn default() -> Self {
        Self {
            threshold_cone_half_angle_rad: std::f32::consts::FRAC_PI_2,
            refine_iterations: 100,
            global_iterations: 3,
            smooth_strength: 1.0,
            area_penalty_weight: 0.1,
            perimeter_area_ratio_weight: 0.0001,
        }
    }
}

impl ComputeChartsOptions {
    /// Returns the maximum cone half-angle threshold in radians.
    pub fn threshold_cone_half_angle_rad(&self) -> f32 {
        self.threshold_cone_half_angle_rad
    }

    /// Returns the number of refinement iterations.
    pub fn refine_iterations(&self) -> u32 {
        self.refine_iterations
    }

    /// Returns the number of global chart-growing iterations.
    pub fn global_iterations(&self) -> u32 {
        self.global_iterations
    }

    /// Returns the normal smoothing strength.
    pub fn smooth_strength(&self) -> f32 {
        self.smooth_strength
    }

    /// Returns the area penalty weight.
    pub fn area_penalty_weight(&self) -> f32 {
        self.area_penalty_weight
    }

    /// Returns the perimeter-to-area ratio weight.
    pub fn perimeter_area_ratio_weight(&self) -> f32 {
        self.perimeter_area_ratio_weight
    }

    /// Returns a copy with the cone half-angle threshold set to
    /// `threshold_cone_half_angle_rad`.
    pub fn with_threshold_cone_half_angle_rad(
        mut self,
        threshold_cone_half_angle_rad: f32,
    ) -> Self {
        self.threshold_cone_half_angle_rad = threshold_cone_half_angle_rad;
        self
    }

    /// Returns a copy with the refinement iteration count set to
    /// `refine_iterations`.
    pub fn with_refine_iterations(mut self, refine_iterations: u32) -> Self {
        self.refine_iterations = refine_iterations;
        self
    }

    /// Returns a copy with the global iteration count set to
    /// `global_iterations`.
    pub fn with_global_iterations(mut self, global_iterations: u32) -> Self {
        self.global_iterations = global_iterations;
        self
    }

    /// Returns a copy with the normal smoothing strength set to
    /// `smooth_strength`.
    pub fn with_smooth_strength(mut self, smooth_strength: f32) -> Self {
        self.smooth_strength = smooth_strength;
        self
    }

    /// Returns a copy with the area penalty weight set to
    /// `area_penalty_weight`.
    pub fn with_area_penalty_weight(mut self, area_penalty_weight: f32) -> Self {
        self.area_penalty_weight = area_penalty_weight;
        self
    }

    /// Returns a copy with the perimeter-to-area ratio weight set to
    /// `perimeter_area_ratio_weight`.
    pub fn with_perimeter_area_ratio_weight(mut self, perimeter_area_ratio_weight: f32) -> Self {
        self.perimeter_area_ratio_weight = perimeter_area_ratio_weight;
        self
    }

    /// Validates the cone threshold and weights.
    ///
    /// The cone threshold must be finite and within `[0, PI]` radians. The
    /// smooth, area and perimeter weights must be finite and non-negative.
    /// Iteration counts may be zero.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when the threshold is outside
    /// `[0, PI]` or not finite, or when a weight is negative, NaN or infinite.
    pub fn validate(&self) -> Result<()> {
        validate_threshold(self.threshold_cone_half_angle_rad)?;
        validate_nonnegative("smooth_strength", self.smooth_strength)?;
        validate_nonnegative("area_penalty_weight", self.area_penalty_weight)?;
        validate_nonnegative(
            "perimeter_area_ratio_weight",
            self.perimeter_area_ratio_weight,
        )
    }
}

/// Options for chart segmentation.
///
/// Defaults mirror the xatlas C++ chart options. No parameterization callback
/// is exposed.
///
/// # Examples
///
/// ```
/// use wgmesh_core::ChartOptions;
///
/// let options = ChartOptions::default().with_max_cost(3.0).with_fix_winding(true);
/// assert_eq!(options.max_cost(), 3.0);
/// assert!(options.fix_winding());
/// options.validate()?;
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChartOptions {
    max_chart_area: f32,
    max_boundary_length: f32,
    normal_deviation_weight: f32,
    roundness_weight: f32,
    straightness_weight: f32,
    normal_seam_weight: f32,
    texture_seam_weight: f32,
    max_cost: f32,
    max_iterations: u32,
    use_input_mesh_uvs: bool,
    fix_winding: bool,
}

impl Default for ChartOptions {
    fn default() -> Self {
        Self {
            max_chart_area: 0.0,
            max_boundary_length: 0.0,
            normal_deviation_weight: 2.0,
            roundness_weight: 0.01,
            straightness_weight: 6.0,
            normal_seam_weight: 4.0,
            texture_seam_weight: 0.5,
            max_cost: 2.0,
            max_iterations: 1,
            use_input_mesh_uvs: false,
            fix_winding: false,
        }
    }
}

impl ChartOptions {
    /// Returns the maximum chart area (`0.0` disables the limit).
    pub fn max_chart_area(&self) -> f32 {
        self.max_chart_area
    }

    /// Returns the maximum chart boundary length (`0.0` disables the limit).
    pub fn max_boundary_length(&self) -> f32 {
        self.max_boundary_length
    }

    /// Returns the normal deviation cost weight.
    pub fn normal_deviation_weight(&self) -> f32 {
        self.normal_deviation_weight
    }

    /// Returns the roundness cost weight.
    pub fn roundness_weight(&self) -> f32 {
        self.roundness_weight
    }

    /// Returns the straightness cost weight.
    pub fn straightness_weight(&self) -> f32 {
        self.straightness_weight
    }

    /// Returns the normal seam cost weight.
    pub fn normal_seam_weight(&self) -> f32 {
        self.normal_seam_weight
    }

    /// Returns the texture seam cost weight.
    pub fn texture_seam_weight(&self) -> f32 {
        self.texture_seam_weight
    }

    /// Returns the maximum chart validity cost.
    pub fn max_cost(&self) -> f32 {
        self.max_cost
    }

    /// Returns the maximum number of chart-growing iterations.
    pub fn max_iterations(&self) -> u32 {
        self.max_iterations
    }

    /// Returns whether input mesh UVs seed chart growth.
    pub fn use_input_mesh_uvs(&self) -> bool {
        self.use_input_mesh_uvs
    }

    /// Returns whether chart winding is corrected.
    pub fn fix_winding(&self) -> bool {
        self.fix_winding
    }

    /// Returns a copy with the maximum chart area set to `max_chart_area`.
    pub fn with_max_chart_area(mut self, max_chart_area: f32) -> Self {
        self.max_chart_area = max_chart_area;
        self
    }

    /// Returns a copy with the maximum boundary length set to
    /// `max_boundary_length`.
    pub fn with_max_boundary_length(mut self, max_boundary_length: f32) -> Self {
        self.max_boundary_length = max_boundary_length;
        self
    }

    /// Returns a copy with the normal deviation weight set to
    /// `normal_deviation_weight`.
    pub fn with_normal_deviation_weight(mut self, normal_deviation_weight: f32) -> Self {
        self.normal_deviation_weight = normal_deviation_weight;
        self
    }

    /// Returns a copy with the roundness weight set to `roundness_weight`.
    pub fn with_roundness_weight(mut self, roundness_weight: f32) -> Self {
        self.roundness_weight = roundness_weight;
        self
    }

    /// Returns a copy with the straightness weight set to `straightness_weight`.
    pub fn with_straightness_weight(mut self, straightness_weight: f32) -> Self {
        self.straightness_weight = straightness_weight;
        self
    }

    /// Returns a copy with the normal seam weight set to `normal_seam_weight`.
    pub fn with_normal_seam_weight(mut self, normal_seam_weight: f32) -> Self {
        self.normal_seam_weight = normal_seam_weight;
        self
    }

    /// Returns a copy with the texture seam weight set to `texture_seam_weight`.
    pub fn with_texture_seam_weight(mut self, texture_seam_weight: f32) -> Self {
        self.texture_seam_weight = texture_seam_weight;
        self
    }

    /// Returns a copy with the maximum validity cost set to `max_cost`.
    pub fn with_max_cost(mut self, max_cost: f32) -> Self {
        self.max_cost = max_cost;
        self
    }

    /// Returns a copy with the chart-growing iteration limit set to
    /// `max_iterations`.
    pub fn with_max_iterations(mut self, max_iterations: u32) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Returns a copy with input-mesh UV seeding enabled or disabled.
    pub fn with_use_input_mesh_uvs(mut self, use_input_mesh_uvs: bool) -> Self {
        self.use_input_mesh_uvs = use_input_mesh_uvs;
        self
    }

    /// Returns a copy with chart winding correction enabled or disabled.
    pub fn with_fix_winding(mut self, fix_winding: bool) -> Self {
        self.fix_winding = fix_winding;
        self
    }

    /// Validates that all `f32` fields are finite and non-negative.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when any `f32` field is negative,
    /// NaN or infinite.
    pub fn validate(&self) -> Result<()> {
        validate_nonnegative("max_chart_area", self.max_chart_area)?;
        validate_nonnegative("max_boundary_length", self.max_boundary_length)?;
        validate_nonnegative("normal_deviation_weight", self.normal_deviation_weight)?;
        validate_nonnegative("roundness_weight", self.roundness_weight)?;
        validate_nonnegative("straightness_weight", self.straightness_weight)?;
        validate_nonnegative("normal_seam_weight", self.normal_seam_weight)?;
        validate_nonnegative("texture_seam_weight", self.texture_seam_weight)?;
        validate_nonnegative("max_cost", self.max_cost)
    }
}

/// Options for packing charts into an atlas.
///
/// Defaults mirror the xatlas C++ pack options. No atlas image output is
/// exposed.
///
/// # Examples
///
/// ```
/// use wgmesh_core::PackOptions;
///
/// let options = PackOptions::default().with_padding(4).with_bilinear(false);
/// assert_eq!(options.padding(), 4);
/// assert!(!options.bilinear());
/// options.validate()?;
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackOptions {
    max_chart_size: u32,
    padding: u32,
    texels_per_unit: f32,
    resolution: u32,
    bilinear: bool,
    block_align: bool,
    brute_force: bool,
    rotate_charts: bool,
    rotate_charts_to_axis: bool,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            max_chart_size: 0,
            padding: 0,
            texels_per_unit: 0.0,
            resolution: 0,
            bilinear: true,
            block_align: false,
            brute_force: false,
            rotate_charts: true,
            rotate_charts_to_axis: true,
        }
    }
}

impl PackOptions {
    /// Returns the maximum chart size in texels (`0` disables the limit).
    pub fn max_chart_size(&self) -> u32 {
        self.max_chart_size
    }

    /// Returns the atlas padding in texels.
    pub fn padding(&self) -> u32 {
        self.padding
    }

    /// Returns the texel density (`0.0` selects an automatic density).
    pub fn texels_per_unit(&self) -> f32 {
        self.texels_per_unit
    }

    /// Returns the target atlas resolution (`0` selects an automatic size).
    pub fn resolution(&self) -> u32 {
        self.resolution
    }

    /// Returns whether bilinear filtering is enabled.
    pub fn bilinear(&self) -> bool {
        self.bilinear
    }

    /// Returns whether chart blocks are aligned.
    pub fn block_align(&self) -> bool {
        self.block_align
    }

    /// Returns whether brute-force packing is used.
    pub fn brute_force(&self) -> bool {
        self.brute_force
    }

    /// Returns whether charts may be rotated.
    pub fn rotate_charts(&self) -> bool {
        self.rotate_charts
    }

    /// Returns whether charts are rotated to an axis.
    pub fn rotate_charts_to_axis(&self) -> bool {
        self.rotate_charts_to_axis
    }

    /// Returns a copy with the maximum chart size set to `max_chart_size`.
    pub fn with_max_chart_size(mut self, max_chart_size: u32) -> Self {
        self.max_chart_size = max_chart_size;
        self
    }

    /// Returns a copy with the atlas padding set to `padding`.
    pub fn with_padding(mut self, padding: u32) -> Self {
        self.padding = padding;
        self
    }

    /// Returns a copy with the texel density set to `texels_per_unit`.
    pub fn with_texels_per_unit(mut self, texels_per_unit: f32) -> Self {
        self.texels_per_unit = texels_per_unit;
        self
    }

    /// Returns a copy with the atlas resolution set to `resolution`.
    pub fn with_resolution(mut self, resolution: u32) -> Self {
        self.resolution = resolution;
        self
    }

    /// Returns a copy with bilinear filtering enabled or disabled.
    pub fn with_bilinear(mut self, bilinear: bool) -> Self {
        self.bilinear = bilinear;
        self
    }

    /// Returns a copy with chart block alignment enabled or disabled.
    pub fn with_block_align(mut self, block_align: bool) -> Self {
        self.block_align = block_align;
        self
    }

    /// Returns a copy with brute-force packing enabled or disabled.
    pub fn with_brute_force(mut self, brute_force: bool) -> Self {
        self.brute_force = brute_force;
        self
    }

    /// Returns a copy with chart rotation enabled or disabled.
    pub fn with_rotate_charts(mut self, rotate_charts: bool) -> Self {
        self.rotate_charts = rotate_charts;
        self
    }

    /// Returns a copy with axis-aligned chart rotation enabled or disabled.
    pub fn with_rotate_charts_to_axis(mut self, rotate_charts_to_axis: bool) -> Self {
        self.rotate_charts_to_axis = rotate_charts_to_axis;
        self
    }

    /// Validates the texel density.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when `texels_per_unit` is
    /// negative, NaN or infinite.
    pub fn validate(&self) -> Result<()> {
        validate_nonnegative("texels_per_unit", self.texels_per_unit)
    }
}

/// Combined options for UV unwrapping.
///
/// Defaults to the nested default option blocks with `return_vmaps = false`.
///
/// # Examples
///
/// ```
/// use wgmesh_core::{PackOptions, UvUnwrapOptions};
///
/// let options = UvUnwrapOptions::default()
///     .with_return_vmaps(true)
///     .with_pack(PackOptions::default().with_padding(2));
/// assert!(options.return_vmaps());
/// assert_eq!(options.pack().padding(), 2);
/// options.validate()?;
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UvUnwrapOptions {
    compute_charts: ComputeChartsOptions,
    chart: ChartOptions,
    pack: PackOptions,
    return_vmaps: bool,
}

impl UvUnwrapOptions {
    /// Returns the chart computation options.
    pub fn compute_charts(&self) -> ComputeChartsOptions {
        self.compute_charts
    }

    /// Returns the chart segmentation options.
    pub fn chart(&self) -> ChartOptions {
        self.chart
    }

    /// Returns the atlas packing options.
    pub fn pack(&self) -> PackOptions {
        self.pack
    }

    /// Returns whether vertex mapping output is requested.
    pub fn return_vmaps(&self) -> bool {
        self.return_vmaps
    }

    /// Returns a copy with the chart computation options set to
    /// `compute_charts`.
    pub fn with_compute_charts(mut self, compute_charts: ComputeChartsOptions) -> Self {
        self.compute_charts = compute_charts;
        self
    }

    /// Returns a copy with the chart segmentation options set to `chart`.
    pub fn with_chart(mut self, chart: ChartOptions) -> Self {
        self.chart = chart;
        self
    }

    /// Returns a copy with the atlas packing options set to `pack`.
    pub fn with_pack(mut self, pack: PackOptions) -> Self {
        self.pack = pack;
        self
    }

    /// Returns a copy with vertex mapping output enabled or disabled.
    pub fn with_return_vmaps(mut self, return_vmaps: bool) -> Self {
        self.return_vmaps = return_vmaps;
        self
    }

    /// Validates all nested option blocks.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when any nested option block
    /// fails its own validation.
    pub fn validate(&self) -> Result<()> {
        self.compute_charts.validate()?;
        self.chart.validate()?;
        self.pack.validate()?;
        Ok(())
    }
}

/// Structural chart output over an original mesh.
///
/// A chart output partitions faces into charts and chart vertices into
/// per-chart ranges:
///
/// - `chart_ids[f]` is the chart of original face `f`.
/// - `vertex_map[r]` is the source mesh vertex of global chart-vertex rank `r`.
/// - `chart_faces` holds three global chart-vertex ranks per chart-sorted face
///   corner.
/// - `chart_vertex_offset` and `chart_face_offset` have `chart_count + 1`
///   entries and partition the chart-vertex ranks and chart-sorted faces per
///   chart.
///
/// The empty mesh is represented by `chart_count = 0`, empty vectors and both
/// offsets equal to `[0]`.
///
/// # Examples
///
/// ```
/// use wgmesh_core::ChartData;
///
/// let charts = ChartData::new(
///     vec![0],
///     vec![0, 1, 2],
///     vec![0, 1, 2],
///     vec![0, 3],
///     vec![0, 1],
///     1,
/// )?;
/// assert_eq!(charts.chart_count(), 1);
/// assert_eq!(charts.num_faces(), 1);
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ChartData {
    chart_ids: Vec<u32>,
    vertex_map: Vec<u32>,
    chart_faces: Vec<u32>,
    chart_vertex_offset: Vec<u32>,
    chart_face_offset: Vec<u32>,
    chart_count: u32,
}

impl ChartData {
    /// Creates validated chart data from its component arrays.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when both offset arrays are not
    /// non-empty with length `chart_count + 1`, when offsets do not start at
    /// zero, are not non-decreasing, or do not end at `vertex_map.len()` and
    /// `chart_ids.len()` respectively, when a chart id is not smaller than
    /// `chart_count`, when `chart_faces.len()` is not three times
    /// `chart_ids.len()`, when per-chart face counts from `chart_ids` disagree
    /// with `chart_face_offset`, or when a chart face rank lies outside its
    /// chart's vertex rank range.
    pub fn new(
        chart_ids: Vec<u32>,
        vertex_map: Vec<u32>,
        chart_faces: Vec<u32>,
        chart_vertex_offset: Vec<u32>,
        chart_face_offset: Vec<u32>,
        chart_count: u32,
    ) -> Result<Self> {
        if chart_vertex_offset.is_empty() || chart_face_offset.is_empty() {
            return Err(WgMeshError::invalid_input(
                "chart data offsets must not be empty",
            ));
        }
        let expected_offset_len = (chart_count as usize).checked_add(1);
        if expected_offset_len != Some(chart_vertex_offset.len())
            || expected_offset_len != Some(chart_face_offset.len())
        {
            return Err(WgMeshError::invalid_input(format!(
                "chart data offsets must have chart_count + 1 = {} entries, got vertex offset \
                 length {} and face offset length {}",
                chart_count.saturating_add(1),
                chart_vertex_offset.len(),
                chart_face_offset.len()
            )));
        }
        if chart_vertex_offset[0] != 0 || chart_face_offset[0] != 0 {
            return Err(WgMeshError::invalid_input(
                "chart data offsets must start at zero",
            ));
        }
        if chart_vertex_offset
            .windows(2)
            .any(|range| range[0] > range[1])
            || chart_face_offset
                .windows(2)
                .any(|range| range[0] > range[1])
        {
            return Err(WgMeshError::invalid_input(
                "chart data offsets must be non-decreasing",
            ));
        }
        let last_vertex = chart_vertex_offset[chart_vertex_offset.len() - 1] as usize;
        if last_vertex != vertex_map.len() {
            return Err(WgMeshError::invalid_input(format!(
                "chart vertex offset must end at vertex_map length {}, got {last_vertex}",
                vertex_map.len()
            )));
        }
        let last_face = chart_face_offset[chart_face_offset.len() - 1] as usize;
        if last_face != chart_ids.len() {
            return Err(WgMeshError::invalid_input(format!(
                "chart face offset must end at chart_ids length {}, got {last_face}",
                chart_ids.len()
            )));
        }
        if chart_ids.len().checked_mul(3) != Some(chart_faces.len()) {
            return Err(WgMeshError::invalid_input(format!(
                "chart_faces length {} must be three times chart_ids length {}",
                chart_faces.len(),
                chart_ids.len()
            )));
        }

        let mut chart_face_counts = vec![0usize; chart_count as usize];
        for &chart_id in &chart_ids {
            if chart_id >= chart_count {
                return Err(WgMeshError::invalid_input(format!(
                    "chart id {chart_id} must be smaller than chart_count {chart_count}"
                )));
            }
            chart_face_counts[chart_id as usize] += 1;
        }
        for (chart, (vertex_range, face_range)) in chart_vertex_offset
            .windows(2)
            .zip(chart_face_offset.windows(2))
            .enumerate()
        {
            let expected_faces = (face_range[1] - face_range[0]) as usize;
            if chart_face_counts[chart] != expected_faces {
                return Err(WgMeshError::invalid_input(format!(
                    "chart {chart} has {} faces in chart_ids but {expected_faces} in \
                     chart_face_offset",
                    chart_face_counts[chart]
                )));
            }
            let face_start = face_range[0] as usize * 3;
            let face_end = face_range[1] as usize * 3;
            let Some(entries) = chart_faces.get(face_start..face_end) else {
                return Err(WgMeshError::invalid_input(format!(
                    "chart {chart} face range {face_start}..{face_end} is out of bounds for {} \
                     chart faces",
                    chart_faces.len()
                )));
            };
            let vertex_start = vertex_range[0];
            let vertex_end = vertex_range[1];
            for &rank in entries {
                if rank < vertex_start || rank >= vertex_end {
                    return Err(WgMeshError::invalid_input(format!(
                        "chart {chart} face vertex rank {rank} is outside chart vertex range \
                         {vertex_start}..{vertex_end}"
                    )));
                }
            }
        }

        Ok(Self {
            chart_ids,
            vertex_map,
            chart_faces,
            chart_vertex_offset,
            chart_face_offset,
            chart_count,
        })
    }

    /// Returns the chart id of each original face.
    pub fn chart_ids(&self) -> &[u32] {
        &self.chart_ids
    }

    /// Returns the source mesh vertex of each global chart-vertex rank.
    pub fn vertex_map(&self) -> &[u32] {
        &self.vertex_map
    }

    /// Returns three global chart-vertex ranks per chart-sorted face corner.
    pub fn chart_faces(&self) -> &[u32] {
        &self.chart_faces
    }

    /// Returns the chart-vertex offset of each chart, followed by the end.
    pub fn chart_vertex_offset(&self) -> &[u32] {
        &self.chart_vertex_offset
    }

    /// Returns the chart-sorted face offset of each chart, followed by the end.
    pub fn chart_face_offset(&self) -> &[u32] {
        &self.chart_face_offset
    }

    /// Returns the number of charts.
    pub fn chart_count(&self) -> u32 {
        self.chart_count
    }

    /// Returns the number of original faces.
    pub fn num_faces(&self) -> usize {
        self.chart_ids.len()
    }

    /// Returns `true` when there are no faces.
    pub fn is_empty(&self) -> bool {
        self.chart_ids.is_empty()
    }
}

/// Unwrapped mesh geometry and atlas layout.
///
/// The output geometry is compacted: `vertices` and `uvs` are parallel and
/// `faces` index into them. `vmapping`, when present, maps each output vertex
/// to the source mesh vertex. The empty output has no vertices, faces, UVs or
/// charts and zero atlas dimensions.
///
/// # Examples
///
/// ```
/// use wgmesh_core::UvUnwrapData;
///
/// let data = UvUnwrapData::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
///     vec![[0, 1, 2]],
///     vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
///     Some(vec![0, 1, 2]),
///     1,
///     512,
///     512,
/// )?;
/// assert!(!data.is_empty());
/// assert_eq!(data.chart_count(), 1);
/// assert_eq!(data.vmapping(), Some([0, 1, 2].as_slice()));
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct UvUnwrapData {
    vertices: Vec<[f32; 3]>,
    faces: Vec<[u32; 3]>,
    uvs: Vec<[f32; 2]>,
    vmapping: Option<Vec<u32>>,
    chart_count: u32,
    atlas_width: u32,
    atlas_height: u32,
}

impl UvUnwrapData {
    /// Creates validated unwrap output data.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when `vertices` and `uvs` have
    /// different lengths, when `vmapping` is `Some` with a length different
    /// from `vertices`, when any face index is not smaller than
    /// `vertices.len()`, or when any vertex or UV coordinate is NaN or
    /// infinite.
    pub fn new(
        vertices: Vec<[f32; 3]>,
        faces: Vec<[u32; 3]>,
        uvs: Vec<[f32; 2]>,
        vmapping: Option<Vec<u32>>,
        chart_count: u32,
        atlas_width: u32,
        atlas_height: u32,
    ) -> Result<Self> {
        if vertices.len() != uvs.len() {
            return Err(WgMeshError::invalid_input(format!(
                "uv unwrap vertices length {} must match uvs length {}",
                vertices.len(),
                uvs.len()
            )));
        }
        if let Some(vmapping) = &vmapping
            && vmapping.len() != vertices.len()
        {
            return Err(WgMeshError::invalid_input(format!(
                "uv unwrap vmapping length {} must match vertices length {}",
                vmapping.len(),
                vertices.len()
            )));
        }
        for &face in &faces {
            for &index in &face {
                if index as usize >= vertices.len() {
                    return Err(WgMeshError::invalid_input(format!(
                        "uv unwrap face index {index} is out of bounds for {} vertices",
                        vertices.len()
                    )));
                }
            }
        }
        for &vertex in &vertices {
            if vertex.iter().any(|value| !value.is_finite()) {
                return Err(WgMeshError::invalid_input(
                    "uv unwrap vertices must be finite",
                ));
            }
        }
        for &uv in &uvs {
            if uv.iter().any(|value| !value.is_finite()) {
                return Err(WgMeshError::invalid_input("uv unwrap uvs must be finite"));
            }
        }
        Ok(Self {
            vertices,
            faces,
            uvs,
            vmapping,
            chart_count,
            atlas_width,
            atlas_height,
        })
    }

    /// Returns the output vertex positions.
    pub fn vertices(&self) -> &[[f32; 3]] {
        &self.vertices
    }

    /// Returns the output triangle faces.
    pub fn faces(&self) -> &[[u32; 3]] {
        &self.faces
    }

    /// Returns the output UV coordinates, parallel to `vertices`.
    pub fn uvs(&self) -> &[[f32; 2]] {
        &self.uvs
    }

    /// Returns the source mesh vertex of each output vertex, when requested.
    pub fn vmapping(&self) -> Option<&[u32]> {
        self.vmapping.as_deref()
    }

    /// Returns the number of charts.
    pub fn chart_count(&self) -> u32 {
        self.chart_count
    }

    /// Returns the atlas width in pixels.
    pub fn atlas_width(&self) -> u32 {
        self.atlas_width
    }

    /// Returns the atlas height in pixels.
    pub fn atlas_height(&self) -> u32 {
        self.atlas_height
    }

    /// Returns `true` when there are no output vertices.
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }
}

/// Combined UV unwrap output and execution statistics.
///
/// # Examples
///
/// ```
/// use std::time::Duration;
/// use wgmesh_core::{Backend, OpStats, UvUnwrapData, UvUnwrapResult};
///
/// let data = UvUnwrapData::new(
///     vec![[0.0; 3]],
///     Vec::new(),
///     vec![[0.0; 2]],
///     None,
///     0,
///     0,
///     0,
/// )?;
/// let stats = OpStats::new(Backend::Cpu, None, 1, 0, Duration::ZERO);
/// let result = UvUnwrapResult::new(data, stats);
/// assert_eq!(result.chart_count(), 0);
/// assert_eq!(result.stats().stages(), 1);
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct UvUnwrapResult {
    data: UvUnwrapData,
    stats: OpStats,
}

impl UvUnwrapResult {
    /// Creates a result from unwrap data and execution statistics.
    pub fn new(data: UvUnwrapData, stats: OpStats) -> Self {
        Self { data, stats }
    }

    /// Returns the unwrap output data.
    pub fn data(&self) -> &UvUnwrapData {
        &self.data
    }

    /// Returns the execution statistics for the unwrap.
    pub fn stats(&self) -> &OpStats {
        &self.stats
    }

    /// Returns the output vertex positions.
    pub fn vertices(&self) -> &[[f32; 3]] {
        self.data.vertices()
    }

    /// Returns the output triangle faces.
    pub fn faces(&self) -> &[[u32; 3]] {
        self.data.faces()
    }

    /// Returns the output UV coordinates.
    pub fn uvs(&self) -> &[[f32; 2]] {
        self.data.uvs()
    }

    /// Returns the source mesh vertex of each output vertex, when requested.
    pub fn vmapping(&self) -> Option<&[u32]> {
        self.data.vmapping()
    }

    /// Returns the number of charts.
    pub fn chart_count(&self) -> u32 {
        self.data.chart_count()
    }

    /// Returns the atlas width in pixels.
    pub fn atlas_width(&self) -> u32 {
        self.data.atlas_width()
    }

    /// Returns the atlas height in pixels.
    pub fn atlas_height(&self) -> u32 {
        self.data.atlas_height()
    }

    /// Returns `true` when there are no output vertices.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

fn validate_threshold(value: f32) -> Result<()> {
    if !value.is_finite() || !(0.0..=std::f32::consts::PI).contains(&value) {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "threshold_cone_half_angle_rad must be finite and within [0, PI], got {value}"
        ))));
    }
    Ok(())
}

fn validate_nonnegative(name: &str, value: f32) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "{name} must be finite and non-negative, got {value}"
        ))));
    }
    Ok(())
}
