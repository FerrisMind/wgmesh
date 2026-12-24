//! Operation option types and signed-distance modes.
//!
//! All option types expose private fields, accessors and consuming `with_*`
//! builders. Use [`Default`] for reference-compatible defaults.

use crate::error::ErrorDetail;
use crate::error::{Result, WgMeshError};

/// Options for QEM mesh simplification.
///
/// # Examples
///
/// ```
/// use wgmesh_core::SimplifyOptions;
///
/// let options = SimplifyOptions::default().with_target_faces(100);
/// assert_eq!(options.target_faces(), 100);
/// options.validate()?;
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimplifyOptions {
    target_faces: usize,
    thresh: f32,
    lambda_edge_length: f32,
    lambda_skinny: f32,
}

impl Default for SimplifyOptions {
    fn default() -> Self {
        Self {
            target_faces: usize::MAX,
            thresh: 1e-8,
            lambda_edge_length: 1e-2,
            lambda_skinny: 1e-3,
        }
    }
}

impl SimplifyOptions {
    /// Returns the target face count.
    pub fn target_faces(&self) -> usize {
        self.target_faces
    }

    /// Returns the collapse cost threshold.
    pub fn thresh(&self) -> f32 {
        self.thresh
    }

    /// Returns the edge-length penalty weight.
    pub fn lambda_edge_length(&self) -> f32 {
        self.lambda_edge_length
    }

    /// Returns the skinny-triangle penalty weight.
    pub fn lambda_skinny(&self) -> f32 {
        self.lambda_skinny
    }

    /// Returns a copy with the target face count set to `target_faces`.
    pub fn with_target_faces(mut self, target_faces: usize) -> Self {
        self.target_faces = target_faces;
        self
    }

    /// Returns a copy with the collapse cost threshold set to `thresh`.
    pub fn with_thresh(mut self, thresh: f32) -> Self {
        self.thresh = thresh;
        self
    }

    /// Returns a copy with the edge-length penalty weight set to `lambda_edge_length`.
    pub fn with_lambda_edge_length(mut self, lambda_edge_length: f32) -> Self {
        self.lambda_edge_length = lambda_edge_length;
        self
    }

    /// Returns a copy with the skinny-triangle penalty weight set to `lambda_skinny`.
    pub fn with_lambda_skinny(mut self, lambda_skinny: f32) -> Self {
        self.lambda_skinny = lambda_skinny;
        self
    }

    /// Validates that the target is non-zero and weights are finite and non-negative.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when `target_faces` is zero or
    /// any weight is negative, NaN or infinite.
    pub fn validate(&self) -> Result<()> {
        if self.target_faces == 0 {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                "simplify target_faces must be greater than zero",
            )));
        }
        validate_nonnegative("thresh", self.thresh)?;
        validate_nonnegative("lambda_edge_length", self.lambda_edge_length)?;
        validate_nonnegative("lambda_skinny", self.lambda_skinny)?;
        Ok(())
    }
}

/// Options for removing degenerate faces.
///
/// # Examples
///
/// ```
/// use wgmesh_core::RemoveDegenerateOptions;
///
/// let options = RemoveDegenerateOptions::default().with_abs_thresh(1e-20);
/// assert_eq!(options.abs_thresh(), 1e-20);
/// options.validate()?;
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemoveDegenerateOptions {
    abs_thresh: f32,
    rel_thresh: f32,
}

impl Default for RemoveDegenerateOptions {
    fn default() -> Self {
        Self {
            abs_thresh: 1e-24,
            rel_thresh: 1e-12,
        }
    }
}

impl RemoveDegenerateOptions {
    /// Returns the absolute area threshold.
    pub fn abs_thresh(&self) -> f32 {
        self.abs_thresh
    }

    /// Returns the relative area threshold.
    pub fn rel_thresh(&self) -> f32 {
        self.rel_thresh
    }

    /// Returns a copy with the absolute area threshold set to `abs_thresh`.
    pub fn with_abs_thresh(mut self, abs_thresh: f32) -> Self {
        self.abs_thresh = abs_thresh;
        self
    }

    /// Returns a copy with the relative area threshold set to `rel_thresh`.
    pub fn with_rel_thresh(mut self, rel_thresh: f32) -> Self {
        self.rel_thresh = rel_thresh;
        self
    }

    /// Validates that both thresholds are finite and non-negative.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when a threshold is negative,
    /// NaN or infinite.
    pub fn validate(&self) -> Result<()> {
        validate_nonnegative("abs_thresh", self.abs_thresh)?;
        validate_nonnegative("rel_thresh", self.rel_thresh)?;
        Ok(())
    }
}

/// Options for filling boundary holes.
///
/// # Examples
///
/// ```
/// use wgmesh_core::FillHolesOptions;
///
/// let options = FillHolesOptions::default().with_max_hole_perimeter(0.1);
/// assert_eq!(options.max_hole_perimeter(), 0.1);
/// options.validate()?;
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FillHolesOptions {
    max_hole_perimeter: f32,
}

impl Default for FillHolesOptions {
    fn default() -> Self {
        Self {
            max_hole_perimeter: 3e-2,
        }
    }
}

impl FillHolesOptions {
    /// Returns the maximum hole perimeter that will be filled.
    pub fn max_hole_perimeter(&self) -> f32 {
        self.max_hole_perimeter
    }

    /// Returns a copy with the maximum hole perimeter set to `max_hole_perimeter`.
    pub fn with_max_hole_perimeter(mut self, max_hole_perimeter: f32) -> Self {
        self.max_hole_perimeter = max_hole_perimeter;
        self
    }

    /// Validates that the maximum perimeter is finite and non-negative.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when `max_hole_perimeter` is
    /// negative, NaN or infinite.
    pub fn validate(&self) -> Result<()> {
        validate_nonnegative("max_hole_perimeter", self.max_hole_perimeter)
    }
}

/// Options for removing small connected components.
///
/// # Examples
///
/// ```
/// use wgmesh_core::RemoveSmallComponentsOptions;
///
/// let options = RemoveSmallComponentsOptions::default().with_min_area(0.5);
/// assert_eq!(options.min_area(), 0.5);
/// options.validate()?;
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemoveSmallComponentsOptions {
    min_area: f32,
}

impl Default for RemoveSmallComponentsOptions {
    fn default() -> Self {
        Self { min_area: 0.0 }
    }
}

impl RemoveSmallComponentsOptions {
    /// Returns the minimum component area that will be kept.
    pub fn min_area(&self) -> f32 {
        self.min_area
    }

    /// Returns a copy with the minimum component area set to `min_area`.
    pub fn with_min_area(mut self, min_area: f32) -> Self {
        self.min_area = min_area;
        self
    }

    /// Validates that the minimum area is finite and non-negative.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when `min_area` is negative,
    /// NaN or infinite.
    pub fn validate(&self) -> Result<()> {
        validate_nonnegative("min_area", self.min_area)
    }
}

/// Largest supported remesh resolution along each axis.
const MAX_REMESH_RESOLUTION: u32 = 4096;

/// Grid cube used by narrow-band dual-contouring remeshing.
///
/// The grid resamples the input surface with `resolution` cells per axis over
/// an axis-aligned cube centered at [`center`](Self::center) with side length
/// [`scale`](Self::scale).
///
/// # Examples
///
/// ```
/// use wgmesh_core::RemeshGrid;
///
/// let grid = RemeshGrid::try_new([0.0, 0.0, 0.0], 2.0)?;
/// assert_eq!(grid.center(), [0.0, 0.0, 0.0]);
/// assert_eq!(grid.scale(), 2.0);
/// grid.validate()?;
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemeshGrid {
    center: [f32; 3],
    scale: f32,
}

impl RemeshGrid {
    /// Creates a grid cube with the given center and side length without
    /// validating it.
    ///
    /// This constructor is retained for compatibility with code that builds a
    /// grid and validates it explicitly. New code should prefer
    /// [`RemeshGrid::try_new`], which enforces the same contract as
    /// [`RemeshGrid::validate`]. Values built with `new` are still rejected by
    /// [`RemeshGrid::validate`], [`RemeshOptions::validate`] and
    /// [`RemeshOptions::resolve_grid`] before they are sampled.
    pub fn new(center: [f32; 3], scale: f32) -> Self {
        Self { center, scale }
    }

    /// Creates and validates a grid cube with the given center and side
    /// length.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] under the same conditions as
    /// [`RemeshGrid::validate`]: non-finite center, non-finite or non-positive
    /// scale, or a grid cube whose bounds overflow the finite `f32` range.
    pub fn try_new(center: [f32; 3], scale: f32) -> Result<Self> {
        let grid = Self::new(center, scale);
        grid.validate()?;
        Ok(grid)
    }

    /// Returns the grid cube center.
    pub fn center(&self) -> [f32; 3] {
        self.center
    }

    /// Returns the grid cube side length.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Validates that the center and scale are finite and the grid cube fits
    /// in the finite `f32` range.
    ///
    /// Every sampled point (cell center or corner) lies within
    /// `center ± scale / 2`, so all three axes of that cube must stay finite.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when the center is not finite,
    /// the scale is not finite or not positive, or either bound of the grid
    /// cube overflows the finite `f32` range.
    pub fn validate(&self) -> Result<()> {
        if self.center.iter().any(|value| !value.is_finite()) {
            return Err(WgMeshError::invalid_input(
                "remesh grid requires a finite center",
            ));
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(WgMeshError::invalid_input(
                "remesh grid requires a finite positive scale",
            ));
        }
        // Check the cube bounds in f64 so a finite center and scale cannot
        // overflow when added.
        let half = self.scale as f64 * 0.5;
        let limit = f32::MAX as f64;
        for &coordinate in &self.center {
            let low = coordinate as f64 - half;
            let high = coordinate as f64 + half;
            if !low.is_finite() || !high.is_finite() || low.abs() > limit || high.abs() > limit {
                return Err(WgMeshError::invalid_input("remesh grid cube is not finite"));
            }
        }
        Ok(())
    }
}

/// Options for narrow-band dual-contouring remeshing.
///
/// Defaults match the reference call site: `resolution = 128`, `band = 1.0`,
/// `project_back = 0.0` and no explicit grid (the grid is derived from the
/// mesh AABB by [`resolve_grid`](Self::resolve_grid)).
///
/// # Examples
///
/// ```
/// use wgmesh_core::RemeshOptions;
///
/// let options = RemeshOptions::default().with_resolution(64).with_band(1.0);
/// assert_eq!(options.resolution(), 64);
/// assert_eq!(options.band(), 1.0);
/// options.validate()?;
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemeshOptions {
    resolution: u32,
    band: f32,
    project_back: f32,
    grid: Option<RemeshGrid>,
}

impl Default for RemeshOptions {
    fn default() -> Self {
        Self {
            resolution: 128,
            band: 1.0,
            project_back: 0.0,
            grid: None,
        }
    }
}

impl RemeshOptions {
    /// Returns the target grid resolution per axis.
    pub fn resolution(&self) -> u32 {
        self.resolution
    }

    /// Returns the narrow-band half-width in cells.
    pub fn band(&self) -> f32 {
        self.band
    }

    /// Returns the project-back factor (`0` disables project-back).
    pub fn project_back(&self) -> f32 {
        self.project_back
    }

    /// Returns the explicit grid cube, if one was configured.
    pub fn grid(&self) -> Option<RemeshGrid> {
        self.grid
    }

    /// Returns a copy with the target grid resolution set to `resolution`.
    pub fn with_resolution(mut self, resolution: u32) -> Self {
        self.resolution = resolution;
        self
    }

    /// Returns a copy with the narrow-band half-width set to `band`.
    pub fn with_band(mut self, band: f32) -> Self {
        self.band = band;
        self
    }

    /// Returns a copy with the project-back factor set to `project_back`.
    pub fn with_project_back(mut self, project_back: f32) -> Self {
        self.project_back = project_back;
        self
    }

    /// Returns a copy with an explicit grid cube.
    ///
    /// The grid is created with the unchecked [`RemeshGrid::new`] constructor;
    /// call [`RemeshOptions::validate`] or [`RemeshOptions::resolve_grid`]
    /// before use, or use [`RemeshOptions::try_with_grid`] to validate
    /// immediately.
    pub fn with_grid(mut self, center: [f32; 3], scale: f32) -> Self {
        self.grid = Some(RemeshGrid::new(center, scale));
        self
    }

    /// Returns a copy with an explicit grid cube after validating it.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when the grid fails
    /// [`RemeshGrid::validate`].
    pub fn try_with_grid(mut self, center: [f32; 3], scale: f32) -> Result<Self> {
        self.grid = Some(RemeshGrid::try_new(center, scale)?);
        Ok(self)
    }

    /// Validates the resolution, band, project-back factor and explicit grid.
    ///
    /// The resolution must be in `2..=4096` and must halve evenly down to a
    /// base resolution of at most `32` (the final base may be odd).
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when the resolution is out of
    /// range or halves unevenly, when `band` or `project_back` is negative,
    /// NaN or infinite, or when the explicit grid fails
    /// [`RemeshGrid::validate`].
    pub fn validate(&self) -> Result<()> {
        if !(2..=MAX_REMESH_RESOLUTION).contains(&self.resolution) {
            return Err(WgMeshError::invalid_input(
                "remesh requires 2 <= resolution <= 4096",
            ));
        }
        self.base_resolution()?;
        validate_nonnegative("band", self.band)?;
        validate_nonnegative("project_back", self.project_back)?;
        if let Some(grid) = self.grid {
            grid.validate()?;
        }
        Ok(())
    }

    /// Returns the reference coarse base resolution.
    ///
    /// The resolution is halved repeatedly while it is greater than `32`,
    /// requiring an even value at every halving step. The final base may be
    /// any value in `1..=32`, including an odd one.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when a value greater than `32`
    /// is odd and therefore cannot be halved evenly.
    pub fn base_resolution(&self) -> Result<u32> {
        let mut base = self.resolution;
        while base > 32 {
            if !base.is_multiple_of(2) {
                return Err(WgMeshError::invalid_input(
                    "remesh requires a resolution that halves evenly down to 32",
                ));
            }
            base /= 2;
        }
        Ok(base)
    }

    /// Resolves the grid cube for the given mesh AABB.
    ///
    /// When an explicit grid is configured, all options are validated and the
    /// explicit grid is returned unchanged. Otherwise the options and the AABB
    /// are validated, the grid center is the AABB midpoint, and the grid side
    /// is `((resolution + 3 * band) / resolution) * extent`, where `extent` is
    /// the largest AABB extent.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when the options are invalid,
    /// when the AABB has non-finite coordinates, `min > max` on any axis, or a
    /// non-positive extent, or when the resolved grid cube fails
    /// [`RemeshGrid::validate`].
    pub fn resolve_grid(&self, aabb: [[f32; 3]; 2]) -> Result<RemeshGrid> {
        self.validate()?;
        if let Some(grid) = self.grid {
            return Ok(grid);
        }
        let [min, max] = aabb;
        for axis in 0..3 {
            if !min[axis].is_finite() || !max[axis].is_finite() {
                return Err(WgMeshError::invalid_input(
                    "remesh grid requires a finite AABB",
                ));
            }
            if min[axis] > max[axis] {
                return Err(WgMeshError::invalid_input(
                    "remesh grid AABB minimum must not exceed maximum",
                ));
            }
        }
        let extent = (max[0] - min[0]).max(max[1] - min[1]).max(max[2] - min[2]);
        if !extent.is_finite() || extent <= 0.0 {
            return Err(WgMeshError::invalid_input(
                "remesh grid requires an AABB with positive extent",
            ));
        }
        let center = [
            (min[0] + max[0]) * 0.5,
            (min[1] + max[1]) * 0.5,
            (min[2] + max[2]) * 0.5,
        ];
        let resolution = self.resolution as f32;
        let scale = ((resolution + 3.0 * self.band) / resolution) * extent;
        let grid = RemeshGrid::try_new(center, scale)?;
        Ok(grid)
    }
}

/// Signed-distance query mode for the BVH layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SignedDistanceMode {
    /// Closest-point distance signed by the side of averaged nearby unit
    /// normals, following the reference's watertight mode (not winding or solid-angle
    /// containment).
    #[default]
    Watertight,
    /// Closest-point distance signed by 32 Fibonacci-lattice stab rays cast in
    /// both directions from a deterministic per-point offset.
    RayStab,
}

/// Options for unsigned-distance queries.
///
/// # Examples
///
/// ```
/// use wgmesh_core::DistanceOptions;
///
/// let options = DistanceOptions::default().with_uvw(true);
/// assert!(options.return_uvw());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DistanceOptions {
    return_uvw: bool,
}

impl DistanceOptions {
    /// Returns whether UVW barycentric coordinates should be returned.
    pub fn return_uvw(&self) -> bool {
        self.return_uvw
    }

    /// Returns a copy with UVW output enabled or disabled.
    pub fn with_uvw(mut self, return_uvw: bool) -> Self {
        self.return_uvw = return_uvw;
        self
    }
}

/// Options for signed-distance queries.
///
/// Defaults to [`SignedDistanceMode::Watertight`] without UVW output.
///
/// # Examples
///
/// ```
/// use wgmesh_core::{SignedDistanceMode, SignedDistanceOptions};
///
/// let options = SignedDistanceOptions::default()
///     .with_mode(SignedDistanceMode::RayStab)
///     .with_uvw(true);
/// assert_eq!(options.mode(), SignedDistanceMode::RayStab);
/// assert!(options.return_uvw());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignedDistanceOptions {
    mode: SignedDistanceMode,
    return_uvw: bool,
}

impl Default for SignedDistanceOptions {
    fn default() -> Self {
        Self {
            mode: SignedDistanceMode::Watertight,
            return_uvw: false,
        }
    }
}

impl SignedDistanceOptions {
    /// Returns the signed-distance evaluation mode.
    pub fn mode(&self) -> SignedDistanceMode {
        self.mode
    }

    /// Returns whether UVW barycentric coordinates should be returned.
    pub fn return_uvw(&self) -> bool {
        self.return_uvw
    }

    /// Returns a copy with the signed-distance mode set to `mode`.
    pub fn with_mode(mut self, mode: SignedDistanceMode) -> Self {
        self.mode = mode;
        self
    }

    /// Returns a copy with UVW output enabled or disabled.
    pub fn with_uvw(mut self, return_uvw: bool) -> Self {
        self.return_uvw = return_uvw;
        self
    }
}

fn validate_nonnegative(name: &str, value: f32) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "{name} must be finite and non-negative, got {value}"
        ))));
    }
    Ok(())
}
