//! Operation option types and signed-distance modes.
//!
//! All option types expose private fields, accessors and consuming `with_*`
//! builders. Use [`Default`] for reference-compatible defaults.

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
            return Err(WgMeshError::InvalidInput(
                "simplify target_faces must be greater than zero".into(),
            ));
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

/// Signed-distance query mode for the BVH layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SignedDistanceMode {
    /// Treat the mesh as watertight and compute signed distance by containment.
    #[default]
    Watertight,
    /// Use ray-stabbing parity for meshes that may have small defects.
    RayStab,
}

fn validate_nonnegative(name: &str, value: f32) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(WgMeshError::InvalidInput(format!(
            "{name} must be finite and non-negative, got {value}"
        )));
    }
    Ok(())
}
