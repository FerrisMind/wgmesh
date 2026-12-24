//! Result value types for BVH ray and distance queries.
//!
//! Query results store one entry per input query and report the backend
//! execution statistics through [`OpStats`]. Constructors validate that the
//! parallel output arrays have equal lengths.

use crate::error::{Result, WgMeshError};
use crate::stats::OpStats;

/// Output of a BVH ray-trace query.
///
/// Entries are parallel: for each query ray, `positions[i]` is the hit point
/// (or the miss sentinel position), `face_ids[i]` is the hit face or `None`
/// on a miss, and `depths[i]` is the hit distance (or the miss sentinel
/// depth).
///
/// # Examples
///
/// ```
/// use std::time::Duration;
/// use wgmesh_core::{Backend, OpStats, RayTraceResult};
///
/// let stats = OpStats::new(Backend::Cpu, None, 0, 0, Duration::ZERO);
/// let result = RayTraceResult::new(
///     vec![[1.0, 0.0, 0.0]],
///     vec![Some(0)],
///     vec![1.0],
///     stats,
/// )?;
/// assert_eq!(result.len(), 1);
/// assert_eq!(result.face_ids(), &[Some(0)]);
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct RayTraceResult {
    positions: Vec<[f32; 3]>,
    face_ids: Vec<Option<u32>>,
    depths: Vec<f32>,
    stats: OpStats,
}

impl RayTraceResult {
    /// Creates a ray-trace result from parallel output arrays.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when `positions`, `face_ids` and
    /// `depths` do not all have the same length.
    pub fn new(
        positions: Vec<[f32; 3]>,
        face_ids: Vec<Option<u32>>,
        depths: Vec<f32>,
        stats: OpStats,
    ) -> Result<Self> {
        if positions.len() != face_ids.len() || positions.len() != depths.len() {
            return Err(WgMeshError::invalid_input(format!(
                "ray trace result arrays must have equal lengths, got positions {}, face_ids {}, \
                 depths {}",
                positions.len(),
                face_ids.len(),
                depths.len()
            )));
        }
        Ok(Self {
            positions,
            face_ids,
            depths,
            stats,
        })
    }

    /// Returns the hit or miss-sentinel positions, one per query ray.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Returns the hit face ids, or `None` for missed rays.
    pub fn face_ids(&self) -> &[Option<u32>] {
        &self.face_ids
    }

    /// Returns the hit depths or miss-sentinel depths, one per query ray.
    pub fn depths(&self) -> &[f32] {
        &self.depths
    }

    /// Returns the execution statistics for the query.
    pub fn stats(&self) -> &OpStats {
        &self.stats
    }

    /// Returns the number of query results.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Returns `true` when there are no query results.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}

/// Output of a BVH unsigned- or signed-distance query.
///
/// Entries are parallel: for each query point, `distances[i]` is the distance
/// (signed for signed-distance queries), `face_ids[i]` is the closest face,
/// and `uvw[i]` is the barycentric closest-point coordinate when UVW output
/// was requested.
///
/// # Examples
///
/// ```
/// use std::time::Duration;
/// use wgmesh_core::{Backend, DistanceResult, OpStats};
///
/// let stats = OpStats::new(Backend::Cpu, None, 0, 0, Duration::ZERO);
/// let result = DistanceResult::new(
///     vec![0.5],
///     vec![0],
///     Some(vec![[0.25, 0.25, 0.5]]),
///     stats,
/// )?;
/// assert_eq!(result.len(), 1);
/// assert_eq!(result.uvw(), Some([[0.25, 0.25, 0.5]].as_slice()));
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DistanceResult {
    distances: Vec<f32>,
    face_ids: Vec<u32>,
    uvw: Option<Vec<[f32; 3]>>,
    stats: OpStats,
}

impl DistanceResult {
    /// Creates a distance result from parallel output arrays.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when `distances` and `face_ids`
    /// have different lengths, or when `uvw` is `Some` with a length different
    /// from `distances`.
    pub fn new(
        distances: Vec<f32>,
        face_ids: Vec<u32>,
        uvw: Option<Vec<[f32; 3]>>,
        stats: OpStats,
    ) -> Result<Self> {
        if distances.len() != face_ids.len() {
            return Err(WgMeshError::invalid_input(format!(
                "distance result arrays must have equal lengths, got distances {} and face_ids {}",
                distances.len(),
                face_ids.len()
            )));
        }
        if let Some(uvw) = &uvw
            && uvw.len() != distances.len()
        {
            return Err(WgMeshError::invalid_input(format!(
                "distance result uvw length {} must match distances length {}",
                uvw.len(),
                distances.len()
            )));
        }
        Ok(Self {
            distances,
            face_ids,
            uvw,
            stats,
        })
    }

    /// Returns the unsigned or signed distances, one per query point.
    pub fn distances(&self) -> &[f32] {
        &self.distances
    }

    /// Returns the closest face ids, one per query point.
    pub fn face_ids(&self) -> &[u32] {
        &self.face_ids
    }

    /// Returns the barycentric UVW coordinates when they were requested.
    pub fn uvw(&self) -> Option<&[[f32; 3]]> {
        self.uvw.as_deref()
    }

    /// Returns the execution statistics for the query.
    pub fn stats(&self) -> &OpStats {
        &self.stats
    }

    /// Returns the number of query results.
    pub fn len(&self) -> usize {
        self.distances.len()
    }

    /// Returns `true` when there are no query results.
    pub fn is_empty(&self) -> bool {
        self.distances.is_empty()
    }
}
