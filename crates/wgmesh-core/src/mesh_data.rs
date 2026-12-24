//! CPU-side mesh value type shared by all WgMesh crates.

use crate::error::ErrorDetail;
use crate::error::{Result, WgMeshError};
use crate::layout::{GpuFace, GpuVertex};

/// Indexed triangle mesh in CPU memory.
///
/// Positions are stored as `[x, y, z]` triples and faces as `[i, j, k]`
/// vertex-index triples. The type validates only the structural contract:
/// finite coordinates, in-range indices, and lengths representable in `u32`.
/// Empty meshes, isolated vertices, duplicate faces, repeated-index or
/// zero-area faces and non-manifold edges are all accepted; cleanup
/// operations handle those conditions. With the `serde` feature enabled,
/// deserialization validates through [`MeshData::new`] and rejects values that
/// violate this contract.
///
/// # Examples
///
/// ```
/// use wgmesh_core::MeshData;
///
/// let mesh = MeshData::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
///     vec![[0, 1, 2]],
/// )?;
/// assert_eq!(mesh.num_vertices(), 3);
/// assert_eq!(mesh.num_faces(), 1);
/// # Ok::<(), wgmesh_core::WgMeshError>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MeshData {
    positions: Vec<[f32; 3]>,
    faces: Vec<[u32; 3]>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MeshData {
    fn deserialize<D>(deserializer: D) -> core::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct MeshDataWire {
            positions: Vec<[f32; 3]>,
            faces: Vec<[u32; 3]>,
        }

        let wire = <MeshDataWire as serde::Deserialize>::deserialize(deserializer)?;
        Self::new(wire.positions, wire.faces).map_err(serde::de::Error::custom)
    }
}

impl MeshData {
    /// Creates a mesh from owned positions and faces after validating them.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::LimitExceeded`] if either collection has more
    /// than `u32::MAX` elements, [`WgMeshError::InvalidInput`] if a position
    /// contains a non-finite coordinate, and [`WgMeshError::IndexOutOfBounds`]
    /// if a face references a vertex that does not exist.
    pub fn new(positions: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> Result<Self> {
        let mesh = Self { positions, faces };
        mesh.validate()?;
        Ok(mesh)
    }

    /// Creates a mesh from flat vertex-coordinate and face-index slices.
    ///
    /// `vertices` holds packed `xyz` triples and `faces` holds packed `ijk`
    /// triples.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] if `vertices.len()` or
    /// `faces.len()` is not a multiple of three, and propagates the errors
    /// documented on [`MeshData::new`] for invalid coordinates or indices.
    pub fn from_flat(vertices: &[f32], faces: &[u32]) -> Result<Self> {
        if !vertices.len().is_multiple_of(3) {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "vertex slice length {} is not a multiple of 3",
                vertices.len()
            ))));
        }
        if !faces.len().is_multiple_of(3) {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "face slice length {} is not a multiple of 3",
                faces.len()
            ))));
        }
        let positions = vertices.as_chunks::<3>().0.to_vec();
        let faces = faces.as_chunks::<3>().0.to_vec();
        Self::new(positions, faces)
    }

    /// Validates limits, coordinate finiteness and face index ranges.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::LimitExceeded`] if either collection has more
    /// than `u32::MAX` elements, [`WgMeshError::InvalidInput`] if a position
    /// contains a non-finite coordinate, and [`WgMeshError::IndexOutOfBounds`]
    /// if a face references a vertex that does not exist.
    pub fn validate(&self) -> Result<()> {
        if u32::try_from(self.positions.len()).is_err() || u32::try_from(self.faces.len()).is_err()
        {
            return Err(WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                "mesh exceeds u32 limits: {} vertices, {} faces",
                self.positions.len(),
                self.faces.len()
            ))));
        }
        for (vertex, position) in self.positions.iter().enumerate() {
            if !position.iter().all(|coordinate| coordinate.is_finite()) {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "vertex {vertex} has a non-finite coordinate"
                ))));
            }
        }
        let len = self.positions.len() as u64;
        for face in &self.faces {
            for &index in face {
                if index as usize >= self.positions.len() {
                    return Err(WgMeshError::IndexOutOfBounds {
                        index: index as u64,
                        len,
                    });
                }
            }
        }
        Ok(())
    }

    /// Returns the vertex positions as `[x, y, z]` triples.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Returns the face vertex indices as `[i, j, k]` triples.
    pub fn faces(&self) -> &[[u32; 3]] {
        &self.faces
    }

    /// Consumes the mesh, returning owned positions and faces.
    pub fn into_parts(self) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        (self.positions, self.faces)
    }

    /// Returns the number of vertices.
    pub fn num_vertices(&self) -> usize {
        self.positions.len()
    }

    /// Returns the number of faces.
    pub fn num_faces(&self) -> usize {
        self.faces.len()
    }

    /// Returns `true` when the mesh has neither vertices nor faces.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty() && self.faces.is_empty()
    }

    /// Returns the packed `xyz` vertex coordinates.
    pub fn as_flat_vertices(&self) -> &[f32] {
        bytemuck::cast_slice(&self.positions)
    }

    /// Returns the packed `ijk` face indices.
    pub fn as_flat_faces(&self) -> &[u32] {
        bytemuck::cast_slice(&self.faces)
    }

    /// Converts the mesh to the padded GPU transfer layout.
    ///
    /// Each vertex becomes `[x, y, z, 0.0]` and each face becomes
    /// `[i, j, k, 0]`.
    pub fn to_gpu_layout(&self) -> (Vec<GpuVertex>, Vec<GpuFace>) {
        let mut vertices = Vec::with_capacity(self.positions.len());
        vertices.extend(
            self.positions
                .iter()
                .map(|position| [position[0], position[1], position[2], 0.0]),
        );
        let mut faces = Vec::with_capacity(self.faces.len());
        faces.extend(self.faces.iter().map(|face| [face[0], face[1], face[2], 0]));
        (vertices, faces)
    }

    /// Creates a mesh from the padded GPU transfer layout.
    ///
    /// The fourth component of each vertex and face is ignored.
    ///
    /// # Errors
    ///
    /// Propagates the errors documented on [`MeshData::new`] for invalid
    /// coordinates or indices.
    pub fn from_gpu_layout(vertices: &[GpuVertex], faces: &[GpuFace]) -> Result<Self> {
        let positions = vertices
            .iter()
            .map(|vertex| [vertex[0], vertex[1], vertex[2]])
            .collect();
        let faces = faces
            .iter()
            .map(|face| [face[0], face[1], face[2]])
            .collect();
        Self::new(positions, faces)
    }
}
