//! Deterministic CPU connectivity caches.
//!
//! The algorithms follow the reference behavior: undirected edges are
//! sorted and deduplicated, adjacency rows are stored in CSR form, boundary
//! and manifold flags follow the reference behavior, and connected
//! components are compressed by ascending root identifier.
//!
//! The reference builds adjacency with GPU atomics, so row ordering inside a
//! cell is not specified there. This implementation chooses a canonical
//! order: every row lists its incident ids in ascending order, matching face
//! order where the runtime order is unspecified. Degenerate and
//! repeated-index faces are not filtered; all three local edges and all
//! vertex corners are counted exactly as the reference expands them.
//!
//! Robust extension: `manifold_bound_adj` skips manifold boundary vertices
//! whose `vert2bound` row does not contain exactly two boundary ordinals.
//! The reference reads the first two entries without checking the row length.

use crate::error::ErrorDetail;
use crate::error::{Result, WgMeshError};
use crate::mesh_data::MeshData;

/// Compressed sparse row adjacency table with `u32` offsets and indices.
///
/// `offsets` has one more element than the number of rows: row `i` spans
/// `indices[offsets[i]..offsets[i + 1]]`. All rows produced by this module are
/// sorted in ascending id order.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Csr {
    offsets: Vec<u32>,
    indices: Vec<u32>,
}

impl Csr {
    /// Creates a CSR table from backend-produced offsets and indices.
    ///
    /// This constructor exists for backends that build adjacency outside this module
    /// (for example GPU readback). Row `i` spans `indices[offsets[i]..offsets[i + 1]]`;
    /// offsets start at zero, are non-decreasing, and end at `indices.len()`. An empty
    /// `offsets` vector is accepted only with empty `indices` and represents an empty
    /// table. Row ordering is not enforced here; [`Connectivity::new`] validates the
    /// ascending row order promised by connectivity accessors.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when the offsets do not describe
    /// `indices`.
    pub fn new(offsets: Vec<u32>, indices: Vec<u32>) -> Result<Self> {
        validate_offsets(&offsets, indices.len(), "CSR")?;
        Ok(Self { offsets, indices })
    }

    /// Returns the row offsets (`rows + 1` values for a non-default table).
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    /// Returns the packed column indices.
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Returns the number of rows.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Returns `true` when the table has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the slice for `index`, or `None` when the row does not exist.
    pub fn row(&self, index: usize) -> Option<&[u32]> {
        let start = *self.offsets.get(index)? as usize;
        let end = *self.offsets.get(index + 1)? as usize;
        self.indices.get(start..end)
    }

    /// Iterates over all rows in ascending row index order.
    pub fn rows(&self) -> impl Iterator<Item = &[u32]> + '_ {
        (0..self.len()).map(move |index| self.row(index).unwrap_or(&[]))
    }
}

/// Compressed connected-component identifiers.
///
/// `count` is the number of components and `ids` holds one identifier per
/// element. Identifiers are compressed by ascending root id (`0..count`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct ComponentIds {
    count: u32,
    ids: Vec<u32>,
}

impl ComponentIds {
    /// Creates compressed component ids from backend-produced data.
    ///
    /// This constructor exists for backends that compress components outside this
    /// module (for example GPU readback). Identifiers are compressed by ascending
    /// root id, so every value in `ids` must be strictly less than `count`.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when an identifier is not less than
    /// `count`.
    pub fn new(count: u32, ids: Vec<u32>) -> Result<Self> {
        if let Some((index, &id)) = ids.iter().enumerate().find(|&(_, &id)| id >= count) {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "component id {id} at index {index} is not less than component count {count}"
            ))));
        }
        Ok(Self { count, ids })
    }

    /// Returns the number of components.
    pub fn count(&self) -> usize {
        self.count as usize
    }

    /// Returns the component identifier for each element.
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// Returns `true` when there are no components.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Boundary loops stored as edge-id runs.
///
/// Each loop is a contiguous run of boundary edge ids in [`BoundaryLoops::edge_ids`],
/// delimited by [`BoundaryLoops::offsets`]. Loop runs are ordered by ascending
/// boundary component id; within a loop, edge ids are ascending because
/// boundary ordinals follow ascending edge ids.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct BoundaryLoops {
    offsets: Vec<u32>,
    edges: Vec<u32>,
}

impl BoundaryLoops {
    /// Creates boundary loops from backend-produced run offsets and edge ids.
    ///
    /// This constructor exists for backends that build loops outside this module
    /// (for example GPU readback). Offsets start at zero, are non-decreasing, and
    /// end at `edges.len()`. An empty `offsets` vector is accepted only with empty
    /// `edges`.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when the offsets do not describe
    /// `edges`.
    pub fn new(offsets: Vec<u32>, edges: Vec<u32>) -> Result<Self> {
        validate_offsets(&offsets, edges.len(), "boundary loop")?;
        Ok(Self { offsets, edges })
    }

    /// Returns the number of boundary loops.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Returns `true` when there are no boundary loops.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the loop offsets (`loops + 1` values).
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    /// Returns the flattened boundary edge ids of all loops.
    pub fn edge_ids(&self) -> &[u32] {
        &self.edges
    }

    /// Iterates over each loop's boundary edge ids.
    pub fn iter(&self) -> impl Iterator<Item = &[u32]> + '_ {
        self.offsets.windows(2).map(move |pair| {
            let start = pair[0] as usize;
            let end = pair[1] as usize;
            &self.edges[start..end]
        })
    }
}

/// reference-compatible connectivity and adjacency caches for a triangle mesh.
///
/// All indices and offsets are `u32`. Edges are canonically oriented as
/// `[min, max]` and sorted by that key; edge ids are positions in the sorted
/// edge list. CSR rows and adjacency pairs are listed in ascending id order.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Connectivity {
    edges: Vec<[u32; 2]>,
    boundaries: Vec<u32>,
    vert_is_boundary: Vec<bool>,
    vert_is_manifold: Vec<bool>,
    vert2face: Csr,
    vert2edge: Csr,
    edge2face: Csr,
    face2edge: Vec<[u32; 3]>,
    vert2bound: Csr,
    manifold_face_adj: Vec<[u32; 2]>,
    manifold_bound_adj: Vec<[u32; 2]>,
    face_components: ComponentIds,
    boundary_components: ComponentIds,
    boundary_loops: BoundaryLoops,
}

impl Connectivity {
    /// Creates connectivity caches from backend-produced parts.
    ///
    /// This constructor exists for backends that compute connectivity outside this
    /// module (for example GPU readback); public callers normally use [`compute`].
    /// It preserves the field semantics documented on each accessor and validates
    /// the structural invariants the CPU builder guarantees:
    ///
    /// - vertex-length arrays agree with `vert_is_boundary`; face-length data agrees
    ///   with `face2edge`; edge-length data agrees with `edges`; boundary-length data
    ///   agrees with `boundaries`;
    /// - `edges` are canonical `[min, max]` pairs in strictly ascending order;
    /// - `boundaries` are strictly ascending edge ids;
    /// - CSR rows are in non-decreasing id order and boundary-loop edge ids are
    ///   strictly ascending within each loop;
    /// - all adjacency, adjacency-pair and boundary-loop references are in range,
    ///   and manifold pairs satisfy the documented `first <= second` order.
    ///
    /// # Errors
    ///
    /// Returns [`WgMeshError::InvalidInput`] when a length, ordering or reference
    /// invariant is violated.
    #[allow(clippy::too_many_arguments)] // plain-data constructor mirrors backend CSR and component fields
    pub fn new(
        edges: Vec<[u32; 2]>,
        boundaries: Vec<u32>,
        vert_is_boundary: Vec<bool>,
        vert_is_manifold: Vec<bool>,
        vert2face: Csr,
        vert2edge: Csr,
        edge2face: Csr,
        face2edge: Vec<[u32; 3]>,
        vert2bound: Csr,
        manifold_face_adj: Vec<[u32; 2]>,
        manifold_bound_adj: Vec<[u32; 2]>,
        face_components: ComponentIds,
        boundary_components: ComponentIds,
        boundary_loops: BoundaryLoops,
    ) -> Result<Self> {
        validate_connectivity_parts(
            &edges,
            &boundaries,
            &vert_is_boundary,
            &vert_is_manifold,
            &vert2face,
            &vert2edge,
            &edge2face,
            &face2edge,
            &vert2bound,
            &manifold_face_adj,
            &manifold_bound_adj,
            &face_components,
            &boundary_components,
            &boundary_loops,
        )?;
        Ok(Self {
            edges,
            boundaries,
            vert_is_boundary,
            vert_is_manifold,
            vert2face,
            vert2edge,
            edge2face,
            face2edge,
            vert2bound,
            manifold_face_adj,
            manifold_bound_adj,
            face_components,
            boundary_components,
            boundary_loops,
        })
    }

    /// Returns the sorted, canonically oriented `[min, max]` edges.
    pub fn edges(&self) -> &[[u32; 2]] {
        &self.edges
    }

    /// Returns boundary edge ids in ascending order.
    pub fn boundaries(&self) -> &[u32] {
        &self.boundaries
    }

    /// Returns whether each vertex is an endpoint of a boundary edge.
    pub fn vert_is_boundary(&self) -> &[bool] {
        &self.vert_is_boundary
    }

    /// Returns whether each vertex is manifold.
    pub fn vert_is_manifold(&self) -> &[bool] {
        &self.vert_is_manifold
    }

    /// Returns vertex-to-face adjacency in ascending face-id order.
    pub fn vert2face(&self) -> &Csr {
        &self.vert2face
    }

    /// Returns vertex-to-edge adjacency in ascending edge-id order.
    pub fn vert2edge(&self) -> &Csr {
        &self.vert2edge
    }

    /// Returns edge-to-face adjacency in ascending face-id order.
    pub fn edge2face(&self) -> &Csr {
        &self.edge2face
    }

    /// Returns the edge ids of local edges `[ab, bc, ca]` for every face.
    pub fn face2edge(&self) -> &[[u32; 3]] {
        &self.face2edge
    }

    /// Returns vertex-to-boundary adjacency in boundary-ordinal order.
    ///
    /// Values are indices into [`Connectivity::boundaries`], not edge ids.
    pub fn vert2bound(&self) -> &Csr {
        &self.vert2bound
    }

    /// Returns manifold face-adjacency pairs `[f0, f1]` with `f0 <= f1`.
    pub fn manifold_face_adj(&self) -> &[[u32; 2]] {
        &self.manifold_face_adj
    }

    /// Returns manifold boundary-adjacency pairs `[b0, b1]` with `b0 <= b1`.
    ///
    /// Values are boundary ordinals, not edge ids.
    pub fn manifold_bound_adj(&self) -> &[[u32; 2]] {
        &self.manifold_bound_adj
    }

    /// Returns face connected-component ids.
    pub fn face_components(&self) -> &ComponentIds {
        &self.face_components
    }

    /// Returns boundary connected-component ids.
    pub fn boundary_components(&self) -> &ComponentIds {
        &self.boundary_components
    }

    /// Returns boundary loops.
    pub fn boundary_loops(&self) -> &BoundaryLoops {
        &self.boundary_loops
    }

    /// Returns the number of unique edges.
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Returns the number of boundary edges.
    pub fn num_boundaries(&self) -> usize {
        self.boundaries.len()
    }

    /// Returns the number of face connected components.
    pub fn num_face_components(&self) -> usize {
        self.face_components.count()
    }

    /// Returns the number of boundary connected components.
    pub fn num_boundary_components(&self) -> usize {
        self.boundary_components.count()
    }

    /// Returns the number of boundary loops.
    pub fn num_boundary_loops(&self) -> usize {
        self.boundary_loops.len()
    }
}

/// Computes deterministic connectivity caches for `data`.
///
/// The mesh must have been constructed or validated through [`MeshData`];
/// this function re-validates it defensively and does not filter degenerate
/// or repeated-index faces.
///
/// # Errors
///
/// Returns [`WgMeshError::InvalidInput`] or [`WgMeshError::IndexOutOfBounds`]
/// if `data` violates the [`MeshData`] contract, and
/// [`WgMeshError::LimitExceeded`] if the vertex count, face count, an edge
/// count, CSR index count or offset does not fit in `u32`.
pub fn compute(data: &MeshData) -> Result<Connectivity> {
    data.validate()?;

    let positions = data.positions();
    let faces = data.faces();
    let vertex_count = positions.len();
    let face_count = faces.len();
    to_u32(vertex_count, "vertex count")?;
    to_u32(face_count, "face count")?;

    check_total(face_count, 3, "face incidence count")?;

    // Edges: expand (a, b), (b, c), (c, a), sort keys, deduplicate.
    let mut edge_keys = Vec::with_capacity(face_count * 3);
    for face in faces {
        let [a, b, c] = *face;
        edge_keys.push(edge_key(a, b));
        edge_keys.push(edge_key(b, c));
        edge_keys.push(edge_key(c, a));
    }
    edge_keys.sort_unstable();
    edge_keys.dedup();
    let edge_count = edge_keys.len();
    to_u32(edge_count, "edge count")?;
    let edges: Vec<[u32; 2]> = edge_keys
        .iter()
        .map(|key| [(key >> 32) as u32, (*key & 0xffff_ffff) as u32])
        .collect();

    // face2edge and edge2face row counts.
    let mut face2edge = vec![[0u32; 3]; face_count];
    let mut edge_face_counts = vec![0u32; edge_count];
    for (face_id, face) in faces.iter().enumerate() {
        let [a, b, c] = *face;
        let local_edges = [(a, b), (b, c), (c, a)];
        let mut local_ids = [0u32; 3];
        for (slot, (start, end)) in local_edges.into_iter().enumerate() {
            let edge_id = find_edge_id(&edge_keys, start, end)?;
            local_ids[slot] = edge_id;
            edge_face_counts[edge_id as usize] = edge_face_counts[edge_id as usize]
                .checked_add(1)
                .ok_or_else(|| limit_error("edge-to-face incidence count"))?;
        }
        face2edge[face_id] = local_ids;
    }

    // edge2face: iterate faces ascending, local edges ab, bc, ca.
    let mut edge2face_writer = CsrWriter::new(&edge_face_counts)?;
    for (face_id, local_ids) in face2edge.iter().enumerate() {
        for &edge_id in local_ids {
            edge2face_writer.push(edge_id as usize, face_id as u32);
        }
    }
    let edge2face = edge2face_writer.finish()?;

    // vert2face: iterate faces ascending, corners a, b, c (duplicates kept).
    let mut vert_face_counts = vec![0u32; vertex_count];
    for face in faces {
        for &vertex in face {
            vert_face_counts[vertex as usize] += 1;
        }
    }
    let mut vert2face_writer = CsrWriter::new(&vert_face_counts)?;
    for (face_id, face) in faces.iter().enumerate() {
        for &vertex in face {
            vert2face_writer.push(vertex as usize, face_id as u32);
        }
    }
    let vert2face = vert2face_writer.finish()?;

    // vert2edge: iterate edges ascending, add edge id to both endpoints.
    check_total(edge_count, 2, "vertex-to-edge incidence count")?;
    let mut vert_edge_counts = vec![0u32; vertex_count];
    for &[start, end] in &edges {
        vert_edge_counts[start as usize] += 1;
        vert_edge_counts[end as usize] += 1;
    }
    let mut vert2edge_writer = CsrWriter::new(&vert_edge_counts)?;
    for (edge_id, &[start, end]) in edges.iter().enumerate() {
        vert2edge_writer.push(start as usize, edge_id as u32);
        vert2edge_writer.push(end as usize, edge_id as u32);
    }
    let vert2edge = vert2edge_writer.finish()?;

    // boundaries and vert_is_boundary.
    let mut boundaries = Vec::new();
    for edge_id in 0..edge_count {
        if edge2face.row(edge_id).is_some_and(|row| row.len() == 1) {
            boundaries.push(edge_id as u32);
        }
    }
    let boundary_count = boundaries.len();
    to_u32(boundary_count, "boundary count")?;
    let mut vert_is_boundary = vec![false; vertex_count];
    for &edge_id in &boundaries {
        let [start, end] = edges[edge_id as usize];
        vert_is_boundary[start as usize] = true;
        vert_is_boundary[end as usize] = true;
    }

    // vert2bound: boundary ordinals (not edge ids) appended to both endpoints.
    check_total(boundary_count, 2, "vertex-to-boundary incidence count")?;
    let mut vert_bound_counts = vec![0u32; vertex_count];
    for &edge_id in &boundaries {
        let [start, end] = edges[edge_id as usize];
        vert_bound_counts[start as usize] += 1;
        vert_bound_counts[end as usize] += 1;
    }
    let mut vert2bound_writer = CsrWriter::new(&vert_bound_counts)?;
    for (ordinal, &edge_id) in boundaries.iter().enumerate() {
        let [start, end] = edges[edge_id as usize];
        vert2bound_writer.push(start as usize, ordinal as u32);
        vert2bound_writer.push(end as usize, ordinal as u32);
    }
    let vert2bound = vert2bound_writer.finish()?;

    // vert_is_manifold.
    let mut vert_is_manifold = vec![true; vertex_count];
    for (vertex, is_manifold) in vert_is_manifold.iter_mut().enumerate() {
        let mut boundary_incidences = 0usize;
        let mut manifold = true;
        if let Some(row) = vert2edge.row(vertex) {
            for &edge_id in row {
                let face_count = edge2face
                    .row(edge_id as usize)
                    .map_or(0, |faces| faces.len());
                if face_count == 1 {
                    boundary_incidences += 1;
                    if boundary_incidences > 2 {
                        manifold = false;
                        break;
                    }
                } else if face_count > 2 {
                    manifold = false;
                    break;
                }
            }
        }
        *is_manifold = manifold;
    }

    // manifold_face_adj: edges with exactly two incident faces.
    let mut manifold_face_adj = Vec::new();
    for edge_id in 0..edge_count {
        let Some(row) = edge2face.row(edge_id) else {
            continue;
        };
        if row.len() == 2 {
            manifold_face_adj.push([row[0], row[1]]);
        }
    }

    // manifold_bound_adj: manifold boundary vertices with exactly two ordinals.
    let mut manifold_bound_adj = Vec::new();
    for vertex in 0..vertex_count {
        if !(vert_is_manifold[vertex] && vert_is_boundary[vertex]) {
            continue;
        }
        let Some(row) = vert2bound.row(vertex) else {
            continue;
        };
        if row.len() == 2 {
            let (first, second) = if row[0] <= row[1] {
                (row[0], row[1])
            } else {
                (row[1], row[0])
            };
            manifold_bound_adj.push([first, second]);
        }
    }

    // face connected components.
    let mut face_dsu = DisjointSet::new(face_count)?;
    for &[first, second] in &manifold_face_adj {
        face_dsu.union_min(first, second);
    }
    let face_components = compress_components(&mut face_dsu, face_count)?;

    // boundary connected components.
    let boundary_components = if boundary_count == 0 {
        ComponentIds::new(0, Vec::new())?
    } else {
        let mut bound_dsu = DisjointSet::new(boundary_count)?;
        for &[first, second] in &manifold_bound_adj {
            bound_dsu.union_min(first, second);
        }
        compress_components(&mut bound_dsu, boundary_count)?
    };

    // boundary loops.
    let boundary_loops = compute_boundary_loops(
        boundary_count,
        &boundaries,
        &edges,
        &vert2bound,
        &boundary_components,
    )?;

    Connectivity::new(
        edges,
        boundaries,
        vert_is_boundary,
        vert_is_manifold,
        vert2face,
        vert2edge,
        edge2face,
        face2edge,
        vert2bound,
        manifold_face_adj,
        manifold_bound_adj,
        face_components,
        boundary_components,
        boundary_loops,
    )
}

fn compute_boundary_loops(
    boundary_count: usize,
    boundaries: &[u32],
    edges: &[[u32; 2]],
    vert2bound: &Csr,
    boundary_components: &ComponentIds,
) -> Result<BoundaryLoops> {
    let loop_component_count = boundary_components.count();
    if boundary_count == 0 || loop_component_count == 0 {
        return BoundaryLoops::new(vec![0], Vec::new());
    }
    let component_ids = boundary_components.ids();
    let mut is_loop = vec![true; loop_component_count];

    for ordinal in 0..boundary_count {
        let self_component = component_ids[ordinal];
        let edge_id = boundaries[ordinal];
        let [start, end] = edges[edge_id as usize];
        for endpoint in [start, end] {
            let mut has_sibling = false;
            if let Some(row) = vert2bound.row(endpoint as usize) {
                for &other in row {
                    let other_index = other as usize;
                    if other_index == ordinal {
                        continue;
                    }
                    if component_ids[other_index] == self_component {
                        has_sibling = true;
                        break;
                    }
                }
            }
            if !has_sibling {
                is_loop[self_component as usize] = false;
            }
        }
    }

    let mut component_sizes = vec![0u32; loop_component_count];
    for &component in component_ids {
        component_sizes[component as usize] += 1;
    }

    let mut offsets = Vec::with_capacity(loop_component_count + 1);
    let mut cursors = vec![0u32; loop_component_count];
    let mut total = 0u32;
    offsets.push(0);
    for (component, &size) in component_sizes.iter().enumerate() {
        if !is_loop[component] {
            continue;
        }
        cursors[component] = total;
        total += size;
        offsets.push(total);
    }

    let mut loop_edges = vec![0u32; total as usize];
    for (ordinal, &component) in component_ids.iter().enumerate() {
        let index = component as usize;
        if !is_loop[index] {
            continue;
        }
        let position = cursors[index] as usize;
        loop_edges[position] = boundaries[ordinal];
        cursors[index] += 1;
    }

    BoundaryLoops::new(offsets, loop_edges)
}

fn edge_key(a: u32, b: u32) -> u64 {
    let (min, max) = if a <= b { (a, b) } else { (b, a) };
    (u64::from(min) << 32) | u64::from(max)
}

fn find_edge_id(edge_keys: &[u64], a: u32, b: u32) -> Result<u32> {
    let index = edge_keys.binary_search(&edge_key(a, b)).map_err(|_| {
        WgMeshError::InternalError(ErrorDetail::new(format!("edge ({a}, {b}) was not indexed")))
    })?;
    to_u32(index, "edge id")
}

fn to_u32(value: usize, what: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| {
        WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "{what} {value} exceeds u32 limits"
        )))
    })
}

fn limit_error(what: &str) -> WgMeshError {
    WgMeshError::LimitExceeded(ErrorDetail::new(format!("{what} exceeds u32 limits")))
}

fn check_total(count: usize, multiplier: usize, what: &str) -> Result<()> {
    let total = count
        .checked_mul(multiplier)
        .ok_or_else(|| limit_error(what))?;
    to_u32(total, what).map(|_| ())
}

fn validate_offsets(offsets: &[u32], index_count: usize, what: &str) -> Result<()> {
    if offsets.is_empty() {
        if index_count == 0 {
            return Ok(());
        }
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "{what} offsets are empty but {index_count} indices are present"
        ))));
    }
    if offsets[0] != 0 {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "{what} offsets must start at 0, found {}",
            offsets[0]
        ))));
    }
    for (row, &offset) in offsets.iter().enumerate().skip(1) {
        if offset < offsets[row - 1] {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "{what} offsets decrease at row {row}: {} < {}",
                offset,
                offsets[row - 1]
            ))));
        }
    }
    let last = offsets[offsets.len() - 1] as usize;
    if last != index_count {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "{what} offsets end at {last}, but {index_count} indices are present"
        ))));
    }
    Ok(())
}

fn validate_indices(indices: &[u32], limit: usize, what: &str) -> Result<()> {
    if let Some((position, &index)) = indices
        .iter()
        .enumerate()
        .find(|&(_, &index)| index as usize >= limit)
    {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "{what} index {index} at position {position} is outside {limit} entries"
        ))));
    }
    Ok(())
}

fn validate_pairs(pairs: &[[u32; 2]], limit: usize, what: &str) -> Result<()> {
    for (position, &[first, second]) in pairs.iter().enumerate() {
        if first > second {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "{what} pair {position} is not ordered: [{first}, {second}]"
            ))));
        }
        if second as usize >= limit {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "{what} pair {position} references {second}, outside {limit} entries"
            ))));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // validates every connectivity field in one pass
fn validate_connectivity_parts(
    edges: &[[u32; 2]],
    boundaries: &[u32],
    vert_is_boundary: &[bool],
    vert_is_manifold: &[bool],
    vert2face: &Csr,
    vert2edge: &Csr,
    edge2face: &Csr,
    face2edge: &[[u32; 3]],
    vert2bound: &Csr,
    manifold_face_adj: &[[u32; 2]],
    manifold_bound_adj: &[[u32; 2]],
    face_components: &ComponentIds,
    boundary_components: &ComponentIds,
    boundary_loops: &BoundaryLoops,
) -> Result<()> {
    let vertex_count = vert_is_boundary.len();
    let face_count = face2edge.len();
    let edge_count = edges.len();
    let boundary_count = boundaries.len();

    if vert_is_manifold.len() != vertex_count {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "vert_is_manifold length {} does not match vertex count {vertex_count}",
            vert_is_manifold.len()
        ))));
    }
    if vert2face.len() != vertex_count {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "vert2face rows {} do not match vertex count {vertex_count}",
            vert2face.len()
        ))));
    }
    if vert2edge.len() != vertex_count {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "vert2edge rows {} do not match vertex count {vertex_count}",
            vert2edge.len()
        ))));
    }
    if vert2bound.len() != vertex_count {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "vert2bound rows {} do not match vertex count {vertex_count}",
            vert2bound.len()
        ))));
    }
    if edge2face.len() != edge_count {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "edge2face rows {} do not match edge count {edge_count}",
            edge2face.len()
        ))));
    }
    if face_components.ids().len() != face_count {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "face component ids {} do not match face count {face_count}",
            face_components.ids().len()
        ))));
    }
    if face_components.count() > face_count {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "face component count {} exceeds face count {face_count}",
            face_components.count()
        ))));
    }
    if boundary_components.ids().len() != boundary_count {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "boundary component ids {} do not match boundary count {boundary_count}",
            boundary_components.ids().len()
        ))));
    }
    if boundary_components.count() > boundary_count {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "boundary component count {} exceeds boundary count {boundary_count}",
            boundary_components.count()
        ))));
    }

    for (index, &[start, end]) in edges.iter().enumerate() {
        if start > end {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "edge {index} is not canonical: [{start}, {end}]"
            ))));
        }
        if start as usize >= vertex_count || end as usize >= vertex_count {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "edge {index} references a vertex outside {vertex_count} vertices"
            ))));
        }
        if index > 0 && edges[index - 1] >= [start, end] {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "edge {index} is not strictly after edge {}",
                index - 1
            ))));
        }
    }
    validate_indices(boundaries, edge_count, "boundary")?;
    if boundaries.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(
            "boundaries are not strictly ascending".to_owned(),
        )));
    }
    let mut expected_boundary = vec![false; vertex_count];
    for &edge_id in boundaries {
        let [start, end] = edges[edge_id as usize];
        expected_boundary[start as usize] = true;
        expected_boundary[end as usize] = true;
    }
    if expected_boundary.as_slice() != vert_is_boundary {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(
            "vert_is_boundary does not match boundary edge endpoints".to_owned(),
        )));
    }

    validate_csr_ascending(vert2face, face_count, "vert2face")?;
    validate_csr_ascending(vert2edge, edge_count, "vert2edge")?;
    validate_csr_ascending(edge2face, face_count, "edge2face")?;
    validate_csr_ascending(vert2bound, boundary_count, "vert2bound")?;
    validate_indices(
        bytemuck::cast_slice::<[u32; 3], u32>(face2edge),
        edge_count,
        "face2edge",
    )?;
    validate_pairs(manifold_face_adj, face_count, "manifold_face_adj")?;
    validate_pairs(manifold_bound_adj, boundary_count, "manifold_bound_adj")?;
    validate_indices(boundary_loops.edge_ids(), edge_count, "boundary loop")?;
    for (index, edge_ids) in boundary_loops.iter().enumerate() {
        if edge_ids.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "boundary loop {index} edge ids are not strictly ascending"
            ))));
        }
    }
    Ok(())
}

fn validate_csr_ascending(csr: &Csr, limit: usize, what: &str) -> Result<()> {
    validate_indices(csr.indices(), limit, what)?;
    for (row, values) in csr.rows().enumerate() {
        if values.windows(2).any(|pair| pair[0] > pair[1]) {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "{what} row {row} is not in ascending order"
            ))));
        }
    }
    Ok(())
}

struct CsrWriter {
    offsets: Vec<u32>,
    indices: Vec<u32>,
    cursors: Vec<u32>,
}

impl CsrWriter {
    fn new(counts: &[u32]) -> Result<Self> {
        let mut offsets = Vec::with_capacity(counts.len() + 1);
        offsets.push(0);
        let mut total = 0u32;
        for &count in counts {
            total = total
                .checked_add(count)
                .ok_or_else(|| limit_error("CSR index count"))?;
            offsets.push(total);
        }
        let cursors = offsets[..counts.len()].to_vec();
        let indices = vec![0u32; total as usize];
        Ok(Self {
            offsets,
            indices,
            cursors,
        })
    }

    fn push(&mut self, row: usize, value: u32) {
        let position = self.cursors[row] as usize;
        self.indices[position] = value;
        self.cursors[row] += 1;
    }

    fn finish(self) -> Result<Csr> {
        Csr::new(self.offsets, self.indices)
    }
}

struct DisjointSet {
    parent: Vec<u32>,
}

impl DisjointSet {
    fn new(count: usize) -> Result<Self> {
        let count_u32 = to_u32(count, "component element count")?;
        Ok(Self {
            parent: (0..count_u32).collect(),
        })
    }

    fn find(&mut self, mut element: u32) -> u32 {
        let mut root = element;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        while self.parent[element as usize] != root {
            let next = self.parent[element as usize];
            self.parent[element as usize] = root;
            element = next;
        }
        root
    }

    fn union_min(&mut self, first: u32, second: u32) {
        let first_root = self.find(first);
        let second_root = self.find(second);
        if first_root < second_root {
            self.parent[second_root as usize] = first_root;
        } else if second_root < first_root {
            self.parent[first_root as usize] = second_root;
        }
    }
}

fn compress_components(dsu: &mut DisjointSet, element_count: usize) -> Result<ComponentIds> {
    let mut root_to_id = vec![u32::MAX; element_count];
    let mut ids = Vec::with_capacity(element_count);
    let mut next_id = 0u32;
    for element in 0..element_count {
        let element_u32 = to_u32(element, "component element index")?;
        let root = dsu.find(element_u32) as usize;
        let id = if root_to_id[root] == u32::MAX {
            let id = next_id;
            root_to_id[root] = id;
            next_id = next_id
                .checked_add(1)
                .ok_or_else(|| limit_error("component count"))?;
            id
        } else {
            root_to_id[root]
        };
        ids.push(id);
    }
    ComponentIds::new(next_id, ids)
}

#[cfg(test)]
mod tests;
