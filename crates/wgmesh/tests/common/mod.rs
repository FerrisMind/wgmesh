//! Shared builders and invariant checks for `wgmesh` facade integration tests.
//!
//! Builders return flat vertex/face buffers that tests pass to
//! [`wgmesh::Mesh::from_cpu`]. Validators consume only the public facade.

#![allow(dead_code)]

use std::sync::{Mutex, OnceLock};

use wgmesh::{
    AdapterPreference, Backend, Connectivity, Csr, GpuContext, Mesh, MeshData, WgMeshError,
};

/// Creates a CPU [`GpuContext`].
pub fn cpu_ctx() -> GpuContext {
    match GpuContext::new(Backend::Cpu) {
        Ok(ctx) => ctx,
        Err(err) => panic!("CPU context creation failed: {err}"),
    }
}

/// Returns whether an environment flag is enabled.
///
/// Any value except `0` or `false` (case-insensitive) enables the flag.
pub fn require_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| {
        let value = value.to_string_lossy();
        !matches!(value.to_ascii_lowercase().as_str(), "0" | "false")
    })
}

/// Returns the per-operation elapsed limit for a GPU adapter.
///
/// Software rasterizers (Mesa llvmpipe, WARP, SwiftShader) are validated for
/// exact output but are orders of magnitude slower than hardware, so they get
/// a wider timeout. Hardware adapters keep the tighter regression bound.
pub fn gpu_elapsed_limit(adapter: &str) -> std::time::Duration {
    let adapter = adapter.to_ascii_lowercase();
    let software = ["llvmpipe", "swiftshader", "basic render driver", "software"];
    if software.iter().any(|needle| adapter.contains(needle)) {
        std::time::Duration::from_secs(600)
    } else {
        std::time::Duration::from_secs(120)
    }
}

/// Environment variable selecting the test backend mask.
pub const TEST_BACKEND_ENV: &str = "WGMESH_TEST_BACKEND";
/// Environment variable selecting an adapter-name substring.
pub const TEST_ADAPTER_ENV: &str = "WGMESH_TEST_ADAPTER";

/// Parses `WGMESH_TEST_BACKEND` syntax: `vulkan`, `dx12`, `metal`, `primary`,
/// `none`, or a comma-separated list of the backend names (case-insensitive).
///
/// A blank spec defaults to `wgpu::Backends::PRIMARY`. `none` disables adapter
/// selection (empty backend mask) and cannot be combined with backend names.
pub fn parse_test_backends(spec: &str) -> Result<wgpu::Backends, String> {
    let mut backends = wgpu::Backends::empty();
    let mut parsed_any = false;
    let mut parsed_none = false;
    for raw in spec.split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        if token.eq_ignore_ascii_case("none") {
            if parsed_any {
                return Err(format!(
                    "{TEST_BACKEND_ENV}=none cannot be combined with backend names"
                ));
            }
            parsed_none = true;
            continue;
        }
        if parsed_none {
            return Err(format!(
                "{TEST_BACKEND_ENV}=none cannot be combined with backend names"
            ));
        }
        let backend = match token.to_ascii_lowercase().as_str() {
            "vulkan" => wgpu::Backends::VULKAN,
            "dx12" => wgpu::Backends::DX12,
            "metal" => wgpu::Backends::METAL,
            "primary" => wgpu::Backends::PRIMARY,
            _ => {
                return Err(format!(
                    "unknown {TEST_BACKEND_ENV} backend {token:?}; expected vulkan, dx12, metal, primary or none"
                ));
            }
        };
        backends |= backend;
        parsed_any = true;
    }
    if parsed_none {
        return Ok(wgpu::Backends::empty());
    }
    if !parsed_any {
        return Ok(wgpu::Backends::PRIMARY);
    }
    Ok(backends)
}

/// Reads the matrix selector from the environment, defaulting to `primary`
/// with no adapter filter.
pub fn test_selection() -> Result<(wgpu::Backends, Option<String>), String> {
    let backends = match std::env::var(TEST_BACKEND_ENV) {
        Ok(spec) => parse_test_backends(&spec)?,
        Err(std::env::VarError::NotPresent) => wgpu::Backends::PRIMARY,
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(format!("{TEST_BACKEND_ENV} is not valid UTF-8"));
        }
    };
    let adapter_filter = match std::env::var(TEST_ADAPTER_ENV) {
        Ok(filter) => {
            let filter = filter.trim();
            if filter.is_empty() {
                None
            } else {
                Some(filter.to_owned())
            }
        }
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(format!("{TEST_ADAPTER_ENV} is not valid UTF-8"));
        }
    };
    Ok((backends, adapter_filter))
}

/// Creates a GPU context using the explicit matrix selector and logs the
/// selected adapter once per test binary.
pub fn create_selected_gpu_context(backend: Backend) -> Result<GpuContext, WgMeshError> {
    let (backends, adapter_filter) =
        test_selection().unwrap_or_else(|err| panic!("invalid GPU test selection: {err}"));
    let max_workgroups = wgmesh_gpu_testkit::test_max_workgroups_from_env()
        .unwrap_or_else(|err| panic!("invalid GPU test selection: {err}"));
    let ctx = GpuContext::with_adapter_max_workgroups(
        backend,
        backends,
        adapter_filter.as_deref(),
        max_workgroups,
    )?;
    log_selected_adapter(&ctx);
    Ok(ctx)
}

/// Creates a GPU context with an explicit lowered
/// `max_compute_workgroups_per_dimension`, ignoring
/// `WGMESH_TEST_MAX_WORKGROUPS`.
pub fn create_gpu_context_with_max_workgroups(
    backend: Backend,
    max_workgroups: u32,
) -> Result<GpuContext, WgMeshError> {
    let (backends, adapter_filter) =
        test_selection().unwrap_or_else(|err| panic!("invalid GPU test selection: {err}"));
    let ctx = GpuContext::with_adapter_max_workgroups(
        backend,
        backends,
        adapter_filter.as_deref(),
        Some(max_workgroups),
    )?;
    log_selected_adapter(&ctx);
    Ok(ctx)
}

/// Serializes the one-time selection log for this test binary.
static SELECTION_LOGGED: OnceLock<()> = OnceLock::new();

fn log_selected_adapter(ctx: &GpuContext) {
    if let Ok(info) = ctx.adapter_info() {
        SELECTION_LOGGED.get_or_init(|| {
            eprintln!(
                "wgmesh test GPU adapter: {} (wgpu backend: {:?})",
                info.name,
                ctx.wgpu_backend()
            );
        });
    }
}

/// Serializes lazy creation of the shared GPU contexts for this test binary.
static GPU_INIT_LOCK: Mutex<()> = Mutex::new(());
static SHARED_AUTO_GPU_CONTEXT: OnceLock<Option<GpuContext>> = OnceLock::new();
static SHARED_GPU_CONTEXT: OnceLock<Option<GpuContext>> = OnceLock::new();

fn shared_gpu_context(
    slot: &'static OnceLock<Option<GpuContext>>,
    backend: Backend,
) -> Option<GpuContext> {
    let _guard = GPU_INIT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    slot.get_or_init(|| create_gpu_context(backend)).clone()
}

fn create_gpu_context(backend: Backend) -> Option<GpuContext> {
    handle_gpu_context(create_selected_gpu_context(backend))
}

fn handle_gpu_context(result: Result<GpuContext, WgMeshError>) -> Option<GpuContext> {
    match result {
        Ok(ctx) if ctx.supports_compute() => Some(ctx),
        Ok(_) if require_flag("WGMESH_REQUIRE_GPU") => {
            panic!("GPU required but no adapter is available (Auto fell back to CPU)");
        }
        Ok(_) => {
            eprintln!("skipping GPU test: no adapter (Auto fell back to CPU)");
            None
        }
        Err(err) if require_flag("WGMESH_REQUIRE_GPU") => {
            panic!("GPU required but context creation failed: {err}");
        }
        Err(
            err @ (WgMeshError::NoAdapter(_)
            | WgMeshError::BackendUnsupported(_)
            | WgMeshError::DeviceLost(_)),
        ) => {
            eprintln!("skipping GPU test: no adapter ({err})");
            None
        }
        Err(err) => panic!("unexpected GPU context error: {err}"),
    }
}

/// Returns the shared explicitly-requested GPU context, or `None` with an
/// explicit skip when no adapter is available.
///
/// Creating and dropping independent wgpu instances/devices concurrently from
/// parallel test threads can crash the Vulkan driver with a native access
/// violation, so every GPU test in a binary reuses one process-wide context.
pub fn gpu_context() -> Option<GpuContext> {
    shared_gpu_context(&SHARED_GPU_CONTEXT, Backend::Gpu(AdapterPreference::Auto))
}

/// Returns the shared `Backend::Auto` GPU context, or `None` with an explicit
/// skip when no GPU adapter is available.
pub fn auto_gpu_context() -> Option<GpuContext> {
    shared_gpu_context(&SHARED_AUTO_GPU_CONTEXT, Backend::Auto)
}

/// Returns a context with an explicit lowered workgroup cap, or `None` with
/// the standard explicit skip/require handling when no adapter is available.
pub fn gpu_context_with_max_workgroups(
    backend: Backend,
    max_workgroups: u32,
) -> Option<GpuContext> {
    handle_gpu_context(create_gpu_context_with_max_workgroups(
        backend,
        max_workgroups,
    ))
}

/// Builds a CPU-backed [`Mesh`] from flat buffers, panicking on error.
pub fn mesh_from(ctx: &GpuContext, vertices: &[f32], faces: &[u32]) -> Mesh {
    match Mesh::from_cpu(ctx, vertices, faces) {
        Ok(mesh) => mesh,
        Err(err) => panic!("mesh creation failed: {err}"),
    }
}

/// Unit cube: 8 vertices, 12 triangles, outward winding.
pub fn cube() -> (Vec<f32>, Vec<u32>) {
    let vertices = [
        0.0, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        1.0, 1.0, 0.0, // 2
        0.0, 1.0, 0.0, // 3
        0.0, 0.0, 1.0, // 4
        1.0, 0.0, 1.0, // 5
        1.0, 1.0, 1.0, // 6
        0.0, 1.0, 1.0, // 7
    ]
    .to_vec();
    let faces = [
        0, 2, 1, 0, 3, 2, // bottom (-z)
        4, 5, 6, 4, 6, 7, // top (+z)
        0, 1, 5, 0, 5, 4, // front (-y)
        2, 3, 7, 2, 7, 6, // back (+y)
        0, 4, 7, 0, 7, 3, // left (-x)
        1, 2, 6, 1, 6, 5, // right (+x)
    ]
    .to_vec();
    (vertices, faces)
}

/// Unit square in the XY plane: 4 vertices, 2 triangles.
pub fn square() -> (Vec<f32>, Vec<u32>) {
    let vertices = [
        0.0, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        1.0, 1.0, 0.0, // 2
        0.0, 1.0, 0.0, // 3
    ]
    .to_vec();
    let faces = [0, 1, 2, 0, 2, 3].to_vec();
    (vertices, faces)
}

/// Unit right tetrahedron: 4 vertices, 4 outward triangles.
pub fn tetra() -> (Vec<f32>, Vec<u32>) {
    let vertices = [
        0.0, 0.0, 0.0, // 0
        1.0, 0.0, 0.0, // 1
        0.0, 1.0, 0.0, // 2
        0.0, 0.0, 1.0, // 3
    ]
    .to_vec();
    let faces = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3].to_vec();
    (vertices, faces)
}

/// Rippled `n x n` grid plane (open mesh), `2 * n * n` triangles.
pub fn grid(n: usize) -> (Vec<f32>, Vec<u32>) {
    assert!(n > 0, "grid resolution must be positive");
    let nf = n as f32;
    let mut vertices = Vec::with_capacity((n + 1) * (n + 1) * 3);
    for j in 0..=n {
        for i in 0..=n {
            let fi = i as f32;
            let fj = j as f32;
            vertices.push(fi / nf);
            vertices.push(0.05 * (fi * 0.9).sin() * (fj * 1.1).cos());
            vertices.push(fj / nf);
        }
    }
    let mut faces = Vec::with_capacity(2 * n * n * 3);
    for j in 0..n {
        for i in 0..n {
            let v00 = (j * (n + 1) + i) as u32;
            let v10 = v00 + 1;
            let v01 = v00 + n as u32 + 1;
            let v11 = v01 + 1;
            faces.extend_from_slice(&[v00, v01, v11]);
            faces.extend_from_slice(&[v00, v11, v10]);
        }
    }
    (vertices, faces)
}

/// Closed triangulated torus: `12 * 8` vertices, `2 * 12 * 8` triangles.
pub fn torus() -> (Vec<f32>, Vec<u32>) {
    use std::f32::consts::TAU;

    const NU: usize = 12;
    const NV: usize = 8;
    const MAJOR_RADIUS: f32 = 2.0;
    const MINOR_RADIUS: f32 = 0.5;

    let mut vertices = Vec::with_capacity(NU * NV * 3);
    for j in 0..NV {
        for i in 0..NU {
            let u = TAU * i as f32 / NU as f32;
            let v = TAU * j as f32 / NV as f32;
            let radius = MAJOR_RADIUS + MINOR_RADIUS * v.cos();
            vertices.push(radius * u.cos());
            vertices.push(radius * u.sin());
            vertices.push(MINOR_RADIUS * v.sin());
        }
    }

    let index = |i: usize, j: usize| -> u32 { ((j % NV) * NU + (i % NU)) as u32 };
    let mut faces = Vec::with_capacity(NU * NV * 6);
    for j in 0..NV {
        for i in 0..NU {
            let v00 = index(i, j);
            let v10 = index(i + 1, j);
            let v01 = index(i, j + 1);
            let v11 = index(i + 1, j + 1);
            faces.extend_from_slice(&[v00, v10, v11]);
            faces.extend_from_slice(&[v00, v11, v01]);
        }
    }
    (vertices, faces)
}

/// Computes caches and asserts the mesh data, geometry and connectivity are valid.
///
/// Returns the validated CPU copy of the mesh. Panics with a diagnostic on any
/// broken invariant.
pub fn assert_valid_mesh(mesh: &mut Mesh) -> MeshData {
    let data = match mesh.to_cpu() {
        Ok(data) => data,
        Err(err) => panic!("to_cpu failed: {err}"),
    };
    if let Err(err) = data.validate() {
        panic!("mesh data failed validation: {err}");
    }
    assert_eq!(mesh.num_vertices(), data.num_vertices());
    assert_eq!(mesh.num_faces(), data.num_faces());
    assert_eq!(mesh.is_empty(), data.is_empty());

    for (vertex, position) in data.positions().iter().enumerate() {
        assert!(
            position.iter().all(|coordinate| coordinate.is_finite()),
            "vertex {vertex} has a non-finite coordinate: {position:?}"
        );
    }
    for (face_id, face) in data.faces().iter().enumerate() {
        for &index in face {
            assert!(
                (index as usize) < data.num_vertices(),
                "face {face_id} references vertex {index} out of {} vertices",
                data.num_vertices()
            );
        }
    }

    let geometry = match mesh.geometry() {
        Ok(geometry) => geometry.clone(),
        Err(err) => panic!("geometry computation failed: {err}"),
    };
    assert_eq!(geometry.face_areas().len(), data.num_faces());
    assert_eq!(geometry.face_normals().len(), data.num_faces());
    assert_eq!(geometry.vertex_normals().len(), data.num_vertices());
    for (face_id, &area) in geometry.face_areas().iter().enumerate() {
        assert!(
            area.is_finite() && area >= 0.0,
            "face {face_id} has invalid area {area}"
        );
    }
    for (face_id, normal) in geometry.face_normals().iter().enumerate() {
        assert_unit_or_zero(*normal, &format!("face {face_id} normal"));
    }
    for (vertex, normal) in geometry.vertex_normals().iter().enumerate() {
        assert_vertex_normal(*normal, &format!("vertex {vertex} normal"));
    }

    let connectivity = match mesh.connectivity() {
        Ok(connectivity) => connectivity.clone(),
        Err(err) => panic!("connectivity computation failed: {err}"),
    };
    assert_connectivity_invariants(&data, &connectivity);
    data
}

/// Asserts structural invariants of `connectivity` against `data`.
pub fn assert_connectivity_invariants(data: &MeshData, connectivity: &Connectivity) {
    let vertex_count = data.num_vertices();
    let face_count = data.num_faces();
    let edges = connectivity.edges();
    let edge_count = edges.len();
    let boundaries = connectivity.boundaries();
    let boundary_count = boundaries.len();

    assert_eq!(connectivity.num_edges(), edge_count);
    assert_eq!(connectivity.num_boundaries(), boundary_count);
    assert_eq!(connectivity.face2edge().len(), face_count);
    assert_eq!(connectivity.vert_is_boundary().len(), vertex_count);
    assert_eq!(connectivity.vert_is_manifold().len(), vertex_count);
    assert_eq!(connectivity.vert2face().len(), vertex_count);
    assert_eq!(connectivity.vert2edge().len(), vertex_count);
    assert_eq!(connectivity.edge2face().len(), edge_count);
    assert_eq!(connectivity.vert2bound().len(), vertex_count);

    let mut previous_edge: Option<[u32; 2]> = None;
    for (edge_id, &[start, end]) in edges.iter().enumerate() {
        assert!(
            start <= end,
            "edge {edge_id} is not canonically ordered: [{start}, {end}]"
        );
        assert!(
            (start as usize) < vertex_count && (end as usize) < vertex_count,
            "edge {edge_id} endpoints [{start}, {end}] out of range for {vertex_count} vertices"
        );
        if let Some(previous) = previous_edge {
            assert!(
                previous < [start, end],
                "edges are not strictly sorted at edge {edge_id}"
            );
        }
        previous_edge = Some([start, end]);
    }

    assert_csr(
        connectivity.vert2face(),
        vertex_count,
        face_count,
        "vert2face",
    );
    assert_csr(
        connectivity.vert2edge(),
        vertex_count,
        edge_count,
        "vert2edge",
    );
    assert_csr(
        connectivity.edge2face(),
        edge_count,
        face_count,
        "edge2face",
    );
    assert_csr(
        connectivity.vert2bound(),
        vertex_count,
        boundary_count,
        "vert2bound",
    );

    let mut previous_boundary: Option<u32> = None;
    for &edge_id in boundaries {
        assert!(
            (edge_id as usize) < edge_count,
            "boundary edge id {edge_id} out of range for {edge_count} edges"
        );
        if let Some(previous) = previous_boundary {
            assert!(
                previous < edge_id,
                "boundaries are not strictly ascending at {edge_id}"
            );
        }
        previous_boundary = Some(edge_id);
    }

    let mut boundary_cursor = 0usize;
    for edge_id in 0..edge_count {
        let row = connectivity
            .edge2face()
            .row(edge_id)
            .unwrap_or_else(|| panic!("edge2face is missing edge {edge_id}"));
        assert!(!row.is_empty(), "edge2face row for edge {edge_id} is empty");
        let next_boundary = boundaries.get(boundary_cursor).copied();
        if next_boundary == Some(edge_id as u32) {
            assert_eq!(
                row.len(),
                1,
                "boundary edge {edge_id} has {} incident faces",
                row.len()
            );
            boundary_cursor += 1;
        } else {
            assert_ne!(
                row.len(),
                1,
                "non-boundary edge {edge_id} has a single incident face"
            );
        }
    }
    assert_eq!(boundary_cursor, boundary_count);

    for (face_id, face) in data.faces().iter().enumerate() {
        let face_edges = connectivity.face2edge()[face_id];
        for (slot, &edge_id) in face_edges.iter().enumerate() {
            let edge_id = edge_id as usize;
            assert!(
                edge_id < edge_count,
                "face {face_id} references edge {edge_id} out of {edge_count} edges"
            );
            let current = face[slot];
            let next = face[(slot + 1) % 3];
            let expected = if current <= next {
                [current, next]
            } else {
                [next, current]
            };
            assert_eq!(
                edges[edge_id], expected,
                "face {face_id} local edge {slot} does not match edge {edge_id}"
            );
            let row = connectivity
                .edge2face()
                .row(edge_id)
                .unwrap_or_else(|| panic!("edge2face is missing edge {edge_id}"));
            assert!(
                row.contains(&(face_id as u32)),
                "edge {edge_id} does not list incident face {face_id}"
            );
        }
    }

    for (vertex_id, row) in connectivity.vert2face().rows().enumerate() {
        for &face_id in row {
            assert!(
                data.faces()[face_id as usize].contains(&(vertex_id as u32)),
                "vert2face vertex {vertex_id} lists face {face_id} that does not contain it"
            );
        }
    }
    for (face_id, face) in data.faces().iter().enumerate() {
        for &vertex in face {
            let row = connectivity
                .vert2face()
                .row(vertex as usize)
                .unwrap_or_else(|| panic!("vert2face is missing vertex {vertex}"));
            assert!(
                row.contains(&(face_id as u32)),
                "vert2face vertex {vertex} is missing face {face_id}"
            );
        }
    }

    for (edge_id, &[start, end]) in edges.iter().enumerate() {
        let start_row = connectivity
            .vert2edge()
            .row(start as usize)
            .unwrap_or_else(|| panic!("vert2edge is missing vertex {start}"));
        let end_row = connectivity
            .vert2edge()
            .row(end as usize)
            .unwrap_or_else(|| panic!("vert2edge is missing vertex {end}"));
        assert!(
            start_row.contains(&(edge_id as u32)) && end_row.contains(&(edge_id as u32)),
            "vert2edge is missing edge {edge_id} on an endpoint"
        );
    }
    for (ordinal, &edge_id) in boundaries.iter().enumerate() {
        let [start, end] = edges[edge_id as usize];
        let start_row = connectivity
            .vert2bound()
            .row(start as usize)
            .unwrap_or_else(|| panic!("vert2bound is missing vertex {start}"));
        let end_row = connectivity
            .vert2bound()
            .row(end as usize)
            .unwrap_or_else(|| panic!("vert2bound is missing vertex {end}"));
        assert!(
            start_row.contains(&(ordinal as u32)) && end_row.contains(&(ordinal as u32)),
            "vert2bound is missing boundary ordinal {ordinal} on an endpoint"
        );
    }
    for (vertex_id, &is_boundary) in connectivity.vert_is_boundary().iter().enumerate() {
        let has_boundary = connectivity
            .vert2bound()
            .row(vertex_id)
            .is_some_and(|row| !row.is_empty());
        assert_eq!(
            is_boundary, has_boundary,
            "vert_is_boundary disagrees with vert2bound for vertex {vertex_id}"
        );
    }

    let two_face_edges = edges
        .iter()
        .enumerate()
        .filter(|(edge_id, _)| {
            connectivity
                .edge2face()
                .row(*edge_id)
                .is_some_and(|row| row.len() == 2)
        })
        .count();
    assert_eq!(
        connectivity.manifold_face_adj().len(),
        two_face_edges,
        "manifold_face_adj does not have one pair per two-face edge"
    );
    for &[first, second] in connectivity.manifold_face_adj() {
        assert!(
            first <= second,
            "manifold face pair is not ordered: [{first}, {second}]"
        );
        assert!(
            (first as usize) < face_count && (second as usize) < face_count,
            "manifold face pair [{first}, {second}] out of range for {face_count} faces"
        );
    }
    for &[first, second] in connectivity.manifold_bound_adj() {
        assert!(
            first <= second,
            "manifold boundary pair is not ordered: [{first}, {second}]"
        );
        assert!(
            (first as usize) < boundary_count && (second as usize) < boundary_count,
            "manifold boundary pair [{first}, {second}] out of range for {boundary_count} boundaries"
        );
    }

    let face_ids = connectivity.face_components().ids();
    let face_component_count = connectivity.face_components().count();
    assert_eq!(connectivity.num_face_components(), face_component_count);
    assert_eq!(face_ids.len(), face_count);
    assert!(
        face_ids
            .iter()
            .all(|&id| (id as usize) < face_component_count)
    );
    if face_count == 0 {
        assert_eq!(face_component_count, 0);
    } else {
        assert!(face_component_count > 0);
        assert_eq!(face_ids[0], 0, "first face component id is not 0");
    }
    let mut seen_face_components = vec![false; face_component_count];
    for &id in face_ids {
        seen_face_components[id as usize] = true;
    }
    assert!(
        seen_face_components.iter().all(|&seen| seen),
        "face component ids are not dense"
    );

    let boundary_ids = connectivity.boundary_components().ids();
    let boundary_component_count = connectivity.boundary_components().count();
    assert_eq!(
        connectivity.num_boundary_components(),
        boundary_component_count
    );
    assert_eq!(boundary_ids.len(), boundary_count);
    assert!(
        boundary_ids
            .iter()
            .all(|&id| (id as usize) < boundary_component_count)
    );
    if boundary_count == 0 {
        assert_eq!(boundary_component_count, 0);
    } else {
        assert!(boundary_component_count > 0);
        assert_eq!(boundary_ids[0], 0, "first boundary component id is not 0");
    }
    let mut seen_boundary_components = vec![false; boundary_component_count];
    for &id in boundary_ids {
        seen_boundary_components[id as usize] = true;
    }
    assert!(
        seen_boundary_components.iter().all(|&seen| seen),
        "boundary component ids are not dense"
    );

    let loops = connectivity.boundary_loops();
    let offsets = loops.offsets();
    let loop_edges = loops.edge_ids();
    assert_eq!(connectivity.num_boundary_loops(), loops.len());
    assert_eq!(loops.len(), offsets.len().saturating_sub(1));
    assert_eq!(offsets.first().copied(), Some(0));
    assert_eq!(offsets.last().copied(), Some(loop_edges.len() as u32));
    assert!(
        offsets.windows(2).all(|pair| pair[0] <= pair[1]),
        "boundary loop offsets are not monotonic"
    );
    assert!(
        loops.len() <= boundary_count,
        "more boundary loops than boundary edges"
    );
    for &edge_id in loop_edges {
        assert!(
            boundaries.binary_search(&edge_id).is_ok(),
            "boundary loop references non-boundary edge {edge_id}"
        );
    }
    for loop_slice in loops.iter() {
        assert!(
            loop_slice.windows(2).all(|pair| pair[0] < pair[1]),
            "boundary loop edges are not strictly ascending: {loop_slice:?}"
        );
    }
}

/// Asserts whether geometry/connectivity caches are populated (via `Debug`).
pub fn assert_caches(mesh: &Mesh, geometry_cached: bool, connectivity_cached: bool) {
    let debug = format!("{mesh:?}");
    assert!(
        debug.contains(&format!("geometry_cached: {geometry_cached}")),
        "unexpected debug output: {debug}"
    );
    assert!(
        debug.contains(&format!("connectivity_cached: {connectivity_cached}")),
        "unexpected debug output: {debug}"
    );
}

/// Computes both lazy caches, panicking on error.
pub fn populate_caches(mesh: &mut Mesh) {
    if let Err(err) = mesh.geometry() {
        panic!("geometry computation failed: {err}");
    }
    if let Err(err) = mesh.connectivity() {
        panic!("connectivity computation failed: {err}");
    }
}

fn assert_unit_or_zero(normal: [f32; 3], label: &str) {
    assert!(
        normal.iter().all(|coordinate| coordinate.is_finite()),
        "{label} has a non-finite component: {normal:?}"
    );
    let length_sq = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    let length = length_sq.sqrt();
    // Subnormal face crosses (for example a face of height 1e-22) lose
    // precision in the f32 `sqrtf(x*x + y*y + z*z)` normalization, so the
    // generic validator allows a small drift while dedicated geometry tests
    // check tight unit length.
    assert!(
        length < 1e-4 || (length - 1.0).abs() < 5e-2,
        "{label} is neither unit nor zero: {normal:?} (length {length})"
    );
}

fn assert_vertex_normal(normal: [f32; 3], label: &str) {
    assert!(
        normal.iter().all(|coordinate| coordinate.is_finite()),
        "{label} has a non-finite component: {normal:?}"
    );
    // The CPU geometry contract yields a normalized unit normal when the
    // area-weighted face cross sum has a valid direction, and zero for an
    // isolated vertex or when both the sum and the first incident cross lack a
    // valid direction. When the sum has no valid direction but the first
    // incident cross does, the raw (unnormalized) first cross is preserved, so
    // a finite non-unit vertex normal is valid and only finiteness is
    // universally required; parity tests compare exact component values.
}

fn assert_csr(csr: &Csr, row_count: usize, value_limit: usize, label: &str) {
    let offsets = csr.offsets();
    let indices = csr.indices();
    assert_eq!(csr.len(), row_count, "{label} row count");
    assert_eq!(offsets.len(), row_count + 1, "{label} offsets length");
    assert_eq!(offsets.first().copied(), Some(0), "{label} first offset");
    assert_eq!(
        offsets.last().copied(),
        Some(indices.len() as u32),
        "{label} last offset"
    );
    assert!(
        offsets.windows(2).all(|pair| pair[0] <= pair[1]),
        "{label} offsets are not monotonic"
    );
    assert!(
        indices.iter().all(|&value| (value as usize) < value_limit),
        "{label} index out of range for limit {value_limit}"
    );
    for (row_index, row) in csr.rows().enumerate() {
        assert_eq!(
            csr.row(row_index),
            Some(row),
            "{label} row accessor mismatch at row {row_index}"
        );
    }
}
