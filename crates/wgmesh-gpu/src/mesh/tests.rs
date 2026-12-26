use super::params::{IndexParams, MeshParams};
use super::storage::{
    canonical_buffer_len, validate_buffer_lengths, validate_staging_buffer_len,
    validate_storage_buffer_len, validate_upload_sizes,
};
use super::wgsl::{
    BOUNDS_CHECK_SNIPPET, FACE_COMPONENTS, MAX_STORAGE_BINDINGS_PER_ENTRY, MESH_WORKGROUP_SIZE,
    PAIR_KEY_LESS_SNIPPET, VERTEX_COMPONENTS, WORKGROUP_SIZE_ATTRIBUTE, concatenate_sources,
};
use super::*;
use crate::GpuContext;
use wgmesh_core::{Backend, MeshData, WgMeshError};

fn assert_send_sync<T: Send + Sync>() {}

fn assert_send_sync_debug<T: Send + Sync + std::fmt::Debug>() {}

/// Returns a device from the shared GPU context, skipping when no adapter is
/// available. Panics when `WGMESH_REQUIRE_GPU` is enabled and no GPU exists.
fn gpu_device() -> Option<wgpu::Device> {
    let ctx = crate::tests::gpu::shared_gpu_context()?;
    Some(
        ctx.device()
            .expect("shared GPU context has a device")
            .clone(),
    )
}

fn test_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[test]
fn mesh_wgsl_constants_match_limits() {
    assert_eq!(MESH_WORKGROUP_SIZE, 64);
    assert_eq!(MAX_STORAGE_BINDINGS_PER_ENTRY, 8);
    assert_eq!(VERTEX_COMPONENTS, 4);
    assert_eq!(FACE_COMPONENTS, 4);
    assert_eq!(WORKGROUP_SIZE_ATTRIBUTE, "@workgroup_size(64)");
    assert!(BOUNDS_CHECK_SNIPPET.contains("fn mesh_in_bounds"));
    assert!(PAIR_KEY_LESS_SNIPPET.contains("fn mesh_pair_key_less"));
}

#[test]
fn mesh_wgsl_snippets_meet_guard_constraints() {
    for snippet in [
        BOUNDS_CHECK_SNIPPET,
        PAIR_KEY_LESS_SNIPPET,
        WORKGROUP_SIZE_ATTRIBUTE,
    ] {
        assert!(!snippet.contains("u64"), "snippet must not use u64");
        assert!(!snippet.contains("f64"), "snippet must not use f64");
        assert!(
            !snippet.contains("atomic<f32>"),
            "snippet must not use float atomics"
        );
    }
}

#[test]
fn concatenate_sources_joins_fragments_in_order() {
    assert_eq!(concatenate_sources(&[]), "");
    assert_eq!(concatenate_sources(&["a"]), "a");
    let joined = concatenate_sources(&[BOUNDS_CHECK_SNIPPET, PAIR_KEY_LESS_SNIPPET]);
    assert_eq!(
        joined,
        format!("{BOUNDS_CHECK_SNIPPET}\n{PAIR_KEY_LESS_SNIPPET}")
    );
}

#[test]
fn mesh_params_uniform_layout_is_stable() {
    assert_eq!(std::mem::size_of::<MeshParams>(), 16);
    assert_eq!(std::mem::align_of::<MeshParams>(), 4);
    let params = MeshParams::new(7, 11);
    assert_eq!(params.vertex_count(), 7);
    assert_eq!(params.face_count(), 11);
    assert_eq!(params, MeshParams::new(7, 11));
    let bytes = bytemuck::bytes_of(&params);
    assert_eq!(bytes.len(), 16);
    assert_eq!(&bytes[8..16], &[0u8; 8], "reserved words must stay zero");
    assert_eq!(MeshParams::default().vertex_count(), 0);
    assert_eq!(MeshParams::default().face_count(), 0);
}

#[test]
fn index_params_blocks_cover_items() {
    assert_eq!(std::mem::size_of::<IndexParams>(), 16);
    assert_eq!(std::mem::align_of::<IndexParams>(), 4);
    for (n, blocks) in [
        (0, 0),
        (1, 1),
        (63, 1),
        (64, 1),
        (65, 2),
        (u32::MAX, 67_108_864),
    ] {
        let params = IndexParams::new(n);
        assert_eq!(params.n(), n);
        assert_eq!(params.blocks(), blocks, "n = {n}");
        assert_eq!(bytemuck::bytes_of(&params).len(), 16);
        assert_eq!(&bytemuck::bytes_of(&params)[8..16], &[0u8; 8]);
    }
    assert_eq!(IndexParams::default().n(), 0);
    assert_eq!(IndexParams::default().blocks(), 0);
}

#[test]
fn canonical_buffer_lengths_cover_empty_and_boundaries() {
    assert_eq!(canonical_buffer_len(0), 4);
    assert_eq!(canonical_buffer_len(1), 16);
    assert_eq!(canonical_buffer_len(63), 1008);
    assert_eq!(canonical_buffer_len(64), 1024);
    assert_eq!(canonical_buffer_len(65), 1040);
    assert_eq!(canonical_buffer_len(u32::MAX), u64::from(u32::MAX) * 16);
}

#[test]
fn storage_buffer_limit_validation_rejects_over_limit() {
    let limits = wgpu::Limits::default();
    assert!(validate_storage_buffer_len(0, &limits, "test").is_ok());
    assert!(
        validate_storage_buffer_len(limits.max_storage_buffer_binding_size, &limits, "test")
            .is_ok()
    );
    let over_storage = limits.max_storage_buffer_binding_size + 1;
    assert!(matches!(
        validate_storage_buffer_len(over_storage, &limits, "test"),
        Err(WgMeshError::LimitExceeded(_))
    ));
    assert!(matches!(
        validate_storage_buffer_len(limits.max_buffer_size + 1, &limits, "test"),
        Err(WgMeshError::LimitExceeded(_))
    ));

    let small_buffer_limit = wgpu::Limits {
        max_buffer_size: 16,
        max_storage_buffer_binding_size: 64,
        ..Default::default()
    };
    assert!(matches!(
        validate_storage_buffer_len(17, &small_buffer_limit, "test"),
        Err(WgMeshError::LimitExceeded(_))
    ));
}

#[test]
fn staging_buffer_limit_validation_uses_buffer_size_only() {
    let limits = wgpu::Limits::default();
    let above_storage = limits.max_storage_buffer_binding_size + 1;
    assert!(above_storage <= limits.max_buffer_size);
    assert!(validate_staging_buffer_len(above_storage, &limits).is_ok());
    assert!(validate_staging_buffer_len(limits.max_buffer_size, &limits).is_ok());
    assert!(matches!(
        validate_staging_buffer_len(limits.max_buffer_size + 1, &limits),
        Err(WgMeshError::LimitExceeded(_))
    ));
}

#[test]
fn upload_size_validation_rejects_over_limit_counts_without_allocation() {
    let limits = wgpu::Limits::default();
    assert_eq!(
        validate_upload_sizes(0, 0, &limits).expect("empty upload fits"),
        (0, 0)
    );
    assert_eq!(
        validate_upload_sizes(65, 12, &limits).expect("small upload fits"),
        (1040, 192)
    );

    let max_vertices =
        u32::try_from(limits.max_storage_buffer_binding_size / 16).expect("limit fits u32");
    let over_vertices = max_vertices + 1;
    assert!(matches!(
        validate_upload_sizes(over_vertices, 0, &limits),
        Err(WgMeshError::LimitExceeded(_))
    ));
    assert!(matches!(
        validate_upload_sizes(0, over_vertices, &limits),
        Err(WgMeshError::LimitExceeded(_))
    ));
    assert!(matches!(
        validate_upload_sizes(u32::MAX, 0, &limits),
        Err(WgMeshError::LimitExceeded(_))
    ));
}

#[test]
fn buffer_length_validation_rejects_short_buffers() {
    assert!(validate_buffer_lengths(0, 0, 4, 4).is_ok());
    assert!(validate_buffer_lengths(1, 1, 16, 16).is_ok());
    assert!(validate_buffer_lengths(65, 12, 1040, 192).is_ok());
    for (vertices, faces, positions, faces_bytes) in [
        (1, 0, 15, 4),
        (0, 1, 4, 15),
        (0, 0, 0, 4),
        (2, 1, 16, 16),
        (1, 2, 16, 16),
    ] {
        let err = validate_buffer_lengths(vertices, faces, positions, faces_bytes)
            .expect_err("short buffer must be rejected");
        assert!(matches!(err, WgMeshError::InvalidInput(_)));
    }
}

#[test]
fn pass_stats_count_stages_and_dispatches() {
    let mut stats = PassStats::new();
    assert_eq!(stats.stages(), 0);
    assert_eq!(stats.dispatches(), 0);
    assert_eq!(stats, PassStats::default());

    stats.record(0);
    assert_eq!(stats.stages(), 1);
    assert_eq!(stats.dispatches(), 0);

    stats.record(3);
    assert_eq!((stats.stages(), stats.dispatches()), (2, 3));

    let mut other = PassStats::new();
    other.record(5).record(1);
    stats.merge(other);
    assert_eq!((stats.stages(), stats.dispatches()), (4, 9));

    let mut saturated = PassStats::new();
    saturated.record(u32::MAX);
    saturated.record(10);
    assert_eq!(saturated.stages(), 2);
    assert_eq!(saturated.dispatches(), u32::MAX);
    let mut extreme = PassStats::new();
    extreme.record(u32::MAX);
    saturated.merge(extreme);
    assert_eq!(saturated.stages(), 3);
    assert_eq!(saturated.dispatches(), u32::MAX);
}

#[test]
fn cpu_context_rejects_executor_and_upload() {
    let ctx = GpuContext::new(Backend::Cpu).expect("CPU context");
    let mesh = MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .expect("valid mesh");

    assert!(matches!(
        GpuExecutor::new(&ctx),
        Err(WgMeshError::BackendUnsupported(_))
    ));
    assert!(matches!(
        GpuMeshData::upload(&ctx, &mesh),
        Err(WgMeshError::BackendUnsupported(_))
    ));
}

#[test]
fn public_mesh_types_are_send_sync_and_debug() {
    assert_send_sync::<PassStats>();
    assert_send_sync::<GpuExecutor>();
    assert_send_sync::<GpuMeshData>();
    assert_send_sync::<GpuOpResult>();
    assert_send_sync_debug::<PassStats>();
    assert_send_sync_debug::<GpuOpResult>();
}

#[test]
fn from_buffers_validates_canonical_lengths() {
    let Some(device) = gpu_device() else {
        return;
    };
    let mesh = GpuMeshData::from_buffers(
        test_buffer(&device, "positions", 48),
        test_buffer(&device, "faces", 16),
        3,
        1,
    )
    .expect("matching buffers are accepted");
    assert_eq!(mesh.vertex_count(), 3);
    assert_eq!(mesh.face_count(), 1);
    assert_eq!(mesh.positions().size(), 48);
    assert_eq!(mesh.faces().size(), 16);

    let empty = GpuMeshData::from_buffers(
        test_buffer(&device, "positions", 4),
        test_buffer(&device, "faces", 4),
        0,
        0,
    )
    .expect("minimal empty buffers are accepted");
    assert_eq!(empty.vertex_count(), 0);
    assert_eq!(empty.face_count(), 0);

    for (position_bytes, face_bytes, vertices, faces) in [
        (32u64, 16u64, 3u32, 1u32),
        (48, 4, 3, 1),
        (4, 4, 1, 0),
        (16, 16, 1, 2),
    ] {
        let err = GpuMeshData::from_buffers(
            test_buffer(&device, "positions-short", position_bytes),
            test_buffer(&device, "faces-short", face_bytes),
            vertices,
            faces,
        )
        .expect_err("short buffers must be rejected");
        assert!(matches!(err, WgMeshError::InvalidInput(_)));
    }
}

#[test]
fn wgsl_compute_entries_that_linearize_use_num_workgroups() {
    fn entry_name(header: &str) -> &str {
        let Some(start) = header.find("fn ").map(|index| index + 3) else {
            return "<unknown>";
        };
        let rest = &header[start..];
        let end = rest
            .find(|character: char| !(character.is_ascii_alphanumeric() || character == '_'))
            .unwrap_or(rest.len());
        if end == 0 { "<unknown>" } else { &rest[..end] }
    }

    let shader_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
    let mut files: Vec<_> = std::fs::read_dir(&shader_dir)
        .unwrap_or_else(|err| panic!("read shader dir {}: {err}", shader_dir.display()))
        .map(|entry| entry.expect("shader directory entry").path())
        .filter(|path| path.is_file() && path.extension().is_some_and(|ext| ext == "wgsl"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no WGSL shader files found");
    let mut entry_count = 0usize;
    for path in files {
        let file_name = path
            .file_name()
            .expect("shader file name")
            .to_string_lossy()
            .into_owned();
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("read shader {file_name}: {err}"));
        for segment in source.split("@compute").skip(1) {
            entry_count += 1;
            let Some(brace) = segment.find('{') else {
                panic!("shader {file_name}: @compute entry has no body");
            };
            let header = &segment[..brace];
            let body = &segment[brace..];
            let name = entry_name(header);
            let reads_global = body.contains("global_id.x");
            let reads_workgroup = body.contains("workgroup_id.x");
            if !reads_global && !reads_workgroup {
                continue;
            }
            if header.contains("@builtin(num_workgroups)") {
                continue;
            }
            let election = "if (global_id.x != 0u) {";
            let election_only = body.matches(election).count() == 1
                && body.matches("global_id.x").count() == 1
                && !body.contains("workgroup_id.x");
            assert!(
                election_only,
                "shader {file_name} entry point {name} reads global_id.x/workgroup_id.x \
                 without @builtin(num_workgroups) in its parameter list"
            );
        }
    }
    assert!(entry_count > 0, "no @compute entry points found");
}
