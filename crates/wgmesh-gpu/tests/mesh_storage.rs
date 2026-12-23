mod common;

use common::gpu_context;
use wgmesh_core::{Backend, MeshData, WgMeshError};
use wgmesh_gpu::mesh::sort::stable_sort_pairs_lex_u32;
use wgmesh_gpu::mesh::{GpuExecutor, GpuMeshData, GpuOpResult, PassStats};
use wgmesh_gpu::{BufferPool, GpuContext, PipelineCache};

fn triangle() -> MeshData {
    MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .expect("triangle is valid")
}

fn cube() -> MeshData {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let faces = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    MeshData::new(positions, faces).expect("cube is valid")
}

/// Deterministic mesh with exactly `vertices` vertices and `faces` faces.
fn mesh_with_counts(vertices: u32, faces: u32) -> MeshData {
    assert!(
        vertices > 0 || faces == 0,
        "faces require at least one vertex"
    );
    let positions = (0..vertices)
        .map(|i| [i as f32 * 0.5, (i % 7) as f32, -((i % 3) as f32)])
        .collect();
    let faces = (0..faces)
        .map(|i| {
            if vertices == 1 {
                [0, 0, 0]
            } else {
                [i % vertices, (i + 1) % vertices, (i + 2) % vertices]
            }
        })
        .collect();
    MeshData::new(positions, faces).expect("generated mesh is valid")
}

fn read_buffer(ctx: &GpuContext, buffer: &wgpu::Buffer, len: u64) -> Vec<u8> {
    assert!(len > 0 && len.is_multiple_of(4));
    let device = ctx.device().expect("GPU device");
    let queue = ctx.queue().expect("GPU queue");
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mesh-storage-test-readback"),
        size: len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mesh-storage-test-copy"),
    });
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, len);
    let _ = queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    staging
        .slice(0..len)
        .map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    rx.recv().expect("map callback").expect("map succeeds");
    let view = staging
        .slice(0..len)
        .get_mapped_range()
        .expect("mapped range");
    let bytes = view.to_vec();
    drop(view);
    staging.unmap();
    bytes
}

fn padded_vertex(bytes: &[u8]) -> [f32; 4] {
    assert_eq!(bytes.len(), 16);
    [
        f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        f32::from_ne_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        f32::from_ne_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        f32::from_ne_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
    ]
}

fn padded_face(bytes: &[u8]) -> [u32; 4] {
    assert_eq!(bytes.len(), 16);
    [
        u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_ne_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        u32::from_ne_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        u32::from_ne_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
    ]
}

fn setup(ctx: &GpuContext) -> (BufferPool, PipelineCache) {
    let pool = BufferPool::from_context(ctx).expect("GPU context required");
    let cache = PipelineCache::new(ctx.device().expect("GPU context required"));
    (pool, cache)
}

fn cpu_lex_sort(keys: &[(u32, u32)], payload: &[u32]) -> (Vec<(u32, u32)>, Vec<u32>) {
    let mut entries: Vec<((u32, u32), u32)> =
        keys.iter().copied().zip(payload.iter().copied()).collect();
    entries.sort_by_key(|&(key, _)| key);
    entries.into_iter().unzip()
}

fn lex_inputs(len: usize) -> (Vec<(u32, u32)>, Vec<u32>) {
    let mut state = 0x1234_5678u32;
    let mut keys = Vec::with_capacity(len);
    for i in 0..len {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let hi = if i % 37 == 0 {
            0
        } else if i % 53 == 0 {
            u32::MAX
        } else {
            state
        };
        let lo = if i % 29 == 0 {
            u32::MAX
        } else if i % 31 == 0 {
            0
        } else {
            state.rotate_left(7)
        };
        keys.push((hi, lo));
    }
    let payload: Vec<u32> = (0..len as u32)
        .map(|i| i.wrapping_mul(7) ^ 0x5A5A_5A5A)
        .collect();
    (keys, payload)
}

#[test]
fn upload_and_readback_roundtrip_cpu_values() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = cube();
    let gpu = GpuMeshData::upload(&ctx, &mesh).expect("cube upload");
    assert_eq!(gpu.vertex_count(), 8);
    assert_eq!(gpu.face_count(), 12);
    assert!(!format!("{gpu:?}").is_empty());
    assert_eq!(gpu.to_mesh_data(&ctx).expect("cube readback"), mesh);
}

#[test]
fn upload_buffers_use_canonical_padded_layout_and_usage() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = mesh_with_counts(5, 3);
    let gpu = GpuMeshData::upload(&ctx, &mesh).expect("upload");

    let expected_usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    assert_eq!(gpu.positions().size(), 5 * 16);
    assert_eq!(gpu.faces().size(), 3 * 16);
    assert!(gpu.positions().usage().contains(expected_usage));
    assert!(gpu.faces().usage().contains(expected_usage));

    let position_bytes = read_buffer(&ctx, gpu.positions(), 5 * 16);
    for (index, chunk) in position_bytes.as_chunks::<16>().0.iter().enumerate() {
        let vertex = padded_vertex(chunk);
        let expected = mesh.positions()[index];
        assert_eq!(vertex, [expected[0], expected[1], expected[2], 0.0]);
    }
    let face_bytes = read_buffer(&ctx, gpu.faces(), 3 * 16);
    for (index, chunk) in face_bytes.as_chunks::<16>().0.iter().enumerate() {
        let face = padded_face(chunk);
        let expected = mesh.faces()[index];
        assert_eq!(face, [expected[0], expected[1], expected[2], 0]);
    }
}

#[test]
fn empty_mesh_uploads_minimal_buffers() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = MeshData::default();
    let gpu = GpuMeshData::upload(&ctx, &mesh).expect("empty upload");
    assert_eq!(gpu.vertex_count(), 0);
    assert_eq!(gpu.face_count(), 0);
    assert_eq!(gpu.positions().size(), 4);
    assert_eq!(gpu.faces().size(), 4);
    assert_eq!(gpu.to_mesh_data(&ctx).expect("empty readback"), mesh);
}

#[test]
fn single_triangle_roundtrips() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = triangle();
    let gpu = GpuMeshData::upload(&ctx, &mesh).expect("triangle upload");
    assert_eq!(gpu.vertex_count(), 3);
    assert_eq!(gpu.face_count(), 1);
    assert_eq!(gpu.positions().size(), 3 * 16);
    assert_eq!(gpu.faces().size(), 16);
    assert_eq!(gpu.to_mesh_data(&ctx).expect("triangle readback"), mesh);
}

#[test]
fn boundary_sizes_roundtrip_exactly() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    for (vertices, faces) in [
        (1, 0),
        (1, 1),
        (63, 63),
        (64, 64),
        (65, 65),
        (65, 63),
        (63, 65),
    ] {
        let mesh = mesh_with_counts(vertices, faces);
        let gpu = GpuMeshData::upload(&ctx, &mesh)
            .unwrap_or_else(|err| panic!("{vertices}/{faces}: upload failed: {err}"));
        assert_eq!(gpu.vertex_count(), vertices);
        assert_eq!(gpu.face_count(), faces);
        let expected_positions = if vertices == 0 {
            4
        } else {
            u64::from(vertices) * 16
        };
        let expected_faces = if faces == 0 { 4 } else { u64::from(faces) * 16 };
        assert_eq!(gpu.positions().size(), expected_positions);
        assert_eq!(gpu.faces().size(), expected_faces);
        let readback = gpu
            .to_mesh_data(&ctx)
            .unwrap_or_else(|err| panic!("{vertices}/{faces}: readback failed: {err}"));
        assert_eq!(readback, mesh, "{vertices}/{faces}");
    }
}

#[test]
fn upload_and_readback_are_deterministic() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = mesh_with_counts(65, 65);
    let first = GpuMeshData::upload(&ctx, &mesh).expect("first upload");
    let second = GpuMeshData::upload(&ctx, &mesh).expect("second upload");
    let first_positions = read_buffer(&ctx, first.positions(), 65 * 16);
    let second_positions = read_buffer(&ctx, second.positions(), 65 * 16);
    let first_faces = read_buffer(&ctx, first.faces(), 65 * 16);
    let second_faces = read_buffer(&ctx, second.faces(), 65 * 16);
    assert_eq!(first_positions, second_positions);
    assert_eq!(first_faces, second_faces);
    assert_eq!(
        first.to_mesh_data(&ctx).expect("first readback"),
        second.to_mesh_data(&ctx).expect("second readback")
    );
    assert_eq!(
        first.to_mesh_data(&ctx).expect("repeat readback"),
        first.to_mesh_data(&ctx).expect("repeat readback")
    );
}

#[test]
fn readback_strips_padding_and_validates_mesh() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = triangle();
    let queue = ctx.queue().expect("GPU queue");

    let gpu = GpuMeshData::upload(&ctx, &mesh).expect("upload");
    queue.write_buffer(gpu.positions(), 12, bytemuck::bytes_of(&1.0f32));
    queue.write_buffer(gpu.faces(), 12, bytemuck::bytes_of(&7u32));
    assert_eq!(gpu.to_mesh_data(&ctx).expect("padding is ignored"), mesh);

    let gpu = GpuMeshData::upload(&ctx, &mesh).expect("upload");
    queue.write_buffer(gpu.faces(), 0, bytemuck::bytes_of(&99u32));
    let err = gpu
        .to_mesh_data(&ctx)
        .expect_err("out-of-range index must fail validation");
    assert!(matches!(
        err,
        WgMeshError::IndexOutOfBounds { index: 99, len: 3 }
    ));

    let gpu = GpuMeshData::upload(&ctx, &mesh).expect("upload");
    queue.write_buffer(gpu.positions(), 0, bytemuck::bytes_of(&f32::NAN));
    let err = gpu
        .to_mesh_data(&ctx)
        .expect_err("non-finite coordinate must fail validation");
    assert!(matches!(err, WgMeshError::InvalidInput(_)));
}

#[test]
fn upload_rejects_mesh_over_device_limits() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let limits = ctx.limits().expect("GPU limits");
    let vertices =
        u32::try_from(limits.max_storage_buffer_binding_size / 16 + 1).expect("limit fits u32");
    let positions = vec![[0.0_f32, 0.0, 0.0]; vertices as usize];
    let mesh = MeshData::new(positions, Vec::new()).expect("valid oversized mesh");
    let err = GpuMeshData::upload(&ctx, &mesh).expect_err("oversized mesh must be rejected");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)));
    assert!(err.to_string().contains("max_storage_buffer_binding_size"));
}

#[test]
fn cpu_context_rejects_upload_executor_and_readback() {
    let ctx = GpuContext::new(Backend::Cpu).expect("CPU context");
    let mesh = triangle();
    assert!(matches!(
        GpuMeshData::upload(&ctx, &mesh),
        Err(WgMeshError::BackendUnsupported(_))
    ));
    assert!(matches!(
        GpuExecutor::new(&ctx),
        Err(WgMeshError::BackendUnsupported(_))
    ));

    let Some(gpu_ctx) = gpu_context() else {
        return;
    };
    let gpu_mesh = GpuMeshData::upload(&gpu_ctx, &mesh).expect("GPU upload");
    assert!(matches!(
        gpu_mesh.to_mesh_data(&ctx),
        Err(WgMeshError::BackendUnsupported(_))
    ));
}

#[test]
fn gpu_executor_starts_empty_and_uploads() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut executor = GpuExecutor::new(&ctx).expect("executor");
    assert_eq!(executor.context().backend(), ctx.backend());
    assert_eq!(executor.buffer_pool().free_buffer_count(), 0);
    assert_eq!(executor.pipeline_cache().cached_pipeline_count(), 0);
    assert_eq!(executor.buffer_pool_mut().free_buffer_count(), 0);
    assert_eq!(executor.pipeline_cache_mut().cached_pipeline_count(), 0);
    assert!(!format!("{executor:?}").is_empty());

    let mesh = triangle();
    let gpu = executor.upload(&mesh).expect("executor upload");
    assert_eq!(gpu.vertex_count(), 3);
    assert_eq!(gpu.face_count(), 1);
    assert_eq!(gpu.to_mesh_data(&ctx).expect("readback"), mesh);
}

#[test]
fn gpu_op_result_exposes_mesh_and_passes() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = triangle();
    let gpu = GpuMeshData::upload(&ctx, &mesh).expect("upload");
    let mut passes = PassStats::new();
    passes.record(2).record(1);
    assert_eq!(passes.stages(), 2);
    assert_eq!(passes.dispatches(), 3);

    let result = GpuOpResult::new(gpu, passes);
    assert_eq!(result.mesh().vertex_count(), 3);
    assert_eq!(result.mesh().face_count(), 1);
    assert_eq!(result.passes(), passes);
    assert!(!format!("{result:?}").is_empty());
    let (mesh, passes) = result.into_parts();
    assert_eq!(mesh.vertex_count(), 3);
    assert_eq!(passes.stages(), 2);
    assert_eq!(passes.dispatches(), 3);
}

#[test]
fn lex_sort_matches_stable_cpu_oracle() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    for len in [0usize, 1, 63, 64, 65, 257] {
        let (keys, payload) = lex_inputs(len);
        let expected = cpu_lex_sort(&keys, &payload);
        let actual = stable_sort_pairs_lex_u32(&ctx, &mut pool, &mut cache, &keys, &payload)
            .unwrap_or_else(|err| panic!("len {len}: lex sort failed: {err}"));
        assert_eq!(actual, expected, "len {len}");
        let repeated = stable_sort_pairs_lex_u32(&ctx, &mut pool, &mut cache, &keys, &payload)
            .expect("repeat lex sort");
        assert_eq!(actual, repeated, "len {len}: sort must be deterministic");
    }

    let (keys, payload) = lex_inputs(200);
    let expected = cpu_lex_sort(&keys, &payload);
    let actual =
        stable_sort_pairs_lex_u32(&ctx, &mut pool, &mut cache, &keys, &payload).expect("lex sort");
    assert_eq!(actual, expected);
}

#[test]
fn lex_sort_matches_cpu_on_full_u32_range_and_ties() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let keys = [
        (u32::MAX, u32::MAX),
        (u32::MAX, 0),
        (0, u32::MAX),
        (0, 0),
        (1, 0),
        (0, 1),
        (0, 0),
        (u32::MAX, 0),
        (0x8000_0000, 0x7FFF_FFFF),
        (0x7FFF_FFFF, 0x8000_0000),
    ];
    let payload: Vec<u32> = (0..keys.len() as u32).map(|i| i * 11).collect();
    let expected = cpu_lex_sort(&keys, &payload);
    let actual = stable_sort_pairs_lex_u32(&ctx, &mut pool, &mut cache, &keys, &payload)
        .expect("lex sort full range");
    assert_eq!(actual, expected);
    let (sorted_keys, sorted_payload) = actual;
    for i in 1..sorted_keys.len() {
        assert!(sorted_keys[i - 1] <= sorted_keys[i]);
        if sorted_keys[i - 1] == sorted_keys[i] {
            assert!(
                sorted_payload[i - 1] < sorted_payload[i],
                "ties keep original order"
            );
        }
    }
}

#[test]
fn lex_sort_validates_inputs() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let (mut pool, mut cache) = setup(&ctx);
    let keys = [(1u32, 2u32), (3, 4)];
    let payload = [0u32];
    let err = stable_sort_pairs_lex_u32(&ctx, &mut pool, &mut cache, &keys, &payload)
        .expect_err("mismatched lengths must be rejected");
    assert!(matches!(err, WgMeshError::InvalidInput(_)));

    let empty =
        stable_sort_pairs_lex_u32(&ctx, &mut pool, &mut cache, &[], &[]).expect("empty sort");
    assert!(empty.0.is_empty());
    assert!(empty.1.is_empty());

    let cpu_ctx = GpuContext::new(Backend::Cpu).expect("CPU context");
    let payload = [0u32, 1];
    let err = stable_sort_pairs_lex_u32(&cpu_ctx, &mut pool, &mut cache, &keys, &payload)
        .expect_err("CPU context must be rejected");
    assert!(matches!(err, WgMeshError::BackendUnsupported(_)));

    let err = stable_sort_pairs_lex_u32(&cpu_ctx, &mut pool, &mut cache, &[], &[])
        .expect_err("CPU context must be rejected for empty input");
    assert!(matches!(err, WgMeshError::BackendUnsupported(_)));
}

#[test]
fn mesh_types_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<GpuExecutor>();
    assert_send_sync::<GpuMeshData>();
    assert_send_sync::<PassStats>();
    assert_send_sync::<GpuOpResult>();
}
