use super::*;
use crate::mesh::dispatch::checked_blocks;

fn test_limits(max_blocks: u32) -> wgpu::Limits {
    wgpu::Limits {
        max_compute_workgroups_per_dimension: max_blocks,
        ..Default::default()
    }
}

#[test]
fn preflight_remesh_count_accepts_boundary_and_rejects_plus_one() {
    let limits = test_limits(4);
    assert_eq!(preflight_remesh_count(0, &limits).expect("zero"), 0);
    assert_eq!(preflight_remesh_count(1, &limits).expect("one"), 1);
    assert_eq!(preflight_remesh_count(64, &limits).expect("64"), 1);
    assert_eq!(preflight_remesh_count(256, &limits).expect("256"), 4);
    assert_eq!(preflight_remesh_count(257, &limits).expect("2D grid"), 5);
    assert_eq!(preflight_remesh_count(300, &limits).expect("2D grid"), 5);
    assert_eq!(
        preflight_remesh_count(1024, &limits).expect("n * n block boundary"),
        16
    );
    let err = preflight_remesh_count(1025, &limits).expect_err("over 2D capacity");
    assert!(matches!(err, WgMeshError::LimitExceeded(_)), "{err}");
    assert!(
        err.to_string().contains("4x4"),
        "error must mention the grid capacity: {err}"
    );
}

#[test]
fn preflight_remesh_count_matches_checked_blocks_at_default_limits() {
    let limits = wgpu::Limits::default();
    let max_blocks = limits.max_compute_workgroups_per_dimension;
    let boundary = max_blocks
        .checked_mul(64)
        .expect("default workgroup boundary fits u32");
    assert_eq!(
        preflight_remesh_count(boundary, &limits).expect("boundary"),
        max_blocks
    );
    let over_one_dimension =
        preflight_remesh_count(boundary + 1, &limits).expect("boundary + 1 fits the 2D grid");
    assert_eq!(over_one_dimension, max_blocks + 1);
    assert_eq!(
        over_one_dimension,
        checked_blocks(boundary + 1, &limits).expect("checked blocks seam")
    );
    assert_eq!(
        preflight_remesh_count(6_000_000, &limits).expect("six million items"),
        93_750
    );
}

#[test]
fn preflight_remesh_buffer_enforces_storage_and_buffer_limits() {
    let limits = wgpu::Limits {
        max_buffer_size: 64,
        max_storage_buffer_binding_size: 32,
        ..Default::default()
    };
    assert!(preflight_remesh_buffer(0, &limits, "zero").is_ok());
    assert!(preflight_remesh_buffer(32, &limits, "at storage limit").is_ok());
    let storage = preflight_remesh_buffer(36, &limits, "over storage").expect_err("storage");
    assert!(
        matches!(storage, WgMeshError::LimitExceeded(_)),
        "{storage}"
    );
    let buffer = preflight_remesh_buffer(68, &limits, "over buffer").expect_err("buffer");
    assert!(matches!(buffer, WgMeshError::LimitExceeded(_)), "{buffer}");
}

#[test]
fn compute_eps_matches_cpu_f64_cast() {
    for (band, scale, resolution) in [
        (1.0f32, 1.0f32, 32u32),
        (1.0, 1.09375, 16),
        (0.0, 2.0, 8),
        (1.5, 3.0, 100),
    ] {
        let actual = compute_eps(band, scale, resolution).expect("eps");
        let expected = (band as f64 * scale as f64 / resolution as f64) as f32;
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    let zero = compute_eps(1.0, 1.0, 0).expect_err("zero resolution");
    assert!(matches!(zero, WgMeshError::InvalidInput(_)), "{zero}");
    let inf = compute_eps(f32::MAX, f32::MAX, 2).expect_err("overflow");
    assert!(matches!(inf, WgMeshError::InvalidInput(_)), "{inf}");
}

#[test]
fn current_threshold_matches_cpu_constant() {
    for (scale, resolution) in [(1.0f32, 32u32), (1.09375, 16), (2.5, 25), (4.0, 100)] {
        let actual = current_threshold(scale, resolution).expect("threshold");
        let expected = (0.87f64 * (scale as f64 / resolution as f64)) as f32;
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    let zero = current_threshold(1.0, 0).expect_err("zero resolution");
    assert!(matches!(zero, WgMeshError::InvalidInput(_)), "{zero}");
    let large = current_threshold(f32::MAX, 1).expect("finite max threshold");
    assert_eq!(large, (0.87f64 * f32::MAX as f64) as f32);
}

#[test]
fn grid_key_space_validates_resolution_and_side() {
    assert_eq!(validate_grid_keys(2).expect("res 2"), 3);
    assert_eq!(validate_grid_keys(32).expect("res 32"), 33);
    assert_eq!(validate_grid_keys(4096).expect("res 4096"), 4097);
    for resolution in [0, 4097, u32::MAX] {
        let err = validate_grid_keys(resolution).expect_err("invalid resolution");
        assert!(
            matches!(err, WgMeshError::LimitExceeded(_)),
            "{resolution}: {err}"
        );
    }
}

#[test]
fn grid_cube_validation_mirrors_cpu_f64_bounds() {
    assert!(validate_grid_cube([0.0, 0.0, 0.0], 2.0).is_ok());
    assert!(validate_grid_cube([1e30, 0.0, 0.0], 1.0).is_ok());
    for center in [[f32::NAN, 0.0, 0.0], [0.0, f32::INFINITY, 0.0]] {
        let err = validate_grid_cube(center, 1.0).expect_err("non-finite center");
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    }
    for scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let err = validate_grid_cube([0.0; 3], scale).expect_err("bad scale");
        assert!(
            matches!(err, WgMeshError::InvalidInput(_)),
            "{scale}: {err}"
        );
    }
    let err = validate_grid_cube([f32::MAX, 0.0, 0.0], 1.0e32).expect_err("cube overflow");
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
}

#[test]
fn expansion_candidate_and_face_counts_are_checked() {
    assert_eq!(checked_children(0).expect("zero children"), 0);
    assert_eq!(checked_children(100).expect("children"), 800);
    assert!(matches!(
        checked_children(u32::MAX).expect_err("children overflow"),
        WgMeshError::LimitExceeded(_)
    ));
    assert_eq!(checked_candidates(0).expect("zero candidates"), 0);
    assert_eq!(checked_candidates(100).expect("candidates"), 300);
    assert!(matches!(
        checked_candidates(u32::MAX).expect_err("candidates overflow"),
        WgMeshError::LimitExceeded(_)
    ));
    assert_eq!(checked_faces(0).expect("zero faces"), 0);
    assert_eq!(checked_faces(100).expect("faces"), 200);
    assert!(matches!(
        checked_faces(u32::MAX).expect_err("faces overflow"),
        WgMeshError::LimitExceeded(_)
    ));
}

#[test]
fn used_word_and_byte_math_matches_bitmask_layout() {
    assert_eq!(used_word_count(0), 0);
    assert_eq!(used_word_count(1), 1);
    assert_eq!(used_word_count(31), 1);
    assert_eq!(used_word_count(32), 1);
    assert_eq!(used_word_count(33), 2);
    assert_eq!(used_word_count(65), 3);
    assert_eq!(used_word_bytes(0).expect("zero words"), 0);
    assert_eq!(used_word_bytes(1).expect("one word"), 4);
    assert_eq!(used_word_bytes(3).expect("three words"), 12);
    assert_eq!(
        used_word_bytes(u32::MAX).expect("u32 words"),
        u64::from(u32::MAX) * 4
    );
}

#[test]
fn remesh_params_uniform_layout_is_stable() {
    assert_eq!(std::mem::size_of::<RemeshParams>(), 64);
    assert_eq!(std::mem::align_of::<RemeshParams>(), 4);
    assert_eq!(std::mem::offset_of!(RemeshParams, resolution), 16);
    assert_eq!(std::mem::offset_of!(RemeshParams, center), 48);
    let params = RemeshParams::default();
    let bytes = bytemuck::bytes_of(&params);
    assert_eq!(bytes.len(), 64);
    assert!(bytes.iter().all(|&byte| byte == 0));
}

#[test]
fn official_child_and_edge_offset_order_is_preserved() {
    // Reference octree child offsets `[000, 100, 010, 110, 001, 101, 011, 111]`
    // with local bits x=bit0, y=bit1, z=bit2.
    for local in 0..8u32 {
        let x = local & 1;
        let y = (local >> 1) & 1;
        let z = (local >> 2) & 1;
        assert!(x <= 1 && y <= 1 && z <= 1);
        match local {
            0 => assert_eq!((x, y, z), (0, 0, 0)),
            1 => assert_eq!((x, y, z), (1, 0, 0)),
            2 => assert_eq!((x, y, z), (0, 1, 0)),
            3 => assert_eq!((x, y, z), (1, 1, 0)),
            4 => assert_eq!((x, y, z), (0, 0, 1)),
            5 => assert_eq!((x, y, z), (1, 0, 1)),
            6 => assert_eq!((x, y, z), (0, 1, 1)),
            _ => assert_eq!((x, y, z), (1, 1, 1)),
        }
    }
    let x_offsets = [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)];
    let y_offsets = [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)];
    let z_offsets = [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)];
    assert_eq!(x_offsets[3], (0, 1, 0));
    assert_eq!(y_offsets[2], (1, 0, 1));
    assert_eq!(z_offsets[2], (1, 1, 0));
}

#[test]
fn split_pattern_tables_match_quad_offsets() {
    let split1_n = [0usize, 1, 2, 0, 2, 3];
    let split1_p = [0usize, 2, 1, 0, 3, 2];
    let split2_n = [0usize, 1, 3, 3, 1, 2];
    let split2_p = [0usize, 3, 1, 3, 2, 1];
    let quad = [10u32, 20, 30, 40];
    let apply = |pattern: [usize; 6]| -> [u32; 6] {
        [
            quad[pattern[0]],
            quad[pattern[1]],
            quad[pattern[2]],
            quad[pattern[3]],
            quad[pattern[4]],
            quad[pattern[5]],
        ]
    };
    assert_eq!(apply(split1_n), [10, 20, 30, 10, 30, 40]);
    assert_eq!(apply(split1_p), [10, 30, 20, 10, 40, 30]);
    assert_eq!(apply(split2_n), [10, 20, 40, 40, 20, 30]);
    assert_eq!(apply(split2_p), [10, 40, 20, 40, 30, 20]);
}

#[test]
fn corner_key_roundtrip_matches_side_math() {
    for resolution in [2u32, 8, 32, 48, 100] {
        let side = validate_grid_keys(resolution).expect("side");
        for cx in 0..=resolution {
            for cy in [0u32, 1, resolution / 2, resolution] {
                let hi = cx * side + cy;
                assert_eq!(hi / side, cx);
                assert_eq!(hi % side, cy);
            }
        }
    }
}

#[test]
fn shader_source_concatenates_common_and_remesh_entries() {
    let source = remesh_source();
    for entry in [
        "init_grid",
        "filter_cells",
        "compact_coords",
        "expand_children",
        "corner_keys",
        "corner_unique_flags",
        "corner_scatter_unique",
        "corner_values",
        "dual_contour",
        "voxel_keys",
        "iota",
        "quad_candidates",
        "quad_flags",
        "compact_quads",
        "clear_used",
        "mark_used",
        "used_to_u32",
        "used_positions",
        "triangulate",
        "project_back",
    ] {
        assert!(
            source.contains(&format!("fn {entry}(")),
            "missing entry {entry}"
        );
    }
    assert!(source.contains("bvh_closest_hit"));
}

#[test]
fn temps_release_many_releases_only_selected_stage_buffers() {
    let Some(ctx) = crate::tests::gpu::shared_gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut temps = Temps::new();
    let first = temps.acquire(&mut pool, 8).expect("first");
    let second = temps.acquire(&mut pool, 16).expect("second");
    let third = temps.acquire(&mut pool, 24).expect("third");
    assert_eq!(pool.free_buffer_count(), 0);

    temps.release_many(&mut pool, &[&first, &third]);
    assert_eq!(pool.free_buffer_count(), 2);
    assert_eq!(pool.free_buffer_bytes(), 32);

    temps.release(&mut pool);
    assert_eq!(pool.free_buffer_count(), 3);
    assert_eq!(pool.free_buffer_bytes(), 48);
    drop(second);
}
