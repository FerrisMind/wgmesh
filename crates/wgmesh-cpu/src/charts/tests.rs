use super::{
    acos_clamped, cos_cu, cub_segment_sum, dot3, length3, norm2_components, normalize_div,
    normalize_rsqrt, sin_cu,
};

// Expected results in this module were recorded from offline reference
// checks using explicit round-to-nearest operations and segmented-reduction
// ordering, matching the reference arithmetic. They
// are expected constants, not values computed by this Rust implementation.

fn assert_bits(actual: f32, expected: u32, label: &str) {
    assert_eq!(
        actual.to_bits(),
        expected,
        "{label}: got 0x{:08x}, expected 0x{expected:08x}",
        actual.to_bits()
    );
}

fn assert_vec_bits(actual: [f32; 3], expected: [u32; 3], label: &str) {
    assert_eq!(
        [
            actual[0].to_bits(),
            actual[1].to_bits(),
            actual[2].to_bits(),
        ],
        expected,
        "{label}: got {:08x?}, expected {expected:08x?}",
        [
            actual[0].to_bits(),
            actual[1].to_bits(),
            actual[2].to_bits(),
        ]
    );
}

#[test]
fn dot3_uses_cuda_fma_order() {
    let a = [f32::from_bits(0x3f80_0001), 1.0, 0.5];
    let b = [
        f32::from_bits(0x3f7f_ffff),
        f32::from_bits(0xbf80_0001),
        0.25,
    ];
    let actual = dot3(a, b);
    assert_bits(actual, 0x3dff_fff8, "dot3");

    let plain = ((a[0] * b[0]) + (a[1] * b[1])) + a[2] * b[2];
    assert_ne!(
        plain.to_bits(),
        actual.to_bits(),
        "test vector must distinguish contraction from plain rounding"
    );
}

#[test]
fn norm2_and_length3_match_cuda_probe() {
    let cases = [
        ([0.3_f32, -1.2_f32, 2.5_f32], 0x40f8_f5c3, 0x4032_8352),
        ([0.1_f32, 0.2_f32, 0.3_f32], 0x3e0f_5c2a, 0x3ebf_92a8),
        (
            [1.0_f32 / 3.0_f32, 1.0_f32 / 7.0_f32, 1.0_f32 / 11.0_f32],
            0x3e0f_2379,
            0x3ebf_6cc3,
        ),
    ];
    for (index, ([dx, dy, dz], expected_norm2, expected_length)) in cases.into_iter().enumerate() {
        let label = format!("norm case {index}");
        assert_bits(
            norm2_components(dx, dy, dz),
            expected_norm2,
            &format!("{label} norm2"),
        );
        assert_bits(
            length3(dx, dy, dz),
            expected_length,
            &format!("{label} length3"),
        );
    }
}

#[test]
fn acos_clamped_matches_cuda_probe() {
    let cases = [
        (0.5_f32, 0x3f86_0a92),
        (-0.25_f32, 0x3fe9_67ae),
        (0.8_f32, 0x3f24_bc7d),
        (0.999_f32, 0x3d37_315a),
        (1.0_f32, 0x0000_0000),
        (0.0_f32, 0x3fc9_0fdb),
        (-0.0_f32, 0x3fc9_0fdb),
        (-1.0_f32, 0x4049_0fdb),
        (f32::from_bits(0x3f0f_5c29), 0x3f79_f60b),
        (f32::NAN, 0x0000_0000),
        (1.000_000_1_f32, 0x0000_0000),
        (-1.000_000_1_f32, 0x4049_0fdb),
    ];
    for (index, (value, expected)) in cases.into_iter().enumerate() {
        assert_bits(
            acos_clamped(value),
            expected,
            &format!("acos_clamped case {index}"),
        );
    }
}

#[test]
fn sincos_cu_matches_cuda_probe() {
    let cases = [
        (0.0_f32, 0x0000_0000, 0x3f80_0000),
        (0.5_f32, 0x3ef5_7744, 0x3f60_a940),
        (1.234_f32, 0x3f71_9e12, 0x3ea9_32ba),
        (std::f32::consts::FRAC_PI_2, 0x3f80_0000, 0xb33b_bd2e),
        (-std::f32::consts::FRAC_PI_2, 0xbf80_0000, 0xb33b_bd2e),
        (3.0_f32, 0x3e10_81c3, 0xbf7d_7026),
        (-0.75_f32, 0xbf2e_7fe1, 0x3f3b_4ff7),
    ];
    for (index, (value, expected_sin, expected_cos)) in cases.into_iter().enumerate() {
        assert_bits(sin_cu(value), expected_sin, &format!("sin_cu case {index}"));
        assert_bits(cos_cu(value), expected_cos, &format!("cos_cu case {index}"));
    }
}

#[test]
fn round_ties_even_handles_negative_halves() {
    assert_eq!((0.5_f32).round_ties_even() as i64, 0);
    assert_eq!((1.5_f32).round_ties_even() as i64, 2);
    assert_eq!((2.5_f32).round_ties_even() as i64, 2);
    assert_eq!((-0.5_f32).round_ties_even() as i64, 0);
    assert_eq!((-1.5_f32).round_ties_even() as i64, -2);
    assert_eq!((-2.5_f32).round_ties_even() as i64, -2);
}

#[test]
fn normalization_paths_match_cuda_probe() {
    let vector = [0.3_f32, -1.2_f32, 2.5_f32];
    assert_vec_bits(
        normalize_div(vector),
        [0x3ddc_45e9, 0xbedc_45e9, 0x3f65_737c],
        "normalize_div",
    );
    assert_vec_bits(
        normalize_rsqrt(vector),
        [0x3ddc_45e9, 0xbedc_45e9, 0x3f65_737d],
        "normalize_rsqrt",
    );
    assert_vec_bits(
        normalize_div([1.0, 1.0, 1.0]),
        [0x3f13_cd3a; 3],
        "normalize_div unit diagonal",
    );
    assert_vec_bits(
        normalize_rsqrt([1.0, 1.0, 1.0]),
        [0x3f13_cd3a; 3],
        "normalize_rsqrt unit diagonal",
    );

    assert_eq!(normalize_div([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    assert_eq!(normalize_rsqrt([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    assert_eq!(normalize_div([f32::NAN, 1.0, 2.0]), [0.0, 0.0, 0.0]);
    assert_eq!(normalize_rsqrt([f32::NAN, 1.0, 2.0]), [0.0, 0.0, 0.0]);
    assert_eq!(normalize_rsqrt([f32::INFINITY, 1.0, 2.0]), [0.0, 0.0, 0.0]);
}

fn sample_value(index: usize) -> f32 {
    match index & 3 {
        0 => 1.0e8_f32,
        1 => 0.125_f32 + (index % 7) as f32 * 0.25_f32,
        2 => -1.0e8_f32,
        _ => 0.375_f32 + (index % 5) as f32 * 0.125_f32,
    }
}

fn sample_vec3(index: usize) -> [f32; 3] {
    let big = match index % 3 {
        0 => 1.0e6_f32,
        1 => -1.0e6_f32,
        _ => 0.0_f32,
    };
    [
        sample_value(index),
        big + 0.5_f32 * (index % 11) as f32,
        sample_value(index + 2),
    ]
}

fn sequential_sum(length: usize) -> f32 {
    let mut sum = 0.0_f32;
    for index in 0..length {
        sum += sample_value(index);
    }
    sum
}

#[test]
fn cub_segmented_sum_matches_cuda_probe_for_small_segments() {
    let cases = [
        (48usize, 0x0000_0000u32, 0x3f20_0000u32),
        (100, 0x0000_0000, 0x3f60_0000),
        (257, 0x4cbe_bc20, 0x4cbe_bc20),
        (300, 0x0000_0000, 0x3f60_0000),
    ];
    for (length, expected, expected_sequential) in cases {
        let actual = cub_segment_sum(0, length, sample_value);
        assert_bits(actual, expected, &format!("cub sum length {length}"));
        assert_bits(
            sequential_sum(length),
            expected_sequential,
            &format!("sequential sum length {length}"),
        );
        if length != 257 {
            assert_ne!(
                actual.to_bits(),
                sequential_sum(length).to_bits(),
                "length {length} must distinguish CUB tree from sequential order"
            );
        }
    }
    assert_bits(
        cub_segment_sum(0, 0, |_| 1.0_f32),
        0x0000_0000,
        "empty segment",
    );
}

#[test]
fn cub_segmented_float3_sum_matches_cuda_probe() {
    let cases = [
        (48usize, [0x0000_0000u32, 0x42e2_0000, 0x0000_0000]),
        (100, [0x0000_0000, 0x4974_3378, 0x0000_0000]),
        (257, [0x4cbe_bc20, 0x441e_e000, 0xccbe_bc20]),
        (300, [0x0000_0000, 0x443a_0000, 0x0000_0000]),
    ];
    for (length, expected) in cases {
        let actual = cub_segment_sum(0, length, sample_vec3);
        assert_vec_bits(actual, expected, &format!("cub float3 sum length {length}"));
    }
    assert_eq!(
        cub_segment_sum(0, 0, |_| [1.0_f32, 2.0, 3.0]),
        [0.0_f32, 0.0, 0.0]
    );
}

/// Expected bit patterns for one segmented sum spanning the 4096-item
/// tile boundary and every start alignment 0..4.
#[test]
fn cub_segmented_sum_large_segments_match_cuda_probe() {
    let cases: [(usize, [u32; 4]); 7] = [
        (4095, [0x0000_0000; 4]),
        (4096, [0x431f_c000, 0, 0, 0]),
        (4097, [0x4cbe_bc33, 0x4cbe_bc20, 0x4cbe_bc20, 0x4cbe_bc20]),
        (5000, [0; 4]),
        (8192, [0x431f_e000, 0, 0, 0]),
        (10000, [0; 4]),
        (16384, [0x4320_2000, 0, 0, 0]),
    ];
    for (length, expected_by_start) in cases {
        for (start, expected) in expected_by_start.into_iter().enumerate() {
            let actual = cub_segment_sum(start, length, sample_value);
            assert_bits(
                actual,
                expected,
                &format!("cub sum length {length} start {start}"),
            );
        }
    }
}

/// Expected bit patterns for a `float3` accumulator. `float3` is not a
/// primitive vector type, so every start alignment keeps the scalar
/// striped order.
#[test]
fn cub_segmented_float3_large_segments_match_cuda_probe() {
    let cases: [(usize, [u32; 3]); 7] = [
        (4095, [0x0000_0000, 0x461f_de00, 0x0000_0000]),
        (4096, [0x0000_0000, 0x4976_a390, 0x0000_0000]),
        (4097, [0x4cbe_bc20, 0x461f_ec00, 0xccbe_bc20]),
        (5000, [0x0000_0000, 0x4643_3200, 0x0000_0000]),
        (8192, [0x0000_0000, 0x469f_f400, 0x0000_0000]),
        (10000, [0x0000_0000, 0x497a_3e58, 0x0000_0000]),
        (16384, [0x0000_0000, 0x497e_2388, 0x0000_0000]),
    ];
    for (length, expected) in cases {
        for start in 0..4 {
            let actual = cub_segment_sum(start, length, sample_vec3);
            assert_vec_bits(
                actual,
                expected,
                &format!("cub float3 sum length {length} start {start}"),
            );
        }
    }
}
