use super::*;

fn reference_hash_mix(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^= value >> 16;
    value
}

fn reference_offset(point: [f32; 3]) -> [f32; 2] {
    let x = point[0].to_bits();
    let y = point[1].to_bits().rotate_left(13);
    let z = point[2].to_bits().rotate_left(23);
    let h = reference_hash_mix(x ^ y ^ z);
    let h2 = reference_hash_mix(h ^ 0x9e37_79b9);
    [
        (h >> 8) as f32 * (1.0 / 16_777_216.0),
        (h2 >> 8) as f32 * (1.0 / 16_777_216.0),
    ]
}

fn reference_fibonacci(index: u32, offset: [f32; 2]) -> [f32; 3] {
    let px = {
        let value = (index as f32 + 1.33) / (32.0 - 1.0 + 2.0 * 1.33) + offset[0];
        value - value.floor()
    };
    let py = {
        let value = index as f32 / std::f32::consts::GOLDEN_RATIO + offset[1];
        value - value.floor()
    };
    let cos_theta = -2.0 * px + 1.0;
    let phi = 2.0 * std::f32::consts::PI * (py - 0.5);
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let (sin_phi, cos_phi) = phi.sin_cos();
    [sin_theta * cos_phi, sin_theta * sin_phi, cos_theta]
}

#[test]
fn point_offset_matches_documented_hash_formula() {
    let samples = [
        [0.0, 0.0, 0.0],
        [0.25, -0.5, 2.0],
        [-0.0, 0.5, -0.0],
        [1e-3, 1.0, -3.5],
    ];
    for point in samples {
        let offset = point_offset(point);
        assert_eq!(
            offset,
            reference_offset(point),
            "offset mismatch for {point:?}"
        );
        for component in offset {
            assert!(
                (0.0..1.0).contains(&component),
                "offset component out of [0, 1): {component}"
            );
        }
    }

    // Hash depends only on point bits, so it is deterministic and differs
    // across distinct points.
    let first = point_offset([0.25, -0.5, 2.0]);
    let second = point_offset([0.25, -0.5, 2.0]);
    assert_eq!(first, second);
    assert_ne!(
        point_offset([0.25, -0.5, 2.0]),
        point_offset([0.25, -0.5, 2.5])
    );
    assert_ne!(point_offset([0.0, 0.0, 0.0]), point_offset([1.0, 0.0, 0.0]));
}

#[test]
fn fibonacci_directions_match_formula_and_are_unit() {
    let offset = [0.125, 0.875];
    for index in [0, 1, 17, 31] {
        let direction = fibonacci_direction(index, offset);
        let expected = reference_fibonacci(index, offset);
        for axis in 0..3 {
            assert!(
                (direction[axis] - expected[axis]).abs() <= 1e-6,
                "direction {index} axis {axis}: {} vs {}",
                direction[axis],
                expected[axis]
            );
        }
        let length = dot(direction, direction).sqrt();
        assert!(
            (length - 1.0).abs() <= 1e-5,
            "direction {index} length {length}"
        );
        assert!(
            direction.iter().any(|value| value.abs() > 0.1),
            "direction {index} must be non-zero"
        );
    }

    // The point-hash offset is used in place of the fixed zero offset, and the
    // two lattices genuinely differ as documented.
    let point = [0.25, 0.5, -0.75];
    let point_offset = point_offset(point);
    assert_ne!(point_offset, [0.0, 0.0]);
    assert_ne!(
        fibonacci_direction(0, point_offset),
        fibonacci_direction(0, [0.0, 0.0])
    );
}

#[test]
fn triangle_unit_normal_skips_degenerate_and_non_finite_normals() {
    let valid = triangle_unit_normal([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .expect("valid normal");
    assert_eq!(valid, [0.0, 0.0, 1.0]);

    let flipped = triangle_unit_normal([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
        .expect("flipped normal");
    assert_eq!(flipped, [0.0, 0.0, -1.0]);

    // Collinear and repeated vertices are degenerate.
    assert!(triangle_unit_normal([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]).is_none());
    assert!(triangle_unit_normal([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]).is_none());

    // Cross product overflow to infinity is skipped.
    assert!(triangle_unit_normal([0.0, 0.0, 0.0], [1e30, 0.0, 0.0], [0.0, 1e30, 0.0]).is_none());
    // Underflow to a zero normal is skipped.
    assert!(triangle_unit_normal([0.0, 0.0, 0.0], [1e-30, 0.0, 0.0], [0.0, 1e-30, 0.0]).is_none());
}

#[test]
fn normal_averaging_and_fallback_order() {
    assert_eq!(average_normal([2.0, 0.0, 0.0], 0), None);
    assert_eq!(average_normal([2.0, 4.0, -2.0], 2), Some([1.0, 2.0, -1.0]));
    assert_eq!(average_normal([f32::INFINITY, 0.0, 0.0], 2), None);

    let averaged = [1.0, 0.0, 0.0];
    let closest = [0.0, 1.0, 0.0];
    assert_eq!(
        choose_sign_normal(Some(averaged), Some(closest)),
        Some(averaged),
        "valid averaged normals win"
    );
    assert_eq!(
        choose_sign_normal(None, Some(closest)),
        Some(closest),
        "closest triangle normal is the first fallback"
    );
    assert_eq!(
        choose_sign_normal(None, None),
        None,
        "no valid normal yields no sign normal"
    );
    // A real averaged normal that happens to sum to zero stays present and
    // keeps the copysign path rather than triggering the no-normal fallback.
    assert_eq!(
        choose_sign_normal(Some([0.0, 0.0, 0.0]), Some(closest)),
        Some([0.0, 0.0, 0.0]),
        "a zero averaged sum is still a valid averaged normal"
    );
}

fn push_triangle(vertices: &mut Vec<f32>, faces: &mut Vec<u32>, triangle: [[f32; 3]; 3]) -> u32 {
    let first_vertex = (vertices.len() / 3) as u32;
    for point in triangle {
        vertices.extend_from_slice(&point);
    }
    faces.extend_from_slice(&[first_vertex, first_vertex + 1, first_vertex + 2]);
    (faces.len() / 3 - 1) as u32
}

#[test]
fn cross_leaf_equal_distance_tie_visits_lower_face_id_second() {
    let mut vertices = Vec::new();
    let mut faces = Vec::new();

    // Face 0 (low id, positive-x centroid) and face 11 (high id, negative-x
    // centroid) share the closest vertex `(0, 0, 1)` for query `(0, 0, 2)`.
    let right_low_id = [[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [2.0, -2.0, 1.0]];
    assert_eq!(push_triangle(&mut vertices, &mut faces, right_low_id), 0);

    for index in 0..5 {
        let offset = index as f32 * 0.1;
        let dummy = [
            [-5.2 + offset, -0.2, 0.0],
            [-4.8 + offset, -0.2, 0.0],
            [-5.0 + offset, 0.2, 0.0],
        ];
        push_triangle(&mut vertices, &mut faces, dummy);
    }
    for index in 0..5 {
        let offset = index as f32 * 0.1;
        let dummy = [
            [4.8 + offset, -0.2, 0.0],
            [5.2 + offset, -0.2, 0.0],
            [5.0 + offset, 0.2, 0.0],
        ];
        push_triangle(&mut vertices, &mut faces, dummy);
    }

    let left_high_id = [[0.0, 0.0, 1.0], [-2.0, 0.0, 1.0], [-2.0, -2.0, 1.0]];
    assert_eq!(push_triangle(&mut vertices, &mut faces, left_high_id), 11);

    let bvh = MeshBvh::build(&vertices, &faces).expect("build tie mesh");
    let low_position = bvh
        .tri_order
        .iter()
        .position(|&id| id == 0)
        .expect("face 0 in tri order");
    let high_position = bvh
        .tri_order
        .iter()
        .position(|&id| id == 11)
        .expect("face 11 in tri order");
    assert!(
        low_position > high_position,
        "face 0 must be visited after face 11: low={low_position} high={high_position}"
    );

    let hits = bvh.unsigned_distance(&[[0.0, 0.0, 2.0]]).expect("query");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].face_id, 0);
    assert_eq!(hits[0].distance, 1.0);
    assert_eq!(hits[0].uvw, [1.0, 0.0, 0.0]);
}

#[test]
fn batch_reports_earliest_invalid_input_error() {
    // Collapsed triangle at -f32::MAX: a query near +f32::MAX is finite in
    // f64 but its closest distance exceeds the finite f32 range.
    let vertices = [
        -f32::MAX,
        0.0,
        0.0, //
        -f32::MAX,
        0.0,
        0.0, //
        -f32::MAX,
        0.0,
        0.0, //
    ];
    let bvh = MeshBvh::build(&vertices, &[0, 1, 2]).expect("build collapsed triangle");
    let nan_point = [f32::NAN, 0.0, 0.0];
    let far_point = [f32::MAX, f32::MAX, 0.0];

    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("one-thread pool");
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("four-thread pool");
    let single_nan = one.install(|| {
        format!(
            "{:?}",
            bvh.unsigned_distance(&[nan_point])
                .expect_err("nan point must fail")
        )
    });
    let single_far = one.install(|| {
        format!(
            "{:?}",
            bvh.unsigned_distance(&[far_point])
                .expect_err("far point must fail")
        )
    });
    assert_ne!(
        single_nan, single_far,
        "invalid inputs must yield distinct errors"
    );

    let batch = [nan_point, far_point];
    for (threads, pool) in [(1, &one), (4, &four)] {
        pool.install(|| {
            let unsigned = bvh.unsigned_distance(&batch).expect_err("batch must fail");
            assert_eq!(
                format!("{unsigned:?}"),
                single_nan,
                "{threads}-thread unsigned_distance must report the earlier input error"
            );
            for mode in [SignedDistanceMode::Watertight, SignedDistanceMode::RayStab] {
                let signed = bvh
                    .signed_distance(&batch, mode)
                    .expect_err("batch must fail");
                assert_eq!(
                    format!("{signed:?}"),
                    single_nan,
                    "{threads}-thread signed_distance {mode:?} must report the earlier input error"
                );
            }
        });
    }
}
