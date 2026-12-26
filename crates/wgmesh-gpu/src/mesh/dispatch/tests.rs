use super::*;

fn limits_with_max(max: u32) -> wgpu::Limits {
    wgpu::Limits {
        max_compute_workgroups_per_dimension: max,
        ..Default::default()
    }
}

fn grid(blocks: u32, x: u32, y: u32) -> DispatchGrid {
    DispatchGrid { blocks, x, y }
}

#[test]
fn checked_grid_cap_three_boundaries() {
    let limits = limits_with_max(3);
    assert_eq!(checked_grid(0, &limits).expect("zero"), grid(0, 0, 0));
    assert_eq!(checked_grid(1, &limits).expect("one"), grid(1, 1, 1));
    assert_eq!(checked_grid(64, &limits).expect("64"), grid(1, 1, 1));
    assert_eq!(checked_grid(192, &limits).expect("192"), grid(3, 3, 1));
    assert_eq!(checked_grid(193, &limits).expect("193"), grid(4, 3, 2));
    assert_eq!(checked_grid(320, &limits).expect("320"), grid(5, 3, 2));
    assert_eq!(checked_grid(384, &limits).expect("384"), grid(6, 3, 2));
    assert_eq!(checked_grid(385, &limits).expect("385"), grid(7, 3, 3));
    let over = checked_grid(577, &limits).expect_err("577 exceeds the 3x3 grid");
    assert!(matches!(over, WgMeshError::LimitExceeded(_)), "{over}");
}

#[test]
fn checked_grid_default_cap_large_counts() {
    let limits = wgpu::Limits::defaults();
    assert_eq!(limits.max_compute_workgroups_per_dimension, 65_535);
    assert_eq!(
        checked_grid(4_194_240, &limits).expect("one full 1D row"),
        grid(65_535, 65_535, 1)
    );
    assert_eq!(
        checked_grid(4_194_241, &limits).expect("first 2D row"),
        grid(65_536, 65_535, 2)
    );
    assert_eq!(
        checked_grid(6_000_000, &limits).expect("six million items"),
        grid(93_750, 65_535, 2)
    );
    assert_eq!(
        checked_grid(4_294_901_760, &limits).expect("exact u32-covered span"),
        grid(67_107_840, 65_535, 1024)
    );
    let over = checked_grid(4_294_901_761, &limits).expect_err("span one over u32");
    assert!(matches!(over, WgMeshError::LimitExceeded(_)), "{over}");
    let max = checked_grid(u32::MAX, &limits).expect_err("u32::MAX overflows span");
    assert!(matches!(max, WgMeshError::LimitExceeded(_)), "{max}");
    assert!(max.to_string().contains("covers 4299096000 items"), "{max}");
}

#[test]
fn grid_for_blocks_rejects_zero_cap_and_over_capacity() {
    let zero_cap = grid_for_blocks(1, 0).expect_err("zero cap must fail");
    assert!(
        matches!(zero_cap, WgMeshError::LimitExceeded(_)),
        "{zero_cap}"
    );

    let cap_one = limits_with_max(1);
    assert_eq!(
        checked_grid(64, &cap_one).expect("cap one boundary"),
        grid(1, 1, 1)
    );
    let over = checked_grid(65, &cap_one).expect_err("cap one plus one");
    assert!(matches!(over, WgMeshError::LimitExceeded(_)), "{over}");
    assert_eq!(grid_for_blocks(1, 1).expect("one block"), (1, 1));
}

#[test]
fn checked_blocks_reports_total_blocks_for_large_counts() {
    let limits = wgpu::Limits::defaults();
    assert_eq!(checked_blocks(0, &limits).expect("zero"), 0);
    assert_eq!(
        checked_blocks(6_000_000, &limits).expect("six million items"),
        93_750
    );
    assert_eq!(
        checked_blocks(4_194_241, &limits).expect("one past one dimension"),
        65_536
    );
}

#[test]
fn grid_invariants_hold_across_caps_and_counts() {
    for cap in [1u32, 2, 3, 7, 64, 65_535] {
        let limits = limits_with_max(cap);
        let mut counts = vec![0u32, 1, 64];
        let bases = [u64::from(cap) * 64, u64::from(cap) * u64::from(cap) * 64];
        for base in bases {
            for value in [base.checked_sub(1), Some(base), base.checked_add(1)]
                .into_iter()
                .flatten()
            {
                if let Ok(count) = u32::try_from(value) {
                    counts.push(count);
                }
            }
        }
        for count in counts {
            let Ok(planned) = checked_grid(count, &limits) else {
                continue;
            };
            assert_eq!(
                planned.blocks,
                count.div_ceil(64),
                "cap {cap}, count {count}: total blocks"
            );
            assert!(
                planned.x <= cap,
                "cap {cap}, count {count}: x {} exceeds cap",
                planned.x
            );
            assert!(
                planned.y <= cap,
                "cap {cap}, count {count}: y {} exceeds cap",
                planned.y
            );
            assert!(
                u64::from(planned.x) * u64::from(planned.y) >= u64::from(planned.blocks),
                "cap {cap}, count {count}: grid {planned:?} does not cover blocks"
            );
            if planned.blocks > 0 && planned.blocks <= cap {
                assert_eq!(
                    (planned.x, planned.y),
                    (planned.blocks, 1),
                    "cap {cap}, count {count}: 1D grid must be preserved"
                );
            }
        }
    }
}
