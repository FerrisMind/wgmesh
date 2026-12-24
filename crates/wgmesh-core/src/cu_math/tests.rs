use super::{EVEN, ODD, rsqrtf};

fn assert_rsqrt_bits(input_bits: u32, expected_bits: u32) {
    let actual = rsqrtf(f32::from_bits(input_bits)).to_bits();
    assert_eq!(
        actual, expected_bits,
        "rsqrtf(0x{input_bits:08x}) = 0x{actual:08x}, expected 0x{expected_bits:08x}"
    );
}

#[test]
fn coefficient_tables_have_expected_endpoints() {
    assert_eq!(EVEN.len(), 64);
    assert_eq!(ODD.len(), 64);
    assert_eq!(EVEN[0], (1_099_511_611_390, -65_531, 3_016));
    assert_eq!(EVEN[63], (780_527_058_940, -23_444, 548));
    assert_eq!(ODD[0], (777_472_098_303, -46_337, 2_132));
    assert_eq!(ODD[63], (551_916_027_902, -16_578, 388));
}

#[test]
fn exact_powers_of_four_are_exact() {
    assert_rsqrt_bits(f32::to_bits(1.0), 0x3f80_0000);
    assert_rsqrt_bits(f32::to_bits(4.0), 0x3f00_0000);
    assert_rsqrt_bits(f32::to_bits(16.0), 0x3e80_0000);
    assert_rsqrt_bits(f32::to_bits(0.25), 0x4000_0000);
    assert_rsqrt_bits(f32::to_bits(0.0625), 0x4080_0000);
}

#[test]
fn adjacent_ones_and_mantissa_bits_match_reference() {
    assert_rsqrt_bits(0x3f80_0000, 0x3f80_0000);
    assert_rsqrt_bits(0x3f80_0001, 0x3f7f_fffe);
    assert_rsqrt_bits(0x3f80_0002, 0x3f7f_fffd);
    assert_rsqrt_bits(0x3f80_0003, 0x3f7f_fffc);
    assert_rsqrt_bits(0x3f7f_ffff, 0x3f80_0000);
    assert_rsqrt_bits(0x3fff_ffff, 0x3f35_04f4);
}

#[test]
fn norm_squared_values_near_one_match_reference() {
    // 0.99999994, 1.0 and 1.0000001 (nearest f32 are 0x3f7fffff and
    // 0x3f800001).
    assert_rsqrt_bits(0x3f7f_ffff, 0x3f80_0000);
    assert_rsqrt_bits(0x3f80_0000, 0x3f80_0000);
    assert_rsqrt_bits(0x3f80_0001, 0x3f7f_fffe);
}

#[test]
fn odd_and_even_exponents_select_their_tables() {
    assert_rsqrt_bits(f32::to_bits(2.0), 0x3f35_04f2);
    assert_rsqrt_bits(f32::to_bits(0.5), 0x3fb5_04f2);
    assert_rsqrt_bits(f32::to_bits(1.5), 0x3f51_05eb);
    assert_rsqrt_bits(f32::to_bits(0.75), 0x3f93_cd3a);
    assert_rsqrt_bits(f32::to_bits(3.0), 0x3f13_cd3a);
}

#[test]
fn extreme_normal_and_subnormal_inputs_match_reference() {
    assert_rsqrt_bits(f32::MAX.to_bits(), 0x1f80_0000);
    assert_rsqrt_bits(f32::MIN_POSITIVE.to_bits(), 0x5f00_0000);
    assert_rsqrt_bits(0x0080_0001, 0x5eff_fffe);
    assert_rsqrt_bits(0x007f_ffff, 0x5f00_0000);
    assert_rsqrt_bits(0x0000_0001, 0x64b5_04f2);
    assert_rsqrt_bits(0x8000_0001, 0x7fff_ffff);
}

#[test]
fn special_inputs_follow_mufu_special_value_rules() {
    assert_rsqrt_bits(0x0000_0000, 0x7f80_0000);
    assert_rsqrt_bits(0x8000_0000, 0xff80_0000);
    assert_rsqrt_bits(f32::to_bits(-1.0), 0x7fff_ffff);
    assert_rsqrt_bits(f32::to_bits(-2.0), 0x7fff_ffff);
    assert_rsqrt_bits(0x7f80_0000, 0x0000_0000);
    assert_rsqrt_bits(0xff80_0000, 0x7fff_ffff);
    assert_rsqrt_bits(0x7fc0_0000, 0x7fff_ffff);
    assert_rsqrt_bits(0xffc0_0000, 0x7fff_ffff);
    assert_rsqrt_bits(0x7f80_0001, 0x7fff_ffff);
}
