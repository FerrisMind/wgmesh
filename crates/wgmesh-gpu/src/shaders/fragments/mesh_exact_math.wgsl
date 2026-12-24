// Shared portable exact binary32 arithmetic for mesh compute shaders.
//
// Runtime-zero barrier contract: every held helper takes `z: u32`, which must
// be a runtime-loaded zero word (for example `bitcast<u32>(params.f3)` from a
// uniform field the host writes as `+0.0`). Passing a literal `0u` lets
// drivers fold or reassociate the expression and breaks portability. XORing
// the bits with this runtime zero blocks algebraic folding/contraction on all
// tested adapters, but it does NOT prevent flush-to-zero of subnormal inputs
// or results. Public exact operations therefore use guarded held double-float
// fast paths for safe normal ranges and fall back to exact integer emulation
// (`xm_fma_exact`, `xm_mul_exact`, `xm_add_exact`, `xm_sub_exact`,
// `xm_sqrt_exact`, `xm_div_exact`) for subnormal, extreme, cancellation,
// non-finite or non-normal inputs.
//
// All declarations are prefixed `xm_`/`XM_` and this fragment declares no
// bindings or entry points, so it can be prepended to any existing shader
// source. Exact arithmetic conventions: NaN results are the canonical quiet
// NaN bit pattern `0x7fffffff`, signed zeros/infinities follow IEEE-754
// round-to-nearest-even, and `xm_rsqrtf*` matches
// `wgmesh_core::cu_math::rsqrtf` bit-for-bit (reference
// reciprocal-square-root table model).
//
// Exported helper groups:
// - predicates/order: xm_is_nan, xm_is_finite, xm_is_normal, xm_is_zero,
//   xm_bneg, xm_babs, xm_bkey, xm_total_cmp, xm_total_lt, xm_total_le,
//   xm_total_gt, xm_total_ge, xm_total_eq, xm_fmin, xm_fmax
// - held primitives: xm_hold, xm_hmul, xm_hadd, xm_hsub, xm_two_sum_held,
//   xm_split_held, xm_two_prod_held, xm_df_add_held, xm_df_sub_held,
//   xm_df_to_f32, xm_df_gt_held
// - exact operations: xm_fma, xm_mul, xm_add, xm_sub, xm_sqrt, xm_div,
//   xm_rsqrtf_bits, xm_rsqrtf

fn xm_is_nan(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u;
}

fn xm_is_finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn xm_is_normal(value: f32) -> bool {
    let exponent = (bitcast<u32>(value) >> 23u) & 0xffu;
    return exponent != 0u && exponent != 0xffu;
}

fn xm_is_zero(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7fffffffu) == 0u;
}

fn xm_bneg(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ 0x80000000u);
}

fn xm_babs(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) & 0x7fffffffu);
}

// Total-order key: negative values invert their bits, non-negative values set
// the sign bit, so unsigned comparison orders -NaN < -inf < ... < -0 < +0 <
// ... < +inf < +NaN.
fn xm_bkey(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    if ((bits & 0x80000000u) != 0u) {
        return bits ^ 0xffffffffu;
    }
    return bits | 0x80000000u;
}

fn xm_total_cmp(a: f32, b: f32) -> i32 {
    let ka = xm_bkey(a);
    let kb = xm_bkey(b);
    if (ka < kb) {
        return -1;
    }
    if (ka > kb) {
        return 1;
    }
    return 0;
}

fn xm_total_lt(a: f32, b: f32) -> bool {
    return xm_bkey(a) < xm_bkey(b);
}

fn xm_total_le(a: f32, b: f32) -> bool {
    return xm_bkey(a) <= xm_bkey(b);
}

fn xm_total_gt(a: f32, b: f32) -> bool {
    return xm_bkey(a) > xm_bkey(b);
}

fn xm_total_ge(a: f32, b: f32) -> bool {
    return xm_bkey(a) >= xm_bkey(b);
}

fn xm_total_eq(a: f32, b: f32) -> bool {
    return xm_bkey(a) == xm_bkey(b);
}

// Exact NaN-ignoring min/max with total-order signed-zero/subnormal ordering
// (-0 < +0), matching the reference `fminf`/`fmaxf` conventions on finite inputs.
fn xm_fmin(a: f32, b: f32) -> f32 {
    if (xm_is_nan(a)) {
        return b;
    }
    if (xm_is_nan(b)) {
        return a;
    }
    if (xm_bkey(a) <= xm_bkey(b)) {
        return a;
    }
    return b;
}

fn xm_fmax(a: f32, b: f32) -> f32 {
    if (xm_is_nan(a)) {
        return b;
    }
    if (xm_is_nan(b)) {
        return a;
    }
    if (xm_bkey(a) >= xm_bkey(b)) {
        return a;
    }
    return b;
}

// Held arithmetic: `z` is a runtime-zero uniform word. Every operation result
// passes through xm_hold so the compiler cannot contract or reassociate.
fn xm_hold(value: f32, z: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ z);
}

fn xm_hmul(a: f32, b: f32, z: u32) -> f32 {
    return xm_hold(a * b, z);
}

fn xm_hadd(a: f32, b: f32, z: u32) -> f32 {
    return xm_hold(a + b, z);
}

fn xm_hsub(a: f32, b: f32, z: u32) -> f32 {
    return xm_hold(a + xm_bneg(b), z);
}

// Knuth TwoSum with held operations: returns `(s, err)` with `s + err = a + b`
// exactly when intermediates do not flush to zero.
fn xm_two_sum_held(a: f32, b: f32, z: u32) -> vec2<f32> {
    let s = xm_hadd(a, b, z);
    let bb = xm_hsub(s, a, z);
    let t1 = xm_hsub(s, bb, z);
    let t2 = xm_hsub(a, t1, z);
    let t3 = xm_hsub(b, bb, z);
    let err = xm_hadd(t2, t3, z);
    return vec2<f32>(s, err);
}

// Veltkamp split with held operations, valid while `a * 4097` stays normal.
fn xm_split_held(a: f32, z: u32) -> vec2<f32> {
    let c = xm_hmul(a, 4097.0, z);
    let t = xm_hsub(c, a, z);
    let hi = xm_hsub(c, t, z);
    let lo = xm_hsub(a, hi, z);
    return vec2<f32>(hi, lo);
}

// Dekker TwoProd with held operations: returns `(p, err)` with `p + err = a*b`
// exactly when intermediates stay normal.
fn xm_two_prod_held(a: f32, b: f32, z: u32) -> vec2<f32> {
    let p = xm_hmul(a, b, z);
    let sa = xm_split_held(a, z);
    let sb = xm_split_held(b, z);
    let p_hi = xm_hmul(sa.x, sb.x, z);
    let e1 = xm_hsub(p_hi, p, z);
    let p2 = xm_hmul(sa.x, sb.y, z);
    let p3 = xm_hmul(sa.y, sb.x, z);
    let p4 = xm_hmul(sa.y, sb.y, z);
    let e2 = xm_hadd(e1, p2, z);
    let e3 = xm_hadd(e2, p3, z);
    let err = xm_hadd(e3, p4, z);
    return vec2<f32>(p, err);
}

// Held double-float addition (Priest/Knuth expansion algorithm).
fn xm_df_add_held(a: vec2<f32>, b: vec2<f32>, z: u32) -> vec2<f32> {
    let s = xm_two_sum_held(a.x, b.x, z);
    let t = xm_two_sum_held(a.y, b.y, z);
    let c = xm_two_sum_held(s.y, t.x, z);
    let v = xm_two_sum_held(s.x, c.x, z);
    let low = xm_two_sum_held(c.y, t.y, z);
    let w = xm_two_sum_held(v.y, low.x, z);
    let total = xm_two_sum_held(w.x, low.y, z);
    return xm_two_sum_held(v.x, total.x, z);
}

fn xm_df_sub_held(a: vec2<f32>, b: vec2<f32>, z: u32) -> vec2<f32> {
    return xm_df_add_held(a, vec2<f32>(xm_bneg(b.x), xm_bneg(b.y)), z);
}

// Rounds a normalized held double-float to f32 by rounding the exact `hi + lo`
// sum with one held add (valid in the guarded normal range).
fn xm_df_to_f32(value: vec2<f32>, z: u32) -> f32 {
    return xm_hadd(value.x, value.y, z);
}

fn xm_df_sign(value: vec2<f32>) -> i32 {
    let hi_bits = bitcast<u32>(value.x);
    if ((hi_bits & 0x7fffffffu) != 0u) {
        if ((hi_bits & 0x80000000u) != 0u) {
            return -1;
        }
        return 1;
    }
    let lo_bits = bitcast<u32>(value.y);
    if ((lo_bits & 0x7fffffffu) != 0u) {
        if ((lo_bits & 0x80000000u) != 0u) {
            return -1;
        }
        return 1;
    }
    return 0;
}

fn xm_df_gt_held(a: vec2<f32>, b: vec2<f32>, z: u32) -> bool {
    return xm_df_sign(xm_df_sub_held(a, b, z)) > 0;
}

fn xm_midpoint_sq_held(a: f32, b: f32, z: u32) -> vec2<f32> {
    let h = xm_hmul(xm_hsub(b, a, z), 0.5, z);
    let prod = xm_two_prod_held(a, b, z);
    let hh = xm_hmul(h, h, z);
    return xm_df_add_held(prod, vec2<f32>(hh, 0.0), z);
}

// Returns whether `value` has a normal leading component of exponent at least
// `min_exp_raw` (biased exponent).
fn xm_df_magnitude_ok(value: vec2<f32>, min_exp_raw: u32) -> bool {
    let hi_mag = bitcast<u32>(value.x) & 0x7fffffffu;
    let hi_exp = (hi_mag >> 23u) & 0xffu;
    if (hi_mag != 0u) {
        return hi_exp != 0u && hi_exp != 0xffu && hi_exp >= min_exp_raw;
    }
    let lo_mag = bitcast<u32>(value.y) & 0x7fffffffu;
    let lo_exp = (lo_mag >> 23u) & 0xffu;
    if (lo_mag == 0u) {
        return false;
    }
    return lo_exp != 0u && lo_exp != 0xffu && lo_exp >= min_exp_raw;
}

// Validates that held double-float `sum` rounds to f32 `r` with a margin at
// least 2^-32 relative to the largest operand exponent. If exact lies near a
// rounding midpoint the caller falls back to integer emulation.
fn xm_df_round_checked(sum: vec2<f32>, r: f32, max_exp_raw: u32, z: u32) -> bool {
    let up = bitcast<f32>(bitcast<u32>(r) + 1u);
    let down = bitcast<f32>(bitcast<u32>(r) - 1u);
    let half_up = xm_hmul(xm_hsub(up, r, z), 0.5, z);
    let half_down = xm_hmul(xm_hsub(r, down, z), 0.5, z);
    let diff_up = xm_df_sub_held(sum, vec2<f32>(r, half_up), z);
    if (xm_df_sign(diff_up) >= 0) {
        return false;
    }
    let diff_down = xm_df_sub_held(sum, vec2<f32>(r, xm_bneg(half_down)), z);
    if (xm_df_sign(diff_down) <= 0) {
        return false;
    }
    var threshold = 1u;
    if (max_exp_raw > 33u) {
        threshold = max_exp_raw - 32u;
    }
    return xm_df_magnitude_ok(diff_up, threshold)
        && xm_df_magnitude_ok(diff_down, threshold);
}

// Exact f32 multiply-add. Fast path: held double-float TwoProd + DF add with
// runtime-zero barriers and a midpoint-margin rounding check for safe normal
// operands/results. Any subnormal, extreme, non-finite, cancellation or
// near-midpoint case falls back to xm_fma_exact (integer, RN-even).
fn xm_fma(a: f32, b: f32, c: f32, z: u32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    let ci = bitcast<u32>(c);
    let ea = (ai >> 23u) & 0xffu;
    let eb = (bi >> 23u) & 0xffu;
    let ec = (ci >> 23u) & 0xffu;
    if (ea >= 30u && ea <= 236u && eb >= 30u && eb <= 236u
        && ec >= 55u && ec <= 230u) {
        let p = xm_hmul(a, b, z);
        let ep = (bitcast<u32>(p) >> 23u) & 0xffu;
        if (ep >= 55u && ep <= 230u) {
            let prod = xm_two_prod_held(a, b, z);
            let sum = xm_df_add_held(prod, vec2<f32>(c, 0.0), z);
            let r = xm_df_to_f32(sum, z);
            let er = (bitcast<u32>(r) >> 23u) & 0xffu;
            if (er >= 55u && er <= 230u) {
                var max_exp = ec;
                if (ep > max_exp) {
                    max_exp = ep;
                }
                if (xm_df_round_checked(sum, r, max_exp, z)) {
                    return r;
                }
            }
        }
    }
    return xm_fma_exact(a, b, c);
}

fn xm_mul(a: f32, b: f32, z: u32) -> f32 {
    let ea = (bitcast<u32>(a) >> 23u) & 0xffu;
    let eb = (bitcast<u32>(b) >> 23u) & 0xffu;
    if (ea != 0u && ea != 0xffu && eb != 0u && eb != 0xffu) {
        let p = xm_hmul(a, b, z);
        let ep = (bitcast<u32>(p) >> 23u) & 0xffu;
        if (ep != 0u && ep != 0xffu) {
            return p;
        }
    }
    return xm_mul_exact(a, b);
}

fn xm_add(a: f32, b: f32, z: u32) -> f32 {
    let ea = (bitcast<u32>(a) >> 23u) & 0xffu;
    let eb = (bitcast<u32>(b) >> 23u) & 0xffu;
    if (ea != 0u && ea != 0xffu && eb != 0u && eb != 0xffu) {
        let s = xm_hadd(a, b, z);
        let es = (bitcast<u32>(s) >> 23u) & 0xffu;
        if (es != 0u && es != 0xffu) {
            return s;
        }
    }
    return xm_add_exact(a, b);
}

fn xm_sub(a: f32, b: f32, z: u32) -> f32 {
    let ea = (bitcast<u32>(a) >> 23u) & 0xffu;
    let eb = (bitcast<u32>(b) >> 23u) & 0xffu;
    if (ea != 0u && ea != 0xffu && eb != 0u && eb != 0xffu) {
        let s = xm_hadd(a, xm_bneg(b), z);
        let es = (bitcast<u32>(s) >> 23u) & 0xffu;
        if (es != 0u && es != 0xffu) {
            return s;
        }
    }
    return xm_sub_exact(a, b);
}

// Held corrected sqrt for positive finite normal inputs: scales the exponent
// into {0, 1}, refines native sqrt with held double-float, verifies by midpoint
// comparisons, then restores the exact power-of-two scale.
fn xm_sqrt_positive_normal_held(x: f32, z: u32) -> f32 {
    let bits = bitcast<u32>(x);
    let e = i32((bits >> 23u) & 0xffu) - 127i;
    let odd = e & 1i;
    let k = (e - odd) / 2i;
    let scale_exp = odd - e;
    let scale_bits = u32(scale_exp + 127i) << 23u;
    let scaled = xm_hmul(x, bitcast<f32>(scale_bits), z);
    let scaled_df = vec2<f32>(scaled, 0.0);
    var s = sqrt(scaled);
    let square = xm_two_prod_held(s, s, z);
    let residual = xm_df_sub_held(scaled_df, square, z);
    let denom = xm_hmul(2.0, s, z);
    s = xm_hadd(s, residual.x / denom, z);
    for (var iter = 0u; iter < 4u; iter = iter + 1u) {
        let up = bitcast<f32>(bitcast<u32>(s) + 1u);
        if (xm_df_gt_held(scaled_df, xm_midpoint_sq_held(s, up, z), z)) {
            s = up;
            continue;
        }
        let down = bitcast<f32>(bitcast<u32>(s) - 1u);
        if (xm_df_gt_held(xm_midpoint_sq_held(down, s, z), scaled_df, z)) {
            s = down;
            continue;
        }
        break;
    }
    let out_scale_bits = u32(k + 127i) << 23u;
    return xm_hmul(s, bitcast<f32>(out_scale_bits), z);
}

// Exact sqrt: held corrected fast path for positive finite normals, integer
// exact fallback for subnormal/zero/negative/non-finite inputs.
fn xm_sqrt(x: f32, z: u32) -> f32 {
    let bits = bitcast<u32>(x);
    let exponent = (bits >> 23u) & 0xffu;
    if ((bits & 0x80000000u) == 0u && exponent != 0u && exponent != 0xffu) {
        return xm_sqrt_positive_normal_held(x, z);
    }
    return xm_sqrt_exact(x);
}

fn xm_div_positive_held(a: f32, b: f32, q0: f32, z: u32) -> f32 {
    var q = q0;
    let lhs = vec2<f32>(a, 0.0);
    for (var iter = 0u; iter < 8u; iter = iter + 1u) {
        let up = bitcast<f32>(bitcast<u32>(q) + 1u);
        let up_half = xm_hmul(xm_hsub(up, q, z), 0.5, z);
        let mid_up = xm_df_add_held(vec2<f32>(q, 0.0), vec2<f32>(up_half, 0.0), z);
        let up_prod = xm_df_add_held(
            xm_two_prod_held(b, mid_up.x, z),
            vec2<f32>(xm_hmul(b, mid_up.y, z), 0.0),
            z
        );
        if (xm_df_gt_held(lhs, up_prod, z)) {
            q = up;
            continue;
        }
        let down = bitcast<f32>(bitcast<u32>(q) - 1u);
        let down_half = xm_hmul(xm_hsub(q, down, z), 0.5, z);
        let mid_down = xm_df_sub_held(
            vec2<f32>(q, 0.0),
            vec2<f32>(down_half, 0.0),
            z
        );
        let down_prod = xm_df_add_held(
            xm_two_prod_held(b, mid_down.x, z),
            vec2<f32>(xm_hmul(b, mid_down.y, z), 0.0),
            z
        );
        if (xm_df_gt_held(down_prod, lhs, z)) {
            q = down;
            continue;
        }
        break;
    }
    return q;
}

// Exact division: held corrected fast path for guarded positive-normal ranges
// (byte-for-byte parity with RN-even division), integer long-division fallback
// for subnormal/extreme/special inputs.
fn xm_div(a: f32, b: f32, z: u32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    let ea_raw = (ai >> 23u) & 0xffu;
    let eb_raw = (bi >> 23u) & 0xffu;
    if (ea_raw != 0u && ea_raw != 0xffu && eb_raw != 0u && eb_raw != 0xffu) {
        let ea = i32(ea_raw) - 127i;
        let eb = i32(eb_raw) - 127i;
        if (ea >= -70 && ea <= 100 && eb >= -97 && eb <= 110) {
            let sign = (ai ^ bi) >> 31u;
            let aa = bitcast<f32>(ai & 0x7fffffffu);
            let bb = bitcast<f32>(bi & 0x7fffffffu);
            let q0 = xm_hold(aa / bb, z);
            let eq_raw = (bitcast<u32>(q0) >> 23u) & 0xffu;
            if (eq_raw >= 30u && eq_raw <= 236u) {
                let q = xm_div_positive_held(aa, bb, q0, z);
                let eq = (bitcast<u32>(q) >> 23u) & 0xffu;
                if (eq != 0u && eq != 0xffu) {
                    if (sign != 0u) {
                        return xm_bneg(q);
                    }
                    return q;
                }
            }
        }
    }
    return xm_div_exact(a, b);
}

// ---------------------------------------------------------------------------
// Exact integer software fallbacks (also usable directly for subnormal ranges).
// ---------------------------------------------------------------------------

struct XmBinary32Parts {
    sign: u32,
    sig: u32,
    exp: i32,
};

struct XmWideSigned {
    sign: u32,
    lo: u32,
    hi: u32,
};

fn xm_wide_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn xm_wide_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x - b.x;
    let borrow = select(0u, 1u, a.x < b.x);
    return vec2<u32>(lo, a.y - b.y - borrow);
}

fn xm_wide_cmp(a: vec2<u32>, b: vec2<u32>) -> i32 {
    if (a.y != b.y) {
        if (a.y > b.y) {
            return 1;
        }
        return -1;
    }
    if (a.x != b.x) {
        if (a.x > b.x) {
            return 1;
        }
        return -1;
    }
    return 0;
}

fn xm_wide_shl1(value: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(value.x << 1u, (value.y << 1u) | (value.x >> 31u));
}

fn xm_wide_shr(value: vec2<u32>, shift: u32) -> vec2<u32> {
    if (shift == 0u) {
        return value;
    }
    if (shift >= 64u) {
        return vec2<u32>(0u, 0u);
    }
    if (shift < 32u) {
        return vec2<u32>(
            (value.x >> shift) | (value.y << (32u - shift)),
            value.y >> shift
        );
    }
    if (shift == 32u) {
        return vec2<u32>(value.y, 0u);
    }
    return vec2<u32>(value.y >> (shift - 32u), 0u);
}

fn xm_wide_bit(value: vec2<u32>, index: u32) -> bool {
    if (index < 32u) {
        return ((value.x >> index) & 1u) != 0u;
    }
    if (index < 64u) {
        return ((value.y >> (index - 32u)) & 1u) != 0u;
    }
    return false;
}

fn xm_wide_low_nonzero(value: vec2<u32>, count: u32) -> bool {
    if (count == 0u) {
        return false;
    }
    if (count >= 64u) {
        return (value.x | value.y) != 0u;
    }
    if (count < 32u) {
        let mask = (1u << count) - 1u;
        return (value.x & mask) != 0u;
    }
    if (count == 32u) {
        return value.x != 0u;
    }
    let mask = (1u << (count - 32u)) - 1u;
    return value.x != 0u || (value.y & mask) != 0u;
}

fn xm_wide_shr_sticky(value: vec2<u32>, shift: u32) -> vec3<u32> {
    if (shift == 0u) {
        return vec3<u32>(value.x, value.y, 0u);
    }
    let shifted = xm_wide_shr(value, shift);
    var sticky = false;
    if (shift >= 64u) {
        sticky = (value.x | value.y) != 0u;
    } else {
        sticky = xm_wide_low_nonzero(value, shift);
    }
    return vec3<u32>(shifted.x, shifted.y, select(0u, 1u, sticky));
}

fn xm_mul_wide(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xffffu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xffffu;
    let b_hi = b >> 16u;
    let p00 = a_lo * b_lo;
    let p01 = a_lo * b_hi;
    let p10 = a_hi * b_lo;
    let p11 = a_hi * b_hi;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | ((mid & 0xffffu) << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

fn xm_unpack_finite(bits: u32) -> XmBinary32Parts {
    let sign = bits >> 31u;
    let exponent = (bits >> 23u) & 0xffu;
    let fraction = bits & 0x007fffffu;
    if (exponent != 0u) {
        return XmBinary32Parts(sign, (1u << 23u) | fraction, i32(exponent) - 150);
    }
    var lead = 0u;
    for (var b = 0u; b < 23u; b = b + 1u) {
        if (((fraction >> b) & 1u) != 0u) {
            lead = b;
        }
    }
    return XmBinary32Parts(sign, fraction << (23u - lead), i32(lead) - 172);
}

fn xm_signed_add(
    sign_a: u32,
    a: vec2<u32>,
    sign_b: u32,
    b: vec2<u32>
) -> XmWideSigned {
    if (sign_a == sign_b) {
        let sum = xm_wide_add(a, b);
        return XmWideSigned(sign_a, sum.x, sum.y);
    }
    let cmp = xm_wide_cmp(a, b);
    if (cmp == 0) {
        return XmWideSigned(0u, 0u, 0u);
    }
    if (cmp > 0) {
        let diff = xm_wide_sub(a, b);
        return XmWideSigned(sign_a, diff.x, diff.y);
    }
    let diff = xm_wide_sub(b, a);
    return XmWideSigned(sign_b, diff.x, diff.y);
}

fn xm_highest_bit(lo: u32, hi: u32) -> u32 {
    if (hi != 0u) {
        var highest = 32u;
        for (var b = 0u; b < 32u; b = b + 1u) {
            if (((hi >> b) & 1u) != 0u) {
                highest = 32u + b;
            }
        }
        return highest;
    }
    var highest = 0u;
    for (var b = 0u; b < 32u; b = b + 1u) {
        if (((lo >> b) & 1u) != 0u) {
            highest = b;
        }
    }
    return highest;
}

// Rounds `(M + r) * 2^scale` to binary32 with round-to-nearest-even, where
// `M = (hi << 32) | lo` and `0 <= r < 1` (`residual_sticky` reports `r != 0`).
fn xm_round_to_f32_bits(
    sign: u32,
    lo: u32,
    hi: u32,
    scale: i32,
    residual_sticky: bool
) -> u32 {
    if (lo == 0u && hi == 0u) {
        return 0u;
    }
    let mb = xm_highest_bit(lo, hi);
    let e_unbiased = i32(mb) + scale;
    let sign_bit = sign << 31u;
    if (e_unbiased < -126) {
        let sh = scale + 149;
        if (sh >= 0) {
            let n = lo << u32(sh);
            return sign_bit | n;
        }
        let k = u32(-sh);
        let wide = vec2<u32>(lo, hi);
        let trunc = xm_wide_shr(wide, k).x;
        let guard = xm_wide_bit(wide, k - 1u);
        let sticky = xm_wide_low_nonzero(wide, k - 1u) || residual_sticky;
        var n = trunc;
        if (guard && (sticky || ((n & 1u) != 0u))) {
            n = n + 1u;
        }
        if (n == 0u) {
            return sign_bit;
        }
        if (n >= 0x00800000u) {
            return sign_bit | 0x00800000u | (n & 0x007fffffu);
        }
        return sign_bit | n;
    }
    var trunc = 0u;
    var guard = false;
    var sticky = residual_sticky;
    if (mb > 23u) {
        let k = mb - 23u;
        trunc = (lo >> k) | (hi << (32u - k));
        guard = ((lo >> (k - 1u)) & 1u) != 0u;
        if (k > 1u) {
            let mask = (1u << (k - 1u)) - 1u;
            sticky = sticky || ((lo & mask) != 0u);
        }
    } else if (mb == 23u) {
        trunc = lo;
    } else {
        let k = 23u - mb;
        trunc = lo << k;
    }
    if (guard && (sticky || ((trunc & 1u) != 0u))) {
        trunc = trunc + 1u;
    }
    var exponent = e_unbiased;
    if (trunc == 0x01000000u) {
        trunc = trunc >> 1u;
        exponent = exponent + 1;
    }
    if (exponent > 127) {
        return sign_bit | 0x7f800000u;
    }
    let biased = u32(exponent + 127);
    return sign_bit | (biased << 23u) | (trunc & 0x007fffffu);
}

// Exact IEEE-754 binary32 fused multiply-add, round-to-nearest-even.
// Reproduces reference fused multiply-add / CPU `f32::mul_add` bit-for-bit
// for finite inputs;
// NaN results use canonical `0x7fffffff`.
fn xm_fma_exact(a: f32, b: f32, c: f32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    let ci = bitcast<u32>(c);
    let sa = ai >> 31u;
    let sb = bi >> 31u;
    let sc = ci >> 31u;
    let ea = (ai >> 23u) & 0xffu;
    let eb = (bi >> 23u) & 0xffu;
    let ec = (ci >> 23u) & 0xffu;
    let fa = ai & 0x007fffffu;
    let fb = bi & 0x007fffffu;
    let fc = ci & 0x007fffffu;
    if ((ea == 0xffu && fa != 0u)
        || (eb == 0xffu && fb != 0u)
        || (ec == 0xffu && fc != 0u)) {
        return bitcast<f32>(0x7fffffffu);
    }
    let a_inf = ea == 0xffu;
    let b_inf = eb == 0xffu;
    let c_inf = ec == 0xffu;
    let a_zero = (ai & 0x7fffffffu) == 0u;
    let b_zero = (bi & 0x7fffffffu) == 0u;
    let c_zero = (ci & 0x7fffffffu) == 0u;
    let product_sign = sa ^ sb;
    if (a_inf || b_inf) {
        if ((a_inf && b_zero) || (b_inf && a_zero)) {
            return bitcast<f32>(0x7fffffffu);
        }
        if (c_inf && sc != product_sign) {
            return bitcast<f32>(0x7fffffffu);
        }
        return bitcast<f32>((product_sign << 31u) | 0x7f800000u);
    }
    if (c_inf) {
        return bitcast<f32>((sc << 31u) | 0x7f800000u);
    }
    if (a_zero || b_zero) {
        if (c_zero) {
            let zero_sign = product_sign & sc;
            return bitcast<f32>(zero_sign << 31u);
        }
        return bitcast<f32>(ci);
    }
    let pa = xm_unpack_finite(ai);
    let pb = xm_unpack_finite(bi);
    let product = xm_mul_wide(pa.sig, pb.sig);
    var p_lo = product.x;
    var p_hi = product.y;
    var ep = pa.exp + pb.exp;
    if ((p_hi & 0x8000u) == 0u) {
        p_hi = (p_hi << 1u) | (p_lo >> 31u);
        p_lo = p_lo << 1u;
        ep = ep - 1;
    }
    if (c_zero) {
        return bitcast<f32>(xm_round_to_f32_bits(product_sign, p_lo, p_hi, ep, false));
    }
    let pc = xm_unpack_finite(ci);
    let c_lo = (pc.sig & 0xffu) << 24u;
    let c_hi = pc.sig >> 8u;
    let ec48 = pc.exp - 24;
    let delta = ep - ec48;
    if (delta == 0) {
        let sum = xm_signed_add(
            product_sign,
            vec2<u32>(p_lo, p_hi),
            pc.sign,
            vec2<u32>(c_lo, c_hi)
        );
        return bitcast<f32>(xm_round_to_f32_bits(sum.sign, sum.lo, sum.hi, ep, false));
    }
    if (delta == 1) {
        let p2 = xm_wide_shl1(vec2<u32>(p_lo, p_hi));
        let sum = xm_signed_add(product_sign, p2, pc.sign, vec2<u32>(c_lo, c_hi));
        return bitcast<f32>(xm_round_to_f32_bits(sum.sign, sum.lo, sum.hi, ec48, false));
    }
    if (delta == -1) {
        let c2 = xm_wide_shl1(vec2<u32>(c_lo, c_hi));
        let sum = xm_signed_add(product_sign, vec2<u32>(p_lo, p_hi), pc.sign, c2);
        return bitcast<f32>(xm_round_to_f32_bits(sum.sign, sum.lo, sum.hi, ep, false));
    }
    let p_higher = delta > 0;
    let larger = select(
        vec2<u32>(c_lo, c_hi),
        vec2<u32>(p_lo, p_hi),
        p_higher
    );
    let smaller = select(
        vec2<u32>(p_lo, p_hi),
        vec2<u32>(c_lo, c_hi),
        p_higher
    );
    let larger_sign = select(pc.sign, product_sign, p_higher);
    let smaller_sign = select(product_sign, pc.sign, p_higher);
    var shift_signed = -delta;
    if (p_higher) {
        shift_signed = delta;
    }
    let shift = u32(shift_signed);
    let shifted = xm_wide_shr_sticky(smaller, shift);
    let s_int = vec2<u32>(shifted.x, shifted.y);
    let frac_sticky = shifted.z != 0u;
    var mag_lo = 0u;
    var mag_hi = 0u;
    if (larger_sign == smaller_sign) {
        let magnitude = xm_wide_add(larger, s_int);
        mag_lo = magnitude.x;
        mag_hi = magnitude.y;
    } else {
        var sub = s_int;
        if (frac_sticky) {
            sub = xm_wide_add(sub, vec2<u32>(1u, 0u));
        }
        let magnitude = xm_wide_sub(larger, sub);
        mag_lo = magnitude.x;
        mag_hi = magnitude.y;
    }
    let scale = select(ec48, ep, p_higher);
    return bitcast<f32>(
        xm_round_to_f32_bits(larger_sign, mag_lo, mag_hi, scale, frac_sticky)
    );
}

// Exact binary32 multiply preserving signed zeros (RN-even).
fn xm_mul_exact(a: f32, b: f32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    let a_zero = (ai & 0x7fffffffu) == 0u;
    let b_zero = (bi & 0x7fffffffu) == 0u;
    if (a_zero || b_zero) {
        let other = select(ai, bi, a_zero);
        if (((other >> 23u) & 0xffu) == 0xffu) {
            return bitcast<f32>(0x7fffffffu);
        }
        let product_sign = (ai ^ bi) >> 31u;
        return bitcast<f32>(product_sign << 31u);
    }
    return xm_fma_exact(a, b, 0.0);
}

fn xm_add_exact(a: f32, b: f32) -> f32 {
    return xm_fma_exact(1.0, a, b);
}

fn xm_sub_exact(a: f32, b: f32) -> f32 {
    let neg_b = bitcast<f32>(bitcast<u32>(b) ^ 0x80000000u);
    return xm_fma_exact(1.0, a, neg_b);
}

// Floor of sqrt(N) for the 64-bit `N = (hi << 32) | lo`, valid when N < 2^53.
fn xm_isqrt64_lo(lo: u32, hi: u32) -> u32 {
    var rem = 0u;
    var root = 0u;
    for (var i = 0u; i < 32u; i = i + 1u) {
        let shift = 62u - 2u * i;
        var pair = 0u;
        if (shift >= 32u) {
            pair = (hi >> (shift - 32u)) & 3u;
        } else {
            pair = (lo >> shift) & 3u;
        }
        rem = (rem << 2u) | pair;
        root = root << 1u;
        let candidate = (root << 1u) | 1u;
        if (rem >= candidate) {
            rem = rem - candidate;
            root = root + 1u;
        }
    }
    return root;
}

// Exact correctly-rounded binary32 sqrt, RN-even, with canonical NaN.
fn xm_sqrt_exact(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    let sign = bits >> 31u;
    let mag = bits & 0x7fffffffu;
    if (mag == 0u) {
        return bitcast<f32>(bits);
    }
    let exponent = (mag >> 23u) & 0xffu;
    let fraction = mag & 0x007fffffu;
    if (exponent == 0xffu) {
        if (fraction != 0u || sign != 0u) {
            return bitcast<f32>(0x7fffffffu);
        }
        return bitcast<f32>(0x7f800000u);
    }
    if (sign != 0u) {
        return bitcast<f32>(0x7fffffffu);
    }
    var mantissa = 0u;
    var scale_exp = 0;
    if (exponent != 0u) {
        mantissa = (1u << 23u) | fraction;
        scale_exp = i32(exponent) - 150;
    } else {
        var lead = 0u;
        for (var b = 0u; b < 23u; b = b + 1u) {
            if (((fraction >> b) & 1u) != 0u) {
                lead = b;
            }
        }
        mantissa = fraction << (23u - lead);
        scale_exp = i32(lead) - 172;
    }
    let parity = scale_exp & 1;
    let half_exp = (scale_exp - parity) / 2;
    let y = mantissa << u32(parity);
    let n_lo = y << 28u;
    let n_hi = y >> 4u;
    let root = xm_isqrt64_lo(n_lo, n_hi);
    let root_sq = xm_mul_wide(root, root);
    let sticky = xm_wide_cmp(root_sq, vec2<u32>(n_lo, n_hi)) != 0;
    return bitcast<f32>(
        xm_round_to_f32_bits(0u, root, 0u, half_exp - 14, sticky)
    );
}

// Exact correctly-rounded binary32 division, RN-even, canonical NaN.
fn xm_div_exact(a: f32, b: f32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    let sign = (ai ^ bi) >> 31u;
    let ea = (ai >> 23u) & 0xffu;
    let eb = (bi >> 23u) & 0xffu;
    let fa = ai & 0x007fffffu;
    let fb = bi & 0x007fffffu;
    if ((ea == 0xffu && fa != 0u) || (eb == 0xffu && fb != 0u)) {
        return bitcast<f32>(0x7fffffffu);
    }
    let a_inf = ea == 0xffu;
    let b_inf = eb == 0xffu;
    let a_zero = (ai & 0x7fffffffu) == 0u;
    let b_zero = (bi & 0x7fffffffu) == 0u;
    if ((a_inf && b_inf) || (a_zero && b_zero)) {
        return bitcast<f32>(0x7fffffffu);
    }
    let sign_mask = sign << 31u;
    if (a_inf || b_zero) {
        return bitcast<f32>(sign_mask | 0x7f800000u);
    }
    if (b_inf || a_zero) {
        return bitcast<f32>(sign_mask);
    }
    let pa = xm_unpack_finite(ai);
    let pb = xm_unpack_finite(bi);
    let ma = pa.sig;
    let mb = pb.sig;
    var rem = 0u;
    var quot = 0u;
    for (var i = 0u; i < 49u; i = i + 1u) {
        let bit_pos = 48u - i;
        var bit = 0u;
        if (bit_pos >= 25u) {
            bit = (ma >> (bit_pos - 25u)) & 1u;
        }
        rem = (rem << 1u) | bit;
        quot = quot << 1u;
        if (rem >= mb) {
            rem = rem - mb;
            quot = quot | 1u;
        }
    }
    let scale = pa.exp - pb.exp - 25;
    return bitcast<f32>(xm_round_to_f32_bits(sign, quot, 0u, scale, rem != 0u));
}

// ---------------------------------------------------------------------------
// Exact reciprocal-square-root table model matching
// `wgmesh_core::cu_math::rsqrtf`.
// ---------------------------------------------------------------------------

// Truncated 15-bit squarer used by the reciprocal-square-root quadratic
// interpolator.
fn xm_square15(v: u32) -> u32 {
    var sum = 0u;
    for (var b = 0u; b < 15u; b = b + 1u) {
        if (((v >> b) & 1u) != 0u) {
            let start = 14u - b;
            for (var m = start; m < 15u; m = m + 1u) {
                if (((v >> m) & 1u) != 0u) {
                    sum = sum + (1u << (b + m));
                }
            }
        }
    }
    return sum >> 15u;
}

// Positive finite normal `bits` through the reciprocal-square-root
// interpolator: 64 EVEN (even unbiased exponent) and 64 ODD segments, each
// entry packed as `(A_lo, A_hi, abs(B), C)` with `y = (A + C*g - |B|*low) >> 16`.
fn xm_rsq_positive_normal(bits: u32) -> u32 {
    let exponent = (bits >> 23u) & 0xffu;
    let fraction = bits & 0x007fffffu;
    let odd: u32 = 1u - (exponent & 1u);
    let half_exp = (i32(exponent) - 127 - i32(odd)) / 2;
    let index = (odd << 23u) | fraction;
    if (index == 0u) {
        return u32(127 - half_exp) << 23u;
    }
    let segment = (index >> 17u) & 63u;
    let low = index & 0x1ffffu;
    let square = xm_square15(low >> 2u);
    var entry: vec4<u32>;
    if (odd == 0u) {
        entry = XM_RSQ_EVEN[segment];
    } else {
        entry = XM_RSQ_ODD[segment];
    }
    let cg = entry.w * square;
    let alo = entry.x + cg;
    let carry = select(0u, 1u, alo < entry.x);
    let ahi = entry.y + carry;
    let abs_b = entry.z;
    let l0 = low & 0xffffu;
    let l1 = low >> 16u;
    let p0 = abs_b * l0;
    let mid = (p0 >> 16u) + abs_b * l1;
    let prod_lo = (p0 & 0xffffu) | ((mid & 0xffffu) << 16u);
    let prod_hi = mid >> 16u;
    let borrow = select(0u, 1u, alo < prod_lo);
    let sum_lo = alo - prod_lo;
    let sum_hi = ahi - prod_hi - borrow;
    let y = (sum_lo >> 16u) | (sum_hi << 16u);
    if (y == 0x01000000u) {
        return u32(127 - half_exp) << 23u;
    }
    return (u32(126 - half_exp) << 23u) | (y & 0x007fffffu);
}

fn xm_rsqrtf_bits(bits: u32) -> u32 {
    let sign = bits & 0x80000000u;
    let mag = bits & 0x7fffffffu;
    if (mag == 0u) {
        return sign | 0x7f800000u;
    }
    let exponent = (mag >> 23u) & 0xffu;
    let fraction = mag & 0x007fffffu;
    if (exponent == 0xffu) {
        if (fraction == 0u && sign == 0u) {
            return 0u;
        }
        return 0x7fffffffu;
    }
    if (sign != 0u) {
        return 0x7fffffffu;
    }
    if (exponent == 0u) {
        var lead = 0u;
        for (var b = 0u; b < 23u; b = b + 1u) {
            if (((fraction >> b) & 1u) != 0u) {
                lead = b;
            }
        }
        let frac_norm = (fraction - (1u << lead)) << (23u - lead);
        let xp = ((lead + 2u) << 23u) | frac_norm;
        let unit = xm_rsq_positive_normal(xp);
        let unit_exp = (unit >> 23u) & 0xffu;
        return (unit & 0x807fffffu) | (((unit_exp + 12u) & 0xffu) << 23u);
    }
    return xm_rsq_positive_normal(mag);
}

fn xm_rsqrtf(x: f32) -> f32 {
    return bitcast<f32>(xm_rsqrtf_bits(bitcast<u32>(x)));
}

const XM_RSQ_EVEN: array<vec4<u32>, 64> = array<vec4<u32>, 64>(
    vec4<u32>(0xffffbffeu, 0x000000ffu, 0x0000fffbu, 0x00000bc8u),
    vec4<u32>(0x05ebbffcu, 0x000000feu, 0x0000fa18u, 0x00000b54u),
    vec4<u32>(0x17643fffu, 0x000000fcu, 0x0000f46fu, 0x00000ae8u),
    vec4<u32>(0x33f93fffu, 0x000000fau, 0x0000eefbu, 0x00000a80u),
    vec4<u32>(0x5b427ffeu, 0x000000f8u, 0x0000e9bbu, 0x00000a20u),
    vec4<u32>(0x8cdbbfffu, 0x000000f6u, 0x0000e4abu, 0x000009c4u),
    vec4<u32>(0xc866bfffu, 0x000000f4u, 0x0000dfc9u, 0x0000096cu),
    vec4<u32>(0x0d89bfffu, 0x000000f3u, 0x0000db13u, 0x00000918u),
    vec4<u32>(0x5bef3fffu, 0x000000f1u, 0x0000d687u, 0x000008c8u),
    vec4<u32>(0xb344fffeu, 0x000000efu, 0x0000d222u, 0x0000087cu),
    vec4<u32>(0x133d7ffcu, 0x000000eeu, 0x0000cde4u, 0x00000838u),
    vec4<u32>(0x7b903fffu, 0x000000ecu, 0x0000c9c9u, 0x000007f0u),
    vec4<u32>(0xebf4ffffu, 0x000000eau, 0x0000c5d1u, 0x000007b0u),
    vec4<u32>(0x6429fffeu, 0x000000e9u, 0x0000c1fau, 0x00000770u),
    vec4<u32>(0xe3ed3ffeu, 0x000000e7u, 0x0000be42u, 0x00000734u),
    vec4<u32>(0x6b027ff8u, 0x000000e6u, 0x0000baa8u, 0x000006f8u),
    vec4<u32>(0xf92dffffu, 0x000000e4u, 0x0000b72bu, 0x000006c4u),
    vec4<u32>(0x8e393ffeu, 0x000000e3u, 0x0000b3cau, 0x00000690u),
    vec4<u32>(0x29ec7ffeu, 0x000000e2u, 0x0000b082u, 0x0000065cu),
    vec4<u32>(0xcc15bffcu, 0x000000e0u, 0x0000ad54u, 0x0000062cu),
    vec4<u32>(0x7482fffeu, 0x000000dfu, 0x0000aa3eu, 0x000005fcu),
    vec4<u32>(0x2304bfffu, 0x000000deu, 0x0000a73fu, 0x000005d0u),
    vec4<u32>(0xd76dbfffu, 0x000000dcu, 0x0000a457u, 0x000005a8u),
    vec4<u32>(0x9192bffcu, 0x000000dbu, 0x0000a184u, 0x00000580u),
    vec4<u32>(0x5149bfffu, 0x000000dau, 0x00009ec5u, 0x00000558u),
    vec4<u32>(0x166b3ffeu, 0x000000d9u, 0x00009c1au, 0x00000530u),
    vec4<u32>(0xe0cf3ffeu, 0x000000d7u, 0x00009982u, 0x0000050cu),
    vec4<u32>(0xb0517ffcu, 0x000000d6u, 0x000096fcu, 0x000004e8u),
    vec4<u32>(0x84cdffffu, 0x000000d5u, 0x00009487u, 0x000004c4u),
    vec4<u32>(0x5e227ffcu, 0x000000d4u, 0x00009224u, 0x000004a8u),
    vec4<u32>(0x3c2d7ff8u, 0x000000d3u, 0x00008fd0u, 0x00000488u),
    vec4<u32>(0x1ed07fffu, 0x000000d2u, 0x00008d8du, 0x0000046cu),
    vec4<u32>(0x05ebfffcu, 0x000000d1u, 0x00008b58u, 0x0000044cu),
    vec4<u32>(0xf1623ffeu, 0x000000cfu, 0x00008932u, 0x00000430u),
    vec4<u32>(0xe115fffeu, 0x000000ceu, 0x0000871au, 0x00000418u),
    vec4<u32>(0xd4ed7fffu, 0x000000cdu, 0x0000850fu, 0x000003fcu),
    vec4<u32>(0xcccd3ffeu, 0x000000ccu, 0x00008311u, 0x000003e0u),
    vec4<u32>(0xc89b7ff8u, 0x000000cbu, 0x00008120u, 0x000003c8u),
    vec4<u32>(0xc83fffffu, 0x000000cau, 0x00007f3bu, 0x000003b0u),
    vec4<u32>(0xcba1bffeu, 0x000000c9u, 0x00007d62u, 0x0000039cu),
    vec4<u32>(0xd2ab7ffcu, 0x000000c8u, 0x00007b94u, 0x00000384u),
    vec4<u32>(0xdd44ffffu, 0x000000c7u, 0x000079d1u, 0x00000370u),
    vec4<u32>(0xeb5a3fffu, 0x000000c6u, 0x00007819u, 0x0000035cu),
    vec4<u32>(0xfcd5bfffu, 0x000000c5u, 0x0000766bu, 0x00000348u),
    vec4<u32>(0x11a33fffu, 0x000000c5u, 0x000074c7u, 0x00000334u),
    vec4<u32>(0x29aeffffu, 0x000000c4u, 0x0000732du, 0x00000324u),
    vec4<u32>(0x44e6fffcu, 0x000000c3u, 0x0000719cu, 0x00000310u),
    vec4<u32>(0x63377fffu, 0x000000c2u, 0x00007013u, 0x000002fcu),
    vec4<u32>(0x848ffffcu, 0x000000c1u, 0x00006e94u, 0x000002ecu),
    vec4<u32>(0xa8de3fffu, 0x000000c0u, 0x00006d1du, 0x000002dcu),
    vec4<u32>(0xd0123ffeu, 0x000000bfu, 0x00006baeu, 0x000002ccu),
    vec4<u32>(0xfa1bfff8u, 0x000000beu, 0x00006a48u, 0x000002c0u),
    vec4<u32>(0x26ebbffdu, 0x000000beu, 0x000068e9u, 0x000002b0u),
    vec4<u32>(0x5671bfffu, 0x000000bdu, 0x00006791u, 0x000002a0u),
    vec4<u32>(0x889fbfffu, 0x000000bcu, 0x00006641u, 0x00000294u),
    vec4<u32>(0xbd66fff8u, 0x000000bbu, 0x000064f8u, 0x00000288u),
    vec4<u32>(0xf4ba7fffu, 0x000000bau, 0x000063b5u, 0x00000278u),
    vec4<u32>(0x2e8c3fffu, 0x000000bau, 0x00006279u, 0x00000268u),
    vec4<u32>(0x6acefffcu, 0x000000b9u, 0x00006144u, 0x0000025cu),
    vec4<u32>(0xa975bfffu, 0x000000b8u, 0x00006015u, 0x00000250u),
    vec4<u32>(0xea747ffcu, 0x000000b7u, 0x00005eecu, 0x00000244u),
    vec4<u32>(0x2dbe7fffu, 0x000000b7u, 0x00005dc9u, 0x0000023cu),
    vec4<u32>(0x7349fffcu, 0x000000b6u, 0x00005cacu, 0x00000230u),
    vec4<u32>(0xbb09bffcu, 0x000000b5u, 0x00005b94u, 0x00000224u)
);

const XM_RSQ_ODD: array<vec4<u32>, 64> = array<vec4<u32>, 64>(
    vec4<u32>(0x04f2bfffu, 0x000000b5u, 0x0000b501u, 0x00000854u),
    vec4<u32>(0x9f18fffcu, 0x000000b3u, 0x0000b0d8u, 0x00000804u),
    vec4<u32>(0x4169ffffu, 0x000000b2u, 0x0000acd7u, 0x000007b4u),
    vec4<u32>(0xeb95bffcu, 0x000000b0u, 0x0000a8fcu, 0x0000076cu),
    vec4<u32>(0x9d52fffeu, 0x000000afu, 0x0000a546u, 0x0000072cu),
    vec4<u32>(0x565b7fffu, 0x000000aeu, 0x0000a1b1u, 0x000006e8u),
    vec4<u32>(0x166cbffeu, 0x000000adu, 0x00009e3eu, 0x000006acu),
    vec4<u32>(0xdd457fffu, 0x000000abu, 0x00009ae9u, 0x00000670u),
    vec4<u32>(0xaaaafffeu, 0x000000aau, 0x000097b2u, 0x00000638u),
    vec4<u32>(0x7e623ffeu, 0x000000a9u, 0x00009496u, 0x00000600u),
    vec4<u32>(0x5835bffeu, 0x000000a8u, 0x00009196u, 0x000005ccu),
    vec4<u32>(0x37efbfffu, 0x000000a7u, 0x00008eafu, 0x0000059cu),
    vec4<u32>(0x1d5fbfffu, 0x000000a6u, 0x00008be1u, 0x00000570u),
    vec4<u32>(0x0854ffffu, 0x000000a5u, 0x00008929u, 0x00000540u),
    vec4<u32>(0xf8a23ff8u, 0x000000a3u, 0x00008688u, 0x00000518u),
    vec4<u32>(0xee1dbfffu, 0x000000a2u, 0x000083fdu, 0x000004f0u),
    vec4<u32>(0xe89b3fffu, 0x000000a1u, 0x00008185u, 0x000004c8u),
    vec4<u32>(0xe7f4bfffu, 0x000000a0u, 0x00007f21u, 0x000004a4u),
    vec4<u32>(0xec047ff0u, 0x0000009fu, 0x00007cd0u, 0x00000480u),
    vec4<u32>(0xf4a4bffcu, 0x0000009eu, 0x00007a90u, 0x0000045cu),
    vec4<u32>(0x01b2bfffu, 0x0000009eu, 0x00007861u, 0x0000043cu),
    vec4<u32>(0x130e3fffu, 0x0000009du, 0x00007643u, 0x0000041cu),
    vec4<u32>(0x28963fffu, 0x0000009cu, 0x00007435u, 0x00000400u),
    vec4<u32>(0x422c3fffu, 0x0000009bu, 0x00007235u, 0x000003e0u),
    vec4<u32>(0x5fb23ffcu, 0x0000009au, 0x00007044u, 0x000003c4u),
    vec4<u32>(0x810bffffu, 0x00000099u, 0x00006e61u, 0x000003acu),
    vec4<u32>(0xa61ebffcu, 0x00000098u, 0x00006c8cu, 0x00000394u),
    vec4<u32>(0xced07fffu, 0x00000097u, 0x00006ac3u, 0x00000378u),
    vec4<u32>(0xfb063fffu, 0x00000096u, 0x00006907u, 0x00000364u),
    vec4<u32>(0x2aa9fffeu, 0x00000096u, 0x00006756u, 0x00000348u),
    vec4<u32>(0x5da23fffu, 0x00000095u, 0x000065b1u, 0x00000334u),
    vec4<u32>(0x93da3fffu, 0x00000094u, 0x00006417u, 0x0000031cu),
    vec4<u32>(0xcd3a3ffcu, 0x00000093u, 0x00006288u, 0x0000030cu),
    vec4<u32>(0x09af7fffu, 0x00000093u, 0x00006103u, 0x000002f8u),
    vec4<u32>(0x49253ffcu, 0x00000092u, 0x00005f88u, 0x000002e4u),
    vec4<u32>(0x8b86fffeu, 0x00000091u, 0x00005e16u, 0x000002d0u),
    vec4<u32>(0xd0c2fffeu, 0x00000090u, 0x00005caeu, 0x000002c0u),
    vec4<u32>(0x18c6bffeu, 0x00000090u, 0x00005b4eu, 0x000002acu),
    vec4<u32>(0x6380ffffu, 0x0000008fu, 0x000059f7u, 0x0000029cu),
    vec4<u32>(0xb0e0ffffu, 0x0000008eu, 0x000058a9u, 0x0000028cu),
    vec4<u32>(0x00d57ffeu, 0x0000008eu, 0x00005762u, 0x0000027cu),
    vec4<u32>(0x534fbfffu, 0x0000008du, 0x00005623u, 0x0000026cu),
    vec4<u32>(0xa83fbffcu, 0x0000008cu, 0x000054ecu, 0x00000260u),
    vec4<u32>(0xff97bffcu, 0x0000008bu, 0x000053bcu, 0x00000250u),
    vec4<u32>(0x5947ffffu, 0x0000008bu, 0x00005293u, 0x00000244u),
    vec4<u32>(0xb543ffffu, 0x0000008au, 0x00005171u, 0x00000238u),
    vec4<u32>(0x137e3fffu, 0x0000008au, 0x00005055u, 0x00000228u),
    vec4<u32>(0x73e83fe0u, 0x00000089u, 0x00004f40u, 0x00000220u),
    vec4<u32>(0xd6773fffu, 0x00000088u, 0x00004e31u, 0x00000214u),
    vec4<u32>(0x3b1ebff8u, 0x00000088u, 0x00004d28u, 0x00000208u),
    vec4<u32>(0xa1d2fffcu, 0x00000087u, 0x00004c24u, 0x000001f8u),
    vec4<u32>(0x0a87bfffu, 0x00000087u, 0x00004b27u, 0x000001f0u),
    vec4<u32>(0x7531ffffu, 0x00000086u, 0x00004a2fu, 0x000001e8u),
    vec4<u32>(0xe1c83ffcu, 0x00000085u, 0x0000493cu, 0x000001dcu),
    vec4<u32>(0x503dfffeu, 0x00000085u, 0x0000484eu, 0x000001d4u),
    vec4<u32>(0xc08b7fffu, 0x00000084u, 0x00004765u, 0x000001c8u),
    vec4<u32>(0x32a53fffu, 0x00000084u, 0x00004681u, 0x000001c0u),
    vec4<u32>(0xa6827ffeu, 0x00000083u, 0x000045a2u, 0x000001b8u),
    vec4<u32>(0x1c1a3fffu, 0x00000083u, 0x000044c7u, 0x000001acu),
    vec4<u32>(0x93627ffeu, 0x00000082u, 0x000043f1u, 0x000001a4u),
    vec4<u32>(0x0c52ffffu, 0x00000082u, 0x0000431fu, 0x0000019cu),
    vec4<u32>(0x86e2bfffu, 0x00000081u, 0x00004251u, 0x00000194u),
    vec4<u32>(0x030a3fffu, 0x00000081u, 0x00004187u, 0x0000018cu),
    vec4<u32>(0x80c23ffeu, 0x00000080u, 0x000040c2u, 0x00000184u)
);
