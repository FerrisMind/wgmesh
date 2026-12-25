// Shared portable exact binary32 arithmetic for mesh compute shaders.
//
// Runtime-zero barrier contract: every held helper takes `z: u32`, which must
// be a runtime-loaded zero word (for example `bitcast<u32>(params.f3)` from a
// uniform field the host writes as `+0.0`). Passing a literal `0u` lets
// drivers fold or reassociate the expression and breaks portability. XORing
// the bits with this runtime zero blocks algebraic folding/contraction on all
// tested adapters, but it does NOT prevent flush-to-zero of subnormal inputs
// or results. Public exact operations use narrow guarded fast paths: held
// native multiply with a normal-result guard, held native add/sub with normal
// input and result guards, truncated-split TwoProd/FastTwoSum FMA with a
// midpoint margin, integer-corrected sqrt in a normal exponent window, and
// normalized-mantissa division seeded by a held native quotient whose fixed
// corrections are accepted only after validating the quotient and remainder.
// Zero, infinity, and NaN special cases are handled directly; inputs outside a
// fast-path guard, out-of-window results, or unvalidated corrections fall back
// to exact integer emulation (`xm_fma_exact`, `xm_mul_exact`, `xm_add_exact`,
// `xm_sub_exact`, `xm_sqrt_exact`, `xm_div_exact`).
//
// All declarations are prefixed `xm_`/`XM_` and this fragment declares no
// bindings or entry points, so it can be prepended to any existing shader
// source. Exact arithmetic conventions: NaN results are the canonical quiet
// NaN bit pattern `0x7fffffff`, signed zeros/infinities follow IEEE-754
// round-to-nearest-even, and `xm_rsqrtf*` matches
// `wgmesh_core::cu_math::rsqrtf` bit-for-bit (reference approximation model).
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
// (-0 < +0), matching reference `fminf`/`fmaxf` conventions on finite inputs.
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
    return xm_hold(a - b, z);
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

// FastTwoSum with magnitude swap: exact when operands are finite normals.
fn xm_two_sum_fast_held(a: f32, b: f32, z: u32) -> vec2<f32> {
    let swap = bitcast<u32>(xm_babs(a)) < bitcast<u32>(xm_babs(b));
    let hi = select(a, b, swap);
    let lo = select(b, a, swap);
    let s = xm_hadd(hi, lo, z);
    let bp = xm_hsub(s, hi, z);
    let err = xm_hsub(lo, bp, z);
    return vec2<f32>(s, err);
}

// Truncated mantissa split with held difference: high and low parts have at
// most 12 significant bits each, so their pairwise products stay exact.
fn xm_split_held(a: f32, z: u32) -> vec2<f32> {
    let hi = bitcast<f32>(bitcast<u32>(a) & 0xfffff000u);
    let lo = xm_hold(a - hi, z);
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

// Exact f32 multiply-add. Fast path: truncated-split TwoProd, magnitude-
// swapped FastTwoSum, then a midpoint-margin rounding check for safe normal
// operands/results. Any subnormal, extreme, non-finite, cancellation or
// near-midpoint case falls back to xm_fma_exact (integer, RN-even).
fn xm_fma(a: f32, b: f32, c: f32, z: u32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    let ci = bitcast<u32>(c);
    if ((ai & 0x7fffffffu) > 0x7f800000u
        || (bi & 0x7fffffffu) > 0x7f800000u
        || (ci & 0x7fffffffu) > 0x7f800000u) {
        return bitcast<f32>(0x7fffffffu);
    }
    let a_zero = (ai & 0x7fffffffu) == 0u;
    let b_zero = (bi & 0x7fffffffu) == 0u;
    let c_zero = (ci & 0x7fffffffu) == 0u;
    if ((a_zero || b_zero)
        && ((ai | bi) & 0x7f800000u) != 0x7f800000u
        && (ci & 0x7f800000u) != 0x7f800000u) {
        if (!c_zero) {
            return c;
        }
        return bitcast<f32>(((ai ^ bi) & ci) & 0x80000000u);
    }
    if (c_zero && !a_zero && !b_zero) {
        return xm_mul(a, b, z);
    }
    let ea = (ai >> 23u) & 0xffu;
    let eb = (bi >> 23u) & 0xffu;
    let ec = (ci >> 23u) & 0xffu;
    if (ea >= 30u && ea <= 236u && eb >= 30u && eb <= 236u
        && ec >= 55u && ec <= 230u) {
        let prod = xm_two_prod_held(a, b, z);
        let ep = (bitcast<u32>(prod.x) >> 23u) & 0xffu;
        if (ep >= 55u && ep <= 230u) {
            let head = xm_two_sum_fast_held(prod.x, c, z);
            let tail = xm_hadd(prod.y, head.y, z);
            let r = xm_hadd(head.x, tail, z);
            let rb = bitcast<u32>(r);
            let er = (rb >> 23u) & 0xffu;
            if (er >= 55u && er <= 230u) {
                let residual = xm_hadd(xm_hsub(head.x, r, z), tail, z);
                let magnitude = xm_babs(residual);
                let exp_adjust = select(24u, 25u, (rb & 0x7fffffu) == 0u);
                let half_min = bitcast<f32>((er - exp_adjust) << 23u);
                let margin = xm_hmul(half_min, 1.0e-5, z);
                if (magnitude < xm_hsub(half_min, margin, z)) {
                    return r;
                }
            }
        }
    }
    let ma = ai & 0x7fffffffu;
    let mb = bi & 0x7fffffffu;
    let mc = ci & 0x7fffffffu;
    let a_inf = ma == 0x7f800000u;
    let b_inf = mb == 0x7f800000u;
    let c_inf = mc == 0x7f800000u;
    let product_sign = (ai ^ bi) >> 31u;
    if (a_inf || b_inf) {
        if ((a_inf && b_zero) || (b_inf && a_zero)) {
            return bitcast<f32>(0x7fffffffu);
        }
        if (c_inf && ((ci >> 31u) != product_sign)) {
            return bitcast<f32>(0x7fffffffu);
        }
        return bitcast<f32>((product_sign << 31u) | 0x7f800000u);
    }
    if (c_inf) {
        return c;
    }
    if (a_zero || b_zero) {
        if (c_zero) {
            return bitcast<f32>(((product_sign & (ci >> 31u)) << 31u));
        }
        return c;
    }
    return xm_fma_exact(a, b, c);
}

fn xm_mul(a: f32, b: f32, z: u32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    let pb = bitcast<u32>(a * b) ^ z;
    if (((pb & 0x7f800000u) - 0x00800000u) < 0x7f000000u) {
        return bitcast<f32>(pb);
    }
    let ma = ai & 0x7fffffffu;
    let mb = bi & 0x7fffffffu;
    if (ma > 0x7f800000u || mb > 0x7f800000u) {
        return bitcast<f32>(0x7fffffffu);
    }
    let a_inf = ma == 0x7f800000u;
    let b_inf = mb == 0x7f800000u;
    let a_zero = ma == 0u;
    let b_zero = mb == 0u;
    if (a_zero || b_zero) {
        if (a_inf || b_inf) {
            return bitcast<f32>(0x7fffffffu);
        }
        return bitcast<f32>((ai ^ bi) & 0x80000000u);
    }
    if (a_inf || b_inf) {
        return bitcast<f32>(((ai ^ bi) & 0x80000000u) | 0x7f800000u);
    }
    return xm_mul_exact(a, b);
}

fn xm_add(a: f32, b: f32, z: u32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    if (((ai & 0x7f800000u) - 0x00800000u) < 0x7f000000u
        && ((bi & 0x7f800000u) - 0x00800000u) < 0x7f000000u) {
        let sb = bitcast<u32>(a + b) ^ z;
        if (((sb & 0x7f800000u) - 0x00800000u) < 0x7f000000u) {
            return bitcast<f32>(sb);
        }
        if ((ai ^ bi) == 0x80000000u) {
            return bitcast<f32>(0u);
        }
    }
    let ma = ai & 0x7fffffffu;
    let mb = bi & 0x7fffffffu;
    let a_zero = ma == 0u;
    let b_zero = mb == 0u;
    if (a_zero && b_zero) {
        return bitcast<f32>((ai & bi) & 0x80000000u);
    }
    if (a_zero) {
        if (mb > 0x7f800000u) {
            return bitcast<f32>(0x7fffffffu);
        }
        return b;
    }
    if (b_zero) {
        if (ma > 0x7f800000u) {
            return bitcast<f32>(0x7fffffffu);
        }
        return a;
    }
    if (ma > 0x7f800000u || mb > 0x7f800000u) {
        return bitcast<f32>(0x7fffffffu);
    }
    let a_inf = ma == 0x7f800000u;
    let b_inf = mb == 0x7f800000u;
    if (a_inf || b_inf) {
        if (a_inf && b_inf && ((ai ^ bi) & 0x80000000u) != 0u) {
            return bitcast<f32>(0x7fffffffu);
        }
        if (a_inf) {
            return a;
        }
        return b;
    }
    return xm_add_exact(a, b);
}

fn xm_sub(a: f32, b: f32, z: u32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    if (((ai & 0x7f800000u) - 0x00800000u) < 0x7f000000u
        && ((bi & 0x7f800000u) - 0x00800000u) < 0x7f000000u) {
        let sb = bitcast<u32>(a - b) ^ z;
        if (((sb & 0x7f800000u) - 0x00800000u) < 0x7f000000u) {
            return bitcast<f32>(sb);
        }
        if (ai == bi) {
            return bitcast<f32>(0u);
        }
    }
    let ma = ai & 0x7fffffffu;
    let mb = bi & 0x7fffffffu;
    let a_zero = ma == 0u;
    let b_zero = mb == 0u;
    if (a_zero && b_zero) {
        return bitcast<f32>((ai & (bi ^ 0x80000000u)) & 0x80000000u);
    }
    if (a_zero) {
        if (mb > 0x7f800000u) {
            return bitcast<f32>(0x7fffffffu);
        }
        return bitcast<f32>(bi ^ 0x80000000u);
    }
    if (b_zero) {
        if (ma > 0x7f800000u) {
            return bitcast<f32>(0x7fffffffu);
        }
        return a;
    }
    if (ma > 0x7f800000u || mb > 0x7f800000u) {
        return bitcast<f32>(0x7fffffffu);
    }
    let a_inf = ma == 0x7f800000u;
    let b_inf = mb == 0x7f800000u;
    if (a_inf || b_inf) {
        if (a_inf && b_inf) {
            if ((ai ^ bi) == 0u) {
                return bitcast<f32>(0x7fffffffu);
            }
            return a;
        }
        if (a_inf) {
            return a;
        }
        return bitcast<f32>(bi ^ 0x80000000u);
    }
    return xm_sub_exact(a, b);
}

// Corrected sqrt for positive finite normal inputs: yields a normal exponent
// window, seeds from native sqrt, adjusts the integer mantissa with exact
// residual checks, then restores the exact power-of-two scale. Falls back to
// integer emulation when the seed exponent is outside the window.
fn xm_sqrt_positive_normal_held(x: f32, z: u32) -> f32 {
    let bits = bitcast<u32>(x);
    let e_raw = (bits >> 23u) & 0xffu;
    let ma = (bits & 0x7fffffu) | 0x800000u;
    let odd = (e_raw & 1u) != 0u;
    let k = select(24u, 23u, odd);
    let n_bits = ((150u + k) << 23u) | (bits & 0x7fffffu);
    let sq_bits = bitcast<u32>(sqrt(bitcast<f32>(n_bits)));
    let sq_exp = (sq_bits >> 23u) & 0xffu;
    if (sq_exp != 150u) {
        return xm_sqrt_exact(x);
    }
    var s = (sq_bits & 0x7fffffu) | 0x800000u;
    var d = i32((ma << k) - s * s);
    let inc0 = d > i32(s << 1u);
    let inc_s0 = s;
    s = s + select(0u, 1u, inc0);
    d = d - select(0i, i32(inc_s0 << 1u) + 1i, inc0);
    let inc1 = d > i32(s << 1u);
    let inc_s1 = s;
    s = s + select(0u, 1u, inc1);
    d = d - select(0i, i32(inc_s1 << 1u) + 1i, inc1);
    let dec0 = d < 0i;
    let dec_s0 = s;
    s = s - select(0u, 1u, dec0);
    d = d + select(0i, i32(dec_s0 << 1u) - 1i, dec0);
    let dec1 = d < 0i;
    let dec_s1 = s;
    s = s - select(0u, 1u, dec1);
    d = d + select(0i, i32(dec_s1 << 1u) - 1i, dec1);
    if (d < 0i || d > i32(s << 1u)) {
        return xm_sqrt_exact(x);
    }
    s = s + select(0u, 1u, d > i32(s));
    var exp_field = (i32(e_raw) + select(126i, 127i, odd)) / 2i;
    if (s == 0x1000000u) {
        s = 0x800000u;
        exp_field = exp_field + 1i;
    }
    let out_bits = (u32(exp_field) << 23u) | (s & 0x7fffffu);
    return bitcast<f32>(out_bits);
}

// Exact sqrt: integer-corrected fast path for positive finite normals,
// integer exact fallback for subnormal/zero/negative/non-finite inputs.
fn xm_sqrt(x: f32, z: u32) -> f32 {
    let bits = bitcast<u32>(x);
    let exponent = (bits >> 23u) & 0xffu;
    if ((bits & 0x80000000u) == 0u && exponent != 0u && exponent != 0xffu) {
        return xm_sqrt_positive_normal_held(x, z);
    }
    return xm_sqrt_exact(x);
}

struct XmDivParts {
    sign: u32,
    mantissa: u32,
    exponent: i32,
};

// Normalize any finite binary32 value to a 24-bit integer mantissa and scale
// exponent, including subnormal inputs.
fn xm_div_parts(value: f32) -> XmDivParts {
    let bits = bitcast<u32>(value);
    let sign = bits >> 31u;
    let abs_bits = bits & 0x7fffffffu;
    let exp_field = (abs_bits >> 23u) & 0xffu;
    var mantissa = abs_bits & 0x007fffffu;
    var exponent = -149i;
    if (exp_field != 0u) {
        mantissa = mantissa | 0x800000u;
        exponent = i32(exp_field) - 150i;
    }
    if (mantissa == 0u) {
        return XmDivParts(sign, 0u, 0);
    }
    if ((mantissa & 0x800000u) == 0u) {
        let shift = 23u - firstLeadingBit(mantissa);
        mantissa = mantissa << shift;
        exponent = exponent - i32(shift);
    }
    return XmDivParts(sign, mantissa, exponent);
}

// Exact division: normalizes finite nonzero operands to 24-bit integer
// mantissas and seeds from a held native quotient of those mantissas. Two
// increment and two decrement corrections are accepted only when the result is
// a 24-bit quotient whose exact wide-product remainder lies in `[0, mb)`;
// otherwise `xm_div_exact` supplies the result. One RN-even rounding pass
// covers subnormal outputs and overflow. NaN uses canonical `0x7fffffff`.
fn xm_div(a: f32, b: f32, z: u32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    let sign = (ai ^ bi) >> 31u;
    let ea_raw = (ai >> 23u) & 0xffu;
    let eb_raw = (bi >> 23u) & 0xffu;
    let fa = ai & 0x007fffffu;
    let fb = bi & 0x007fffffu;
    if ((ea_raw == 0xffu && fa != 0u) || (eb_raw == 0xffu && fb != 0u)) {
        return bitcast<f32>(0x7fffffffu);
    }
    let a_inf = ea_raw == 0xffu;
    let b_inf = eb_raw == 0xffu;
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

    let pa = xm_div_parts(a);
    let pb = xm_div_parts(b);
    let ma = pa.mantissa;
    let mb = pb.mantissa;
    let target_shift = select(23u, 24u, ma < mb);
    let seed = xm_hold(f32(ma) / f32(mb), z);
    let seed_bits = bitcast<u32>(seed);
    let seed_exp = i32((seed_bits >> 23u) & 0xffu);
    let seed_mant = (seed_bits & 0x007fffffu) | 0x800000u;
    let shift = seed_exp - 150i + i32(target_shift);
    if (shift < -2i || shift > 2i) {
        return xm_div_exact(a, b);
    }
    var s = seed_mant;
    if (shift > 0i) {
        s = seed_mant << u32(shift);
    } else if (shift < 0i) {
        s = seed_mant >> u32(-shift);
    }
    let mb_signed = i32(mb);
    var rem = i32((ma << target_shift) - s * mb);
    let inc0 = rem >= mb_signed;
    s = s + select(0u, 1u, inc0);
    rem = rem - select(0i, mb_signed, inc0);
    let inc1 = rem >= mb_signed;
    s = s + select(0u, 1u, inc1);
    rem = rem - select(0i, mb_signed, inc1);
    let dec0 = rem < 0i;
    s = s - select(0u, 1u, dec0);
    rem = rem + select(0i, mb_signed, dec0);
    let dec1 = rem < 0i;
    s = s - select(0u, 1u, dec1);
    rem = rem + select(0i, mb_signed, dec1);

    if (s < 0x00800000u || s >= 0x01000000u
        || rem < 0i || rem >= mb_signed) {
        return xm_div_exact(a, b);
    }
    let num_lo = ma << target_shift;
    let num_hi = ma >> (32u - target_shift);
    let product = xm_mul_wide(s, mb);
    let rem_u = u32(rem);
    let diff_lo = num_lo - rem_u;
    let borrow = select(0u, 1u, num_lo < rem_u);
    let diff_hi = num_hi - borrow;
    if (product.x != diff_lo || product.y != diff_hi) {
        return xm_div_exact(a, b);
    }

    let eq_parts = pa.exponent - pb.exponent - i32(target_shift);
    let raw_exp = eq_parts + 150i;
    if (raw_exp <= 0i) {
        let k = -eq_parts - 149i;
        if (k >= 25i) {
            return bitcast<f32>(sign_mask);
        }
        let ku = u32(k);
        let trunc = s >> ku;
        let guard = ((s >> (ku - 1u)) & 1u) != 0u;
        var sticky = rem != 0i;
        if (ku > 1u) {
            let mask = (1u << (ku - 1u)) - 1u;
            sticky = sticky || ((s & mask) != 0u);
        }
        var n = trunc;
        if (guard && (sticky || ((n & 1u) != 0u))) {
            n = n + 1u;
        }
        if (n == 0u) {
            return bitcast<f32>(sign_mask);
        }
        if (n >= 0x00800000u) {
            return bitcast<f32>(sign_mask | 0x00800000u);
        }
        return bitcast<f32>(sign_mask | n);
    }
    if (raw_exp >= 255i) {
        return bitcast<f32>(sign_mask | 0x7f800000u);
    }
    let twice = u32(rem) << 1u;
    s = s + select(0u, 1u, twice > mb - (s & 1u));
    var out_exp = raw_exp;
    if (s == 0x1000000u) {
        s = 0x800000u;
        out_exp = out_exp + 1i;
    }
    if (out_exp >= 255i) {
        return bitcast<f32>(sign_mask | 0x7f800000u);
    }
    return bitcast<f32>(
        sign_mask | (u32(out_exp) << 23u) | (s & 0x007fffffu)
    );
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
    if (fraction == 0u) {
        return XmBinary32Parts(sign, 0u, -172);
    }
    let lead = firstLeadingBit(fraction);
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
        return 32u + firstLeadingBit(hi);
    }
    if (lo != 0u) {
        return firstLeadingBit(lo);
    }
    return 0u;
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
    let mb = i32(xm_highest_bit(lo, hi));
    let e_unbiased = mb + scale;
    var q = e_unbiased - 23i;
    if (q < -149i) {
        q = -149i;
    }
    var n = 0u;
    var guard = false;
    var sticky = residual_sticky;
    let sh_left = scale - q;
    if (sh_left >= 0) {
        n = lo << u32(sh_left);
    } else {
        let k = u32(-sh_left);
        let wide = vec2<u32>(lo, hi);
        n = xm_wide_shr(wide, k).x;
        guard = xm_wide_bit(wide, k - 1u);
        sticky = sticky || xm_wide_low_nonzero(wide, k - 1u);
    }
    if (guard && (sticky || ((n & 1u) != 0u))) {
        n = n + 1u;
    }
    let sign_bit = sign << 31u;
    if (e_unbiased < -126i) {
        if (n == 0u) {
            return sign_bit;
        }
        if (n >= 0x00800000u) {
            return sign_bit | 0x00800000u;
        }
        return sign_bit | n;
    }
    var biased = q + 150i;
    if (n == 0x01000000u) {
        n = n >> 1u;
        biased = biased + 1i;
    }
    if (biased >= 255i) {
        return sign_bit | 0x7f800000u;
    }
    return sign_bit | (u32(biased) << 23u) | (n & 0x007fffffu);
}

// Exact IEEE-754 binary32 fused multiply-add, round-to-nearest-even.
// Reproduces reference fused multiply-add / CPU `f32::mul_add` bit-for-bit
// for finite inputs;
// NaN results use canonical `0x7fffffff`.
fn xm_fma_exact(a: f32, b: f32, c: f32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    let ci = bitcast<u32>(c);
    let product_sign = (ai ^ bi) >> 31u;
    let c_zero = (ci & 0x7fffffffu) == 0u;
    let pa = xm_unpack_finite(ai);
    let pb = xm_unpack_finite(bi);
    let product = xm_mul_wide(pa.sig, pb.sig);
    var out_sign = product_sign;
    var out_lo = product.x;
    var out_hi = product.y;
    var out_scale = pa.exp + pb.exp;
    if ((out_hi & 0x8000u) == 0u) {
        out_hi = (out_hi << 1u) | (out_lo >> 31u);
        out_lo = out_lo << 1u;
        out_scale = out_scale - 1;
    }
    var out_sticky = false;
    if (!c_zero) {
        let pc = xm_unpack_finite(ci);
        let p_vec = vec2<u32>(out_lo, out_hi);
        let c_vec = vec2<u32>((pc.sig & 0xffu) << 24u, pc.sig >> 8u);
        let ec48 = pc.exp - 24;
        let delta = out_scale - ec48;
        if (delta == 0) {
            let sum = xm_signed_add(product_sign, p_vec, pc.sign, c_vec);
            out_sign = sum.sign;
            out_lo = sum.lo;
            out_hi = sum.hi;
        } else if (delta == 1) {
            let p2 = xm_wide_shl1(p_vec);
            let sum = xm_signed_add(product_sign, p2, pc.sign, c_vec);
            out_sign = sum.sign;
            out_lo = sum.lo;
            out_hi = sum.hi;
            out_scale = ec48;
        } else if (delta == -1) {
            let c2 = xm_wide_shl1(c_vec);
            let sum = xm_signed_add(product_sign, p_vec, pc.sign, c2);
            out_sign = sum.sign;
            out_lo = sum.lo;
            out_hi = sum.hi;
        } else {
            let p_higher = delta > 0;
            let larger = select(c_vec, p_vec, p_higher);
            let smaller = select(p_vec, c_vec, p_higher);
            let larger_sign = select(pc.sign, product_sign, p_higher);
            let smaller_sign = select(product_sign, pc.sign, p_higher);
            var shift_signed = -delta;
            if (p_higher) {
                shift_signed = delta;
            }
            let shifted = xm_wide_shr_sticky(smaller, u32(shift_signed));
            let s_int = vec2<u32>(shifted.x, shifted.y);
            out_sticky = shifted.z != 0u;
            out_sign = larger_sign;
            out_scale = select(ec48, out_scale, p_higher);
            if (larger_sign == smaller_sign) {
                let magnitude = xm_wide_add(larger, s_int);
                out_lo = magnitude.x;
                out_hi = magnitude.y;
            } else {
                var sub = s_int;
                if (out_sticky) {
                    sub = xm_wide_add(sub, vec2<u32>(1u, 0u));
                }
                let magnitude = xm_wide_sub(larger, sub);
                out_lo = magnitude.x;
                out_hi = magnitude.y;
            }
        }
    }
    return bitcast<f32>(
        xm_round_to_f32_bits(out_sign, out_lo, out_hi, out_scale, out_sticky)
    );
}

// Exact binary32 multiply for finite nonzero inputs (RN-even).
fn xm_mul_exact(a: f32, b: f32) -> f32 {
    let pa = xm_unpack_finite(bitcast<u32>(a));
    let pb = xm_unpack_finite(bitcast<u32>(b));
    let product = xm_mul_wide(pa.sig, pb.sig);
    return bitcast<f32>(
        xm_round_to_f32_bits(
            pa.sign ^ pb.sign,
            product.x,
            product.y,
            pa.exp + pb.exp,
            false
        )
    );
}

fn xm_add_bits(ai: u32, bi: u32) -> f32 {
    let pa = xm_unpack_finite(ai);
    let pb = xm_unpack_finite(bi);
    let a_vec = vec2<u32>((pa.sig & 0xffu) << 24u, pa.sig >> 8u);
    let b_vec = vec2<u32>((pb.sig & 0xffu) << 24u, pb.sig >> 8u);
    let sa = pa.exp - 24;
    let sb = pb.exp - 24;
    // Equal exponents still need a mantissa comparison so subtraction always
    // aligns the smaller magnitude against the larger one.
    let a_higher = sa > sb || (sa == sb && xm_wide_cmp(a_vec, b_vec) >= 0);
    let larger = select(b_vec, a_vec, a_higher);
    let smaller = select(a_vec, b_vec, a_higher);
    let larger_sign = select(pb.sign, pa.sign, a_higher);
    let smaller_sign = select(pa.sign, pb.sign, a_higher);
    let delta = select(sb - sa, sa - sb, a_higher);
    let shifted = xm_wide_shr_sticky(smaller, u32(delta));
    let s_int = vec2<u32>(shifted.x, shifted.y);
    let sticky = shifted.z != 0u;
    var sum = vec2<u32>(0u, 0u);
    if (larger_sign == smaller_sign) {
        sum = xm_wide_add(larger, s_int);
    } else {
        var sub = s_int;
        if (sticky) {
            sub = xm_wide_add(sub, vec2<u32>(1u, 0u));
        }
        sum = xm_wide_sub(larger, sub);
    }
    let scale = select(sb, sa, a_higher);
    return bitcast<f32>(
        xm_round_to_f32_bits(larger_sign, sum.x, sum.y, scale, sticky)
    );
}

fn xm_add_exact(a: f32, b: f32) -> f32 {
    return xm_add_bits(bitcast<u32>(a), bitcast<u32>(b));
}

fn xm_sub_exact(a: f32, b: f32) -> f32 {
    return xm_add_bits(bitcast<u32>(a), bitcast<u32>(b) ^ 0x80000000u);
}

// Floor of sqrt(N) for the 64-bit `N = (hi << 32) | lo`, valid when N < 2^53.
fn xm_isqrt64_lo(lo: u32, hi: u32) -> u32 {
    var rem = 0u;
    var root = 0u;
    let mb = xm_highest_bit(lo, hi);
    let pairs = (mb >> 1u) + 1u;
    for (var j = 0u; j < pairs; j = j + 1u) {
        let p = pairs - 1u - j;
        let shift = 2u * p;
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
        let lead = firstLeadingBit(fraction);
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
// Exact reciprocal-square-root approximation model matching
// `wgmesh_core::cu_math::rsqrtf`.
// ---------------------------------------------------------------------------

// Low three-degree terms of a 3-bit by 3-bit product.
fn xm_square15_low3(x: u32, y: u32) -> u32 {
    let x0 = x & 1u;
    let x1 = (x >> 1u) & 1u;
    let x2 = (x >> 2u) & 1u;
    let y0 = y & 1u;
    let y1 = (y >> 1u) & 1u;
    let y2 = (y >> 2u) & 1u;
    return x0 * y0
        + 2u * (x0 * y1 + x1 * y0)
        + 4u * (x0 * y2 + x1 * y1 + x2 * y0);
}

// Truncated 15-bit squarer used by the reciprocal-square-root quadratic
// interpolator: keeps only bit-pair products whose combined degree is at least 14.
fn xm_square15(v: u32) -> u32 {
    let low = v & 0x7fu;
    let high = v >> 7u;
    let a0 = low & 0x0fu;
    let a1 = (low >> 4u) & 0x07u;
    let b0 = high & 0x0fu;
    let b1 = (high >> 4u) & 0x07u;
    let low_part = a0 * b0
        + ((xm_square15_low3(a0, b1) + xm_square15_low3(a1, b0)) << 4u);
    let cross = low * high - low_part;
    let high14 = high * high + (cross >> 6u);
    return high14 >> 1u;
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
