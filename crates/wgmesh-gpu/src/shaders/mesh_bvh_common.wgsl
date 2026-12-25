// Shared WGSL declarations for the GPU LBVH build/query kernels.
//
// Concatenate this fragment after `mesh_exact_math.wgsl` and before an entry
// shader. The fragment declares no bindings: every entry shader must declare
// storage variables named `bvh_nodes: array<BvhNode>` and
// `bvh_triangles: array<BvhTriangle>` (read or read_write as the entry
// requires) for the traversal helpers below.
//
// Result-affecting normal-range query arithmetic uses held `xm_` operations
// whose runtime-zero barriers block reassociation and FMA contraction,
// matching IEEE-754 RN-even when operands and results are normal. The exact
// helpers below document their own non-normal and special-case guards.
// Traversal-only lower bounds and slab intervals use native arithmetic with
// conservative margins so adapter rounding differences can only visit extra
// nodes.
//
// The node member `aux` maps to the Rust `BvhNode.meta` field at byte offset
// 32 (48-byte layout); `meta` is a reserved keyword in naga 31, so WGSL uses
// `aux`. A node or leaf is empty iff `aux.z == 1 && aux.y == 0` (padded leaf)
// or `min.x > max.x` (canonical empty-AABB sentinel).

struct BvhNode {
    min: vec4<f32>,
    max: vec4<f32>,
    aux: vec4<u32>,
};

struct BvhTriangle {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    face: vec4<u32>,
};

const BVH_LEAF_SIZE: u32 = 4u;
const BVH_MAX_STACK: u32 = 64u;
const BVH_RAY_MISS_T: f32 = 1.0e6;
const BVH_PRUNE_REL_SLACK: f32 = 1.0e-5;
const BVH_PRUNE_ABS_SLACK: f32 = 1.0e-9;

// Query arithmetic uses held operations: the runtime-zero barrier blocks
// reassociation and FMA contraction, matching IEEE-754 RN-even for normal
// inputs and normal results. Conservative traversal tests below use native
// add/sub with margins chosen so their rounding differences can only keep
// extra nodes.
fn bvh_mul(a: f32, b: f32, z: u32) -> f32 {
    return xm_hmul(a, b, z);
}

fn bvh_add(a: f32, b: f32, z: u32) -> f32 {
    return xm_hadd(a, b, z);
}

fn bvh_sub(a: f32, b: f32, z: u32) -> f32 {
    return xm_hsub(a, b, z);
}

fn bvh_finite(value: f32) -> bool {
    return xm_is_finite(value);
}

fn bvh_add3(a: vec3<f32>, b: vec3<f32>, z: u32) -> vec3<f32> {
    return vec3<f32>(
        bvh_add(a.x, b.x, z),
        bvh_add(a.y, b.y, z),
        bvh_add(a.z, b.z, z)
    );
}

fn bvh_sub3(a: vec3<f32>, b: vec3<f32>, z: u32) -> vec3<f32> {
    return vec3<f32>(
        bvh_sub(a.x, b.x, z),
        bvh_sub(a.y, b.y, z),
        bvh_sub(a.z, b.z, z)
    );
}

fn bvh_scale3(v: vec3<f32>, factor: f32, z: u32) -> vec3<f32> {
    return vec3<f32>(
        bvh_mul(v.x, factor, z),
        bvh_mul(v.y, factor, z),
        bvh_mul(v.z, factor, z)
    );
}

// Non-fused dot product matching the CPU reference order
// `(a.x*b.x + a.y*b.y) + a.z*b.z`.
fn bvh_dot3(a: vec3<f32>, b: vec3<f32>, z: u32) -> f32 {
    let p0 = bvh_mul(a.x, b.x, z);
    let p1 = bvh_mul(a.y, b.y, z);
    let p2 = bvh_mul(a.z, b.z, z);
    return bvh_add(bvh_add(p0, p1, z), p2, z);
}

fn bvh_cross3(a: vec3<f32>, b: vec3<f32>, z: u32) -> vec3<f32> {
    return vec3<f32>(
        bvh_sub(bvh_mul(a.y, b.z, z), bvh_mul(a.z, b.y, z), z),
        bvh_sub(bvh_mul(a.z, b.x, z), bvh_mul(a.x, b.z, z), z),
        bvh_sub(bvh_mul(a.x, b.y, z), bvh_mul(a.y, b.x, z), z)
    );
}

fn bvh_dist_sq(a: vec3<f32>, b: vec3<f32>, z: u32) -> f32 {
    let d = bvh_sub3(a, b, z);
    return bvh_dot3(d, d, z);
}

// Exact binary32 division matching the CPU RN-even result. Operands are
// normalized to 24-bit integer mantissas; a held native quotient of those
// mantissas (always in [0.5, 2]) seeds an integer remainder correction.
// Four fixed correction steps absorb native rounding error, then the result is
// rounded once at the destination precision, including subnormal outputs and
// exponent overflow. This avoids adapter-specific full-exponent division and
// avoids inlining the shared integer exact-math fallback at every query site.
fn bvh_div(a: f32, b: f32, z: u32) -> f32 {
    let ai = bitcast<u32>(a);
    let bi = bitcast<u32>(b);
    let sign = (ai ^ bi) >> 31u;
    let ea_raw = (ai >> 23u) & 0xffu;
    let eb_raw = (bi >> 23u) & 0xffu;
    let fa = ai & 0x007fffffu;
    let fb = bi & 0x007fffffu;
    if ((ea_raw == 0xffu && fa != 0u)
        || (eb_raw == 0xffu && fb != 0u)) {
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

    let pa = bvh_slab_parts(a);
    let pb = bvh_slab_parts(b);
    let ma = pa.mantissa;
    let mb = pb.mantissa;
    let lt = ma < mb;
    let target_shift = select(23u, 24u, lt);
    let seed = xm_hold(f32(ma) / f32(mb), z);
    let seed_bits = bitcast<u32>(seed);
    let seed_exp = i32((seed_bits >> 23u) & 0xffu);
    let seed_mant = (seed_bits & 0x007fffffu) | 0x800000u;
    let shift = seed_exp - 150i + i32(target_shift);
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

// Correctly-rounded binary32 sqrt (RN-even, canonical NaN) using the same
// normalized 24-bit mantissa representation as `bvh_div`. Native sqrt seeds an
// integer residual correction in a normal exponent window, keeping the kernel
// compact; non-finite and negative inputs short-circuit, and unusual seed
// failures use an integer fallback loop.
fn bvh_sqrt(x: f32, z: u32) -> f32 {
    let bits = bitcast<u32>(x);
    let sign = bits >> 31u;
    let mag = bits & 0x7fffffffu;
    if (mag == 0u) {
        return bitcast<f32>(bits);
    }
    let raw_exp = (mag >> 23u) & 0xffu;
    let frac = mag & 0x007fffffu;
    if (raw_exp == 0xffu) {
        if (frac != 0u || sign != 0u) {
            return bitcast<f32>(0x7fffffffu);
        }
        return bitcast<f32>(0x7f800000u);
    }
    if (sign != 0u) {
        return bitcast<f32>(0x7fffffffu);
    }
    let parts = bvh_slab_parts(x);
    let m = parts.mantissa;
    let e = parts.exponent;
    let parity = e & 1;
    let k = u32(24 - parity);
    let n_bits = ((150u + k) << 23u) | (m & 0x007fffffu);
    let sq_bits = bitcast<u32>(sqrt(bitcast<f32>(n_bits)));
    let sq_exp = (sq_bits >> 23u) & 0xffu;
    var s = (sq_bits & 0x007fffffu) | 0x800000u;
    if (sq_exp == 151u) {
        s = s << 1u;
    } else if (sq_exp != 150u) {
        return bvh_sqrt_integer(m, k, e, parity);
    }
    var d = i32((m << k) - s * s);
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
        return bvh_sqrt_integer(m, k, e, parity);
    }
    s = s + select(0u, 1u, d > i32(s));
    var exp_field = (e + parity) / 2i + 138i;
    if (s == 0x1000000u) {
        s = 0x800000u;
        exp_field = exp_field + 1i;
    }
    return bitcast<f32>(
        (u32(exp_field) << 23u) | (s & 0x007fffffu)
    );
}

// Exact integer sqrt for the `bvh_sqrt` fallback path: `m` is a normalized
// 24-bit mantissa and `k` is 23 or 24, so `N = m * 2^k < 2^48`.
fn bvh_sqrt_integer(m: u32, k: u32, e: i32, parity: i32) -> f32 {
    let hi = m >> (32u - k);
    let lo = m << k;
    var rem = 0u;
    var root = 0u;
    for (var i = 0u; i < 24u; i = i + 1u) {
        let shift = 46u - 2u * i;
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
    if (rem > root) {
        root = root + 1u;
    }
    var exp_field = (e + parity) / 2i + 138i;
    if (root == 0x1000000u) {
        root = 0x800000u;
        exp_field = exp_field + 1i;
    }
    return bitcast<f32>(
        (u32(exp_field) << 23u) | (root & 0x007fffffu)
    );
}

fn bvh_reciprocal(b: f32, z: u32) -> f32 {
    return bvh_div(1.0, b, z);
}

fn safe_reciprocal(den: f32, z: u32) -> f32 {
    let eps = 1.0e-6;
    if (xm_babs(den) < eps) {
        let quotient = bvh_reciprocal(eps, z);
        if (den <= 0.0) {
            return xm_bneg(quotient);
        }
        return quotient;
    }
    return bvh_reciprocal(den, z);
}

// Squared distance from `point` to the closed box [bmin, bmax], accumulated in
// x, y, z order to match the CPU reference.
fn aabb_distance_sq(
    point: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    z: u32,
) -> f32 {
    var distance_sq = 0.0;
    if (point.x < bmin.x) {
        let offset = bvh_sub(bmin.x, point.x, z);
        distance_sq = bvh_add(distance_sq, bvh_mul(offset, offset, z), z);
    } else if (point.x > bmax.x) {
        let offset = bvh_sub(point.x, bmax.x, z);
        distance_sq = bvh_add(distance_sq, bvh_mul(offset, offset, z), z);
    }
    if (point.y < bmin.y) {
        let offset = bvh_sub(bmin.y, point.y, z);
        distance_sq = bvh_add(distance_sq, bvh_mul(offset, offset, z), z);
    } else if (point.y > bmax.y) {
        let offset = bvh_sub(point.y, bmax.y, z);
        distance_sq = bvh_add(distance_sq, bvh_mul(offset, offset, z), z);
    }
    if (point.z < bmin.z) {
        let offset = bvh_sub(bmin.z, point.z, z);
        distance_sq = bvh_add(distance_sq, bvh_mul(offset, offset, z), z);
    } else if (point.z > bmax.z) {
        let offset = bvh_sub(point.z, bmax.z, z);
        distance_sq = bvh_add(distance_sq, bvh_mul(offset, offset, z), z);
    }
    return distance_sq;
}

fn bvh_node_is_empty(node_min: vec4<f32>, node_max: vec4<f32>, aux: vec4<u32>) -> bool {
    return (aux.z == 1u && aux.y == 0u) || node_min.x > node_max.x;
}

// Conservative slab interval test used by ray traversal. Normal-operand axes
// use native division in the tested fast range; non-normal operands use the
// integer-normalized fallback below. Entry/exit pruning through
// `bvh_clear_above` applies relative and absolute margins far above adapter
// rounding differences, so boxes are only discarded or pruned when the
// decision is unambiguous. Triangle and distance arithmetic stays exact, and
// the traversal result is order independent, so accepting additional boxes
// never changes the final hit.
struct BvhSlab {
    valid: bool,
    entry: f32,
};

const BVH_SLAB_REL_MARGIN: f32 = 1.0e-5;
const BVH_SLAB_ABS_MARGIN: f32 = 1.0e-6;

fn bvh_slab_is_normal(value: f32) -> bool {
    let exponent = (bitcast<u32>(value) >> 23u) & 0xffu;
    return exponent >= 1u && exponent <= 254u;
}

fn bvh_slab_sub(a: f32, b: f32) -> f32 {
    return a - b;
}

fn bvh_slab_margin(value: f32) -> f32 {
    let magnitude = xm_babs(value);
    return magnitude * BVH_SLAB_REL_MARGIN + BVH_SLAB_ABS_MARGIN;
}

struct BvhSlabParts {
    sign: u32,
    mantissa: u32,
    exponent: i32,
}

// Normalize a finite binary32 value to `sign * mantissa * 2^exponent` with a
// 24-bit mantissa. Subnormal inputs normalize without floating-point
// operations so flush-to-zero adapters keep their magnitude.
fn bvh_slab_parts(value: f32) -> BvhSlabParts {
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
        return BvhSlabParts(sign, 0u, 0);
    }
    if ((mantissa & 0x800000u) == 0u) {
        let shift = 23u - firstLeadingBit(mantissa);
        mantissa = mantissa << shift;
        exponent = exponent - i32(shift);
    }
    return BvhSlabParts(sign, mantissa, exponent);
}

fn bvh_slab_normalize_diff(diff: i32, scale_exp: i32) -> BvhSlabParts {
    if (diff == 0i) {
        return BvhSlabParts(0u, 0u, 0);
    }
    let sign = select(0u, 1u, diff < 0i);
    var magnitude = u32(select(diff, -diff, diff < 0i));
    let top = firstLeadingBit(magnitude);
    if (top > 23u) {
        magnitude = magnitude >> (top - 23u);
    } else {
        magnitude = magnitude << (23u - top);
    }
    let exponent = scale_exp + i32(top) - 23i;
    return BvhSlabParts(sign, magnitude, exponent);
}

// Approximate `a - b` normalized to 24 bits using integer alignment. Close
// exponents align exactly; distant exponents retain five fractional bits,
// which keeps the rounding error far below the slab comparison margin.
fn bvh_slab_sub_parts(a: BvhSlabParts, b: BvhSlabParts) -> BvhSlabParts {
    if (a.mantissa == 0u) {
        if (b.mantissa == 0u) {
            return BvhSlabParts(0u, 0u, 0);
        }
        return BvhSlabParts(b.sign ^ 1u, b.mantissa, b.exponent);
    }
    if (b.mantissa == 0u) {
        return a;
    }
    let diff = a.exponent - b.exponent;
    if (diff >= -1i && diff <= 1i) {
        var ma = a.mantissa;
        var mb = b.mantissa;
        var emin = a.exponent;
        if (diff == 1i) {
            ma = ma << 1u;
            emin = b.exponent;
        } else if (diff == -1i) {
            mb = mb << 1u;
            emin = a.exponent;
        }
        let sa = select(1i, -1i, a.sign != 0u);
        let sb = select(1i, -1i, b.sign != 0u);
        let integer_diff = sa * i32(ma) - sb * i32(mb);
        return bvh_slab_normalize_diff(integer_diff, emin);
    }
    let max_exp = max(a.exponent, b.exponent);
    let shift_a = 5i + (a.exponent - max_exp);
    let shift_b = 5i + (b.exponent - max_exp);
    var ua = a.mantissa;
    if (shift_a >= 0i) {
        ua = a.mantissa << u32(shift_a);
    } else if (shift_a > -32i) {
        ua = a.mantissa >> u32(-shift_a);
    } else {
        ua = 0u;
    }
    var ub = b.mantissa;
    if (shift_b >= 0i) {
        ub = b.mantissa << u32(shift_b);
    } else if (shift_b > -32i) {
        ub = b.mantissa >> u32(-shift_b);
    } else {
        ub = 0u;
    }
    let sa = select(1i, -1i, a.sign != 0u);
    let sb = select(1i, -1i, b.sign != 0u);
    let integer_diff = sa * i32(ua) - sb * i32(ub);
    return bvh_slab_normalize_diff(integer_diff, max_exp - 5i);
}

fn bvh_slab_ratio_parts(num: BvhSlabParts, den: BvhSlabParts) -> f32 {
    let sign = num.sign ^ den.sign;
    if (num.mantissa == 0u) {
        return bitcast<f32>(sign << 31u);
    }
    if (den.mantissa == 0u) {
        return bitcast<f32>((sign << 31u) | 0x7f800000u);
    }
    let quotient = f32(num.mantissa) / f32(den.mantissa);
    let q_bits = bitcast<u32>(quotient);
    let q_exp = (q_bits >> 23u) & 0xffu;
    let out_exp = i32(q_exp) + num.exponent - den.exponent;
    if (out_exp <= 0i) {
        return bitcast<f32>(sign << 31u);
    }
    if (out_exp >= 255i) {
        return bitcast<f32>((sign << 31u) | 0x7f800000u);
    }
    return bitcast<f32>(
        (sign << 31u) | (u32(out_exp) << 23u) | (q_bits & 0x007fffffu)
    );
}

// Per-axis fallback for non-normal operands. It normalizes operands with
// integer bit operations and derives the quotient from a normal-range
// mantissa division, so subnormal directions and bounds survive flush-to-zero
// adapters and cannot produce a false `+inf` entry.
fn bvh_slab_pair_nonnormal(
    lo: f32,
    hi: f32,
    origin: f32,
    direction: f32,
) -> vec2<f32> {
    let origin_parts = bvh_slab_parts(origin);
    let direction_parts = bvh_slab_parts(direction);
    let near_parts = bvh_slab_sub_parts(
        bvh_slab_parts(lo), origin_parts
    );
    let far_parts = bvh_slab_sub_parts(
        bvh_slab_parts(hi), origin_parts
    );
    return vec2<f32>(
        bvh_slab_ratio_parts(near_parts, direction_parts),
        bvh_slab_ratio_parts(far_parts, direction_parts)
    );
}

// True only when `a` is provably above `b` despite the per-value margin.
// Positive infinity is clearly above every value except positive infinity and
// NaN; non-finite values otherwise stay conservative.
fn bvh_clear_above(a: f32, b: f32, z: u32) -> bool {
    if (xm_is_nan(a) || xm_is_nan(b)) {
        return false;
    }
    let positive_inf = 0x7f800000u;
    let negative_inf = 0xff800000u;
    let ab = bitcast<u32>(a);
    let bb = bitcast<u32>(b);
    if (ab == positive_inf) {
        return bb != positive_inf;
    }
    if (ab == negative_inf) {
        return false;
    }
    if (bb == negative_inf) {
        return true;
    }
    if (bb == positive_inf) {
        return false;
    }
    let limit = b + bvh_slab_margin(b) + bvh_slab_margin(a);
    return a > limit;
}

fn bvh_slab_operand_fast(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    let exponent = (bits >> 23u) & 0xffu;
    return (exponent >= 1u && exponent <= 254u)
        || (bits & 0x7fffffffu) == 0u;
}
fn bvh_slab_direction_fast(value: f32) -> bool {
    let abs_bits = bitcast<u32>(value) & 0x7fffffffu;
    if (abs_bits == 0u) {
        return true;
    }
    let exponent = (abs_bits >> 23u) & 0xffu;
    return exponent >= 32u && exponent <= 254u;
}

fn bvh_slab_entry_slow(
    origin: vec3<f32>,
    direction: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    z: u32,
) -> BvhSlab {
    let inf = bitcast<f32>(0x7f800000u);
    var tmin = -inf;
    var tmax = inf;
    let axes = array<vec4<f32>, 3>(
        vec4<f32>(bmin.x, bmax.x, origin.x, direction.x),
        vec4<f32>(bmin.y, bmax.y, origin.y, direction.y),
        vec4<f32>(bmin.z, bmax.z, origin.z, direction.z)
    );
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let values = axes[axis];
        let lo = values.x;
        let hi = values.y;
        let origin_axis = values.z;
        let direction_axis = values.w;
        if ((bitcast<u32>(direction_axis) & 0x7fffffffu) == 0u) {
            if (origin_axis < lo || origin_axis > hi) {
                return BvhSlab(false, inf);
            }
        } else {
            let bounds = bvh_slab_pair_nonnormal(
                lo, hi, origin_axis, direction_axis
            );
            let near = min(bounds.x, bounds.y);
            let far = max(bounds.x, bounds.y);
            if (near > tmin) {
                tmin = near;
            }
            if (far < tmax) {
                tmax = far;
            }
        }
    }
    if (bvh_clear_above(tmin, tmax, z)) {
        return BvhSlab(false, inf);
    }
    if (bvh_finite(tmax) && tmax < 0.0
        && bvh_clear_above(xm_bneg(tmax), 0.0, z)) {
        return BvhSlab(false, inf);
    }
    return BvhSlab(true, tmin);
}

fn ray_slab_entry(
    origin: vec3<f32>,
    direction: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    z: u32,
) -> BvhSlab {
    let inf = bitcast<f32>(0x7f800000u);
    if (bmin.x > bmax.x || bmin.y > bmax.y || bmin.z > bmax.z) {
        return BvhSlab(false, inf);
    }
    let fast_operands = bvh_slab_operand_fast(bmin.x)
        && bvh_slab_operand_fast(bmax.x)
        && bvh_slab_operand_fast(origin.x)
        && bvh_slab_operand_fast(bmin.y)
        && bvh_slab_operand_fast(bmax.y)
        && bvh_slab_operand_fast(origin.y)
        && bvh_slab_operand_fast(bmin.z)
        && bvh_slab_operand_fast(bmax.z)
        && bvh_slab_operand_fast(origin.z)
        && bvh_slab_direction_fast(direction.x)
        && bvh_slab_direction_fast(direction.y)
        && bvh_slab_direction_fast(direction.z);
    if (!fast_operands) {
        return bvh_slab_entry_slow(origin, direction, bmin, bmax, z);
    }
    var tmin = -inf;
    var tmax = inf;
    if (direction.x == 0.0) {
        if (origin.x < bmin.x || origin.x > bmax.x) {
            return BvhSlab(false, inf);
        }
    } else {
        let first = (bmin.x - origin.x) / direction.x;
        let second = (bmax.x - origin.x) / direction.x;
        let near = min(first, second);
        let far = max(first, second);
        if (near > tmin) {
            tmin = near;
        }
        if (far < tmax) {
            tmax = far;
        }
    }
    if (direction.y == 0.0) {
        if (origin.y < bmin.y || origin.y > bmax.y) {
            return BvhSlab(false, inf);
        }
    } else {
        let first = (bmin.y - origin.y) / direction.y;
        let second = (bmax.y - origin.y) / direction.y;
        let near = min(first, second);
        let far = max(first, second);
        if (near > tmin) {
            tmin = near;
        }
        if (far < tmax) {
            tmax = far;
        }
    }
    if (direction.z == 0.0) {
        if (origin.z < bmin.z || origin.z > bmax.z) {
            return BvhSlab(false, inf);
        }
    } else {
        let first = (bmin.z - origin.z) / direction.z;
        let second = (bmax.z - origin.z) / direction.z;
        let near = min(first, second);
        let far = max(first, second);
        if (near > tmin) {
            tmin = near;
        }
        if (far < tmax) {
            tmax = far;
        }
    }
    if (bvh_clear_above(tmin, tmax, z)) {
        return BvhSlab(false, inf);
    }
    if (bvh_finite(tmax) && tmax < 0.0
        && bvh_clear_above(xm_bneg(tmax), 0.0, z)) {
        return BvhSlab(false, inf);
    }
    return BvhSlab(true, tmin);
}

// Two-sided Möller intersection in the reference branch and arithmetic order.
// Returns the hit distance or BVH_RAY_MISS_T (1e6) when the barycentric and t
// predicates reject.
fn ray_triangle_t(
    origin: vec3<f32>,
    direction: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    z: u32,
) -> f32 {
    let v1v0 = bvh_sub3(b, a, z);
    let v2v0 = bvh_sub3(c, a, z);
    let rov0 = bvh_sub3(origin, a, z);
    let n = bvh_cross3(v1v0, v2v0, z);
    let q = bvh_cross3(rov0, direction, z);
    let d = safe_reciprocal(bvh_dot3(direction, n, z), z);
    let u = bvh_mul(d, xm_bneg(bvh_dot3(q, v2v0, z)), z);
    let v = bvh_mul(d, bvh_dot3(q, v1v0, z), z);
    let t = bvh_mul(d, xm_bneg(bvh_dot3(n, rov0, z)), z);
    if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0
        && bvh_add(u, v, z) <= 1.0 && t >= 0.0) {
        return t;
    }
    return BVH_RAY_MISS_T;
}

struct BvhClosestPoint {
    position: vec3<f32>,
    uvw: vec3<f32>,
    dist_sq: f32,
};

struct BvhEdgeCandidate {
    position: vec3<f32>,
    uvw: vec3<f32>,
};

fn bvh_interp_axis(uvw: vec3<f32>, a: f32, b: f32, c: f32, z: u32) -> f32 {
    let partial = bvh_add(bvh_mul(uvw.x, a, z), bvh_mul(uvw.y, b, z), z);
    return bvh_add(partial, bvh_mul(uvw.z, c, z), z);
}

fn bvh_finish_closest(
    point: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    uvw: vec3<f32>,
    z: u32,
) -> BvhClosestPoint {
    let position = vec3<f32>(
        bvh_interp_axis(uvw, a.x, b.x, c.x, z),
        bvh_interp_axis(uvw, a.y, b.y, c.y, z),
        bvh_interp_axis(uvw, a.z, b.z, c.z, z)
    );
    return BvhClosestPoint(position, uvw, bvh_dist_sq(point, position, z));
}

fn bvh_clamp_unit(value: f32) -> f32 {
    if (value < 0.0) {
        return 0.0;
    }
    if (value > 1.0) {
        return 1.0;
    }
    return value;
}

fn bvh_edge_candidate(
    point: vec3<f32>,
    start: vec3<f32>,
    end: vec3<f32>,
    start_uvw: vec3<f32>,
    end_uvw: vec3<f32>,
    z: u32,
) -> BvhEdgeCandidate {
    let direction = bvh_sub3(end, start, z);
    let length_sq = bvh_dot3(direction, direction, z);
    var t = 0.0;
    if (length_sq > 0.0) {
        let numerator = bvh_dot3(bvh_sub3(point, start, z), direction, z);
        t = bvh_clamp_unit(bvh_div(numerator, length_sq, z));
    }
    let position = bvh_add3(start, bvh_scale3(direction, t, z), z);
    let uvw = vec3<f32>(
        bvh_add(
            start_uvw.x,
            bvh_mul(bvh_sub(end_uvw.x, start_uvw.x, z), t, z),
            z
        ),
        bvh_add(
            start_uvw.y,
            bvh_mul(bvh_sub(end_uvw.y, start_uvw.y, z), t, z),
            z
        ),
        bvh_add(
            start_uvw.z,
            bvh_mul(bvh_sub(end_uvw.z, start_uvw.z, z), t, z),
            z
        )
    );
    return BvhEdgeCandidate(position, uvw);
}

fn bvh_degenerate_uvw(
    point: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    z: u32,
) -> vec3<f32> {
    var best_uvw = vec3<f32>(0.0, 0.0, 0.0);
    var best_dist = 0.0;
    let edge_limit = 3u + select(1u, 0u, z == 0u);
    var edge = 0u;
    loop {
        if (edge >= edge_limit) {
            break;
        }
        var start = a;
        var end = b;
        var start_uvw = vec3<f32>(1.0, 0.0, 0.0);
        var end_uvw = vec3<f32>(0.0, 1.0, 0.0);
        if (edge == 1u) {
            start = b;
            end = c;
            start_uvw = vec3<f32>(0.0, 1.0, 0.0);
            end_uvw = vec3<f32>(0.0, 0.0, 1.0);
        } else if (edge >= 2u) {
            start = c;
            end = a;
            start_uvw = vec3<f32>(0.0, 0.0, 1.0);
            end_uvw = vec3<f32>(1.0, 0.0, 0.0);
        }
        let cand = bvh_edge_candidate(
            point, start, end, start_uvw, end_uvw, z
        );
        let dist = bvh_dist_sq(point, cand.position, z);
        if (edge == 0u || dist < best_dist) {
            best_uvw = cand.uvw;
            best_dist = dist;
        }
        edge = edge + 1u;
    }
    return best_uvw;
}

// Closest point on triangle (a, b, c) using the Ericson region algorithm in
// the same branch/arithmetic order as the CPU `triangle_uvw`.
fn closest_point_on_triangle(
    point: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    z: u32,
) -> BvhClosestPoint {
    let ab = bvh_sub3(b, a, z);
    let ac = bvh_sub3(c, a, z);
    let ap = bvh_sub3(point, a, z);
    let d1 = bvh_dot3(ab, ap, z);
    let d2 = bvh_dot3(ac, ap, z);
    var kind = 0u;
    var num = 0.0;
    var den = 1.0;
    var face_vb = 0.0;
    var face_vc = 0.0;
    if (d1 <= 0.0 && d2 <= 0.0) {
        kind = 6u;
    } else {
        let bp = bvh_sub3(point, b, z);
        let d3 = bvh_dot3(ab, bp, z);
        let d4 = bvh_dot3(ac, bp, z);
        if (d3 >= 0.0 && d4 <= d3) {
            kind = 7u;
        } else {
            let vc = bvh_sub(bvh_mul(d1, d4, z), bvh_mul(d3, d2, z), z);
            if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
                kind = 1u;
                num = d1;
                den = bvh_sub(d1, d3, z);
            } else {
                let cp = bvh_sub3(point, c, z);
                let d5 = bvh_dot3(ab, cp, z);
                let d6 = bvh_dot3(ac, cp, z);
                if (d6 >= 0.0 && d5 <= d6) {
                    kind = 8u;
                } else {
                    let vb = bvh_sub(bvh_mul(d5, d2, z), bvh_mul(d1, d6, z), z);
                    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
                        kind = 2u;
                        num = d2;
                        den = bvh_sub(d2, d6, z);
                    } else {
                        let va = bvh_sub(
                            bvh_mul(d3, d6, z), bvh_mul(d5, d4, z), z
                        );
                        let d4d3 = bvh_sub(d4, d3, z);
                        let d5d6 = bvh_sub(d5, d6, z);
                        if (va <= 0.0 && d4d3 >= 0.0 && d5d6 >= 0.0) {
                            kind = 3u;
                            num = d4d3;
                            den = bvh_add(d4d3, d5d6, z);
                        } else {
                            let denominator = bvh_add(
                                bvh_add(va, vb, z), vc, z
                            );
                            if (denominator > 0.0
                                && bvh_finite(denominator)) {
                                kind = 4u;
                                num = 1.0;
                                den = denominator;
                                face_vb = vb;
                                face_vc = vc;
                            } else {
                                kind = 5u;
                            }
                        }
                    }
                }
            }
        }
    }

    var ratio = 0.0;
    if (kind == 4u
        || ((kind == 1u || kind == 2u || kind == 3u) && den != 0.0)) {
        ratio = bvh_div(num, den, z);
    }

    var uvw = vec3<f32>(0.0, 0.0, 0.0);
    if (kind == 1u) {
        uvw = vec3<f32>(bvh_sub(1.0, ratio, z), ratio, 0.0);
    } else if (kind == 2u) {
        uvw = vec3<f32>(bvh_sub(1.0, ratio, z), 0.0, ratio);
    } else if (kind == 3u) {
        uvw = vec3<f32>(0.0, bvh_sub(1.0, ratio, z), ratio);
    } else if (kind == 4u) {
        let v = bvh_mul(face_vb, ratio, z);
        let w = bvh_mul(face_vc, ratio, z);
        uvw = vec3<f32>(bvh_sub(bvh_sub(1.0, v, z), w, z), v, w);
    } else if (kind == 5u) {
        uvw = bvh_degenerate_uvw(point, a, b, c, z);
    } else if (kind == 6u) {
        uvw = vec3<f32>(1.0, 0.0, 0.0);
    } else if (kind == 7u) {
        uvw = vec3<f32>(0.0, 1.0, 0.0);
    } else {
        uvw = vec3<f32>(0.0, 0.0, 1.0);
    }
    return bvh_finish_closest(point, a, b, c, uvw, z);
}

struct BvhClosestHit {
    dist_sq: f32,
    face_id: u32,
    uvw: vec3<f32>,
    position: vec3<f32>,
};

fn bvh_prune_limit(best_dist_sq: f32) -> f32 {
    return best_dist_sq * (1.0 + BVH_PRUNE_REL_SLACK)
        + BVH_PRUNE_ABS_SLACK;
}

// Fast lower bound for traversal pruning only. Rounding may differ from the
// squared-distance query by a few ULP, far below the prune slack.
fn bvh_aabb_distance_sq_fast(
    point: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
) -> f32 {
    let delta = max(
        max(bmin - point, point - bmax),
        vec3<f32>(0.0, 0.0, 0.0)
    );
    return delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
}

// Lower bound on the squared distance from `point` to a triangle's AABB,
// used to skip leaf triangles that cannot beat the current best distance.
fn bvh_triangle_aabb_distance_sq(point: vec3<f32>, tri: BvhTriangle) -> f32 {
    let min_corner = min(min(tri.a.xyz, tri.b.xyz), tri.c.xyz);
    let max_corner = max(max(tri.a.xyz, tri.b.xyz), tri.c.xyz);
    let delta = max(
        max(min_corner - point, point - max_corner),
        vec3<f32>(0.0, 0.0, 0.0)
    );
    return delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
}

// Closest-hit traversal over the module-scope `bvh_nodes` and
// `bvh_triangles` arrays. Before a hit is known children are pushed right then
// left (left pops first); afterwards the nearer child is popped first, with
// ties keeping the earlier push order. Triangles are visited in leaf order,
// equal squared distances choose the lower original face id, and node pruning
// uses the conservative limit `best_dist_sq * (1 + 1e-5) + 1e-9` (prune only
// when `dbb > limit`), so ordering changes cannot alter the selected hit.
fn bvh_closest_hit(point: vec3<f32>, z: u32) -> BvhClosestHit {
    var stack: array<u32, 64>;
    var sp = 0u;
    stack[0] = 0u;
    sp = 1u;

    let inf = bitcast<f32>(0x7f800000u);
    var best_dist_sq = inf;
    var best_face_id = 0xffffffffu;
    var best_uvw = vec3<f32>(0.0, 0.0, 0.0);
    var best_position = vec3<f32>(0.0, 0.0, 0.0);

    loop {
        if (sp == 0u) {
            break;
        }
        sp = sp - 1u;
        let node_index = stack[sp];
        let node = bvh_nodes[node_index];
        if (bvh_node_is_empty(node.min, node.max, node.aux)) {
            continue;
        }
        let dbb = bvh_aabb_distance_sq_fast(point, node.min.xyz, node.max.xyz);
        if (dbb > bvh_prune_limit(best_dist_sq)) {
            continue;
        }

        if (node.aux.z == 1u) {
            let start = node.aux.x;
            let count = node.aux.y;
            let tri_count = arrayLength(&bvh_triangles);
            var k = 0u;
            loop {
                if (k >= count) {
                    break;
                }
                let tri_index = start + k;
                if (tri_index < tri_count) {
                    let tri = bvh_triangles[tri_index];
                    let face_id = tri.face.x;
                    let skip = best_face_id != 0xffffffffu
                        && bvh_triangle_aabb_distance_sq(point, tri)
                            > bvh_prune_limit(best_dist_sq);
                    if (!skip) {
                        let hit = closest_point_on_triangle(
                            point, tri.a.xyz, tri.b.xyz, tri.c.xyz, z
                        );
                        if (hit.dist_sq < best_dist_sq
                            || (hit.dist_sq == best_dist_sq && face_id < best_face_id)) {
                            best_dist_sq = hit.dist_sq;
                            best_face_id = face_id;
                            best_uvw = hit.uvw;
                            best_position = hit.position;
                        }
                    }
                }
                k = k + 1u;
            }
        } else {
            let left_index = node.aux.x;
            let right_index = node.aux.y;
            let left_node = bvh_nodes[left_index];
            let right_node = bvh_nodes[right_index];
            let left_empty = bvh_node_is_empty(
                left_node.min, left_node.max, left_node.aux
            );
            let right_empty = bvh_node_is_empty(
                right_node.min, right_node.max, right_node.aux
            );
            if (best_face_id == 0xffffffffu) {
                if (!right_empty && sp < BVH_MAX_STACK) {
                    stack[sp] = right_index;
                    sp = sp + 1u;
                }
                if (!left_empty && sp < BVH_MAX_STACK) {
                    stack[sp] = left_index;
                    sp = sp + 1u;
                }
            } else {
                let left_d = bvh_aabb_distance_sq_fast(
                    point, left_node.min.xyz, left_node.max.xyz
                );
                let right_d = bvh_aabb_distance_sq_fast(
                    point, right_node.min.xyz, right_node.max.xyz
                );
                let child_limit = bvh_prune_limit(best_dist_sq);
                if (left_d <= right_d) {
                    if (!right_empty && !(right_d > child_limit)
                        && sp < BVH_MAX_STACK) {
                        stack[sp] = right_index;
                        sp = sp + 1u;
                    }
                    if (!left_empty && !(left_d > child_limit)
                        && sp < BVH_MAX_STACK) {
                        stack[sp] = left_index;
                        sp = sp + 1u;
                    }
                } else {
                    if (!left_empty && !(left_d > child_limit)
                        && sp < BVH_MAX_STACK) {
                        stack[sp] = left_index;
                        sp = sp + 1u;
                    }
                    if (!right_empty && !(right_d > child_limit)
                        && sp < BVH_MAX_STACK) {
                        stack[sp] = right_index;
                        sp = sp + 1u;
                    }
                }
            }
        }
    }

    if (best_face_id == 0xffffffffu && arrayLength(&bvh_triangles) > 0u) {
        let tri = bvh_triangles[0];
        let hit = closest_point_on_triangle(
            point, tri.a.xyz, tri.b.xyz, tri.c.xyz, z
        );
        return BvhClosestHit(hit.dist_sq, tri.face.x, hit.uvw, hit.position);
    }
    return BvhClosestHit(best_dist_sq, best_face_id, best_uvw, best_position);
}

// The shared fragment declares no bindings, so this unreachable entry exists
// only so every shader file satisfies the repository shader guard's
// "has a compute entry point with @workgroup_size(64)" rule. Entry shaders
// concatenate this fragment before declaring their real kernels, and this
// placeholder is never dispatched.
@compute @workgroup_size(64)
fn bvh_common_placeholder() {
}
