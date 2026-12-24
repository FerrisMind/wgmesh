// Deterministic face and vertex geometry for canonical triangle meshes.
//
// Face geometry follows the reference operation order in f32: cross of
// `(v1 - v0)` and `(v2 - v0)` with fused multiply-add, area
// `0.5 * sqrt(norm2)`, and normalized cross using the exact reference
// reciprocal-square-root model, including the subnormal scaling and
// special-value paths. `norm2` uses the reference order
// `fma(z, z, fma(x, x, y * y))`.
//
// Zero or non-finite crosses produce zero face normals instead of NaN.
//
// Vertex normals sum unnormalized face crosses over the vertex-to-face CSR row
// in ascending incident face order (the row is canonically sorted ascending)
// with plain sequential componentwise f32 additions, then normalize with the
// same exact `rsqrtf` model and norm2 order. When the sum has no valid
// direction the normalized first incident face cross is used; isolated
// vertices and invalid first crosses yield zero.

struct MeshGeometryParams {
    vertex_count: u32,
    face_count: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: MeshGeometryParams;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> faces: array<vec4<u32>>;

// face_geometry outputs
@group(0) @binding(3) var<storage, read_write> crosses: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> areas: array<f32>;
@group(0) @binding(5) var<storage, read_write> normals: array<vec4<f32>>;

// vertex_normals inputs/output
@group(0) @binding(6) var<storage, read> vert2face_offsets: array<u32>;
@group(0) @binding(7) var<storage, read> vert2face_indices: array<u32>;
@group(0) @binding(8) var<storage, read_write> vertex_normals_out: array<vec4<f32>>;

fn mesh_finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn mesh_vec3_finite(value: vec3<f32>) -> bool {
    return mesh_finite(value.x) && mesh_finite(value.y) && mesh_finite(value.z);
}

struct MgBinary32Parts {
    sign: u32,
    sig: u32,
    exp: i32,
};

struct MgWideSigned {
    sign: u32,
    lo: u32,
    hi: u32,
};

fn mg_wide_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn mg_wide_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x - b.x;
    let borrow = select(0u, 1u, a.x < b.x);
    return vec2<u32>(lo, a.y - b.y - borrow);
}

fn mg_wide_cmp(a: vec2<u32>, b: vec2<u32>) -> i32 {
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

fn mg_wide_shl1(value: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(value.x << 1u, (value.y << 1u) | (value.x >> 31u));
}

fn mg_wide_shr(value: vec2<u32>, shift: u32) -> vec2<u32> {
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

fn mg_wide_bit(value: vec2<u32>, index: u32) -> bool {
    if (index < 32u) {
        return ((value.x >> index) & 1u) != 0u;
    }
    if (index < 64u) {
        return ((value.y >> (index - 32u)) & 1u) != 0u;
    }
    return false;
}

fn mg_wide_low_nonzero(value: vec2<u32>, count: u32) -> bool {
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

fn mg_wide_shr_sticky(value: vec2<u32>, shift: u32) -> vec3<u32> {
    if (shift == 0u) {
        return vec3<u32>(value.x, value.y, 0u);
    }
    let shifted = mg_wide_shr(value, shift);
    var sticky = false;
    if (shift >= 64u) {
        sticky = (value.x | value.y) != 0u;
    } else {
        sticky = mg_wide_low_nonzero(value, shift);
    }
    return vec3<u32>(shifted.x, shifted.y, select(0u, 1u, sticky));
}

fn mg_mul_wide(a: u32, b: u32) -> vec2<u32> {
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

fn mg_unpack_finite(bits: u32) -> MgBinary32Parts {
    let sign = bits >> 31u;
    let exponent = (bits >> 23u) & 0xffu;
    let fraction = bits & 0x007fffffu;
    if (exponent != 0u) {
        return MgBinary32Parts(sign, (1u << 23u) | fraction, i32(exponent) - 150);
    }
    var lead = 0u;
    for (var b = 0u; b < 23u; b = b + 1u) {
        if (((fraction >> b) & 1u) != 0u) {
            lead = b;
        }
    }
    return MgBinary32Parts(sign, fraction << (23u - lead), i32(lead) - 172);
}

fn mg_signed_add(
    sign_a: u32,
    a: vec2<u32>,
    sign_b: u32,
    b: vec2<u32>
) -> MgWideSigned {
    if (sign_a == sign_b) {
        let sum = mg_wide_add(a, b);
        return MgWideSigned(sign_a, sum.x, sum.y);
    }
    let cmp = mg_wide_cmp(a, b);
    if (cmp == 0) {
        return MgWideSigned(0u, 0u, 0u);
    }
    if (cmp > 0) {
        let diff = mg_wide_sub(a, b);
        return MgWideSigned(sign_a, diff.x, diff.y);
    }
    let diff = mg_wide_sub(b, a);
    return MgWideSigned(sign_b, diff.x, diff.y);
}

fn mg_highest_bit(lo: u32, hi: u32) -> u32 {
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

// Round `(M + r) * 2^scale` to binary32 with round-to-nearest-even, where
// `M = (hi << 32) | lo` and `0 <= r < 1` (`residual_sticky` reports `r != 0`).
// Callers only set `residual_sticky` when `M` has at least 46 significant bits,
// so `r` only affects the sticky bit below the rounding position.
fn mg_round_to_f32_bits(
    sign: u32,
    lo: u32,
    hi: u32,
    scale: i32,
    residual_sticky: bool
) -> u32 {
    if (lo == 0u && hi == 0u) {
        return 0u;
    }
    let mb = mg_highest_bit(lo, hi);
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
        let trunc = mg_wide_shr(wide, k).x;
        let guard = mg_wide_bit(wide, k - 1u);
        let sticky = mg_wide_low_nonzero(wide, k - 1u) || residual_sticky;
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

// Software IEEE-754 binary32 fused multiply-add, round-to-nearest-even.
//
// WGSL `fma` lowers to GLSL.std.450 Fma on Vulkan; on some Vulkan adapters
// that path rounds the multiply and add separately, and WGSL `sqrt`
// differs from correctly rounded sqrtf by 1 ULP. This integer implementation
// reproduces reference fused multiply-add / CPU `f32::mul_add` and
// `sqrtf` / `f32::sqrt` bit-for-bit on finite and special inputs.
fn mg_fma(a: f32, b: f32, c: f32) -> f32 {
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
    let pa = mg_unpack_finite(ai);
    let pb = mg_unpack_finite(bi);
    let product = mg_mul_wide(pa.sig, pb.sig);
    var p_lo = product.x;
    var p_hi = product.y;
    var ep = pa.exp + pb.exp;
    if ((p_hi & 0x8000u) == 0u) {
        p_hi = (p_hi << 1u) | (p_lo >> 31u);
        p_lo = p_lo << 1u;
        ep = ep - 1;
    }
    if (c_zero) {
        return bitcast<f32>(mg_round_to_f32_bits(product_sign, p_lo, p_hi, ep, false));
    }
    let pc = mg_unpack_finite(ci);
    let c_lo = (pc.sig & 0xffu) << 24u;
    let c_hi = pc.sig >> 8u;
    let ec48 = pc.exp - 24;
    let delta = ep - ec48;
    if (delta == 0) {
        let sum = mg_signed_add(
            product_sign,
            vec2<u32>(p_lo, p_hi),
            pc.sign,
            vec2<u32>(c_lo, c_hi)
        );
        return bitcast<f32>(mg_round_to_f32_bits(sum.sign, sum.lo, sum.hi, ep, false));
    }
    if (delta == 1) {
        let p2 = mg_wide_shl1(vec2<u32>(p_lo, p_hi));
        let sum = mg_signed_add(product_sign, p2, pc.sign, vec2<u32>(c_lo, c_hi));
        return bitcast<f32>(mg_round_to_f32_bits(sum.sign, sum.lo, sum.hi, ec48, false));
    }
    if (delta == -1) {
        let c2 = mg_wide_shl1(vec2<u32>(c_lo, c_hi));
        let sum = mg_signed_add(product_sign, vec2<u32>(p_lo, p_hi), pc.sign, c2);
        return bitcast<f32>(mg_round_to_f32_bits(sum.sign, sum.lo, sum.hi, ep, false));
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
    let shifted = mg_wide_shr_sticky(smaller, shift);
    let s_int = vec2<u32>(shifted.x, shifted.y);
    let frac_sticky = shifted.z != 0u;
    var mag_lo = 0u;
    var mag_hi = 0u;
    if (larger_sign == smaller_sign) {
        let magnitude = mg_wide_add(larger, s_int);
        mag_lo = magnitude.x;
        mag_hi = magnitude.y;
    } else {
        var sub = s_int;
        if (frac_sticky) {
            sub = mg_wide_add(sub, vec2<u32>(1u, 0u));
        }
        let magnitude = mg_wide_sub(larger, sub);
        mag_lo = magnitude.x;
        mag_hi = magnitude.y;
    }
    let scale = select(ec48, ep, p_higher);
    return bitcast<f32>(
        mg_round_to_f32_bits(larger_sign, mag_lo, mag_hi, scale, frac_sticky)
    );
}

// Floor of sqrt(N) for the 64-bit `N = (hi << 32) | lo`, valid when N < 2^53
// so the root fits in 32 bits (used by the f32 sqrt rounding path below).
fn mg_isqrt64_lo(lo: u32, hi: u32) -> u32 {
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

fn mg_sqrtf(x: f32) -> f32 {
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
    let root = mg_isqrt64_lo(n_lo, n_hi);
    let root_sq = mg_mul_wide(root, root);
    let sticky = mg_wide_cmp(root_sq, vec2<u32>(n_lo, n_hi)) != 0;
    return bitcast<f32>(
        mg_round_to_f32_bits(0u, root, 0u, half_exp - 14, sticky)
    );
}

// Exact binary32 multiply, add and subtract in round-to-nearest-even. The
// some Vulkan drivers flush denormals in shader float operations, so
// geometry arithmetic routes through the integer helpers instead of WGSL
// operators.
fn mg_mul(a: f32, b: f32) -> f32 {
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
    return mg_fma(a, b, 0.0);
}

fn mg_add(a: f32, b: f32) -> f32 {
    return mg_fma(1.0, a, b);
}

fn mg_sub(a: f32, b: f32) -> f32 {
    let neg_b = bitcast<f32>(bitcast<u32>(b) ^ 0x80000000u);
    return mg_fma(1.0, a, neg_b);
}

// `norm2(x, y, z) = fma(z, z, fma(x, x, y * y))` in reference order.
fn mesh_norm_sq(value: vec3<f32>) -> f32 {
    let y_sq = mg_mul(value.y, value.y);
    let xy_sq = mg_fma(value.x, value.x, y_sq);
    return mg_fma(value.z, value.z, xy_sq);
}

// Truncated 15-bit squarer used by the reciprocal-square-root quadratic
// interpolator:
// sums the partial products with bit-pair index sum >= 14 and shifts by 15.
fn mg_square15(v: u32) -> u32 {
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
fn mg_rsq_positive_normal(bits: u32) -> u32 {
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
    let square = mg_square15(low >> 2u);
    var entry: vec4<u32>;
    if (odd == 0u) {
        entry = MG_RSQ_EVEN[segment];
    } else {
        entry = MG_RSQ_ODD[segment];
    }

    // 64-bit unsigned `A + C * g - |B| * low` using two 32-bit limbs.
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

// Exact reciprocal-square-root model matching
// `wgmesh_core::cu_math::rsqrtf` bit-for-bit.
fn mg_rsqrtf_bits(bits: u32) -> u32 {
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
        // Positive subnormal: pre-scale by 2^24 by normalizing the significand
        // in bits, evaluate the positive-normal model, then scale the result
        // by 2^12.
        var lead = 0u;
        for (var b = 0u; b < 23u; b = b + 1u) {
            if (((fraction >> b) & 1u) != 0u) {
                lead = b;
            }
        }
        let frac_norm = (fraction - (1u << lead)) << (23u - lead);
        let xp = ((lead + 2u) << 23u) | frac_norm;
        let unit = mg_rsq_positive_normal(xp);
        let unit_exp = (unit >> 23u) & 0xffu;
        return (unit & 0x807fffffu) | (((unit_exp + 12u) & 0xffu) << 23u);
    }
    return mg_rsq_positive_normal(mag);
}

fn mg_rsqrtf(x: f32) -> f32 {
    return bitcast<f32>(mg_rsqrtf_bits(bitcast<u32>(x)));
}

fn mesh_has_valid_direction(value: vec3<f32>) -> bool {
    if (!mesh_vec3_finite(value)) {
        return false;
    }
    let length_sq = mesh_norm_sq(value);
    let bits = bitcast<u32>(length_sq);
    return bits != 0u && bits < 0x7f800000u;
}

fn mesh_normalize_vec3(value: vec3<f32>) -> vec3<f32> {
    if (!mesh_has_valid_direction(value)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let length_sq = mesh_norm_sq(value);
    let length_bits = bitcast<u32>(length_sq);
    if (length_bits == 0u || length_bits >= 0x7f800000u) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let inv_length = mg_rsqrtf(length_sq);
    let normalized = vec3<f32>(
        mg_mul(value.x, inv_length),
        mg_mul(value.y, inv_length),
        mg_mul(value.z, inv_length)
    );
    if (!mesh_vec3_finite(normalized)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return normalized;
}

fn mesh_face_cross(face: vec4<u32>) -> vec3<f32> {
    let v0 = positions[face.x].xyz;
    let v1 = positions[face.y].xyz;
    let v2 = positions[face.z].xyz;
    let e1 = vec3<f32>(
        mg_sub(v1.x, v0.x),
        mg_sub(v1.y, v0.y),
        mg_sub(v1.z, v0.z)
    );
    let e2 = vec3<f32>(
        mg_sub(v2.x, v0.x),
        mg_sub(v2.y, v0.y),
        mg_sub(v2.z, v0.z)
    );
    let nx = mg_fma(e1.y, e2.z, -mg_mul(e1.z, e2.y));
    let ny = mg_fma(e1.z, e2.x, -mg_mul(e1.x, e2.z));
    let nz = mg_fma(e1.x, e2.y, -mg_mul(e1.y, e2.x));
    return vec3<f32>(nx, ny, nz);
}

@compute @workgroup_size(64)
fn face_geometry(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let face_id = global_id.x;
    if (face_id >= params.face_count) {
        return;
    }
    let cross = mesh_face_cross(faces[face_id]);
    let length_sq = mesh_norm_sq(cross);
    let area = mg_mul(0.5, mg_sqrtf(length_sq));
    let normal = mesh_normalize_vec3(cross);
    crosses[face_id] = vec4<f32>(cross.x, cross.y, cross.z, 0.0);
    areas[face_id] = area;
    normals[face_id] = vec4<f32>(normal.x, normal.y, normal.z, 0.0);
}

@compute @workgroup_size(64)
fn vertex_normals(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let vertex = global_id.x;
    if (vertex >= params.vertex_count) {
        return;
    }
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var first_cross = vec3<f32>(0.0, 0.0, 0.0);
    var has_first = false;
    let start = vert2face_offsets[vertex];
    let end = vert2face_offsets[vertex + 1u];
    var index = start;
    loop {
        if (index >= end) {
            break;
        }
        let face_id = vert2face_indices[index];
        let cross = mesh_face_cross(faces[face_id]);
        if (!has_first) {
            first_cross = cross;
            has_first = true;
        }
        sum.x = mg_add(sum.x, cross.x);
        sum.y = mg_add(sum.y, cross.y);
        sum.z = mg_add(sum.z, cross.z);
        index = index + 1u;
    }
    var normal = vec3<f32>(0.0, 0.0, 0.0);
    if (mesh_has_valid_direction(sum)) {
        normal = mesh_normalize_vec3(sum);
    } else if (has_first) {
        normal = mesh_normalize_vec3(first_cross);
    }
    vertex_normals_out[vertex] = vec4<f32>(normal.x, normal.y, normal.z, 0.0);
}

const MG_RSQ_EVEN: array<vec4<u32>, 64> = array<vec4<u32>, 64>(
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

const MG_RSQ_ODD: array<vec4<u32>, 64> = array<vec4<u32>, 64>(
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
