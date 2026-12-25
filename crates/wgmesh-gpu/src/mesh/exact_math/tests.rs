//! GPU numeric tests for the shared exact arithmetic WGSL fragment.
//!
//! Each test builds a compute pipeline from the fragment plus the test entry
//! below and compares raw `u32` result bits against Rust reference operations
//! and `wgmesh_core::cu_math::rsqrtf` (when a GPU is available).

use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use wgmesh_core::cu_math::rsqrtf;

use super::exact_math_source;
use crate::{BindingSpec, BufferPool, GpuContext, PipelineCache};

use crate::tests::gpu::shared_gpu_context;

const PROBE_ENTRY: &str = r#"
struct XmProbeParams {
    z: u32,
    mode: u32,
    count: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: XmProbeParams;
@group(0) @binding(1) var<storage, read> inputs: array<u32>;
@group(0) @binding(2) var<storage, read_write> outputs: array<u32>;

var<private> xm_test_seed_bits: u32;

@compute @workgroup_size(64)
fn xm_probe(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.count) {
        return;
    }
    let in_base = index * 3u;
    let out_base = index * 4u;
    xm_test_seed_bits = inputs[in_base + 2u];
    let a = bitcast<f32>(inputs[in_base]);
    let b = bitcast<f32>(inputs[in_base + 1u]);
    let c = bitcast<f32>(inputs[in_base + 2u]);
    let z = params.z;
    if (params.mode == 0u) {
        outputs[out_base] = bitcast<u32>(xm_fma(a, b, c, z));
        outputs[out_base + 1u] = bitcast<u32>(xm_mul(a, b, z));
        outputs[out_base + 2u] = bitcast<u32>(xm_add(a, b, z));
        outputs[out_base + 3u] = bitcast<u32>(xm_sub(a, b, z));
    } else if (params.mode == 1u) {
        outputs[out_base] = bitcast<u32>(xm_sqrt(a, z));
        outputs[out_base + 1u] = bitcast<u32>(xm_rsqrtf(a));
        outputs[out_base + 2u] = xm_rsqrtf_bits(bitcast<u32>(b));
        outputs[out_base + 3u] = bitcast<u32>(xm_sqrt_exact(a));
    } else if (params.mode == 2u) {
        outputs[out_base] = bitcast<u32>(xm_div(a, b, z));
    } else if (params.mode == 7u) {
        outputs[out_base] = bitcast<u32>(xm_div(1.0, b, z));
    } else if (params.mode == 3u) {
        outputs[out_base] = bitcast<u32>(xm_fmin(a, b));
        outputs[out_base + 1u] = bitcast<u32>(xm_fmax(a, b));
        outputs[out_base + 2u] = bitcast<u32>(xm_bneg(a));
        outputs[out_base + 3u] = bitcast<u32>(xm_babs(a));
    } else if (params.mode == 4u) {
        var mask = 0u;
        if (xm_is_nan(a)) {
            mask = mask | 1u;
        }
        if (xm_is_nan(b)) {
            mask = mask | 2u;
        }
        if (xm_is_finite(a)) {
            mask = mask | 4u;
        }
        if (xm_is_finite(b)) {
            mask = mask | 8u;
        }
        if (xm_total_lt(a, b)) {
            mask = mask | 16u;
        }
        if (xm_total_le(a, b)) {
            mask = mask | 32u;
        }
        if (xm_total_gt(a, b)) {
            mask = mask | 64u;
        }
        if (xm_total_ge(a, b)) {
            mask = mask | 128u;
        }
        if (xm_total_eq(a, b)) {
            mask = mask | 256u;
        }
        outputs[out_base] = mask;
        outputs[out_base + 1u] = bitcast<u32>(xm_total_cmp(a, b));
        var extra = 0u;
        if (xm_is_normal(a)) {
            extra = extra | 1u;
        }
        if (xm_is_normal(b)) {
            extra = extra | 2u;
        }
        if (xm_is_zero(a)) {
            extra = extra | 4u;
        }
        if (xm_is_zero(b)) {
            extra = extra | 8u;
        }
        outputs[out_base + 2u] = extra;
    } else if (params.mode == 5u) {
        let split = xm_split_held(a, z);
        let prod = xm_two_prod_held(a, b, z);
        outputs[out_base] = bitcast<u32>(split.x);
        outputs[out_base + 1u] = bitcast<u32>(split.y);
        outputs[out_base + 2u] = bitcast<u32>(prod.x);
        outputs[out_base + 3u] = bitcast<u32>(prod.y);
    } else if (params.mode == 6u) {
        let prod = xm_two_prod_held(a, b, z);
        let sum = xm_df_add_held(prod, vec2<f32>(c, 0.0), z);
        let rounded = xm_df_to_f32(sum, z);
        let split_sum = xm_add(xm_hmul(a, b, z), c, z);
        outputs[out_base] = bitcast<u32>(sum.x);
        outputs[out_base + 1u] = bitcast<u32>(sum.y);
        outputs[out_base + 2u] = bitcast<u32>(rounded);
        outputs[out_base + 3u] = bitcast<u32>(split_sum);
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ProbeParams {
    z: u32,
    mode: u32,
    count: u32,
    pad: u32,
}

fn probe_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| format!("{}\n{}", exact_math_source(), PROBE_ENTRY))
}

fn seed_probe_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        const NATIVE_SEED: &str = "let seed = xm_hold(f32(ma) / f32(mb), z);";
        const OVERRIDE_SEED: &str = "let seed = xm_hold(bitcast<f32>(xm_test_seed_bits), z);";
        let patched = exact_math_source().replacen(NATIVE_SEED, OVERRIDE_SEED, 1);
        assert!(
            patched.contains(OVERRIDE_SEED) && !patched.contains(NATIVE_SEED),
            "seed-override probe must replace the production division seed"
        );
        format!("{}\n{}", patched, PROBE_ENTRY)
    })
}

fn gpu_context() -> Option<GpuContext> {
    shared_gpu_context()
}

fn run_probe(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mode: u32,
    cases: &[(u32, u32, u32)],
) -> Vec<[u32; 4]> {
    run_probe_with_source(ctx, pool, cache, probe_source(), mode, cases)
}

fn run_probe_with_source(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    source: &str,
    mode: u32,
    cases: &[(u32, u32, u32)],
) -> Vec<[u32; 4]> {
    assert!(!cases.is_empty(), "probe needs at least one case");
    let count = u32::try_from(cases.len()).expect("case count fits u32");
    let mut inputs = Vec::with_capacity(cases.len() * 3);
    for (a, b, c) in cases {
        inputs.extend_from_slice(&[*a, *b, *c]);
    }
    let params = ProbeParams {
        z: 0,
        mode,
        count,
        pad: 0,
    };
    let device = ctx.device().expect("device");
    let specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage(2),
    ];
    let layout = cache.bind_group_layout(&specs).expect("layout");
    let pipeline = cache
        .compute_pipeline(source, "xm_probe", &specs)
        .expect("pipeline");
    let uniform = pool.upload_uniform(&params).expect("uniform");
    let input_buffer = pool.upload(&inputs).expect("input");
    let output_buffer = pool.upload(&vec![0u32; cases.len() * 4]).expect("output");
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("xm-probe"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("xm-probe-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("xm-probe-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
    }
    let _ = ctx.queue().expect("queue").submit([encoder.finish()]);
    let raw = pool
        .readback::<u32>(&output_buffer, cases.len() * 4)
        .expect("readback");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| [chunk[0], chunk[1], chunk[2], chunk[3]])
        .collect()
}

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15_u64);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9_u64);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb_u64);
        ((z ^ (z >> 31)) >> 32) as u32
    }

    fn bits_in_range(&mut self, exp_min: u32, exp_max: u32) -> u32 {
        let sign = (self.next_u32() & 1) << 31;
        let span = exp_max - exp_min + 1;
        let exponent = exp_min + (self.next_u32() % span);
        let mantissa = self.next_u32() & 0x007f_ffff;
        sign | (exponent << 23) | mantissa
    }

    fn subnormal_bits(&mut self) -> u32 {
        let sign = (self.next_u32() & 1) << 31;
        let mantissa = 1 + (self.next_u32() % 0x007f_ffff);
        sign | mantissa
    }
}

fn to_f32(bits: u32) -> f32 {
    f32::from_bits(bits)
}

fn canonical_nan() -> u32 {
    0x7fff_ffff
}

fn expected_nan_bits(value_bits: u32, expected: f32, label: &str) {
    if expected.is_nan() {
        assert_eq!(
            value_bits,
            canonical_nan(),
            "{label}: NaN result must use canonical NaN, got 0x{value_bits:08x}"
        );
    } else {
        assert_eq!(
            value_bits,
            expected.to_bits(),
            "{label}: got 0x{value_bits:08x}, expected 0x{:08x} ({expected})",
            expected.to_bits()
        );
    }
}

fn total_key(value: f32) -> u32 {
    let bits = value.to_bits();
    if (bits & 0x8000_0000) != 0 {
        bits ^ 0xffff_ffff
    } else {
        bits | 0x8000_0000
    }
}

fn ref_fmin(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if total_key(a) <= total_key(b) { a } else { b }
}

fn ref_fmax(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if total_key(a) >= total_key(b) { a } else { b }
}

fn sqrt_expected_bits(bits: u32) -> u32 {
    let exponent = (bits >> 23) & 0xff;
    let sign = bits >> 31;
    let magnitude = bits & 0x7fff_ffff;
    if exponent == 0xff && (bits & 0x007f_ffff) != 0 {
        return canonical_nan();
    }
    if sign != 0 && magnitude != 0 {
        return canonical_nan();
    }
    to_f32(bits).sqrt().to_bits()
}

fn div_expected_bits(a: f32, b: f32) -> u32 {
    if a.is_nan() || b.is_nan() {
        return canonical_nan();
    }
    let result = a / b;
    if result.is_nan() {
        canonical_nan()
    } else {
        result.to_bits()
    }
}

fn special_operand_bits() -> Vec<u32> {
    vec![
        0x0000_0000, // +0
        0x8000_0000, // -0
        0x0000_0001, // +min subnormal
        0x8000_0001, // -min subnormal
        0x007f_ffff, // +max subnormal
        0x807f_ffff, // -max subnormal
        0x0080_0000, // +min normal
        0x8080_0000, // -min normal
        0x8080_0001, // -(min normal + 1 ulp)
        0x3f00_0000, // 0.5
        0xbf00_0000, // -0.5
        0x3f7f_ffff, // 1 - ulp/2
        0x3f80_0000, // 1.0
        0xbf80_0000, // -1.0
        0x3f80_0001, // 1 + ulp
        0x4000_0000, // 2.0
        0x7f7f_ffff, // max normal
        0xff7f_ffff, // -max normal
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7fc0_0000, // canonical qNaN
        0xffc0_0000, // negative qNaN
        0x7fc0_0001, // qNaN payload
        0x7f80_0001, // sNaN
        0xffa0_0002, // negative sNaN payload
    ]
}

#[test]
fn exact_math_fragment_prepends_and_validates() {
    assert!(exact_math_source().contains("fn xm_fma("));
    assert!(exact_math_source().contains("fn xm_rsqrtf_bits("));
    let Some(ctx) = gpu_context() else {
        return;
    };
    let device = ctx.device().expect("device");
    for (name, shader) in [
        ("geometry", include_str!("../../shaders/mesh_geometry.wgsl")),
        ("charts", include_str!("../../shaders/mesh_charts.wgsl")),
    ] {
        let source = format!("{}\n{}", exact_math_source(), shader);
        let mut cache = PipelineCache::new(device);
        cache
            .shader_module(&source)
            .unwrap_or_else(|err| panic!("prepended {name} shader must validate: {err}"));
    }
}

#[test]
fn exact_math_predicates_and_minmax_match_reference() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let values = special_operand_bits();
    let mut cases = Vec::with_capacity(values.len() * values.len());
    for &a in &values {
        for &b in &values {
            cases.push((a, b, 0));
        }
    }
    let minmax = run_probe(&ctx, &mut pool, &mut cache, 3, &cases);
    let predicates = run_probe(&ctx, &mut pool, &mut cache, 4, &cases);
    let mut compared = 0usize;
    for (index, &(a_bits, b_bits, _)) in cases.iter().enumerate() {
        let a = to_f32(a_bits);
        let b = to_f32(b_bits);
        assert_eq!(
            minmax[index][0],
            ref_fmin(a, b).to_bits(),
            "fmin(a=0x{a_bits:08x}, b=0x{b_bits:08x})"
        );
        assert_eq!(
            minmax[index][1],
            ref_fmax(a, b).to_bits(),
            "fmax(a=0x{a_bits:08x}, b=0x{b_bits:08x})"
        );
        assert_eq!(
            minmax[index][2],
            a_bits ^ 0x8000_0000,
            "bneg(a=0x{a_bits:08x})"
        );
        assert_eq!(
            minmax[index][3],
            a_bits & 0x7fff_ffff,
            "babs(a=0x{a_bits:08x})"
        );

        let mut mask = 0u32;
        if a.is_nan() {
            mask |= 1;
        }
        if b.is_nan() {
            mask |= 2;
        }
        if a.is_finite() {
            mask |= 4;
        }
        if b.is_finite() {
            mask |= 8;
        }
        let ordered = total_key(a).cmp(&total_key(b));
        if ordered.is_lt() {
            mask |= 16;
        }
        if ordered.is_le() {
            mask |= 32;
        }
        if ordered.is_gt() {
            mask |= 64;
        }
        if ordered.is_ge() {
            mask |= 128;
        }
        if a_bits == b_bits {
            mask |= 256;
        }
        assert_eq!(
            predicates[index][0], mask,
            "predicates(a=0x{a_bits:08x}, b=0x{b_bits:08x})"
        );
        let expected_cmp = match ordered {
            std::cmp::Ordering::Less => -1i32,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        };
        assert_eq!(
            predicates[index][1] as i32, expected_cmp,
            "total_cmp(a=0x{a_bits:08x}, b=0x{b_bits:08x})"
        );
        let mut extra = 0u32;
        let exp_a = (a_bits >> 23) & 0xff;
        let exp_b = (b_bits >> 23) & 0xff;
        if exp_a != 0 && exp_a != 0xff {
            extra |= 1;
        }
        if exp_b != 0 && exp_b != 0xff {
            extra |= 2;
        }
        if (a_bits & 0x7fff_ffff) == 0 {
            extra |= 4;
        }
        if (b_bits & 0x7fff_ffff) == 0 {
            extra |= 8;
        }
        assert_eq!(
            predicates[index][2], extra,
            "normal/zero flags(a=0x{a_bits:08x}, b=0x{b_bits:08x})"
        );
        compared += 1;
    }
    eprintln!(
        "exact_math predicates/minmax compared {compared} pairs on {:?}",
        ctx.wgpu_backend()
    );
}

fn arithmetic_cases() -> Vec<(u32, u32, u32, &'static str)> {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let mut cases = Vec::new();
    for _ in 0..20_000 {
        let a = rng.bits_in_range(90, 165);
        let b = rng.bits_in_range(90, 165);
        let c = rng.bits_in_range(90, 165);
        cases.push((a, b, c, "moderate-normal"));
    }
    for _ in 0..5_000 {
        let a = rng.bits_in_range(1, 254);
        let b = rng.bits_in_range(1, 254);
        let c = rng.bits_in_range(1, 254);
        cases.push((a, b, c, "full-normal"));
    }
    let special = special_operand_bits();
    for &a in &special {
        for &b in &special {
            for &c in &special {
                cases.push((a, b, c, "special-cube"));
            }
        }
    }
    cases.extend([
        (0x3f80_0800, 0x3f80_0800, 0xbf80_0000, "fused-vs-split"),
        (0x007f_ffff, 0x3f80_0001, 0x807f_ffff, "geometry-probe-55"),
        (
            0x0080_0000,
            0x3f00_0000,
            0x0000_0000,
            "normal-times-half-subnormal",
        ),
        (
            0x0080_0000,
            0x3f7f_ffff,
            0x0000_0000,
            "normal-rounds-boundary",
        ),
        (0x0080_0000, 0x0000_0000, 0x8080_0001, "cancel-to-subnormal"),
        (
            0x0080_0001,
            0x0000_0000,
            0x8080_0000,
            "cancel-to-min-subnormal",
        ),
        (0x7f7f_ffff, 0x7f7f_ffff, 0x0000_0000, "overflow-product"),
        (0xff7f_ffff, 0x7f7f_ffff, 0x7f7f_ffff, "overflow-cancel"),
    ]);
    cases
}

#[test]
fn exact_math_arithmetic_matches_rust() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let cases = arithmetic_cases();
    let run_cases: Vec<(u32, u32, u32)> = cases.iter().map(|&(a, b, c, _)| (a, b, c)).collect();
    let results = run_probe(&ctx, &mut pool, &mut cache, 0, &run_cases);
    let mut compared = 0usize;
    for (index, &(a_bits, b_bits, c_bits, label)) in cases.iter().enumerate() {
        let a = to_f32(a_bits);
        let b = to_f32(b_bits);
        let c = to_f32(c_bits);
        let got = results[index];
        expected_nan_bits(
            got[0],
            a.mul_add(b, c),
            &format!("{label} fma(0x{a_bits:08x},0x{b_bits:08x},0x{c_bits:08x})"),
        );
        expected_nan_bits(
            got[1],
            a * b,
            &format!("{label} mul(0x{a_bits:08x},0x{b_bits:08x})"),
        );
        expected_nan_bits(
            got[2],
            a + b,
            &format!("{label} add(0x{a_bits:08x},0x{b_bits:08x})"),
        );
        expected_nan_bits(
            got[3],
            a - b,
            &format!("{label} sub(0x{a_bits:08x},0x{b_bits:08x})"),
        );
        compared += 1;
    }
    let fused_case = run_probe(
        &ctx,
        &mut pool,
        &mut cache,
        6,
        &[(0x3f80_0800, 0x3f80_0800, 0xbf80_0000)],
    );
    assert_eq!(fused_case[0][2], 0x3a00_0400, "fused path bits");
    assert_eq!(fused_case[0][3], 0x3a00_0000, "held split path bits");
    eprintln!(
        "exact_math arithmetic compared {compared} triples on {:?}",
        ctx.wgpu_backend()
    );
}

#[test]
fn exact_math_held_df_helpers_match_reference() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut triples = Vec::new();
    for _ in 0..20_000 {
        triples.push((
            rng.bits_in_range(90, 165),
            rng.bits_in_range(90, 165),
            rng.bits_in_range(90, 165),
        ));
    }
    let split_prod = run_probe(&ctx, &mut pool, &mut cache, 5, &triples);
    for (index, &(a_bits, b_bits, _)) in triples.iter().enumerate() {
        let a = to_f32(a_bits);
        let b = to_f32(b_bits);
        let hi = to_f32(split_prod[index][0]);
        let lo = to_f32(split_prod[index][1]);
        assert_eq!(
            (hi as f64) + (lo as f64),
            a as f64,
            "split(0x{a_bits:08x}) exactness"
        );
        let p = to_f32(split_prod[index][2]);
        let err = to_f32(split_prod[index][3]);
        assert_eq!(
            (p as f64) + (err as f64),
            (a as f64) * (b as f64),
            "two_prod(0x{a_bits:08x},0x{b_bits:08x}) exactness"
        );
        assert_eq!(p.to_bits(), (a * b).to_bits(), "two_prod main product");
        assert_eq!(
            err.to_bits(),
            a.mul_add(b, -p).to_bits(),
            "two_prod error term"
        );
    }
    let df_results = run_probe(&ctx, &mut pool, &mut cache, 6, &triples);
    for (index, &(a_bits, b_bits, c_bits)) in triples.iter().enumerate() {
        let a = to_f32(a_bits);
        let b = to_f32(b_bits);
        let c = to_f32(c_bits);
        let fused = a.mul_add(b, c);
        assert_eq!(
            df_results[index][2],
            fused.to_bits(),
            "held df fma(0x{a_bits:08x},0x{b_bits:08x},0x{c_bits:08x}) got 0x{:08x} expected 0x{:08x}",
            df_results[index][2],
            fused.to_bits()
        );
        let split = std::hint::black_box(std::hint::black_box(a * b) + c);
        assert_eq!(
            df_results[index][3],
            split.to_bits(),
            "held split fma(0x{a_bits:08x},0x{b_bits:08x},0x{c_bits:08x})"
        );
    }
    eprintln!(
        "exact_math held df compared {} triples on {:?}",
        triples.len(),
        ctx.wgpu_backend()
    );
}

fn sqrt_cases() -> Vec<u32> {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let mut values = Vec::new();
    for _ in 0..6_000 {
        let bits = rng.bits_in_range(1, 254) & 0x7fff_ffff;
        values.push(bits);
    }
    for _ in 0..4_000 {
        values.push(rng.subnormal_bits() & 0x7fff_ffff);
    }
    for bits in [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x0000_0002,
        0x0040_0000,
        0x007f_ffff,
        0x0080_0000,
        0x0080_0001,
        0x3f7f_ffff,
        0x3f80_0000,
        0x3f80_0001,
        0x4000_0000,
        0x7f7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0xbf80_0000,
        0x8000_0001,
        0x807f_ffff,
        0x7fc0_0000,
        0xffc0_0001,
        0x7f80_0001,
    ] {
        values.push(bits);
    }
    for exponent in 1..255u32 {
        values.push((exponent << 23) | 0x0000_0001);
        values.push((exponent << 23) | 0x007f_ffff);
    }
    values
}

#[test]
fn exact_math_sqrt_matches_reference() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let values = sqrt_cases();
    let cases: Vec<(u32, u32, u32)> = values.iter().map(|&bits| (bits, bits, 0)).collect();
    let results = run_probe(&ctx, &mut pool, &mut cache, 1, &cases);
    let mut compared = 0usize;
    for (index, &bits) in values.iter().enumerate() {
        let expected = sqrt_expected_bits(bits);
        assert_eq!(
            results[index][0], expected,
            "xm_sqrt(0x{bits:08x}) got 0x{:08x}, expected 0x{expected:08x}",
            results[index][0]
        );
        assert_eq!(
            results[index][3], expected,
            "xm_sqrt_exact(0x{bits:08x}) got 0x{:08x}, expected 0x{expected:08x}",
            results[index][3]
        );
        compared += 1;
    }
    eprintln!(
        "exact_math sqrt compared {compared} values on {:?}",
        ctx.wgpu_backend()
    );
}

fn rsqrt_cases() -> Vec<u32> {
    let mut values = Vec::new();
    // All 128 parity/segment table keys with low-mantissa boundaries.
    for parity in 0..2u32 {
        let exponent = if parity == 0 { 127u32 } else { 128u32 };
        for segment in 0..64u32 {
            let base = segment << 17;
            for low in [0u32, 1, 0x1_0000, 0x1_ffff] {
                values.push((exponent << 23) | base | low);
            }
        }
    }
    // Boundaries around every segment transition.
    for segment in 0..64u32 {
        let boundary = segment << 17;
        values.push((127u32 << 23) | boundary);
        values.push((128u32 << 23) | boundary);
        if boundary > 0 {
            values.push((127u32 << 23) | (boundary - 1));
            values.push((128u32 << 23) | (boundary - 1));
        }
        if boundary < 0x007f_ffff {
            values.push((127u32 << 23) | (boundary + 1));
            values.push((128u32 << 23) | (boundary + 1));
        }
    }
    // All exponent powers and neighboring mantissas.
    for exponent in 1..255u32 {
        values.push(exponent << 23);
        values.push((exponent << 23) | 0x007f_ffff);
        values.push((exponent << 23) | 0x0000_0001);
    }
    // Positive subnormals covering every leading bit position plus bounds.
    for lead in 0..23u32 {
        values.push(1u32 << lead);
        values.push((1u32 << (lead + 1)) - 1);
    }
    let mut rng = Rng(0x0f0f_1234_5678_9abc);
    for _ in 0..500 {
        values.push(rng.subnormal_bits() & 0x7fff_ffff);
    }
    // Special values and signed/negative/subnormal cases.
    for bits in [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x0000_0002,
        0x007f_ffff,
        0x8000_0001,
        0x807f_ffff,
        0x3f80_0000,
        0xbf80_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x7fc0_0000,
        0xffc0_0001,
        0x7f80_0001,
    ] {
        values.push(bits);
    }
    values
}

#[test]
fn exact_math_rsqrt_matches_cu_math() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let values = rsqrt_cases();
    let cases: Vec<(u32, u32, u32)> = values.iter().map(|&bits| (bits, bits, 0)).collect();
    let results = run_probe(&ctx, &mut pool, &mut cache, 1, &cases);
    let mut compared = 0usize;
    for (index, &bits) in values.iter().enumerate() {
        let expected = rsqrtf(to_f32(bits)).to_bits();
        assert_eq!(
            results[index][1], expected,
            "xm_rsqrtf(0x{bits:08x}) got 0x{:08x}, expected 0x{expected:08x}",
            results[index][1]
        );
        assert_eq!(
            results[index][2], expected,
            "xm_rsqrtf_bits(0x{bits:08x}) got 0x{:08x}, expected 0x{expected:08x}",
            results[index][2]
        );
        compared += 1;
    }
    eprintln!(
        "exact_math rsqrt compared {compared} values on {:?}",
        ctx.wgpu_backend()
    );
}

fn div_cases() -> Vec<(u32, u32)> {
    let mut rng = Rng(0xdead_beef_1234_5678);
    let mut pairs = Vec::new();
    for _ in 0..10_000 {
        pairs.push((rng.bits_in_range(90, 165), rng.bits_in_range(90, 165)));
    }
    for _ in 0..5_000 {
        pairs.push((rng.bits_in_range(1, 254), rng.bits_in_range(1, 254)));
    }
    for _ in 0..3_000 {
        let pick = rng.next_u32() % 3;
        let a = if pick == 0 {
            rng.subnormal_bits()
        } else {
            rng.bits_in_range(1, 254)
        };
        let b = if pick == 1 {
            rng.subnormal_bits()
        } else {
            rng.bits_in_range(1, 254)
        };
        pairs.push((a, b));
    }
    let special = special_operand_bits();
    for &a in &special {
        for &b in &special {
            pairs.push((a, b));
        }
    }
    pairs.extend([
        (0x2df9_444c, 0x71f4_d219),
        (0xae4a_94c0, 0xea4e_6759),
        (0x2fe6_f247, 0x0041_e0e1),
        (0x0076_912d, 0x0053_c654),
        (0x0080_0000, 0x4000_0000),
        (0x0080_0000, 0x3f00_0000),
        (0x3f80_0000, 0x7f7f_ffff),
        (0x7f7f_ffff, 0x3f80_0000),
    ]);
    pairs
}

#[test]
fn exact_math_div_matches_reference() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let pairs = div_cases();
    let cases: Vec<(u32, u32, u32)> = pairs.iter().map(|&(a, b)| (a, b, 0)).collect();
    let results = run_probe(&ctx, &mut pool, &mut cache, 2, &cases);
    let mut compared = 0usize;
    for (index, &(a_bits, b_bits)) in pairs.iter().enumerate() {
        let expected = div_expected_bits(to_f32(a_bits), to_f32(b_bits));
        assert_eq!(
            results[index][0], expected,
            "xm_div(0x{a_bits:08x}, 0x{b_bits:08x}) got 0x{:08x}, expected 0x{expected:08x}",
            results[index][0]
        );
        compared += 1;
    }
    eprintln!(
        "exact_math div compared {compared} pairs on {:?}",
        ctx.wgpu_backend()
    );
}

fn normalized_div_parts(bits: u32) -> (u32, i32) {
    let abs_bits = bits & 0x7fff_ffff;
    let exp_field = (abs_bits >> 23) & 0xff;
    let mut mantissa = abs_bits & 0x007f_ffff;
    let mut exponent = -149i32;
    if exp_field != 0 {
        mantissa |= 0x0080_0000;
        exponent = exp_field as i32 - 150;
    }
    if mantissa == 0 {
        return (0, 0);
    }
    if (mantissa & 0x0080_0000) == 0 {
        let top = 31 - mantissa.leading_zeros();
        let shift = 23 - top;
        mantissa <<= shift;
        exponent -= shift as i32;
    }
    (mantissa, exponent)
}

fn division_seed_bits(a_bits: u32, b_bits: u32) -> u32 {
    let (ma, _) = normalized_div_parts(a_bits);
    let (mb, _) = normalized_div_parts(b_bits);
    ((ma as f32) / (mb as f32)).to_bits()
}

fn perturbed_seed_pairs() -> Vec<(u32, u32)> {
    let mut pairs = vec![
        (0x3fb9_d16f, 0x3f9f_4b83),
        (0x3f80_0000, 0x4049_0fdb),
        (0x3f7f_ffff, 0x3f80_0000),
        (0x0000_0001, 0x3f80_0000),
        (0x007f_ffff, 0x0080_0000),
        (0x3f80_0000, 0x0000_0001),
        (0xbf80_0000, 0x4049_0fdb),
        (0x3f80_0000, 0xbf80_0000),
        (0x7f7f_ffff, 0x3f00_0000),
    ];
    let mut rng = Rng(0x6a09_e667_f3bc_c909);
    for _ in 0..512 {
        pairs.push((rng.bits_in_range(90, 165), rng.bits_in_range(90, 165)));
    }
    pairs
}

#[test]
fn exact_math_div_validates_perturbed_native_seed() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let pairs = perturbed_seed_pairs();
    let deltas = [-4i32, -3, -2, 2, 3, 4];
    let one_bits = 0x3f80_0000u32;
    let mut div_cases = Vec::with_capacity(pairs.len() * deltas.len());
    let mut recip_cases = Vec::with_capacity(pairs.len() * deltas.len());
    for &(a_bits, b_bits) in &pairs {
        let div_seed = division_seed_bits(a_bits, b_bits);
        let recip_seed = division_seed_bits(one_bits, b_bits);
        for &delta in &deltas {
            let offset = delta as u32;
            div_cases.push((a_bits, b_bits, div_seed.wrapping_add(offset)));
            recip_cases.push((one_bits, b_bits, recip_seed.wrapping_add(offset)));
        }
    }
    let div_results = run_probe_with_source(
        &ctx,
        &mut pool,
        &mut cache,
        seed_probe_source(),
        2,
        &div_cases,
    );
    for (index, &(a_bits, b_bits, seed_bits)) in div_cases.iter().enumerate() {
        let expected = div_expected_bits(to_f32(a_bits), to_f32(b_bits));
        assert_eq!(
            div_results[index][0], expected,
            "perturbed xm_div(0x{a_bits:08x}, 0x{b_bits:08x}) seed=0x{seed_bits:08x} got 0x{:08x}, expected 0x{expected:08x}",
            div_results[index][0]
        );
    }
    let recip_results = run_probe_with_source(
        &ctx,
        &mut pool,
        &mut cache,
        seed_probe_source(),
        7,
        &recip_cases,
    );
    for (index, &(_, b_bits, seed_bits)) in recip_cases.iter().enumerate() {
        let expected = div_expected_bits(to_f32(one_bits), to_f32(b_bits));
        assert_eq!(
            recip_results[index][0], expected,
            "perturbed xm_div(1.0, 0x{b_bits:08x}) seed=0x{seed_bits:08x} got 0x{:08x}, expected 0x{expected:08x}",
            recip_results[index][0]
        );
    }
    eprintln!(
        "exact_math perturbed-seed division compared {} + {} cases on {:?}",
        div_cases.len(),
        recip_cases.len(),
        ctx.wgpu_backend()
    );
}
