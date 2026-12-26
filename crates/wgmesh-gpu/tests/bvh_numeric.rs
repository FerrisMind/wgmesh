mod common;

use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use common::gpu_context;
use wgmesh_gpu::{BindingSpec, BufferPool, GpuContext, PipelineCache};

const PROBE_ENTRY: &str = r#"
struct BvhProbeParams {
    z: u32,
    mode: u32,
    count: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: BvhProbeParams;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> bvh_triangles: array<BvhTriangle>;
@group(0) @binding(3) var<storage, read> inputs: array<u32>;
@group(0) @binding(4) var<storage, read_write> outputs: array<u32>;

var<private> xm_test_seed_bits: u32;

@compute @workgroup_size(64)
fn bvh_probe(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>
) {
    let index = global_id.x + global_id.y * grid.x * 64u;
    if (index >= params.count) {
        return;
    }
    let z = params.z;
    let out_base = index * 4u;
    if (params.mode == 0u) {
        let in_base = index * 2u;
        let a = bitcast<f32>(inputs[in_base]);
        let b = bitcast<f32>(inputs[in_base + 1u]);
        outputs[out_base] = bitcast<u32>(bvh_div(a, b, z));
        outputs[out_base + 1u] = bitcast<u32>(bvh_reciprocal(b, z));
    } else if (params.mode == 1u) {
        let in_base = index * 12u;
        let origin = vec3<f32>(
            bitcast<f32>(inputs[in_base]),
            bitcast<f32>(inputs[in_base + 1u]),
            bitcast<f32>(inputs[in_base + 2u])
        );
        let direction = vec3<f32>(
            bitcast<f32>(inputs[in_base + 3u]),
            bitcast<f32>(inputs[in_base + 4u]),
            bitcast<f32>(inputs[in_base + 5u])
        );
        let bmin = vec3<f32>(
            bitcast<f32>(inputs[in_base + 6u]),
            bitcast<f32>(inputs[in_base + 7u]),
            bitcast<f32>(inputs[in_base + 8u])
        );
        let bmax = vec3<f32>(
            bitcast<f32>(inputs[in_base + 9u]),
            bitcast<f32>(inputs[in_base + 10u]),
            bitcast<f32>(inputs[in_base + 11u])
        );
        let slab = ray_slab_entry(origin, direction, bmin, bmax, z);
        outputs[out_base] = select(0u, 1u, slab.valid);
        outputs[out_base + 1u] = bitcast<u32>(slab.entry);
    } else if (params.mode == 2u) {
        let a = bitcast<f32>(inputs[index * 2u]);
        let b = bitcast<f32>(inputs[index * 2u + 1u]);
        outputs[out_base] = select(0u, 1u, bvh_clear_above(a, b, z));
    } else if (params.mode == 3u) {
        let a = bitcast<f32>(inputs[index]);
        outputs[out_base] = bitcast<u32>(bvh_sqrt(a, z));
    } else if (params.mode == 4u) {
        let in_base = index * 4u;
        let a = bitcast<f32>(inputs[in_base]);
        let b = bitcast<f32>(inputs[in_base + 1u]);
        xm_test_seed_bits = inputs[in_base + 2u];
        if (inputs[in_base + 3u] != 0u) {
            outputs[out_base] = bitcast<u32>(bvh_reciprocal(b, z));
        } else {
            outputs[out_base] = bitcast<u32>(bvh_div(a, b, z));
        }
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
    SOURCE.get_or_init(|| {
        format!(
            "{}\n{}\n{}",
            include_str!("../src/shaders/fragments/mesh_exact_math.wgsl"),
            include_str!("../src/shaders/mesh_bvh_common.wgsl"),
            PROBE_ENTRY
        )
    })
}

fn seed_probe_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        const NATIVE_SEED: &str = "let seed = xm_hold(f32(ma) / f32(mb), z);";
        const OVERRIDE_SEED: &str = "let seed = xm_hold(bitcast<f32>(xm_test_seed_bits), z);";
        let patched = include_str!("../src/shaders/fragments/mesh_exact_math.wgsl").replacen(
            NATIVE_SEED,
            OVERRIDE_SEED,
            1,
        );
        assert!(
            patched.contains(OVERRIDE_SEED) && !patched.contains(NATIVE_SEED),
            "seed-override probe must replace the production division seed"
        );
        format!(
            "{}\n{}\n{}",
            patched,
            include_str!("../src/shaders/mesh_bvh_common.wgsl"),
            PROBE_ENTRY
        )
    })
}

fn run_probe(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    mode: u32,
    inputs: &[u32],
    stride: usize,
) -> Vec<[u32; 4]> {
    run_probe_with_source(ctx, pool, cache, probe_source(), mode, inputs, stride)
}

fn run_probe_with_source(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    source: &str,
    mode: u32,
    inputs: &[u32],
    stride: usize,
) -> Vec<[u32; 4]> {
    assert!(!inputs.is_empty());
    assert_eq!(inputs.len() % stride, 0);
    let count = u32::try_from(inputs.len() / stride).expect("case count fits u32");
    let blocks = count.div_ceil(64);
    let cap = ctx
        .limits()
        .expect("GPU limits")
        .max_compute_workgroups_per_dimension;
    assert!(
        cap > 0,
        "bvh numeric probe requires a nonzero 2D grid capacity"
    );
    assert!(
        u64::from(blocks) <= u64::from(cap) * u64::from(cap),
        "bvh numeric probe requires {blocks} workgroups, exceeding the 2D grid capacity {cap}x{cap}"
    );
    let x = blocks.min(cap);
    let y = blocks.div_ceil(x);
    assert!(y <= cap, "2D grid capacity {cap}x{cap} cannot fit y={y}");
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
        BindingSpec::storage_read_only(2),
        BindingSpec::storage_read_only(3),
        BindingSpec::storage(4),
    ];
    let layout = cache.bind_group_layout(&specs).expect("layout");
    let pipeline = cache
        .compute_pipeline(source, "bvh_probe", &specs)
        .expect("pipeline");
    let dummy_node = pool.upload(&[0u32; 12]).expect("dummy node");
    let dummy_triangle = pool.upload(&[0u32; 16]).expect("dummy triangle");
    let uniform = pool.upload_uniform(&params).expect("uniform");
    let input_buffer = pool.upload(inputs).expect("input");
    let output_buffer = pool
        .upload(&vec![0u32; inputs.len() / stride * 4])
        .expect("output");
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bvh-probe"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: dummy_node.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: dummy_triangle.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("bvh-probe-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bvh-probe-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
    let _ = ctx.queue().expect("queue").submit([encoder.finish()]);
    let raw = pool
        .readback::<u32>(&output_buffer, inputs.len() / stride * 4)
        .expect("readback");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| [chunk[0], chunk[1], chunk[2], chunk[3]])
        .collect()
}

#[test]
fn division_and_reciprocal_match_reference_across_ranges() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut inputs = Vec::new();
    let finite = |raw: u32| {
        let mut bits = raw;
        if ((bits >> 23) & 0xff) == 0xff {
            bits &= !0x0080_0000;
        }
        bits
    };
    for _ in 0..4096 {
        let a = finite(next() as u32);
        let b = finite(next() as u32);
        inputs.extend_from_slice(&[a, b]);
    }
    let explicit = [
        (0x0000_0001u32, 0x3f80_0000u32),
        (0x0000_0001, 0x0000_0002),
        (0x007f_ffff, 0x3f80_0000),
        (0x0080_0000, 0x0000_0001),
        (0x7f7f_ffff, 0x3f00_0000),
        (0x7f7f_ffff, 0x3f80_0000),
        (0x3f80_0000, 0x7f7f_ffff),
        (0x3f80_0000, 0x0000_0001),
        (0x3f80_0000, 0x4049_0fdb),
        (0xbf80_0000, 0x4049_0fdb),
        (0x0000_0000, 0xbf80_0000),
        (0x8000_0000, 0x3f80_0000),
        (0x7f7f_ffff, 0x0000_0001),
        (0x7f80_0000, 0x7f80_0000),
        (0x7f80_0000, 0x3f80_0000),
        (0x3f80_0000, 0x0000_0000),
        (0xbf80_0000, 0x0000_0000),
        (0x0000_0000, 0x0000_0000),
        (0x8000_0000, 0x8000_0000),
        (0x7fc0_0001, 0x3f80_0000),
        (0x3f80_0000, 0x7fc0_0001),
        (0x7f80_0000, 0x0000_0000),
        (0x0000_0000, 0x7f80_0000),
    ];
    for &(a, b) in &explicit {
        inputs.extend_from_slice(&[a, b]);
    }
    let results = run_probe(&ctx, &mut pool, &mut cache, 0, &inputs, 2);
    for (index, result) in results.iter().enumerate() {
        let a = f32::from_bits(inputs[index * 2]);
        let b = f32::from_bits(inputs[index * 2 + 1]);
        let quotient = a / b;
        let expected_div = if quotient.is_nan() {
            0x7fff_ffff
        } else {
            quotient.to_bits()
        };
        assert_eq!(
            result[0],
            expected_div,
            "division case {index} a=0x{:08x} b=0x{:08x}",
            inputs[index * 2],
            inputs[index * 2 + 1]
        );
        let reciprocal = 1.0f32 / b;
        let expected_recip = if reciprocal.is_nan() {
            0x7fff_ffff
        } else {
            reciprocal.to_bits()
        };
        assert_eq!(
            result[1],
            expected_recip,
            "reciprocal case {index} b=0x{:08x}",
            inputs[index * 2 + 1]
        );
    }
}

#[test]
fn sqrt_matches_reference_across_ranges() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let mut state = 0x243f_6a88_85a3_08d3u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut inputs = Vec::new();
    let explicit = [
        0x0000_0000u32,
        0x8000_0000,
        0x0000_0001,
        0x0000_0002,
        0x0000_0003,
        0x0040_0000,
        0x007f_ffff,
        0x0080_0000,
        0x0080_0001,
        0x3f80_0000,
        0x4000_0000,
        0x4040_0000,
        0x7f7f_ffff,
        0x7f00_0000,
        0x7e80_0000,
        0x8000_0001,
        0xbf80_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0001,
        0xffc0_0001,
    ];
    for bits in explicit {
        inputs.push(bits);
    }
    for _ in 0..8192 {
        let mut bits = next() as u32;
        if ((bits >> 23) & 0xff) == 0xff {
            bits &= !0x0080_0000;
        }
        inputs.push(bits);
    }
    let results = run_probe(&ctx, &mut pool, &mut cache, 3, &inputs, 1);
    for (index, result) in results.iter().enumerate() {
        let x = f32::from_bits(inputs[index]);
        let expected = x.sqrt();
        let expected_bits = if expected.is_nan() {
            0x7fff_ffff
        } else {
            expected.to_bits()
        };
        assert_eq!(
            result[0], expected_bits,
            "sqrt case {index} x=0x{:08x}",
            inputs[index]
        );
    }
}

fn slab_inputs(origin: [f32; 3], direction: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> [u32; 12] {
    let mut out = [0u32; 12];
    for (index, value) in origin
        .into_iter()
        .chain(direction)
        .chain(bmin)
        .chain(bmax)
        .enumerate()
    {
        out[index] = value.to_bits();
    }
    out
}

#[test]
fn slab_keeps_finite_subnormal_directions_and_bounds() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let min_subnormal = f32::from_bits(0x0040_0000);
    let axis_min = 500.0f32 * min_subnormal;
    let axis_max = 1000.0f32 * min_subnormal;
    let cases = [
        slab_inputs(
            [0.0, 0.0, 0.0],
            [min_subnormal, 0.0, 0.0],
            [axis_min, -1.0, -1.0],
            [axis_max, 1.0, 1.0],
        ),
        slab_inputs(
            [0.0, 0.0, 0.0],
            [0.0, -min_subnormal, 0.0],
            [-1.0, -axis_max, -1.0],
            [1.0, -axis_min, 1.0],
        ),
        slab_inputs(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, min_subnormal],
            [-1.0, -1.0, axis_min],
            [1.0, 1.0, axis_max],
        ),
        slab_inputs(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [min_subnormal, -1.0, -1.0],
            [f32::from_bits(0x0080_0000), 1.0, 1.0],
        ),
    ];
    let mut inputs = Vec::new();
    for case in cases {
        inputs.extend_from_slice(&case);
    }
    let results = run_probe(&ctx, &mut pool, &mut cache, 1, &inputs, 12);
    let expected_entry = [
        500.0f32.to_bits(),
        500.0f32.to_bits(),
        500.0f32.to_bits(),
        0.0f32.to_bits(),
    ];
    assert_eq!(expected_entry[0], 0x43fa_0000);
    for (index, result) in results.iter().enumerate() {
        assert_eq!(result[0], 1, "slab case {index} must stay valid");
        assert_eq!(
            result[1], expected_entry[index],
            "slab case {index} entry bits"
        );
    }
}

#[test]
fn clear_above_handles_infinities_nan_and_margins() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let inf = f32::INFINITY.to_bits();
    let ninf = f32::NEG_INFINITY.to_bits();
    let nan = f32::NAN.to_bits();
    let cases = [
        (inf, 1.0f32.to_bits(), 1u32),
        (inf, inf, 0u32),
        (inf, nan, 0u32),
        (ninf, (-1.0f32).to_bits(), 0u32),
        (1.0f32.to_bits(), ninf, 1u32),
        (nan, 0.0f32.to_bits(), 0u32),
        (2.0f32.to_bits(), 1.0f32.to_bits(), 1u32),
        (1.000_001f32.to_bits(), 1.0f32.to_bits(), 0u32),
        (1.001f32.to_bits(), 1.0f32.to_bits(), 1u32),
    ];
    let mut inputs = Vec::new();
    for (a, b, _) in cases {
        inputs.extend_from_slice(&[a, b]);
    }
    let results = run_probe(&ctx, &mut pool, &mut cache, 2, &inputs, 2);
    for (index, result) in results.iter().enumerate() {
        assert_eq!(result[0], cases[index].2, "clear_above case {index}");
    }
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

fn division_expected_bits(a_bits: u32, b_bits: u32) -> u32 {
    let value = f32::from_bits(a_bits) / f32::from_bits(b_bits);
    if value.is_nan() {
        0x7fff_ffff
    } else {
        value.to_bits()
    }
}

#[test]
fn perturbed_division_and_reciprocal_seeds_match_reference() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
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
    let mut state = 0x6a09_e667_f3bc_c909u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let finite_normal = |raw: u32| {
        let exponent = 90 + (raw % (165 - 90 + 1));
        let sign = (raw & 1) << 31;
        sign | (exponent << 23) | ((raw >> 1) & 0x007f_ffff)
    };
    for _ in 0..256 {
        let a = finite_normal(next() as u32);
        let b = finite_normal(next() as u32);
        pairs.push((a, b));
    }
    let deltas = [-4i32, -3, -2, 2, 3, 4];
    let mut cases = Vec::new();
    for &(a_bits, b_bits) in &pairs {
        let div_seed = division_seed_bits(a_bits, b_bits);
        let recip_seed = division_seed_bits(0x3f80_0000, b_bits);
        for &delta in &deltas {
            let offset = delta as u32;
            cases.push((a_bits, b_bits, div_seed.wrapping_add(offset), false));
            cases.push((a_bits, b_bits, recip_seed.wrapping_add(offset), true));
        }
    }
    let mut inputs = Vec::with_capacity(cases.len() * 4);
    for &(a_bits, b_bits, seed_bits, reciprocal) in &cases {
        inputs.extend_from_slice(&[a_bits, b_bits, seed_bits, u32::from(reciprocal)]);
    }
    let results = run_probe_with_source(
        &ctx,
        &mut pool,
        &mut cache,
        seed_probe_source(),
        4,
        &inputs,
        4,
    );
    for (index, &(a_bits, b_bits, seed_bits, reciprocal)) in cases.iter().enumerate() {
        let expected = if reciprocal {
            division_expected_bits(0x3f80_0000, b_bits)
        } else {
            division_expected_bits(a_bits, b_bits)
        };
        assert_eq!(
            results[index][0],
            expected,
            "{} seed=0x{seed_bits:08x} a=0x{a_bits:08x} b=0x{b_bits:08x} got 0x{:08x}, expected 0x{expected:08x}",
            if reciprocal {
                "bvh_reciprocal"
            } else {
                "bvh_div"
            },
            results[index][0]
        );
    }
    eprintln!(
        "bvh perturbed-seed division/reciprocal compared {} cases on {:?}",
        cases.len(),
        ctx.wgpu_backend()
    );
}
