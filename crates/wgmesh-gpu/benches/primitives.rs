//! Criterion benchmarks for the `wgmesh-gpu` WGSL primitives.
//!
//! The benchmark selects the GPU through `wgmesh_gpu_testkit::TestSelection`
//! (`WGMESH_TEST_BACKEND`, `WGMESH_TEST_ADAPTER`) and honours
//! `WGMESH_REQUIRE_GPU`. One context, buffer pool and pipeline cache are reused
//! for the whole run. `WGMESH_BENCH_SMOKE=1` restricts sizes to 5000 and sets
//! the Criterion sample size to 10; `WGMESH_BENCH_SIZES` overrides the
//! comma-separated sizes.

#![forbid(unsafe_code)]

use std::fs;
use std::hint::black_box;
use std::path::PathBuf;

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, Throughput};
use serde_json::{Value, json};
use wgmesh_core::{AdapterPreference, Backend, WgMeshError};
use wgmesh_gpu::primitives::{
    KeyValueU32, PairKey, PairKeyValue, compact_u32, csr_build_u32, hash_table_u32, pair_table_u32,
    radix_sort_pairs_u32, scan_exclusive_u32, scan_inclusive_u32, segmented_reduce_f32,
    segmented_reduce_u32, union_find_u32,
};
use wgmesh_gpu::{BufferPool, GpuContext, PipelineCache};
use wgmesh_gpu_testkit::TestSelection;

fn require_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| {
        let value = value.to_string_lossy();
        !matches!(value.to_ascii_lowercase().as_str(), "0" | "false")
    })
}

fn env_string(name: &str) -> Value {
    match std::env::var(name) {
        Ok(value) => Value::String(value),
        Err(std::env::VarError::NotPresent) => Value::Null,
        Err(std::env::VarError::NotUnicode(_)) => json!("<non-unicode>"),
    }
}

fn bench_sizes() -> Vec<usize> {
    if let Some(raw) = std::env::var_os("WGMESH_BENCH_SIZES") {
        let raw = raw.to_string_lossy();
        let sizes: Vec<usize> = raw
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(|part| {
                part.parse::<usize>().unwrap_or_else(|err| {
                    panic!("invalid WGMESH_BENCH_SIZES entry {part:?}: {err}")
                })
            })
            .collect();
        if sizes.is_empty() {
            panic!("WGMESH_BENCH_SIZES must contain at least one size");
        }
        if sizes.contains(&0) {
            panic!("WGMESH_BENCH_SIZES entries must be positive");
        }
        return sizes;
    }
    if require_flag("WGMESH_BENCH_SMOKE") {
        return vec![5000];
    }
    vec![5000, 50_000, 500_000]
}

fn profile_name() -> &'static str {
    if cfg!(debug_assertions) {
        "debug"
    } else {
        "release-bench"
    }
}

fn output_root() -> PathBuf {
    if let Some(home) = std::env::var_os("CRITERION_HOME") {
        PathBuf::from(home)
    } else if let Some(target) = std::env::var_os("CARGO_TARGET_DIR") {
        PathBuf::from(target).join("criterion")
    } else {
        PathBuf::from("target").join("criterion")
    }
}

fn backend_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Cpu => "cpu",
        Backend::Gpu(_) => "gpu",
        Backend::Auto => "auto",
    }
}

fn adapter_json(info: &wgpu::AdapterInfo) -> Value {
    json!({
        "name": info.name,
        "driver": info.driver,
        "driver_info": info.driver_info,
        "vendor": info.vendor,
        "device": info.device,
        "device_type": format!("{:?}", info.device_type),
        "device_pci_bus_id": info.device_pci_bus_id,
        "subgroup_min_size": info.subgroup_min_size,
        "subgroup_max_size": info.subgroup_max_size,
    })
}

fn write_metadata(value: &Value) {
    let root = output_root();
    fs::create_dir_all(&root).unwrap_or_else(|err| {
        panic!(
            "failed to create benchmark metadata directory {}: {err}",
            root.display()
        )
    });
    let path = root.join("wgmesh-primitives-metadata.json");
    let text = serde_json::to_string_pretty(value).expect("serialize primitive metadata");
    fs::write(&path, text)
        .unwrap_or_else(|err| panic!("failed to write metadata {}: {err}", path.display()));
    eprintln!("wrote primitive benchmark metadata: {}", path.display());
}

fn skip_or_fail(reason: &str) {
    if require_flag("WGMESH_REQUIRE_GPU") {
        panic!("GPU required for primitive benchmarks but unavailable: {reason}");
    }
    eprintln!("skipping GPU primitive benchmarks: {reason}");
}

fn bench_scan_exclusive(
    group: &mut BenchmarkGroup<'_, WallTime>,
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n: usize,
) {
    let input: Vec<u32> = (0..n).map(|i| (i as u32 % 17) + 1).collect();
    group.bench_function(format!("scan_exclusive_u32/{n}"), |b| {
        b.iter(|| {
            let out = scan_exclusive_u32(ctx, pool, cache, black_box(&input))
                .expect("scan_exclusive_u32 failed");
            black_box(out)
        });
    });
}

fn bench_scan_inclusive(
    group: &mut BenchmarkGroup<'_, WallTime>,
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n: usize,
) {
    let input: Vec<u32> = (0..n).map(|i| (i as u32 % 17) + 1).collect();
    group.bench_function(format!("scan_inclusive_u32/{n}"), |b| {
        b.iter(|| {
            let out = scan_inclusive_u32(ctx, pool, cache, black_box(&input))
                .expect("scan_inclusive_u32 failed");
            black_box(out)
        });
    });
}

fn bench_compact(
    group: &mut BenchmarkGroup<'_, WallTime>,
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n: usize,
) {
    let values: Vec<u32> = (0..n as u32).collect();
    let mask: Vec<u32> = (0..n).map(|i| u32::from(i % 3 != 0)).collect();
    group.bench_function(format!("compact_u32/{n}"), |b| {
        b.iter(|| {
            let out = compact_u32(ctx, pool, cache, black_box(&values), black_box(&mask))
                .expect("compact_u32 failed");
            black_box(out)
        });
    });
}

fn bench_radix_sort_pairs(
    group: &mut BenchmarkGroup<'_, WallTime>,
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n: usize,
) {
    let keys: Vec<u32> = (0..n)
        .map(|i| (i as u32).wrapping_mul(2_654_435_761))
        .collect();
    let values: Vec<u32> = (0..n as u32).collect();
    group.bench_function(format!("radix_sort_pairs_u32/{n}"), |b| {
        b.iter(|| {
            let out = radix_sort_pairs_u32(ctx, pool, cache, black_box(&keys), black_box(&values))
                .expect("radix_sort_pairs_u32 failed");
            black_box(out)
        });
    });
}

fn segmented_offsets(n: usize) -> Vec<u32> {
    let mut offsets = vec![0u32];
    let mut end = 0usize;
    while end < n {
        end = (end + 64).min(n);
        offsets.push(end as u32);
    }
    offsets
}

fn bench_segmented_reduce_u32(
    group: &mut BenchmarkGroup<'_, WallTime>,
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n: usize,
) {
    let offsets = segmented_offsets(n);
    let values: Vec<u32> = (0..n).map(|i| (i as u32 % 1000) + 1).collect();
    group.bench_function(format!("segmented_reduce_u32/{n}"), |b| {
        b.iter(|| {
            let out =
                segmented_reduce_u32(ctx, pool, cache, black_box(&offsets), black_box(&values))
                    .expect("segmented_reduce_u32 failed");
            black_box(out)
        });
    });
}

fn bench_segmented_reduce_f32(
    group: &mut BenchmarkGroup<'_, WallTime>,
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n: usize,
) {
    let offsets = segmented_offsets(n);
    let values: Vec<f32> = (0..n).map(|i| (i % 100) as f32 * 0.25 + 0.5).collect();
    group.bench_function(format!("segmented_reduce_f32/{n}"), |b| {
        b.iter(|| {
            let out =
                segmented_reduce_f32(ctx, pool, cache, black_box(&offsets), black_box(&values))
                    .expect("segmented_reduce_f32 failed");
            black_box(out)
        });
    });
}

fn bench_hash_table(
    group: &mut BenchmarkGroup<'_, WallTime>,
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n: usize,
) {
    let capacity = (n + 1).next_power_of_two() as u32;
    let entries: Vec<KeyValueU32> = (0..n)
        .map(|i| KeyValueU32 {
            key: i as u32,
            value: (i as u32).wrapping_mul(3),
        })
        .collect();
    let queries: Vec<u32> = (0..n)
        .map(|i| if i % 2 == 0 { i as u32 } else { (n + i) as u32 })
        .collect();
    group.bench_function(format!("hash_table_u32/{n}"), |b| {
        b.iter(|| {
            let out = hash_table_u32(
                ctx,
                pool,
                cache,
                black_box(&entries),
                black_box(&queries),
                capacity,
            )
            .expect("hash_table_u32 failed");
            black_box(out)
        });
    });
}

fn bench_pair_table(
    group: &mut BenchmarkGroup<'_, WallTime>,
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n: usize,
) {
    let entries: Vec<PairKeyValue> = (0..n)
        .map(|i| PairKeyValue {
            key_hi: i as u32 / 100,
            key_lo: i as u32 % 100,
            value: i as u32,
        })
        .collect();
    let queries: Vec<PairKey> = (0..n)
        .map(|i| {
            if i % 2 == 0 {
                PairKey {
                    hi: i as u32 / 100,
                    lo: i as u32 % 100,
                }
            } else {
                PairKey {
                    hi: 1_000_000 + i as u32,
                    lo: i as u32,
                }
            }
        })
        .collect();
    group.bench_function(format!("pair_table_u32/{n}"), |b| {
        b.iter(|| {
            let out = pair_table_u32(ctx, pool, cache, black_box(&entries), black_box(&queries))
                .expect("pair_table_u32 failed");
            black_box(out)
        });
    });
}

fn bench_csr_build(
    group: &mut BenchmarkGroup<'_, WallTime>,
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n: usize,
) {
    let n_rows = (n / 4).max(1) as u32;
    let rows: Vec<u32> = (0..n).map(|i| (i as u32) % n_rows).collect();
    let values: Vec<u32> = (0..n as u32).collect();
    group.bench_function(format!("csr_build_u32/{n}"), |b| {
        b.iter(|| {
            let out = csr_build_u32(
                ctx,
                pool,
                cache,
                n_rows,
                black_box(&rows),
                black_box(&values),
            )
            .expect("csr_build_u32 failed");
            black_box(out)
        });
    });
}

fn bench_union_find(
    group: &mut BenchmarkGroup<'_, WallTime>,
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n: usize,
) {
    let n_vertices = n as u32;
    let edges: Vec<[u32; 2]> = (1..n_vertices).map(|i| [i / 2, i]).collect();
    group.bench_function(format!("union_find_u32/{n}"), |b| {
        b.iter(|| {
            let out = union_find_u32(ctx, pool, cache, n_vertices, black_box(&edges))
                .expect("union_find_u32 failed");
            black_box(out)
        });
    });
}

fn bench_all(
    criterion: &mut Criterion,
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    sizes: &[usize],
) {
    let mut group = criterion.benchmark_group("primitives");
    for &n in sizes {
        group.throughput(Throughput::Elements(n as u64));
        bench_scan_exclusive(&mut group, ctx, pool, cache, n);
        bench_scan_inclusive(&mut group, ctx, pool, cache, n);
        bench_compact(&mut group, ctx, pool, cache, n);
        bench_radix_sort_pairs(&mut group, ctx, pool, cache, n);
        bench_segmented_reduce_u32(&mut group, ctx, pool, cache, n);
        bench_segmented_reduce_f32(&mut group, ctx, pool, cache, n);
        bench_hash_table(&mut group, ctx, pool, cache, n);
        bench_pair_table(&mut group, ctx, pool, cache, n);
        bench_csr_build(&mut group, ctx, pool, cache, n);
        bench_union_find(&mut group, ctx, pool, cache, n);
    }
    group.finish();
}

fn main() {
    let smoke = require_flag("WGMESH_BENCH_SMOKE");
    let sizes = bench_sizes();
    let selection = TestSelection::from_env()
        .unwrap_or_else(|err| panic!("invalid benchmark GPU test selection: {err}"));

    let mut skip_reason: Option<String> = None;
    let ctx = match GpuContext::with_adapter(
        Backend::Gpu(AdapterPreference::Auto),
        selection.backends,
        selection.adapter_filter.as_deref(),
    ) {
        Ok(ctx) if ctx.supports_compute() => Some(ctx),
        Ok(_) => {
            let reason = "GPU context has no compute adapter".to_owned();
            skip_or_fail(&reason);
            skip_reason = Some(reason);
            None
        }
        Err(
            err @ (WgMeshError::NoAdapter(_)
            | WgMeshError::BackendUnsupported(_)
            | WgMeshError::DeviceLost(_)),
        ) => {
            let reason = err.to_string();
            skip_or_fail(&reason);
            skip_reason = Some(reason);
            None
        }
        Err(err) => panic!("unexpected GPU context error: {err}"),
    };

    let (adapter, wgpu_backend) = match &ctx {
        Some(ctx) => {
            let info = ctx.adapter_info().expect("GPU context has adapter info");
            let backend = ctx.wgpu_backend().expect("GPU context has wgpu backend");
            (adapter_json(info), Value::String(format!("{backend:?}")))
        }
        None => (Value::Null, Value::Null),
    };
    let skipped = ctx.is_none();
    let metadata = json!({
        "benchmark": "primitives",
        "criterion_version": "0.8.2",
        "backend": if skipped { "unavailable" } else { backend_name(Backend::Gpu(AdapterPreference::Auto)) },
        "requested_backend": "gpu(AdapterPreference::Auto)",
        "wgpu_backend": wgpu_backend,
        "adapter": adapter,
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "package": "wgmesh-gpu",
        "package_version": env!("CARGO_PKG_VERSION"),
        "rust_version": env!("CARGO_PKG_RUST_VERSION"),
        "profile": profile_name(),
        "debug_assertions": cfg!(debug_assertions),
        "features": [],
        "sizes": sizes,
        "smoke": smoke,
        "sample_size": if smoke { 10 } else { 100 },
        "selection": {
            "WGMESH_TEST_BACKEND": env_string("WGMESH_TEST_BACKEND"),
            "WGMESH_TEST_ADAPTER": env_string("WGMESH_TEST_ADAPTER"),
            "WGMESH_REQUIRE_GPU": env_string("WGMESH_REQUIRE_GPU"),
            "backends_mask": format!("{:?}", selection.backends),
            "adapter_filter": selection.adapter_filter,
        },
        "skipped": skipped,
        "skip_reason": skip_reason,
        "operations": [
            "scan_exclusive_u32",
            "scan_inclusive_u32",
            "compact_u32",
            "radix_sort_pairs_u32",
            "segmented_reduce_u32",
            "segmented_reduce_f32",
            "hash_table_u32",
            "pair_table_u32",
            "csr_build_u32",
            "union_find_u32",
        ],
        "notes": [
            "one GpuContext, BufferPool and PipelineCache are reused for the whole run",
            "hash_table_u32 capacity is the next power of two above the input size",
            "union_find_u32 uses binary-tree edges (i/2, i) over the input size",
            "segmented_reduce uses 64-element segments",
        ],
    });
    write_metadata(&metadata);

    let Some(ctx) = ctx else {
        return;
    };

    let mut pool = BufferPool::from_context(&ctx).expect("create GPU buffer pool for benchmarks");
    let mut cache = PipelineCache::new(ctx.device().expect("GPU context has device"));
    let mut criterion = Criterion::default();
    if smoke {
        criterion = criterion.sample_size(10);
    }
    let mut criterion = criterion.configure_from_args();
    bench_all(&mut criterion, &ctx, &mut pool, &mut cache, &sizes);
    criterion.final_summary();
}
