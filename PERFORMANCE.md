# WgMesh Performance Report: Windows Local Benchmark (2026-12-26)

## Scope

This is a point-in-time local Windows benchmark report for the tree at commit
`5d7fb66` (`5d7fb6654c877383a1366d25dbc2076fd64b3e15`), measured on 2026-12-26.
It covers Criterion measurements of wgmesh GPU stages, same-host CPU stages and
GPU primitives on two GPUs (Vulkan and DX12), plus an approximate CuMesh CUDA
reference on the RTX 3060 and a hosted macOS Metal reference table. The CuMesh
RTX 3060 column and the hosted macOS Metal table are carried over unchanged
from the report of 2026-12-25 and were not re-run.

This is **report-only** and **not a CI performance gate**. Measurements are
environment-specific: hardware, drivers, operating system, background load and
sample counts all affect the results. Do not treat the numbers as portable
across machines or runner images.

For build/run commands, benchmark environment variables and the separate
regression-gate policy, see the
[Benchmarks and performance gate](README.md#benchmarks-and-performance-gate)
section of `README.md`.

## Environment

| Component | Details |
|---|---|
| Windows host | Windows x86_64. All four Windows cells ran on the same host CPU: AMD Ryzen 7 3700X 8-Core Processor, 8 cores / 16 logical processors. |
| GPU A | Adapter `NVIDIA GeForce RTX 3060`, 12 GB. Vulkan driver `NVIDIA`, driver_info `621.47`; DX12 driver `32.0.16.2147`, driver_info empty. |
| GPU B | Adapter `Radeon RX 570 Series`. Vulkan driver `AMD proprietary driver`, driver_info `26.5.2 (AMD proprietary shader compiler)`; DX12 driver `31.0.21925.1001`, driver_info empty. |
| wgpu backends | Vulkan and DX12 with explicit adapter selection (`WGMESH_REQUIRE_GPU=1`, `WGMESH_TEST_BACKEND`, `WGMESH_TEST_ADAPTER`). Selection failed closed on a missing or ambiguous adapter. |
| CuMesh reference | RTX 3060 CUDA; Python 3.11.9; PyTorch 2.5.1+cu124 (CUDA 12.4); CuMesh commit `12289e1062f0603f2f0d0771b02e1395d247f26f`. |
| Hosted macOS reference (optional table below) | Hosted macOS arm64 VM, paravirtual Metal adapter reported as `Apple Paravirtual device` in the hosted runner notes/README; adapter metadata was absent from the hosted artifact. Report-only CI run `51806316174` at commit `e28308b`. |

All four Windows cells (`rx570-vulkan`, `rx570-dx12`, `rtx3060-vulkan` and
`rtx3060-dx12`) ran sequentially, one benchmark process at a time. Every
`cargo bench` invocation recorded exit code 0 except the `rx570-dx12`
primitives invocation: its exit code was not recorded because its wrapper
script was edited while it ran and failed only after the benchmark process had
finished. Its console log shows all 20 primitive benchmarks completed.

## Methodology

### wgmesh Criterion benchmarks

- Criterion 0.8.2; targets `wgmesh-gpu::primitives` and `wgmesh::stages`;
  sizes `5000` and `50000` (`WGMESH_BENCH_SIZES=5000,50000`); flags
  `--noplot --warm-up-time 1 --measurement-time 3 --sample-size 10`.
- Mean point estimates are reported in milliseconds (ms). Small values keep
  extra decimals so they do not round to zero. Ratios are computed from
  unrounded mean values.
- 64 estimates per cell: 44 stage estimates (11 stages x CPU/GPU x 2 sizes) and
  20 primitive estimates (10 operations x 2 sizes). All four cells produced the
  full set.
- Each cell was run as separate filtered `cargo bench` invocations with the
  same flags: `prims` (primitives target), `stages-fast` (`upload`,
  `preprocess`, `readback`, `xatlas_only`, `simplify`, `remesh`, `bvh_*`) and
  `stages-slow` (`charts`, `xatlas_total`). The `rx570-vulkan` cell ran its
  `bvh_*` stages in a separate `stages-bvh` invocation. Every estimate has its
  own warm-up and measurement.
- The optional bunny stage was skipped because no bunny cache was present (no
  download attempted), leaving 64 Criterion benchmark directories per cell
  rather than 66.
- **Metadata discrepancy:** the metadata JSON files report `sample_size: 100`
  because the non-smoke value is hardcoded, while the CLI flags and run logs
  used `--sample-size 10` and collected 10 samples per estimate. The reported
  estimates come from the 10-sample runs.

Stage definitions and timing boundaries:

- Synthetic grid meshes: 5000 faces / 2601 vertices and 50000 faces / 25326
  vertices; `bvh_*` stages use 256 deterministic ray or distance queries.
- `simplify` targets `max(faces / 2, 1)` faces; `remesh` uses resolution 64 and
  band 1.0.
- `xatlas_only` is CPU-only and runs on CPU-precomputed charts;
  `xatlas_total` includes cleanup, chart computation, xatlas compute/pack and
  assembly (xatlas compute and pack are not exposed separately).
- GPU stage timings include facade readback where results return to the CPU
  (`preprocess`, `charts`, `readback`, `xatlas_total` and query stages; GPU
  `uv_unwrap` copies mesh data back before CPU xatlas work and GPU `charts`
  performs chart/control readback). GPU `upload` includes an empty
  queue submit per iteration to bound staging memory; CPU `upload` and
  `readback` measure validation/clone work.
- CPU-backed meshes build the CPU BVH on the first query call and reuse it
  until `clear_cache` or a mutating operation, matching the GPU path; GPU
  meshes build the GPU BVH on the first call (warmup) and reuse the cached
  BVH on measured calls. Query `OpStats` are recorded after one warm call;
  `first_call` entries record the cold BVH build.
- `Throughput::Elements(faces)` is used for every stage; one GPU context and
  buffer pool are reused for the whole run; executors created for fresh meshes
  share the context-owned pipeline cache.
- `hash_table_u32` capacity is the next power of two above the input size;
  `union_find_u32` uses binary-tree edges `(i/2, i)`; `segmented_reduce` uses
  64-element segments.

### CuMesh reference

The CuMesh reference harness ran on the RTX 3060 with CUDA and mapped the
wgmesh stage IDs to the nearest CuMesh operations. It used the same synthetic
grid meshes, the same 256 deterministic queries and matching option defaults
where applicable (for example `simplify` target `max(faces // 2, 1)`, `remesh`
resolution 64 / band 1.0, and watertight signed distance mode).

- Timing protocol: one untimed warmup, then at least 10 samples with a 3 s
  measurement budget capped at 200 samples per stage. Fast stages hit the
  200-sample cap; slower stages collected 10-101 samples. Means are reported in
  the tables below.
- Wall time includes the post-operation `torch.cuda.synchronize()` and CPU
  copies where the wgmesh facade returns CPU data. CuMesh paths involving
  Python loops include that interpreter overhead.
- All 22 stage/size results (11 stages x 2 sizes) completed with status `ok`;
  the full run took about 59 s.
- `bvh_*` query stages exclude BVH construction on the CuMesh side: one BVH is
  built per size before timing (2.699 ms at 5000 faces, 33.814 ms at 50000
  faces) and shared across the three query stages.

### Reading the tables

All stage, primitive and CuMesh values are mean times in ms. Criterion means are
the `mean.point_estimate` values from the per-benchmark `estimates.json` files;
CuMesh means are the `stats.mean_s` values from the CuMesh results JSON. Tables
are derived from the raw run artifacts, and ratios are computed before rounding.

## Tables

### a. GPU stage means (ms)

CuMesh column is an approximate mapping (see the side-by-side notes below);
`preprocess` in particular is not a like-for-like comparison.

**Size 5000**

| Stage | RX 570 Vulkan | RX 570 DX12 | RTX 3060 Vulkan | RTX 3060 DX12 | CuMesh RTX 3060 (approx) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `upload` | 0.125 | 0.107 | 0.0670 | 0.126 | 0.0984 |
| `preprocess` | 9.246 | 16.323 | 7.636 | 18.279 | 0.446 |
| `charts` | 2219.755 | 2256.653 | 756.674 | 769.681 | 187.797 |
| `readback` | 0.196 | 0.197 | 0.137 | 0.187 | 0.140 |
| `xatlas_total` | 2372.741 | 2383.912 | 1010.300 | 937.215 | 367.482 |
| `xatlas_only` † | 159.871 | 158.508 | 153.918 | 147.978 | 161.176 |
| `simplify` | 36.748 | 32.853 | 26.470 | 24.542 | 8.478 |
| `remesh` | 31.635 | 28.356 | 11.327 | 12.032 | 10.739 |
| `bvh_ray` | 2.666 | 2.840 | 0.723 | 0.705 | 0.396 |
| `bvh_unsigned` | 3.120 | 3.283 | 0.835 | 0.906 | 0.305 |
| `bvh_signed` | 4.174 | 4.389 | 1.192 | 1.175 | 0.401 |

**Size 50000**

| Stage | RX 570 Vulkan | RX 570 DX12 | RTX 3060 Vulkan | RTX 3060 DX12 | CuMesh RTX 3060 (approx) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `upload` | 1.287 | 0.568 | 0.858 | 0.419 | 0.372 |
| `preprocess` | 26.048 | 28.086 | 13.998 | 14.688 | 1.355 |
| `charts` | 2528.375 | 2553.698 | 838.893 | 855.893 | 262.895 |
| `readback` | 0.876 | 0.954 | 0.304 | 0.382 | 0.255 |
| `xatlas_total` | 3508.389 | 3516.634 | 1783.680 | 1823.250 | 1678.792 |
| `xatlas_only` † | 873.367 | 960.667 | 931.207 | 883.819 | 1139.203 |
| `simplify` | 69.568 | 78.468 | 48.090 | 37.438 | 29.851 |
| `remesh` | 64.186 | 99.554 | 19.774 | 21.338 | 47.418 |
| `bvh_ray` | 5.466 | 5.364 | 1.205 | 1.243 | 0.896 |
| `bvh_unsigned` | 5.638 | 5.799 | 1.466 | 1.480 | 0.611 |
| `bvh_signed` | 7.016 | 7.890 | 2.014 | 1.866 | 0.654 |

† `xatlas_only` is a CPU-only measurement inside each wgmesh backend cell; its
cross-cell differences are host-CPU run variance, not GPU or backend results.
The CuMesh column is a different approximate reconstructed path (see mapping
notes), so this CPU-only statement does not apply to it.

### b. Same-host CPU vs GPU stage means (RTX 3060 host, wgmesh CPU backend)

CPU and GPU values are from the `rtx3060-vulkan` cell. A GPU/CPU ratio above
1.00x means the GPU path took longer than the CPU path; below 1.00x means the
GPU path was faster. `xatlas_only` is CPU-only on both configurations, so its
two columns are two CPU runs of the same stage.

**Size 5000**

| Stage | CPU (ms) | RTX 3060 Vulkan GPU (ms) | GPU/CPU |
| --- | ---: | ---: | ---: |
| `upload` | 0.0162 | 0.0670 | 4.14x |
| `preprocess` | 1.253 | 7.636 | 6.10x |
| `charts` | 121.240 | 756.674 | 6.24x |
| `readback` | 0.00422 | 0.137 | 32.48x |
| `xatlas_total` | 289.685 | 1010.300 | 3.49x |
| `xatlas_only` | 156.031 | 153.918 | 0.99x |
| `simplify` | 10.337 | 26.470 | 2.56x |
| `remesh` | 18.985 | 11.327 | 0.60x |
| `bvh_ray` | 0.0548 | 0.723 | 13.20x |
| `bvh_unsigned` | 0.0899 | 0.835 | 9.30x |
| `bvh_signed` | 0.118 | 1.192 | 10.07x |

**Size 50000**

| Stage | CPU (ms) | RTX 3060 Vulkan GPU (ms) | GPU/CPU |
| --- | ---: | ---: | ---: |
| `upload` | 0.164 | 0.858 | 5.24x |
| `preprocess` | 17.543 | 13.998 | 0.80x |
| `charts` | 1033.452 | 838.893 | 0.81x |
| `readback` | 0.0344 | 0.304 | 8.83x |
| `xatlas_total` | 1937.110 | 1783.680 | 0.92x |
| `xatlas_only` | 1093.976 | 931.207 | 0.85x |
| `simplify` | 52.609 | 48.090 | 0.91x |
| `remesh` | 43.989 | 19.774 | 0.45x |
| `bvh_ray` | 0.0639 | 1.205 | 18.84x |
| `bvh_unsigned` | 0.182 | 1.466 | 8.07x |
| `bvh_signed` | 0.203 | 2.014 | 9.94x |

### c. GPU primitives (ms)

**Size 5000**

| Operation | RX 570 Vulkan | RX 570 DX12 | RTX 3060 Vulkan | RTX 3060 DX12 |
| --- | ---: | ---: | ---: | ---: |
| `scan_exclusive_u32` | 0.274 | 0.220 | 0.154 | 0.249 |
| `scan_inclusive_u32` | 0.301 | 0.252 | 0.228 | 0.286 |
| `compact_u32` | 0.311 | 0.285 | 0.253 | 0.329 |
| `radix_sort_pairs_u32` | 0.657 | 0.611 | 0.471 | 0.515 |
| `segmented_reduce_u32` | 0.246 | 0.233 | 0.162 | 0.244 |
| `segmented_reduce_f32` | 0.260 | 0.269 | 0.168 | 0.263 |
| `hash_table_u32` | 0.397 | 0.386 | 0.306 | 0.392 |
| `pair_table_u32` | 3.625 | 3.182 | 1.452 | 1.512 |
| `csr_build_u32` | 0.813 | 0.663 | 0.422 | 0.669 |
| `union_find_u32` | 0.782 | 0.684 | 0.440 | 0.800 |

**Size 50000**

| Operation | RX 570 Vulkan | RX 570 DX12 | RTX 3060 Vulkan | RTX 3060 DX12 |
| --- | ---: | ---: | ---: | ---: |
| `scan_exclusive_u32` | 0.568 | 0.502 | 0.220 | 0.347 |
| `scan_inclusive_u32` | 0.552 | 0.480 | 0.236 | 0.344 |
| `compact_u32` | 0.691 | 0.672 | 0.279 | 0.422 |
| `radix_sort_pairs_u32` | 1.444 | 1.247 | 0.565 | 0.624 |
| `segmented_reduce_u32` | 0.358 | 0.337 | 0.175 | 0.221 |
| `segmented_reduce_f32` | 0.338 | 0.356 | 0.212 | 0.257 |
| `hash_table_u32` | 1.535 | 1.613 | 0.702 | 1.076 |
| `pair_table_u32` | 27.272 | 23.340 | 8.049 | 8.416 |
| `csr_build_u32` | 1.641 | 1.451 | 0.687 | 0.725 |
| `union_find_u32` | 2.256 | 2.046 | 0.547 | 1.151 |

### d. CuMesh RTX 3060 CUDA side-by-side (approximate)

The last column is the CuMesh speedup relative to the wgmesh RTX 3060 Vulkan
GPU path (`wgmesh GPU / CuMesh`); above 1.00x means CuMesh was faster, below
1.00x means wgmesh was faster. All mappings are name-based approximations.

**Size 5000**

| Stage | wgmesh Vulkan GPU (ms) | wgmesh CPU (ms) | CuMesh CUDA (ms) | CuMesh speedup vs wgmesh GPU |
| --- | ---: | ---: | ---: | ---: |
| `upload` | 0.0670 | 0.0162 | 0.0984 | 0.68x |
| `preprocess` | 7.636 | 1.253 | 0.446 | 17.13x |
| `charts` | 756.674 | 121.240 | 187.797 | 4.03x |
| `readback` | 0.137 | 0.00422 | 0.140 | 0.98x |
| `xatlas_total` | 1010.300 | 289.685 | 367.482 | 2.75x |
| `xatlas_only` † | 153.918 | 156.031 | 161.176 | 0.95x |
| `simplify` | 26.470 | 10.337 | 8.478 | 3.12x |
| `remesh` | 11.327 | 18.985 | 10.739 | 1.05x |
| `bvh_ray` | 0.723 | 0.0548 | 0.396 | 1.83x |
| `bvh_unsigned` | 0.835 | 0.0899 | 0.305 | 2.74x |
| `bvh_signed` | 1.192 | 0.118 | 0.401 | 2.97x |

**Size 50000**

| Stage | wgmesh Vulkan GPU (ms) | wgmesh CPU (ms) | CuMesh CUDA (ms) | CuMesh speedup vs wgmesh GPU |
| --- | ---: | ---: | ---: | ---: |
| `upload` | 0.858 | 0.164 | 0.372 | 2.30x |
| `preprocess` | 13.998 | 17.543 | 1.355 | 10.33x |
| `charts` | 838.893 | 1033.452 | 262.895 | 3.19x |
| `readback` | 0.304 | 0.0344 | 0.255 | 1.19x |
| `xatlas_total` | 1783.680 | 1937.110 | 1678.792 | 1.06x |
| `xatlas_only` † | 931.207 | 1093.976 | 1139.203 | 0.82x |
| `simplify` | 48.090 | 52.609 | 29.851 | 1.61x |
| `remesh` | 19.774 | 43.989 | 47.418 | 0.42x |
| `bvh_ray` | 1.205 | 0.0639 | 0.896 | 1.34x |
| `bvh_unsigned` | 1.466 | 0.182 | 0.611 | 2.40x |
| `bvh_signed` | 2.014 | 0.203 | 0.654 | 3.08x |

† wgmesh `xatlas_only` timings are CPU-only; the CuMesh value is the
approximate reconstructed path including GPU reads/transfers/gathers (see
mapping notes).

Mapping notes and caveats:

- **All rows are approximate.** CuMesh is Python + PyTorch + CUDA extensions;
  wgmesh is Rust + wgpu. Inputs match, but kernel structure, allocation/caching
  behavior and host overhead differ, so treat differences as directional.
- **`preprocess` is not directly comparable.** The CuMesh proxy covers a subset
  of connectivity and geometry work (edges and normals plus readback) rather
  than wgmesh's full `Mesh::connectivity` + `Mesh::geometry` payload. The large
  ratio is a workload difference, not a like-for-like speedup.
- **`xatlas_only` is a reconstructed internal path** on the CuMesh side (not a
  public single API). It includes GPU reads, gathers and D2D/D2H chart
  transfers that wgmesh's CPU-only `xatlas_only` does not perform; this explains
  the near-parity at 5000 faces and CuMesh being slower at 50000 faces.
- **`remesh`:** both sides' timed calls include BVH construction. The
  asymmetry is that CuMesh's center/scale were precomputed outside timing while
  wgmesh resolves its grid inside the timed call.
- **`bvh_*`:** CuMesh BVH construction is excluded (built once per size before
  timing and shared across the three query stages). wgmesh GPU BVH is cached
  after warmup; the CPU BVH is built on the first call and reused. Query
  timings include GPU upload and readback where applicable.
- **`charts` at 50000 faces:** the CuMesh mean of 0.263 s is inflated by two
  early outliers (0.506 s and 0.417 s); the median is 0.218 s. The ratio in the
  table uses the mean; a median-based ratio would be larger.
- **`upload` / `readback`:** approximate proxy semantics. CuMesh `upload`
  includes `CuMesh.init`; `readback` includes CuMesh D2D copies before the D2H
  copy. wgmesh uses its own staging/validation path.
- **`charts` / `xatlas_total` option defaults** match the wgmesh defaults where
  applicable, but chart/cleanup implementations and Python loop overhead differ;
  `simplify` uses different decimation implementations.

### e. Hosted macOS Metal reference vs local RTX 3060 Vulkan (stages, ms)

This table is **report-only reference data, not a Windows cell**. Hosted Metal
values come from CI run `51806316174` at commit `e28308b` on a hosted macOS
arm64 VM (paravirtual Metal adapter reported as `Apple Paravirtual device` in
the hosted runner notes/README; adapter metadata was absent from the hosted
artifact), while the Vulkan column comes from this Windows report at commit
`5d7fb66` on the RTX 3060. Machine, OS, adapter and commit differ, and the
paravirtual Metal numbers are **not representative of physical Apple Silicon**.
Hosted rows are excluded from the Windows cells and Windows ratios.
`Metal/Vulkan = macOS time / Windows RTX 3060 Vulkan time`; above 1.00x means
the macOS run took longer.

| Stage | macOS Metal 5000 | macOS Metal 50000 | RTX 3060 Vulkan 5000 | RTX 3060 Vulkan 50000 | Metal/Vulkan 5000 | Metal/Vulkan 50000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `upload` | 0.747 | 1.245 | 0.0670 | 0.858 | 11.15x | 1.45x |
| `preprocess` | 803.562 | 486.085 | 7.636 | 13.998 | 105.23x | 34.73x |
| `charts` | 4447.311 | 4047.951 | 756.674 | 838.893 | 5.88x | 4.83x |
| `readback` | 0.789 | 2.016 | 0.137 | 0.304 | 5.76x | 6.63x |
| `xatlas_total` | 4606.659 | 5177.990 | 1010.300 | 1783.680 | 4.56x | 2.90x |
| `xatlas_only` † | 122.142 | 581.392 | 153.918 | 931.207 | n/a | n/a |
| `simplify` | 834.056 | 1057.889 | 26.470 | 48.090 | 31.51x | 22.00x |
| `remesh` | 562.385 | 618.221 | 11.327 | 19.774 | 49.65x | 31.26x |
| `bvh_ray` | 4.723 | 7.511 | 0.723 | 1.205 | 6.53x | 6.23x |
| `bvh_unsigned` | 4.706 | 6.425 | 0.835 | 1.466 | 5.63x | 4.38x |
| `bvh_signed` | 5.386 | 6.955 | 1.192 | 2.014 | 4.52x | 3.45x |

† CPU-only stage on both sides; timings compare macOS host CPU with Windows
host CPU, not Metal/Vulkan.

## Key findings

### Changes since the report of 2026-12-25

Comparison basis: same host, same protocol, commits `99de9fa` (previous
report) and `5d7fb66` (this run), 10 samples per estimate, so treat small
differences as noise. For the primitives whose code did not change, the
previous/this run ratio ranged from 0.96x (`scan_inclusive_u32` at 5000) to
1.60x (`scan_exclusive_u32` at 50000). Ratios below are previous / this run,
given as 5000 / 50000 faces.

**Stage means before / after, RTX 3060 Vulkan cell**

| Stage | Size | GPU previous (ms) | GPU this run (ms) | GPU previous / this run | CPU previous (ms) | CPU this run (ms) | CPU previous / this run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `upload` | 5000 | 0.134 | 0.0670 | 1.99x | 0.0196 | 0.0162 | 1.21x |
| `preprocess` | 5000 | 46.870 | 7.636 | 6.14x | 1.483 | 1.253 | 1.18x |
| `charts` | 5000 | 779.178 | 756.674 | 1.03x | 275.589 | 121.240 | 2.27x |
| `readback` | 5000 | 0.154 | 0.137 | 1.12x | 0.00518 | 0.00422 | 1.23x |
| `xatlas_total` | 5000 | 1032.043 | 1010.300 | 1.02x | 469.340 | 289.685 | 1.62x |
| `xatlas_only` | 5000 | 183.002 | 153.918 | 1.19x | 188.048 | 156.031 | 1.21x |
| `simplify` | 5000 | 98.177 | 26.470 | 3.71x | 26.995 | 10.337 | 2.61x |
| `remesh` | 5000 | 77.902 | 11.327 | 6.88x | 132.745 | 18.985 | 6.99x |
| `bvh_ray` | 5000 | 0.714 | 0.723 | 0.99x | 1.478 | 0.0548 | 26.98x |
| `bvh_unsigned` | 5000 | 0.885 | 0.835 | 1.06x | 1.733 | 0.0899 | 19.28x |
| `bvh_signed` | 5000 | 1.212 | 1.192 | 1.02x | 1.999 | 0.118 | 16.89x |
| `upload` | 50000 | 0.928 | 0.858 | 1.08x | 0.149 | 0.164 | 0.91x |
| `preprocess` | 50000 | 80.087 | 13.998 | 5.72x | 16.547 | 17.543 | 0.94x |
| `charts` | 50000 | 1486.632 | 838.893 | 1.77x | 3081.671 | 1033.452 | 2.98x |
| `readback` | 50000 | 0.424 | 0.304 | 1.39x | 0.0251 | 0.0344 | 0.73x |
| `xatlas_total` | 50000 | 2508.325 | 1783.680 | 1.41x | 4073.497 | 1937.110 | 2.10x |
| `xatlas_only` | 50000 | 963.502 | 931.207 | 1.03x | 966.717 | 1093.976 | 0.88x |
| `simplify` | 50000 | 234.186 | 48.090 | 4.87x | 58.414 | 52.609 | 1.11x |
| `remesh` | 50000 | 90.008 | 19.774 | 4.55x | 224.611 | 43.989 | 5.11x |
| `bvh_ray` | 50000 | 1.380 | 1.205 | 1.15x | 15.411 | 0.0639 | 240.98x |
| `bvh_unsigned` | 50000 | 1.543 | 1.466 | 1.05x | 16.503 | 0.182 | 90.81x |
| `bvh_signed` | 50000 | 2.177 | 2.014 | 1.08x | 16.047 | 0.203 | 79.23x |

**Primitives before / after, RTX 3060 Vulkan cell**

| Operation | Size | Previous (ms) | This run (ms) | Previous / this run |
| --- | ---: | ---: | ---: | ---: |
| `scan_exclusive_u32` | 5000 | 0.181 | 0.154 | 1.17x |
| `scan_inclusive_u32` | 5000 | 0.219 | 0.228 | 0.96x |
| `compact_u32` | 5000 | 0.256 | 0.253 | 1.01x |
| `radix_sort_pairs_u32` | 5000 | 0.463 | 0.471 | 0.98x |
| `segmented_reduce_u32` | 5000 | 0.187 | 0.162 | 1.16x |
| `segmented_reduce_f32` | 5000 | 0.214 | 0.168 | 1.28x |
| `hash_table_u32` | 5000 | 0.385 | 0.306 | 1.26x |
| `pair_table_u32` | 5000 | 1.604 | 1.452 | 1.10x |
| `csr_build_u32` | 5000 | 0.520 | 0.422 | 1.23x |
| `union_find_u32` | 5000 | 0.564 | 0.440 | 1.28x |
| `scan_exclusive_u32` | 50000 | 0.352 | 0.220 | 1.60x |
| `scan_inclusive_u32` | 50000 | 0.348 | 0.236 | 1.48x |
| `compact_u32` | 50000 | 0.430 | 0.279 | 1.54x |
| `radix_sort_pairs_u32` | 50000 | 1.384 | 0.565 | 2.45x |
| `segmented_reduce_u32` | 50000 | 0.207 | 0.175 | 1.18x |
| `segmented_reduce_f32` | 50000 | 0.268 | 0.212 | 1.26x |
| `hash_table_u32` | 50000 | 1.033 | 0.702 | 1.47x |
| `pair_table_u32` | 50000 | 9.762 | 8.049 | 1.21x |
| `csr_build_u32` | 50000 | 1.547 | 0.687 | 2.25x |
| `union_find_u32` | 50000 | 0.823 | 0.547 | 1.50x |

Code changes between the two commits and the rows they explain:

- `226dc29` and `2ab7b5a` (one pipeline cache per GPU context, shared by
  executors for fresh meshes and the GPU BVH build): GPU `preprocess`
  (6.14x / 5.72x), `simplify` (3.71x / 4.87x) and `remesh` (6.88x / 4.55x)
  are the largest GPU drops; fresh meshes no longer compile their own
  pipelines. GPU `bvh_*` rows stayed near parity (0.99x-1.15x).
- `94d6e07` (parallel radix kernels instead of serial scan kernels):
  `csr_build_u32` (1.23x / 2.25x) and `pair_table_u32` (1.10x / 1.21x)
  improved; `radix_sort_pairs_u32` was 0.98x at 5000 and 2.45x at 50000.
- `5967d1b` and `7593d22` (one queue submit per chart readback): GPU `charts`
  (1.03x / 1.77x) and GPU `xatlas_total` (1.02x / 1.41x).
- `ab836bc` and `ea84b3c` (CPU BVH cache and rayon batched queries): the CPU
  `bvh_*` rows show 16.89x-26.98x at 5000 and 79.23x-240.98x at 50000, but
  they are not a like-for-like comparison. The previous report rebuilt the CPU
  BVH inside every timed call; this run queries a BVH built on the first call
  and reused, like the GPU path. The ratios mix that moved build with the rayon
  batched queries, and this run cannot separate the two, so they are not a
  speed-up of the query code. The CPU `remesh` stage (6.99x / 5.11x) still
  builds its own BVH on every call and samples its narrow band through the
  batched closest-point queries (`closest_points`, `closest_points_within`),
  which the same commit moved to rayon.
- `5863f82` and `f7341ee` (rayon in independent CPU chart loops): CPU `charts`
  (2.27x / 2.98x) and CPU `xatlas_total` (1.62x / 2.10x).
- CPU `simplify` also shows lower times (2.61x / 1.11x). No commit between the
  two reports changed the CPU simplification code, and the previous report
  already recorded CPU `simplify` at 5000 faces from 12.392 ms (`rx570-dx12`)
  to 29.778 ms (`rx570-vulkan`) across its cells, so this difference is not
  attributed to a code change.

### RTX 3060 vs RX 570 (Vulkan)

At both sizes the RTX 3060 was faster on all 10 GPU stages; the smallest margin
was `preprocess` at 5000 faces (7.636 vs 9.246 ms, 1.21x). `xatlas_only` is
CPU-only and excluded from backend comparisons. Notable gains included:

- `charts`: 756.674 ms vs 2219.755 ms (2.93x) at 5000 faces; 838.893 ms vs
  2528.375 ms (3.01x) at 50000 faces.
- `xatlas_total`: 1010.300 ms vs 2372.741 ms (2.35x) at 5000 faces; 1783.680
  ms vs 3508.389 ms (1.97x) at 50000 faces.
- `readback`: 0.137 vs 0.196 ms (1.43x) at 5000 faces; 0.304 vs 0.876 ms
  (2.88x) at 50000 faces. `preprocess` at 50000 faces: 13.998 vs 26.048 ms
  (1.86x).
- BVH stages: roughly 3.5x-4.5x faster. At 5000 faces: `bvh_ray` 0.723 vs
  2.666 ms (3.69x), `bvh_unsigned` 0.835 vs 3.120 ms (3.73x), `bvh_signed`
  1.192 vs 4.174 ms (3.50x). At 50000 faces: `bvh_ray` 1.205 vs 5.466 ms
  (4.54x), `bvh_unsigned` 1.466 vs 5.638 ms (3.85x), `bvh_signed` 2.014 vs
  7.016 ms (3.48x).
- `simplify`: 26.470 vs 36.748 ms (1.39x) at 5000; 48.090 vs 69.568 ms
  (1.45x) at 50000. `remesh`: 11.327 vs 31.635 ms (2.79x) at 5000; 19.774 vs
  64.186 ms (3.25x) at 50000.

GPU primitives were 1.23x-4.12x faster on the RTX 3060 (Vulkan). The smallest
gain was `compact_u32` at 5000 faces (0.253 vs 0.311 ms, 1.23x); larger gains
included `union_find_u32` at 50000 (0.547 vs 2.256 ms, 4.12x),
`pair_table_u32` (2.50x / 3.39x), `csr_build_u32` (1.93x / 2.39x) and
`radix_sort_pairs_u32` at 50000 (0.565 vs 1.444 ms, 2.55x).

### Vulkan vs DX12

- **RTX 3060, 5000 faces:** Vulkan was faster on 6 of the 10 GPU stages
  (`upload` 1.87x, `preprocess` 2.39x, `readback` 1.36x, `remesh` 1.06x,
  `bvh_unsigned` 1.08x, `charts` 1.02x); DX12 was faster for `xatlas_total`
  (0.93x), `simplify` (0.93x), `bvh_ray` (0.98x) and `bvh_signed` (0.99x).
  Vulkan was faster on all 10 primitives (1.04x-1.82x).
- **RTX 3060, 50000 faces:** mostly within about 10%. DX12 was faster for
  `upload` (0.419 vs 0.858 ms), `simplify` (37.438 vs 48.090 ms) and slightly
  for `bvh_signed` (1.866 vs 2.014 ms); Vulkan was faster for `readback`
  (0.304 vs 0.382 ms); `preprocess`, `charts`, `xatlas_total`, `remesh`,
  `bvh_ray` and `bvh_unsigned` were close (within about 8%). Vulkan was faster
  on all 10 primitives (1.05x-2.10x).
- **RX 570:** at 5000 faces the result was mixed: DX12 was faster for `upload`
  (0.107 vs 0.125 ms), `simplify` (32.853 vs 36.748 ms) and `remesh` (28.356
  vs 31.635 ms); Vulkan was faster for `preprocess` (9.246 vs 16.323 ms) and
  the BVH stages (1.05x-1.07x); `charts`, `readback` and `xatlas_total` were
  near parity (within 2%). At 50000 faces DX12 was faster for `upload` (0.568
  vs 1.287 ms) and slightly for `bvh_ray` (5.364 vs 5.466 ms); Vulkan was
  faster for `remesh` (64.186 vs 99.554 ms), `bvh_signed` (7.016 vs 7.890 ms),
  `readback`, `simplify` and `preprocess`; `charts`, `xatlas_total` and
  `bvh_unsigned` were near parity (within 3%). On the RX 570, DX12 was faster
  on most primitives (DX12/Vulkan about 0.80x-0.97x at 5000 and 0.86x-0.97x at
  50000), with `segmented_reduce_f32` faster on Vulkan at both sizes and
  `hash_table_u32` faster on Vulkan at 50000.
- `xatlas_only` is CPU-only and excluded from these backend comparisons.
- These backend differences are modest relative to the RTX 3060 vs RX 570
  gaps, and the 10-sample protocol is not sufficient to make strong claims about
  small differences. Treat them as directional.

### CuMesh vs wgmesh on the RTX 3060 (approximate)

- CuMesh was faster on `charts` (4.03x at 5000, 3.19x at 50000), `simplify`
  (3.12x / 1.61x), `xatlas_total` (2.75x / 1.06x) and `bvh_*` (1.34x-3.08x).
  `remesh` was near parity at 5000 faces (1.05x), and wgmesh was faster at
  50000 faces (0.42x).
- `upload` and `readback` were faster on wgmesh at 5000 faces (0.68x-0.98x)
  and faster on CuMesh at 50000 faces (1.19x-2.30x).
- `xatlas_only` was near parity at 5000 faces (0.95x) and CuMesh was slower
  at 50000 faces (0.82x) under the reconstructed path with extra GPU reads,
  transfers and gathers.
- `preprocess` is not comparable: the CuMesh proxy covers much less work than
  wgmesh's connectivity + geometry stage, so the 17.13x / 10.33x ratios should
  not be read as a like-for-like speedup.

### wgmesh GPU vs CPU on the same host

At 5000 faces, the CPU path was faster for `upload` (0.0162 vs 0.0670 ms; GPU
4.14x slower), `preprocess` (1.253 vs 7.636 ms; 6.10x), `charts` (121.240 vs
756.674 ms; 6.24x), `readback` (0.00422 vs 0.137 ms), `xatlas_total` (289.685
vs 1010.300 ms; 3.49x), `simplify` (10.337 vs 26.470 ms; 2.56x) and the BVH
stages (`bvh_ray` 0.0548 vs 0.723 ms, 13.20x; `bvh_unsigned` 0.0899 vs 0.835
ms, 9.30x; `bvh_signed` 0.118 vs 1.192 ms, 10.07x). The GPU path was faster
for `remesh` (11.327 vs 18.985 ms; CPU 1.68x slower).

At 50000 faces, the GPU path was faster for `preprocess` (13.998 vs 17.543 ms;
CPU 1.25x slower), `charts` (838.893 vs 1033.452 ms; 1.23x), `xatlas_total`
(1783.680 vs 1937.110 ms; 1.09x), `simplify` (48.090 vs 52.609 ms; 1.09x) and
`remesh` (19.774 vs 43.989 ms; 2.22x). The CPU path was faster for `upload`
(0.164 vs 0.858 ms), `readback` (0.0344 vs 0.304 ms) and the BVH stages
(`bvh_ray` 0.0639 vs 1.205 ms, 18.84x; `bvh_unsigned` 0.182 vs 1.466 ms,
8.07x; `bvh_signed` 0.203 vs 2.014 ms, 9.94x).

Both sides now query a cached BVH: CPU-backed meshes build the CPU BVH on the
first query call and reuse it, and GPU-backed meshes reuse the GPU BVH built
during warmup (see Methodology).

`xatlas_only` is CPU-only for both columns, so its differences (156.031 vs
153.918 ms at 5000; 1093.976 vs 931.207 ms at 50000) reflect CPU run
variance, not GPU work.

### Hosted macOS paravirtual Metal

The hosted paravirtual Metal adapter was slower than the local RTX 3060 Vulkan
path on all 10 GPU stages at both sizes. `xatlas_only` is CPU-only on both
sides, so its row is a host-CPU comparison (122.142 vs 153.918 ms at 5000
faces; 581.392 vs 931.207 ms at 50000), not a Metal/Vulkan result. Overhead
ratios on the 10 GPU stages ranged from 1.45x (`upload` at 50000) to 105.23x
(`preprocess` at 5000). This is a hosted paravirtual VM on a different machine,
OS and commit (`e28308b` vs `5d7fb66`); the numbers are not representative of
physical Apple Silicon.

## Caveats

- **Environment-specific snapshot.** These results were collected on one
  Windows host with specific GPU drivers and background load. They are
  report-only and are not a CI performance gate; do not compare them directly
  with other runners, GPUs or commits.
- **10 samples per estimate.** Criterion used `--sample-size 10` with 1 s
  warm-up and 3 s measurement time, and only means are reported here. A single
  outlier can move an estimate; small differences (especially in the fast,
  transfer-bound stages) are not statistically strong.
- **CPU run-to-run variance.** CPU baselines were collected separately in each
  cell, and the same-host CPU times differ across cells (for example, `simplify`
  at 5000 faces ranged from 10.166 ms in `rtx3060-dx12` to 11.006 ms in
  `rx570-dx12`). Small CPU differences should not be over-interpreted. Table b
  uses the `rtx3060-vulkan` cell's CPU results.
- **CuMesh mapping is approximate.** Different stacks (Rust/wgpu vs
  Python/PyTorch/CUDA), different implementations and Python overhead make the
  side-by-side directional. `preprocess` is a smaller proxy workload and is not
  comparable; `xatlas_only` is a reconstructed internal path with extra GPU
  reads/transfers/gathers; both `remesh` paths include BVH construction inside
  the timed call, with CuMesh center/scale precomputed outside timing and
  wgmesh resolving its grid inside the call; `bvh_*` excludes BVH construction
  on the CuMesh side; `charts` at 50000 has
  two early outliers that inflate the mean (median 0.218 s vs mean 0.263 s).
- **Metadata `sample_size` discrepancy.** Both metadata JSON files report
  `sample_size: 100` (hardcoded for non-smoke runs) while the actual runs used
  10 samples; the estimates and logs reflect 10 samples.
- **Hosted reference is separate.** Hosted macOS and Ubuntu artifacts are not
  Windows cells and are excluded from the Windows tables and ratios. The hosted
  macOS run used a different commit, OS, VM and adapter, and its artifact does
  not contain adapter metadata; hosted Metal values are not representative of
  physical Apple Silicon.
- **No quality or performance gate claims.** The benchmarks validate that
  outputs are produced and are sane/non-empty; they do not assert numerical
  equivalence or pass/fail a performance threshold.

## Reproducing

Use the build and run commands plus environment-variable descriptions in
[Benchmarks and performance gate](README.md#benchmarks-and-performance-gate).
The Windows cells used explicit adapter selection (`WGMESH_REQUIRE_GPU=1`,
`WGMESH_TEST_BACKEND`, `WGMESH_TEST_ADAPTER`), sizes `5000,50000`
(`WGMESH_BENCH_SIZES=5000,50000`) and the Criterion flags listed in
[Methodology](#methodology). No fixture downloads are required; the optional
bunny stage is skipped when its cache file is absent.

The CuMesh rows come from an external Python/PyTorch/CUDA harness that is not
included in this repository; those comparisons are directional and are not
reproducible from this repository alone.
