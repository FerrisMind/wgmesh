# WgMesh Performance Report: Windows Local Benchmark (2026-12-25)

## Scope

This is a point-in-time local Windows benchmark report for the tree at commit
`99de9fa` (`99de9faec841fd330eeb808cdda24f4ba9be501f`), measured on 2026-12-25.
It covers Criterion measurements of wgmesh GPU stages, same-host CPU stages and
GPU primitives on two GPUs (Vulkan and DX12), plus an approximate CuMesh CUDA
reference on the RTX 3060 and a hosted macOS Metal reference table.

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
| Windows host | Windows x86_64. All four Windows cells ran on the same host CPU; the CPU model is not recorded in the artifacts. |
| GPU A | NVIDIA GeForce RTX 3060, 12 GB. Vulkan driver `621.47`; DX12 driver `32.0.16.2147`. |
| GPU B | AMD Radeon RX 570 Series. Vulkan driver `AMD proprietary driver 26.5.2`; DX12 driver `31.0.21925.1001`. |
| wgpu backends | Vulkan and DX12 with explicit adapter selection (`WGMESH_REQUIRE_GPU=1`, `WGMESH_TEST_BACKEND`, `WGMESH_TEST_ADAPTER`). Selection failed closed on a missing or ambiguous adapter. |
| CuMesh reference | RTX 3060 CUDA; Python 3.11.9; PyTorch 2.5.1+cu124 (CUDA 12.4); CuMesh commit `12289e1062f0603f2f0d0771b02e1395d247f26f`. |
| Hosted macOS reference (optional table below) | Hosted macOS arm64 VM, paravirtual Metal adapter reported as `Apple Paravirtual device` in the hosted runner notes/README; adapter metadata was absent from the hosted artifact. Report-only CI run `51806316174` at commit `e28308b`. |

All four Windows cells completed sequentially (one benchmark process at a time)
with exit code 0: `rx570-vulkan`, `rx570-dx12`, `rtx3060-vulkan` and
`rtx3060-dx12`.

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
  `first_call` entries record the cold BVH build. The CPU `bvh_*` rows and
  CPU-inclusive BVH ratios in the tables were measured with per-call rebuild
  (report of 2026-12-25) and will change when the benchmark is re-run.
- `Throughput::Elements(faces)` is used for every stage; one GPU context and
  buffer pool are reused for the whole run; executors created for fresh meshes share the
  context-owned pipeline cache.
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
| `upload` | 0.169 | 0.115 | 0.134 | 0.166 | 0.0984 |
| `preprocess` | 47.723 | 45.847 | 46.870 | 81.205 | 0.446 |
| `charts` | 3707.474 | 2951.416 | 779.178 | 972.899 | 187.797 |
| `readback` | 0.311 | 0.221 | 0.154 | 0.246 | 0.140 |
| `xatlas_total` | 3819.148 | 3014.294 | 1032.043 | 1242.757 | 367.482 |
| `xatlas_only` † | 187.176 | 179.967 | 183.002 | 192.249 | 161.176 |
| `simplify` | 151.775 | 123.570 | 98.177 | 188.953 | 8.478 |
| `remesh` | 140.713 | 120.667 | 77.902 | 117.719 | 10.739 |
| `bvh_ray` | 3.409 | 3.085 | 0.714 | 0.940 | 0.396 |
| `bvh_unsigned` | 4.274 | 3.560 | 0.885 | 0.988 | 0.305 |
| `bvh_signed` | 5.838 | 4.996 | 1.212 | 1.332 | 0.401 |

**Size 50000**

| Stage | RX 570 Vulkan | RX 570 DX12 | RTX 3060 Vulkan | RTX 3060 DX12 | CuMesh RTX 3060 (approx) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `upload` | 1.258 | 0.912 | 0.928 | 0.479 | 0.372 |
| `preprocess` | 207.747 | 208.162 | 80.087 | 82.100 | 1.355 |
| `charts` | 7707.631 | 7268.934 | 1486.632 | 1365.938 | 262.895 |
| `readback` | 1.341 | 1.534 | 0.424 | 0.481 | 0.255 |
| `xatlas_total` | 8671.801 | 8269.824 | 2508.325 | 2272.253 | 1678.792 |
| `xatlas_only` † | 1003.646 | 1116.649 | 963.502 | 852.273 | 1139.203 |
| `simplify` | 620.625 | 639.867 | 234.186 | 241.314 | 29.851 |
| `remesh` | 191.013 | 253.344 | 90.008 | 101.740 | 47.418 |
| `bvh_ray` | 6.848 | 7.379 | 1.380 | 1.328 | 0.896 |
| `bvh_unsigned` | 7.438 | 8.383 | 1.543 | 1.601 | 0.611 |
| `bvh_signed` | 8.965 | 10.199 | 2.177 | 2.014 | 0.654 |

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
| `upload` | 0.0196 | 0.134 | 6.82x |
| `preprocess` | 1.483 | 46.870 | 31.60x |
| `charts` | 275.589 | 779.178 | 2.83x |
| `readback` | 0.00518 | 0.154 | 29.65x |
| `xatlas_total` | 469.340 | 1032.043 | 2.20x |
| `xatlas_only` | 188.048 | 183.002 | 0.97x |
| `simplify` | 26.995 | 98.177 | 3.64x |
| `remesh` | 132.745 | 77.902 | 0.59x |
| `bvh_ray` † | 1.478 | 0.714 | 0.48x |
| `bvh_unsigned` † | 1.733 | 0.885 | 0.51x |
| `bvh_signed` † | 1.999 | 1.212 | 0.61x |

**Size 50000**

| Stage | CPU (ms) | RTX 3060 Vulkan GPU (ms) | GPU/CPU |
| --- | ---: | ---: | ---: |
| `upload` | 0.149 | 0.928 | 6.21x |
| `preprocess` | 16.547 | 80.087 | 4.84x |
| `charts` | 3081.671 | 1486.632 | 0.48x |
| `readback` | 0.0251 | 0.424 | 16.89x |
| `xatlas_total` | 4073.497 | 2508.325 | 0.62x |
| `xatlas_only` | 966.717 | 963.502 | 1.00x |
| `simplify` | 58.414 | 234.186 | 4.01x |
| `remesh` | 224.611 | 90.008 | 0.40x |
| `bvh_ray` † | 15.411 | 1.380 | 0.09x |
| `bvh_unsigned` † | 16.503 | 1.543 | 0.09x |
| `bvh_signed` † | 16.047 | 2.177 | 0.14x |

† CPU `bvh_*` times were measured with per-call BVH rebuild, before the CPU
BVH cache existed; GPU `bvh_*` times use the GPU BVH built on the first call
(warmup) and reused afterward (see Methodology).

### c. GPU primitives (ms)

**Size 5000**

| Operation | RX 570 Vulkan | RX 570 DX12 | RTX 3060 Vulkan | RTX 3060 DX12 |
| --- | ---: | ---: | ---: | ---: |
| `scan_exclusive_u32` | 0.373 | 0.358 | 0.181 | 0.285 |
| `scan_inclusive_u32` | 0.431 | 0.405 | 0.219 | 0.331 |
| `compact_u32` | 0.544 | 0.511 | 0.256 | 0.386 |
| `radix_sort_pairs_u32` | 1.338 | 1.593 | 0.463 | 0.735 |
| `segmented_reduce_u32` | 0.346 | 0.363 | 0.187 | 0.298 |
| `segmented_reduce_f32` | 0.308 | 0.340 | 0.214 | 0.286 |
| `hash_table_u32` | 0.617 | 0.649 | 0.385 | 0.524 |
| `pair_table_u32` | 5.982 | 5.765 | 1.604 | 2.032 |
| `csr_build_u32` | 1.822 | 1.558 | 0.520 | 0.847 |
| `union_find_u32` | 1.094 | 0.969 | 0.564 | 0.982 |

**Size 50000**

| Operation | RX 570 Vulkan | RX 570 DX12 | RTX 3060 Vulkan | RTX 3060 DX12 |
| --- | ---: | ---: | ---: | ---: |
| `scan_exclusive_u32` | 0.798 | 0.747 | 0.352 | 0.451 |
| `scan_inclusive_u32` | 0.735 | 0.748 | 0.348 | 0.475 |
| `compact_u32` | 1.021 | 0.960 | 0.430 | 0.587 |
| `radix_sort_pairs_u32` | 7.158 | 7.170 | 1.384 | 1.707 |
| `segmented_reduce_u32` | 0.480 | 0.484 | 0.207 | 0.307 |
| `segmented_reduce_f32` | 0.514 | 0.515 | 0.268 | 0.330 |
| `hash_table_u32` | 1.795 | 1.851 | 1.033 | 1.053 |
| `pair_table_u32` | 42.830 | 41.646 | 9.762 | 10.307 |
| `csr_build_u32` | 7.680 | 7.359 | 1.547 | 1.815 |
| `union_find_u32` | 2.933 | 2.916 | 0.823 | 1.477 |

### d. CuMesh RTX 3060 CUDA side-by-side (approximate)

The last column is the CuMesh speedup relative to the wgmesh RTX 3060 Vulkan
GPU path (`wgmesh GPU / CuMesh`); above 1.00x means CuMesh was faster, below
1.00x means wgmesh was faster. All mappings are name-based approximations.

**Size 5000**

| Stage | wgmesh Vulkan GPU (ms) | wgmesh CPU (ms) | CuMesh CUDA (ms) | CuMesh speedup vs wgmesh GPU |
| --- | ---: | ---: | ---: | ---: |
| `upload` | 0.134 | 0.0196 | 0.0984 | 1.36x |
| `preprocess` | 46.870 | 1.483 | 0.446 | 105.12x |
| `charts` | 779.178 | 275.589 | 187.797 | 4.15x |
| `readback` | 0.154 | 0.00518 | 0.140 | 1.09x |
| `xatlas_total` | 1032.043 | 469.340 | 367.482 | 2.81x |
| `xatlas_only` † | 183.002 | 188.048 | 161.176 | 1.14x |
| `simplify` | 98.177 | 26.995 | 8.478 | 11.58x |
| `remesh` | 77.902 | 132.745 | 10.739 | 7.25x |
| `bvh_ray` | 0.714 | 1.478 | 0.396 | 1.80x |
| `bvh_unsigned` | 0.885 | 1.733 | 0.305 | 2.91x |
| `bvh_signed` | 1.212 | 1.999 | 0.401 | 3.02x |

**Size 50000**

| Stage | wgmesh Vulkan GPU (ms) | wgmesh CPU (ms) | CuMesh CUDA (ms) | CuMesh speedup vs wgmesh GPU |
| --- | ---: | ---: | ---: | ---: |
| `upload` | 0.928 | 0.149 | 0.372 | 2.49x |
| `preprocess` | 80.087 | 16.547 | 1.355 | 59.12x |
| `charts` | 1486.632 | 3081.671 | 262.895 | 5.65x |
| `readback` | 0.424 | 0.0251 | 0.255 | 1.66x |
| `xatlas_total` | 2508.325 | 4073.497 | 1678.792 | 1.49x |
| `xatlas_only` † | 963.502 | 966.717 | 1139.203 | 0.85x |
| `simplify` | 234.186 | 58.414 | 29.851 | 7.85x |
| `remesh` | 90.008 | 224.611 | 47.418 | 1.90x |
| `bvh_ray` | 1.380 | 15.411 | 0.896 | 1.54x |
| `bvh_unsigned` | 1.543 | 16.503 | 0.611 | 2.53x |
| `bvh_signed` | 2.177 | 16.047 | 0.654 | 3.33x |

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
  after warmup; the CPU BVH numbers were measured with per-call rebuild,
  before the CPU BVH cache existed. Query timings include GPU upload
  and readback where applicable.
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
`99de9fa` on the RTX 3060. Machine, OS, adapter and commit differ, and the
paravirtual Metal numbers are **not representative of physical Apple Silicon**.
Hosted rows are excluded from the Windows cells and Windows ratios.
`Metal/Vulkan = macOS time / Windows RTX 3060 Vulkan time`; above 1.00x means
the macOS run took longer.

| Stage | macOS Metal 5000 | macOS Metal 50000 | RTX 3060 Vulkan 5000 | RTX 3060 Vulkan 50000 | Metal/Vulkan 5000 | Metal/Vulkan 50000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `upload` | 0.747 | 1.245 | 0.134 | 0.928 | 5.60x | 1.34x |
| `preprocess` | 803.562 | 486.085 | 46.870 | 80.087 | 17.14x | 6.07x |
| `charts` | 4447.311 | 4047.951 | 779.178 | 1486.632 | 5.71x | 2.72x |
| `readback` | 0.789 | 2.016 | 0.154 | 0.424 | 5.14x | 4.75x |
| `xatlas_total` | 4606.659 | 5177.990 | 1032.043 | 2508.325 | 4.46x | 2.06x |
| `xatlas_only` † | 122.142 | 581.392 | 183.002 | 963.502 | n/a | n/a |
| `simplify` | 834.056 | 1057.889 | 98.177 | 234.186 | 8.50x | 4.52x |
| `remesh` | 562.385 | 618.221 | 77.902 | 90.008 | 7.22x | 6.87x |
| `bvh_ray` | 4.723 | 7.511 | 0.714 | 1.380 | 6.61x | 5.44x |
| `bvh_unsigned` | 4.706 | 6.425 | 0.885 | 1.543 | 5.32x | 4.16x |
| `bvh_signed` | 5.386 | 6.955 | 1.212 | 2.177 | 4.44x | 3.19x |

† CPU-only stage on both sides; timings compare macOS host CPU with Windows
host CPU, not Metal/Vulkan.

## Key findings

### RTX 3060 vs RX 570 (Vulkan)

At both sizes the RTX 3060 was faster on all 10 GPU stages; `preprocess` at 5000
faces was near parity (46.870 ms vs 47.723 ms, 1.02x). `xatlas_only` is CPU-only
and excluded from backend comparisons. Notable gains included:

- `charts`: 779.178 ms vs 3707.474 ms (4.76x) at 5000 faces; 1486.632 ms vs
  7707.631 ms (5.18x) at 50000 faces.
- `xatlas_total`: 1032.043 ms vs 3819.148 ms (3.70x) at 5000 faces; 2508.325 ms
  vs 8671.801 ms (3.46x) at 50000 faces.
- `readback`: 0.154 vs 0.311 ms (2.03x) at 5000 faces; 0.424 vs 1.341 ms
  (3.16x) at 50000 faces. `preprocess` at 50000 faces: 80.087 vs 207.747 ms
  (2.59x).
- BVH stages: roughly 4.1x-5.0x faster. At 5000 faces: `bvh_ray` 0.714 vs
  3.409 ms (4.77x), `bvh_unsigned` 0.885 vs 4.274 ms (4.83x), `bvh_signed`
  1.212 vs 5.838 ms (4.82x). At 50000 faces: `bvh_ray` 1.380 vs 6.848 ms
  (4.96x), `bvh_unsigned` 1.543 vs 7.438 ms (4.82x), `bvh_signed` 2.177 vs
  8.965 ms (4.12x).
- `simplify`: 98.177 vs 151.775 ms (1.55x) at 5000; 234.186 vs 620.625 ms
  (2.65x) at 50000. `remesh`: 77.902 vs 140.713 ms (1.81x) at 5000; 90.008 vs
  191.013 ms (2.12x) at 50000.

GPU primitives were 1.44x-5.17x faster on the RTX 3060 (Vulkan). The smallest
gain was `segmented_reduce_f32` at 5000 faces (0.214 vs 0.308 ms, 1.44x); larger
gains included `radix_sort_pairs_u32` at 50000 (1.384 vs 7.158 ms, 5.17x),
`pair_table_u32` (3.73x / 4.39x), `csr_build_u32` (3.51x / 4.97x) and
`union_find_u32` at 50000 (3.56x).

### Vulkan vs DX12

- **RTX 3060, 5000 faces:** Vulkan was faster on all 10 GPU stages (up to 1.92x;
  `simplify` 98.177 vs 188.953 ms, `remesh` 77.902 vs 117.719 ms, `preprocess`
  46.870 vs 81.205 ms) and on all 10 primitives.
- **RTX 3060, 50000 faces:** mixed and often within roughly 10-20%. Vulkan was
  slower for `upload` (0.928 vs 0.479 ms), `charts` (1486.632 vs 1365.938 ms)
  and `xatlas_total` (2508.325 vs 2272.253 ms); Vulkan was faster for `readback`
  (0.424 vs 0.481 ms) and `remesh` (90.008 vs 101.740 ms); `preprocess`,
  `simplify` and BVH stages were close. Primitives were faster on Vulkan at
  50000, with `hash_table_u32` near parity (1.033 vs 1.053 ms).
- **RX 570:** DX12 was faster on all 10 GPU stages at 5000 faces (1.04x-1.47x).
  At 50000 faces the result was mixed: DX12 faster for `upload`, `charts` and
  `xatlas_total`; Vulkan faster for `remesh` (191.013 vs 253.344 ms),
  `readback` and the BVH stages; `simplify` was close. Primitives were mixed
  and generally within about 20%.
- `xatlas_only` is CPU-only and excluded from these backend comparisons.
- These backend differences are modest relative to the RTX 3060 vs RX 570
  gaps, and the 10-sample protocol is not sufficient to make strong claims about
  small differences. Treat them as directional.

### CuMesh vs wgmesh on the RTX 3060 (approximate)

- CuMesh was faster on `charts` (4.15x at 5000, 5.65x at 50000), `simplify`
  (11.58x / 7.85x), `remesh` (7.25x / 1.90x), `xatlas_total` (2.81x / 1.49x)
  and `bvh_*` (1.54x-3.33x).
- `upload` and `readback` were close: within 1.09x-1.36x at 5000 faces and
  1.66x-2.49x at 50000 faces.
- `xatlas_only` was roughly parity at 5000 faces (1.14x) and CuMesh was slower
  at 50000 faces (0.85x) under the reconstructed path with extra GPU reads,
  transfers and gathers.
- `preprocess` is not comparable: the CuMesh proxy covers much less work than
  wgmesh's connectivity + geometry stage, so the 105x / 59x ratios should not be
  read as a like-for-like speedup.

### wgmesh GPU vs CPU on the same host

At 5000 faces, the CPU path was faster for `charts` (275.589 vs 779.178 ms; GPU
2.83x slower), `preprocess` (1.483 vs 46.870 ms; 31.60x), `simplify` (26.995 vs
98.177 ms; 3.64x) and `xatlas_total` (469.340 vs 1032.043 ms; 2.20x); `upload`
(0.0196 vs 0.134 ms) and `readback` (0.00518 vs 0.154 ms) were also faster on
CPU. The GPU path was faster for `remesh` (77.902 vs 132.745 ms; CPU 1.70x
slower) and the BVH stages (`bvh_ray` 0.714 vs 1.478 ms, 2.07x; `bvh_unsigned`
0.885 vs 1.733 ms, 1.96x; `bvh_signed` 1.212 vs 1.999 ms, 1.65x).

At 50000 faces, the GPU path was faster for `charts` (1486.632 vs 3081.671 ms;
CPU 2.07x slower), `xatlas_total` (2508.325 vs 4073.497 ms; 1.62x), `remesh`
(90.008 vs 224.611 ms; 2.50x) and BVH (`bvh_ray` 1.380 vs 15.411 ms, 11.17x;
`bvh_unsigned` 1.543 vs 16.503 ms, 10.70x; `bvh_signed` 2.177 vs 16.047 ms,
7.37x). The CPU path remained faster for `simplify` (58.414 vs 234.186 ms; GPU
4.01x slower), `preprocess` (16.547 vs 80.087 ms; 4.84x) and the transfer stages
`upload` (0.149 vs 0.928 ms) and `readback` (0.0251 vs 0.424 ms).

BVH ratios compare CPU times measured with per-call BVH rebuild, before the
CPU BVH cache existed, against GPU times using the warm cached GPU BVH (see
Methodology).

`xatlas_only` is CPU-only for both columns, so its near-parity (188.048 vs
183.002 ms at 5000; 966.717 vs 963.502 ms at 50000) reflects CPU run variance,
not GPU work.

### Hosted macOS paravirtual Metal

The hosted paravirtual Metal adapter was slower than the local RTX 3060 Vulkan
path on all 10 GPU stages at both sizes. `xatlas_only` is CPU-only on both
sides, so its row is a host-CPU comparison (122.142 vs 183.002 ms at 5000
faces; 581.392 vs 963.502 ms at 50000), not a Metal/Vulkan result. Overhead
ratios on the 10 GPU stages ranged from 1.34x (`upload` at 50000) to 17.14x
(`preprocess` at 5000). This is a hosted paravirtual VM on a different machine,
OS and commit (`e28308b` vs `99de9fa`); the numbers are not representative of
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
  at 5000 faces ranged from 12.392 ms in `rx570-dx12` to 29.778 ms in
  `rx570-vulkan`). Small CPU differences should not be over-interpreted. Table b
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
