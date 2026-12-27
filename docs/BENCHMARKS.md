# Benchmarks and performance gate

Two Criterion benchmark targets cover primitives and pipeline stages. They use
the facade/testkit selection environment and never download fixtures.

## Targets

| Target | Location | Coverage |
|---|---|---|
| `wgmesh-gpu::primitives` | `crates/wgmesh-gpu/benches/primitives.rs` | GPU primitives `scan_exclusive_u32`, `scan_inclusive_u32`, `compact_u32`, `radix_sort_pairs_u32`, `segmented_reduce_u32`, `segmented_reduce_f32`, `hash_table_u32`, `pair_table_u32`, `csr_build_u32`, `union_find_u32` at `5000`, `50000`, `500000` elements with `Throughput::Elements`. Reuses one context/pool/pipeline cache; backend selected by `WGMESH_TEST_BACKEND`/`WGMESH_TEST_ADAPTER`; explicit skip when no adapter exists unless `WGMESH_REQUIRE_GPU=1`, which fails. |
| `wgmesh::stages` | `crates/wgmesh/benches/stages.rs` (requires `xatlas`) | Synthetic grid meshes at `5000`, `50000`, `500000`, `1000000` faces; CPU (`Backend::Cpu`) and GPU (`Backend::Gpu(AdapterPreference::Auto)`) baselines through the facade public API. Stage IDs: `upload`, `preprocess`, `charts`, `readback`, `xatlas_total`, `xatlas_only`, `simplify`, `remesh`, `bvh_ray`, `bvh_unsigned`, `bvh_signed`. Optional real-bunny stage only when `WGMESH_BUNNY_PATH` or the cache file exists; otherwise it prints an explicit skip. |

Stage accounting: `xatlas_total` includes cleanup, charts, xatlas
compute/pack and assembly; `xatlas_only` measures `uv_unwrap_with_charts` on
CPU charts. The xatlas compute and pack phases are not exposed separately.
The stages metadata also records `OpStats` stage and dispatch counts per
configuration.

## Trials and skips

Before a backend stage is registered, the bench tries it once, only for
benchmarks that Criterion's filter can select: no positional `FILTER` means
all of them, `--exact` means only that benchmark ID, a `FILTER` that is a
plain literal (after one leading `^` and one trailing `$` are stripped)
means the IDs containing it, and any other `FILTER` (a regular expression)
means all of them; `--list` and `--ignored` try nothing, because neither
runs a benchmark. For `upload`,
`preprocess`, `charts`, `xatlas_total`, `simplify` and `remesh` the trial
runs the stage on a fresh throwaway mesh; `readback` runs one `to_cpu()` on
the prepared mesh; `bvh_ray`, `bvh_unsigned` and `bvh_signed` use the
warm-up call the bench already makes on the prepared mesh; `xatlas_only` and
the optional bunny stage have no trial. The trial
is not measured, and the timed code is unchanged. When a trial fails at the
requested mesh size with a GPU device limit (`WgMeshError::LimitExceeded`),
the stage is skipped for that size and backend with an explicit stderr line
such as `skipping gpu/preprocess/1000000: GPU limit exceeded: ...`, and the
run continues; any other failure still aborts the run. Count-derived
dispatches use a 2D workgroup grid when one dimension would exceed
`max_compute_workgroups_per_dimension`: up to the cap they stay `(blocks, 1)`,
and larger counts use `(cap, ceil(blocks / cap), 1)`. GPU `preprocess` at
`1000000` faces needs 93,750 workgroups and dispatches `(65535, 2, 1)` on an
RTX 3060 (Vulkan), so every stage runs at that size; `LimitExceeded` is
reserved for grids that cannot be represented (`cap == 0`, more than `cap^2`
workgroups, or a launched span above `u32::MAX + 1` items). `--list` still
prints an ID that a trial would skip, because listing does not try the stage.

## Size controls

- `WGMESH_BENCH_SMOKE=1` restricts sizes to `5000` and sets the Criterion
  sample size to 10.
- `WGMESH_BENCH_SIZES` overrides the comma-separated size list; default
  `5000,50000,500000,1000000` for `wgmesh::stages` and
  `5000,50000,500000` for `wgmesh-gpu::primitives`.
- `WGMESH_BENCH_SKIP_PROBE=1` skips the stages probe pass that runs the
  stages whose facade API returns `OpStats` (`charts`, `xatlas_total`,
  `simplify`, `remesh`, `bvh_ray`, `bvh_unsigned`, `bvh_signed`; each BVH
  query stage once cold and once warm) once per size and backend to fill
  `op_stats` in `wgmesh-stages-metadata.json`. It does not probe `upload`,
  `preprocess`, `readback` or `xatlas_only`; the metadata lists those under
  `op_stats_unavailable_stages`. With `WGMESH_BENCH_SKIP_PROBE=1`, `op_stats`
  in that file is empty. `probe_skipped` is `true` whenever the probe did not
  run, i.e. with `WGMESH_BENCH_SKIP_PROBE=1` or with `--list`. Use it for
  filtered runs (for example one stage at a large size), which are otherwise
  much slower.

The `1000000`-face size is by far the slowest part of a full
`cargo bench --bench stages` run; set `WGMESH_BENCH_SIZES` to a smaller list
to leave it out.

## Commands

```bash
# Compile all benchmark targets without running them
cargo bench --workspace --all-features --no-run --locked --bench primitives --bench stages

# Quick smoke: run each benchmark once without measuring
WGMESH_BENCH_SMOKE=1 cargo bench --workspace --all-features --locked --bench primitives --bench stages -- --test

# Local measurement (optionally with a fast size override)
cargo bench --workspace --all-features --locked --bench primitives --bench stages -- --noplot
```

Explicit `--bench primitives --bench stages` target selection is required:
`cargo bench --workspace` otherwise also runs library unit-test harnesses,
whose libtest runner rejects Criterion flags such as `--noplot`.

## Metadata artifacts

Metadata artifacts are written under the Criterion directory of the Cargo
target directory (`target/criterion/` by default):

- `target/criterion/wgmesh-primitives-metadata.json`: backend, adapter
  name/driver/driver_info/vendor/device/type, wgpu backend, OS, architecture,
  package version, `rust-version`, profile and features.
- `target/criterion/wgmesh-stages-metadata.json`: the same environment fields
  plus `op_stats` stage/dispatch counts for each configuration (empty when
  the probe did not run) and a `probe_skipped` flag.

## Performance regression gate

`scripts/ci/perf_gate.sh` supports `record` and
`compare`. Both modes default `WGMESH_BENCH_SIZES` to `5000,50000,500000`,
so the gate does not run the `1000000`-face size; the variable can override
the list for the gate. `record` saves a Criterion baseline (default name
`perf-baseline`, override with `PERF_BASELINE`); `compare` runs against that
baseline with `--baseline-lenient` and fails if no comparison estimates are
produced, so a missing baseline cannot pass green. Criterion itself does not
fail on regressions, so the script inspects every `*/change/estimates.json`
under `${PERF_CRITERION_ROOT:-${CRITERION_HOME:-target/criterion}}` and fails when both
`.mean.point_estimate` and `.mean.confidence_interval.lower_bound` exceed
`PERF_THRESHOLD` (default `0.10`, i.e. 10%). It prints the file, point
estimate and lower bound, uses `jq` when available or an `awk` fallback, and
supports a synthetic self-test through `PERF_CRITERION_ROOT`. Criterion's
output root follows `CRITERION_HOME` when set; set `CRITERION_HOME` and
`PERF_CRITERION_ROOT` to the same persistent directory to carry a baseline
between runs.

```bash
bash scripts/ci/perf_gate.sh record
bash scripts/ci/perf_gate.sh compare
```

## CI policy

The hosted CI `perf-report` job (Ubuntu CPU) and `perf-report-metal`
job (macOS arm64 paravirtual Metal GPU) are **report-only**
(`continue-on-error: true`, reduced sizes `5000,50000`, artifacts
`perf-report` and `perf-report-metal`). The Metal job selects
`WGMESH_TEST_BACKEND=metal` with `WGMESH_REQUIRE_GPU=1` so a missing adapter
fails instead of skipping. The 10% gate runs only in
`.github/workflows/perf-stable.yml` on a dedicated stable self-hosted runner
guarded by `vars.WGMESH_PERF_RUNNER != ''`; it is `workflow_dispatch` only
with a `mode` input of `record` or `compare`. The job sets `CRITERION_HOME`
and `PERF_CRITERION_ROOT` to `${{ github.workspace }}/../wgmesh-perf-criterion`
(a sibling of the checkout, so checkout cleaning does not remove the stored
baseline) and sets `WGMESH_REQUIRE_GPU=1` so a missing adapter fails instead
of silently skipping GPU benchmarks. Do not gate GPU benchmarks on software
or paravirtual adapters (WARP/lavapipe/paravirtual Metal); compare only
compatible environments.

See the [performance report](../PERFORMANCE.md) and
[Development](DEVELOPMENT.md#ci-and-backend-matrix) for the full workflow and
backend matrix.
