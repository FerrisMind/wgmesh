# WgMesh

WgMesh is a Rust workspace for mesh inspection and processing: geometry and
connectivity analysis, mesh cleanup, QEM simplification, BVH ray/distance
queries, narrow-band remeshing, chart clustering and UV unwrap. A deterministic
CPU backend serves as the reference path, while a headless `wgpu` compute
backend provides GPU implementations of the hot paths. CuMesh is the
functional reference; CPU and GPU results are guarded by differential, parity
and golden tests.

Status: **M5 release-readiness** (backend matrix, benchmarks, CI gates,
coverage policy and release documentation). The supported public API is the
`wgmesh` facade crate. The other seven workspace crates are internal
implementation details even though they are compiled and tested in the
workspace.

## Workspace layout

| Crate | Role | Surface |
|---|---|---|
| `wgmesh-core` | Core mesh data, options, errors, validation and shared contracts | Internal |
| `wgmesh-cpu` | CPU reference backend: cleanup, QEM simplification, BVH, charts, remesh, normal cones | Internal |
| `wgmesh-gpu` | `wgpu` context, buffer pool, pipeline cache, WGSL primitives, GPU BVH/charts and composition | Internal |
| `wgmesh-uv` | Safe `xatlas-rs-v2` wrapper, chart/UV host assembly, robust UV extension, optional `uvunwrap` backend | Internal |
| `wgmesh-io` | OBJ, PLY (ASCII/binary) and STL loading/writing; UV OBJ export | Internal |
| `wgmesh-gpu-testkit` | Headless `wgpu` test harness and backend/adapter selection from environment | Internal |
| `wgmesh` | Public facade: backend policy, `GpuContext`, `Mesh` handle/caches, re-exports and I/O module | **Supported public API** |
| `wgmesh-cli` | `wgmesh` command line binary; depends only on the facade | Internal (binary) |

All workspace crates use `#![forbid(unsafe_code)]`; `wgmesh-cpu` and
`wgmesh-uv` stay `wgpu`-free, and `wgmesh-cli` depends only on `wgmesh`.

## Requirements and build

- **Rust 1.100.0** (edition 2024, `rust-version = "1.88"`). The repository
  pins this toolchain in `rust-toolchain.toml` with `clippy`, `rustfmt` and
  `llvm-tools-preview`; `rustup` selects it automatically inside the
  repository.
- **C++ toolchain and libclang for the default `xatlas` feature.**
  `xatlas-rs-v2` compiles the bundled xatlas C++ sources through `cc` and
  generates bindings with `bindgen`. Install a C++ compiler (MSVC on Windows,
  `clang` on Unix) and libclang/LLVM headers for your platform. If bindgen
  cannot locate libclang, set `LIBCLANG_PATH` to the directory containing
  `libclang`.
- **No Python or CUDA** is required or used by the product, tests, benchmarks
  or CI scripts. CuMesh reference outputs are offline-generated goldens
  committed under test fixtures. Tests and benchmarks never download data; the
  Stanford bunny fixture is opt-in locally (see
  [Test environment variables](#test-environment-variables)).
- **No-xatlas builds** are supported without a C++ toolchain or libclang. The
  existing feature contract is unchanged: `wgmesh` defaults to `xatlas`,
  `--no-default-features` removes it, and `--features uvunwrap` enables the
  pure-Rust `uvunwrap` backend without pulling in `xatlas-rs-v2`.

```bash
# Default build (xatlas enabled)
cargo build --workspace --all-features --locked

# CPU-only / no-xatlas checks
cargo check -p wgmesh --no-default-features --all-targets --locked
cargo test -p wgmesh --no-default-features --features uvunwrap --locked
cargo test -p wgmesh-uv --no-default-features --features uvunwrap --locked
```

## Cargo features

Feature names are additive and follow the M4 contract unchanged.

| Feature | Default | Enables | Notes |
|---|---|---|---|
| `xatlas` | Yes | `wgmesh-uv/xatlas`, `xatlas-rs-v2` | Default UV backend; requires a C++ toolchain and libclang at build time. Enables `UvAtlas`, `uv_unwrap_with_charts`, `uv_unwrap_robust`, `Mesh::uv_unwrap`, the `wgmesh unwrap` subcommand and the `wgmesh::stages` benchmark target. |
| `serde` | No | `wgmesh-core/serde` | `Serialize`/`Deserialize` for core value types that support it (`MeshData`). |
| `uvunwrap` | No | `wgmesh-uv/uvunwrap` (pure-Rust `uvunwrap` 0.3) | Alternative UV backend that does not require xatlas, a C++ compiler or libclang. Can be combined with `xatlas` or used with `--no-default-features`. |

`--all-features` enables `xatlas`, `serde` and `uvunwrap`. A CLI built with
`--no-default-features --features uvunwrap` omits the `unwrap` subcommand,
because that command writes xatlas-based UV atlases.

## CLI quick start

Build the binary with `cargo build -p wgmesh-cli --locked`; it is written to
`target/debug/wgmesh` (`wgmesh.exe` on Windows). The examples below assume the
binary is named `wgmesh`.

Global options are accepted before or after the subcommand: `--backend
auto|gpu|cpu`, `--adapter auto|high-performance|low-power` (only with
`--backend gpu`), `--json` and `-v`/`--verbose`. Input formats are inferred
from the file extension; output formats are inferred from the output extension
unless noted.

```bash
# Inspect a mesh (human-readable text, or one JSON object on stdout)
wgmesh info mesh.obj
wgmesh --json info mesh.obj
wgmesh --backend cpu info mesh.obj

# Cleanup stages
wgmesh clean in.obj out.obj --remove-duplicate-faces --fill-holes 0.1

# QEM simplification toward a target face count
wgmesh simplify in.obj out.obj --target-faces 10000

# Narrow-band dual-contouring remesh
wgmesh remesh in.obj out.obj --resolution 128 --band 1 --project-back 0.9

# UV unwrap into a packed atlas; output must be .obj (default xatlas build)
wgmesh unwrap in.obj out.obj --page-size 1024 --padding 2

# BVH queries: points.txt holds "x y z" for unsigned/signed,
# rays.txt holds "ox oy oz dx dy dz" for ray
wgmesh bvh mesh.obj --query points.txt --mode unsigned
wgmesh bvh mesh.obj --query rays.txt --mode ray
```

`clean` uses `--remove-duplicate-faces` as the canonical flag (the old
`--remove-duplicates` spelling is accepted as an alias). `bvh` supports
`--mode unsigned|signed|ray`; `--signed-mode watertight|raystab` applies only
with `--mode signed`, and `--uvw` requests barycentric coordinates for
unsigned/signed queries.

`wgmesh bench` is a reserved, honest stub: it accepts trailing arguments for
command-surface stability, then exits with status 1 and the message
`bench is not implemented in this milestone`. No benchmark work runs and no
output file is created. Benchmarks are run through `cargo bench` (see
[Benchmarks and performance gate](#benchmarks-and-performance-gate)).

## `wgmesh info` diagnostic contract

`wgmesh info` reports mesh counts and analysis metrics plus four diagnostic
fields. They are present in both the JSON object and the text output:

| Field | JSON type | Text line | CPU value | GPU value |
|---|---|---|---|---|
| `backend` | string | `backend: <value>` | `cpu` | `gpu` |
| `requested_backend` | string | `requested_backend: <value>` | The request: `cpu`, `auto` or `gpu` | The request: `auto` or `gpu` |
| `adapter` | string or `null` | `adapter: none` when null | `null` / `none` | Non-empty adapter name |
| `wgpu_backend` | string or `null` | `wgpu_backend: none` when null | `null` / `none` | Non-empty wgpu backend name, e.g. `vulkan`, `dx12` or `metal` |

Illustrative CPU text fields:

```text
backend: cpu
requested_backend: cpu
adapter: none
wgpu_backend: none
```

Illustrative CPU JSON fields:

```json
{"backend":"cpu","requested_backend":"cpu","adapter":null,"wgpu_backend":null}
```

The actual JSON output includes the complete report as one object on stdout.
On CPU execution `adapter` and `wgpu_backend` are `null` in JSON and `none` in
text; on GPU execution both are non-empty strings. `requested_backend` always
echoes the CLI request, so an `--backend auto` call that falls back to CPU has
`backend: cpu` and `requested_backend: auto`.

**CLI backend-selection limitation:** the CLI creates `GpuContext` with
`wgpu::Backends::PRIMARY` and has no backend-mask flag. It therefore cannot
force DX12 versus Vulkan; `--adapter` selects a preference, not a graphics API.
`WGMESH_TEST_BACKEND` and `WGMESH_TEST_ADAPTER` affect the testkit,
integration tests and benchmarks only, not the CLI process. Backend-matrix
jobs pin Vulkan or Metal through the testkit environment; DX12 and other
Windows targets are verified locally. `wgmesh info` reports whichever primary
adapter `wgpu` selects.

## Test environment variables

Tests, parity harnesses and benchmarks share these variables. `WGMESH_REQUIRE_*`
flags use truthy semantics: any value other than `0` or `false`
(case-insensitive) enables the flag; use `1` (for example
`WGMESH_REQUIRE_GPU=1`).

| Variable | Effect |
|---|---|
| `WGMESH_TEST_BACKEND` | Test/benchmark backend mask: `vulkan`, `dx12`, `metal`, `primary`, `none`, or a comma-separated list of the backend names (case-insensitive). Unset or blank means `wgpu::Backends::PRIMARY`. `none` disables adapter selection (empty mask, so GPU-dependent tests explicitly skip and cannot be combined with backend names). Does not affect the CLI binary. |
| `WGMESH_TEST_ADAPTER` | Case-insensitive adapter-name substring filter. When set, exactly one adapter must match; selection fails closed instead of falling back to CPU. Blank means no filter. |
| `WGMESH_REQUIRE_GPU` | When truthy, GPU tests fail instead of explicitly skipping when no adapter/backend is available, the device is lost, or Auto would fall back to CPU. Without it, GPU tests print an explicit skip reason. |
| `WGMESH_REQUIRE_BUNNY` | When truthy, bunny-fixture tests fail instead of skipping when the Stanford bunny file is absent. Without it, bunny-fixture tests print an explicit skip reason when the file is absent; the heavy parity golden test is also `#[ignore]` and requires `--ignored`. |
| `WGMESH_REQUIRE_CLI` | When truthy, CLI-dependent tests fail instead of skipping when the `wgmesh` binary cannot be found. The CI CPU/GPU matrix scripts export this. |
| `WGMESH_BUNNY_PATH` | Explicit path to `bun_zipper.ply`; takes precedence over the test cache. |
| `WGMESH_TEST_CACHE` | Test cache root; defaults to `target/test-cache`. The bunny fixture cache path is `<cache>/bunny/bun_zipper.ply`. |
| `WGMESH_TEST_MAX_WORKGROUPS` | Optional decimal `u32` lowering the test device's `max_compute_workgroups_per_dimension` so small meshes exercise the 2D workgroup grid. Unset or blank keeps the device default; invalid values are a selection error. |
| `WGMESH_XATLAS_STRICT_GAZEBO` | When truthy, the xatlas gazebo protocol test asserts exact `332` charts. By default the test prints the observed count, accepts `{332, 333}`, and fails on any other count. Used on local Windows MSVC reference runs. |

`WGMESH_CLI_BIN` is also honored by CLI-dependent tests: an explicit binary
path takes precedence over `CARGO_BIN_EXE_wgmesh` and a `wgmesh`/`wgmesh.exe`
binary on `PATH`. Without one of these, CLI tests skip explicitly unless
`WGMESH_REQUIRE_CLI` is truthy.

Examples:

```bash
# Require a GPU adapter and fail if none is available
WGMESH_REQUIRE_GPU=1 cargo test -p wgmesh-gpu --all-features --locked --test bvh_build

# Pin Vulkan lavapipe and fail closed
WGMESH_TEST_BACKEND=vulkan WGMESH_TEST_ADAPTER=llvmpipe WGMESH_REQUIRE_GPU=1 \
  cargo test -p wgmesh --all-features --locked --test gpu_parity

# Require the bunny fixture, which must already exist
WGMESH_BUNNY_PATH=path/to/bun_zipper.ply WGMESH_REQUIRE_BUNNY=1 \
  cargo test -p wgmesh --all-features --locked --test m3_bunny
```

The optional local helper `bash scripts/fetch_bunny.sh` downloads the Stanford
bunny archive into the test cache once and verifies its SHA-256; it is never
called by tests, benchmarks or CI. Use it only when you explicitly want the
bunny parity tests to run locally, or point `WGMESH_BUNNY_PATH` at an existing
file.

## Tests and quality gates

Run commands from the repository root. All cargo commands use `--locked`.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked
cargo test --workspace --all-features --doc --locked
cargo test --workspace --all-features --locked
bash scripts/ci/feature_matrix.sh
bash scripts/ci/check_hygiene.sh
bash scripts/ci/run_cpu_matrix.sh
```

`scripts/ci/feature_matrix.sh` covers default, no-default-features, `serde`,
`uvunwrap` and `--all-features` combinations across the workspace, including
checks that no-xatlas trees do not resolve `xatlas-rs-v2`.
`scripts/ci/check_hygiene.sh` enforces test placement (no inline
`#[cfg(test)] mod` blocks and no `#[test]` inside production source outside
`tests.rs`/`tests/*.rs`), absence of `std::collections::HashMap`/`HashSet` in
production source, and xatlas absence in gated trees.

Local GPU smoke run (choose the backend available on your machine; the script
requires a non-empty `WGMESH_TEST_BACKEND`, exports `WGMESH_REQUIRE_GPU=1` and
`WGMESH_REQUIRE_CLI=1`, builds the CLI, and fails closed if no adapter
matches):

```bash
WGMESH_TEST_BACKEND=vulkan bash scripts/ci/run_gpu_matrix.sh
WGMESH_TEST_BACKEND=dx12 bash scripts/ci/run_gpu_matrix.sh
```

Tests are kept in `crates/<crate>/tests/` and `src/<module>/tests.rs` (or
`src/<module>/tests/*.rs`); production files only declare test modules.

Golden parity: vertices, faces, vmaps, chart partitions and GPU-vs-CPU UV
output are compared bit-for-bit. Reference-golden UV coordinates are bit-exact
on Windows MSVC (the recorded golden toolchain); other host toolchains compile
the xatlas C++ dependency against a different libm, whose trig differences
(observed maximum 2 ULP on the hosted Linux matrix) allow at most
four float32 ULP per UV coordinate as a cross-libm margin; any larger
difference fails. `.cargo/config.toml` sets `CXXFLAGS=-ffp-contract=off` so
Apple Clang on arm64 cannot fuse multiply-add pairs into FMA and change xatlas
chart or atlas layout; MSVC ignores the flag because `/fp:precise` already
keeps contraction off. GPU-vs-CPU UV output remains bit-exact.

## Benchmarks and performance gate

Two Criterion benchmark targets cover primitives and pipeline stages. They use
the facade/testkit selection environment and never download fixtures.

| Target | Location | Coverage |
|---|---|---|
| `wgmesh-gpu::primitives` | `crates/wgmesh-gpu/benches/primitives.rs` | GPU primitives `scan_exclusive_u32`, `scan_inclusive_u32`, `compact_u32`, `radix_sort_pairs_u32`, `segmented_reduce_u32`, `segmented_reduce_f32`, `hash_table_u32`, `pair_table_u32`, `csr_build_u32`, `union_find_u32` at `5000`, `50000`, `500000` elements with `Throughput::Elements`. Reuses one context/pool/pipeline cache; backend selected by `WGMESH_TEST_BACKEND`/`WGMESH_TEST_ADAPTER`; explicit skip when no adapter exists unless `WGMESH_REQUIRE_GPU=1`, which fails. |
| `wgmesh::stages` | `crates/wgmesh/benches/stages.rs` (requires `xatlas`) | Synthetic grid meshes at `5000`, `50000`, `500000`, `1000000` faces; CPU (`Backend::Cpu`) and GPU (`Backend::Gpu(AdapterPreference::Auto)`) baselines through the facade public API. Stage IDs: `upload`, `preprocess`, `charts`, `readback`, `xatlas_total`, `xatlas_only`, `simplify`, `remesh`, `bvh_ray`, `bvh_unsigned`, `bvh_signed`. Optional real-bunny stage only when `WGMESH_BUNNY_PATH` or the cache file exists; otherwise it prints an explicit skip. |

Stage accounting: `xatlas_total` includes cleanup, charts, xatlas
compute/pack and assembly; `xatlas_only` measures `uv_unwrap_with_charts` on
CPU charts. The xatlas compute and pack phases are not exposed separately.
The stages metadata also records `OpStats` stage and dispatch counts per
configuration.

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
warm-up call on the prepared mesh that the bench already made before this
change; `xatlas_only` and the optional bunny stage have no trial. The trial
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

Size controls:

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

Metadata artifacts are written under the Criterion directory of the Cargo
target directory (`target/criterion/` by default):

- `target/criterion/wgmesh-primitives-metadata.json`: backend, adapter
  name/driver/driver_info/vendor/device/type, wgpu backend, OS, architecture,
  package version, `rust-version`, profile and features.
- `target/criterion/wgmesh-stages-metadata.json`: the same environment fields
  plus `op_stats` stage/dispatch counts for each configuration (empty when
  the probe did not run) and a `probe_skipped` flag.

Performance regression gate: `scripts/ci/perf_gate.sh` supports `record` and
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

Policy: the hosted CI `perf-report` job (Ubuntu CPU) and `perf-report-metal`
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

## Coverage

Coverage is measured with `cargo-llvm-cov` **0.9.4** and the
`llvm-tools-preview` toolchain component. `scripts/ci/coverage.sh` runs from
the repository root and writes:

- `target/coverage/cov.json` (global and per-file summary),
- `target/coverage/lcov.info`,
- `target/coverage/coverage-by-crate.tsv` (crate, percent, covered/total),
- `target/coverage/gate.txt` (measured versus threshold report).

The script groups files under `crates/<crate>/` and compares the measured
results against `scripts/ci/coverage-thresholds.txt`, which contains an
`overall=<pct>` line plus per-crate entries for `wgmesh-core`, `wgmesh-cpu`,
`wgmesh-gpu`, `wgmesh-uv`, `wgmesh`, `wgmesh-io`, `wgmesh-cli` and
`wgmesh-gpu-testkit`. Set `WGMESH_COV_FAIL_UNDER_LINES=<overall>` to add
`cargo-llvm-cov`'s global `--fail-under-lines` backstop once the baseline is
known; the per-crate gate remains authoritative, and `--doctests` is not used
on stable.

Threshold policy: thresholds **must be calibrated from an observed local
`cargo llvm-cov` run** (observed baseline minus a small margin, or the spec
target when the measured result is higher; never above measured), then
ratcheted upward as coverage improves. The checked-in floors were calibrated
on a Windows MSVC run with Rust 1.100.0, workspace `--all-features` and
`WGMESH_REQUIRE_GPU=1` on a hardware NVIDIA Vulkan adapter: overall measured
92.39% (22700/24570 lines), with per-crate measurements and floors recorded
in `scripts/ci/coverage-thresholds.txt` (measured minus a 3 percentage point
margin). CI enforces the same floors on Ubuntu 24.04 with Mesa lavapipe;
confirm or re-calibrate from the first CI artifact if platform coverage
differs, then ratchet upward. Spec targets are roughly 80% overall, 80-90%
for GPU modules/shader glue and 70-80% for Rust glue/integration; 100% is not
a goal. A local verification rerun of `scripts/ci/coverage.sh` on Windows
MSVC with Rust 1.100.0, `--all-features` and a hardware RX 570 Vulkan adapter
measured overall 92.39% (22718/24588 lines) with every per-crate floor
passing. The raw artifacts from that run (`cov.json`, `lcov.info`,
`coverage-by-crate.tsv`, `gate.txt`) are retained in the external M5
verification artifacts. By default `cargo-llvm-cov` excludes test files, so
the report measures production code.

CI runs coverage on `ubuntu-24.04` with Mesa lavapipe and
`WGMESH_TEST_BACKEND=vulkan`, `WGMESH_TEST_ADAPTER=llvmpipe`,
`WGMESH_REQUIRE_GPU=1`, uploading `target/coverage/` as the `coverage`
artifact.

## CI and backend matrix

Workflows live under `.github/workflows/` and are **manual-only**
(`workflow_dispatch`); pushes and pull requests do not start CI.

- `.github/workflows/ci.yml`: `fmt`, `clippy`, `docs` (rustdoc with
  `-D warnings` plus doctests), `feature-matrix`, `hygiene`, `bench` (compile
  plus smoke), `coverage` (Ubuntu lavapipe, artifact), `perf-report`
  (Ubuntu CPU report-only, artifact) and `perf-report-metal` (macOS Metal
  report-only, artifact).
- `.github/workflows/backend-matrix.yml`: CPU matrix and GPU matrix.
- `.github/workflows/perf-stable.yml`: `workflow_dispatch` only, input `mode`
  (`record` or `compare`), job guarded by
  `vars.WGMESH_PERF_RUNNER != ''`, running
  `bash scripts/ci/perf_gate.sh ${{ inputs.mode }}`. No push or pull-request
  trigger.

Hosted GPU cells use software or virtual adapters and are labeled
**software/fallback**, not hardware coverage:

| Job | Runner | Backend / adapter | Kind | Notes |
|---|---|---|---|---|
| `cpu` | `ubuntu-24.04`, `macos-15` | CPU | Hosted | `run_cpu_matrix.sh` then `api_contract`; sets `WGMESH_TEST_BACKEND=none` so GPU-dependent tests explicitly skip even when a software adapter exists |
| `linux-lavapipe` | `ubuntu-24.04` | Vulkan / `llvmpipe` | Hosted software/fallback | Mesa lavapipe; same environment as coverage |
| `macos-metal` | `macos-15` | Metal, no adapter filter | Hosted, fail-closed | Hosted arm64 exposes a paravirtual Metal device (`Apple Paravirtual device`); the job fails closed (no `continue-on-error`) if no adapter is available or tests fail |
| `hardware-linux` | `${{ vars.WGMESH_GPU_LINUX_RUNNER }}` | Vulkan, adapter empty | Optional self-hosted | `if: vars.WGMESH_GPU_LINUX_RUNNER != ''` |
| `hardware-macos` | `${{ vars.WGMESH_GPU_MACOS_RUNNER }}` | Metal, adapter empty | Optional self-hosted | `if: vars.WGMESH_GPU_MACOS_RUNNER != ''` |

All `backend-matrix.yml` GPU test jobs run `bash scripts/ci/run_gpu_matrix.sh`
with `WGMESH_REQUIRE_GPU=1` (the script also exports it and
`WGMESH_REQUIRE_CLI=1`) so a missing adapter, unsupported backend or silent
fallback fails the job. The report-only Metal benchmark job sets
`WGMESH_REQUIRE_GPU=1` directly. The hosted Ubuntu lavapipe job is a Mesa
lavapipe software path, not hardware Vulkan coverage. Windows targets (CPU,
DX12 and Vulkan) are verified locally rather than in GitHub Actions; hosted
Windows DX12 WARP (`Microsoft Basic Render Driver`) was removed after it timed
out or crashed (`STATUS_HEAP_CORRUPTION`) while executing the exact-math
`mesh_geometry` compute shader. CLI GPU smoke tests skip when
`WGMESH_TEST_BACKEND=none` or, on Windows, when `WGMESH_TEST_ADAPTER` selects
a software adapter: the CLI intentionally ignores the testkit selector, so it
would otherwise target WARP instead of the selected test adapter. Linux
lavapipe and hardware runs still execute those CLI GPU smoke tests. Hardware
coverage is conditional on registering
self-hosted runners in the repository variables
`WGMESH_GPU_LINUX_RUNNER` and `WGMESH_GPU_MACOS_RUNNER`. Each optional job has
its own job-level `if:`
guard, so an unset variable skips the job before any runner is requested (no
self-hosted job queues when unconfigured). Skipped jobs report success, so
hardware coverage is conditional and must not be treated as a required check.
Similarly, `perf-stable.yml` is gated by `vars.WGMESH_PERF_RUNNER`.

Workflows pin runner labels (`ubuntu-24.04`, `macos-15`) and
actions (`actions/checkout@v7`, `actions-rust-lang/setup-rust-toolchain@v2`,
`taiki-e/install-action@v2` with `cargo-llvm-cov@0.9.4`), use
`permissions: contents: read`, bash as the default shell, job timeouts and
`--locked` Cargo commands. Hosted compile jobs provision or verify libclang
before xatlas-building Cargo commands: Ubuntu installs `libclang-dev`, `clang`
and `llvm` and exports `LIBCLANG_PATH`; macOS verifies Xcode `libclang.dylib`.
GitHub-hosted runner execution evidence (including the observed
`Apple Paravirtual device` Metal adapter and completed CPU, coverage, and
benchmark jobs) is tracked in the external M5 verification artifact; the
report-only `perf-report-metal` job remains to be observed on its first
manual dispatch.

Gazebo xatlas chart-count policy: upstream xatlas `test.cpp` expects 333
charts, while the pinned Windows MSVC reference toolchain has observed 332.
The gazebo protocol test prints the actual chart count, accepts `{332, 333}`
by default, and fails on any other value; `WGMESH_XATLAS_STRICT_GAZEBO=1`
(used on local Windows MSVC reference runs) asserts exact `332`. All other xatlas
fixtures keep exact chart counts. Re-baseline explicitly if `xatlas-rs-v2` is
updated.

## License and publish policy

This workspace is licensed under the **Apache License, Version 2.0**. The
root `LICENSE` file contains the complete, unmodified standard Apache License
2.0 text, and every crate manifest inherits `license = "Apache-2.0"` from the
workspace metadata.

- All eight crates have `publish = false`; crates.io publication is deferred.
  Releases are internal-only source/artifact releases.
- The `wgmesh` facade is the only supported public API; the other crates are
  implementation details and may change without compatibility guarantees.
- Workspace metadata: version `0.1.0`, edition 2024, `rust-version = "1.88"`,
  authors `FerrisMind`, repository
  `https://github.com/FerrisMind/wgmesh`.
- The manual public API checklist review is recorded in the external M5
  review artifact rather than in this repository.

Contribute and release against the gates above: format, Clippy, rustdoc,
doctests, tests, feature matrix, hygiene, benchmark compile/smoke, local GPU
smoke when an adapter is available, and the coverage policy.
