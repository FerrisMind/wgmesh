# Development

## Requirements and build

- **Rust: MSRV 1.88** (edition 2024, `rust-version = "1.88"`). CI builds with
  current stable Rust.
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

Feature names are additive and follow the documented feature contract.

| Feature | Default | Enables | Notes |
|---|---|---|---|
| `xatlas` | Yes | `wgmesh-uv/xatlas`, `xatlas-rs-v2` | Default UV backend; requires a C++ toolchain and libclang at build time. Enables `UvAtlas`, `uv_unwrap_with_charts`, `uv_unwrap_robust`, `Mesh::uv_unwrap`, the `wgmesh unwrap` subcommand and the `wgmesh::stages` benchmark target. |
| `serde` | No | `wgmesh-core/serde` | `Serialize`/`Deserialize` for core value types that support it (`MeshData`). |
| `uvunwrap` | No | `wgmesh-uv/uvunwrap` (pure-Rust `uvunwrap` 0.3) | Alternative UV backend that does not require xatlas, a C++ compiler or libclang. Can be combined with `xatlas` or used with `--no-default-features`. |

`--all-features` enables `xatlas`, `serde` and `uvunwrap`. A CLI built with
`--no-default-features --features uvunwrap` omits the `unwrap` subcommand,
because that command writes xatlas-based UV atlases.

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

## Golden parity

Vertices, faces, vmaps, chart partitions and GPU-vs-CPU UV output are compared
bit-for-bit. Reference-golden UV coordinates are bit-exact on Windows MSVC
(the recorded golden toolchain); other host toolchains compile the xatlas C++
dependency against a different libm, whose trig differences (observed maximum
2 ULP on the hosted Linux matrix) allow at most four float32 ULP per UV
coordinate as a cross-libm margin; any larger difference fails.
`.cargo/config.toml` sets `CXXFLAGS=-ffp-contract=off` so Apple Clang on arm64
cannot fuse multiply-add pairs into FMA and change xatlas chart or atlas
layout; MSVC ignores the flag because `/fp:precise` already keeps contraction
off. GPU-vs-CPU UV output remains bit-exact.

## Coverage

Coverage is measured with `cargo-llvm-cov` **0.9.4** and the
`llvm-tools-preview` toolchain component, which the CI coverage job installs.
`scripts/ci/coverage.sh` runs from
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
on a Windows MSVC run with workspace `--all-features` and
`WGMESH_REQUIRE_GPU=1` on a hardware NVIDIA Vulkan adapter: overall measured
92.39% (22700/24570 lines), with per-crate measurements and floors recorded
in `scripts/ci/coverage-thresholds.txt` (measured minus a 3 percentage point
margin). CI enforces the same floors on Ubuntu 24.04 with Mesa lavapipe;
confirm or re-calibrate from the first CI artifact if platform coverage
differs, then ratchet upward. Spec targets are roughly 80% overall, 80-90%
for GPU modules/shader glue and 70-80% for Rust glue/integration; 100% is not
a goal. A local verification rerun of `scripts/ci/coverage.sh` on Windows
MSVC with `--all-features` and a hardware RX 570 Vulkan adapter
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
coverage is conditional on registering self-hosted runners in the repository
variables `WGMESH_GPU_LINUX_RUNNER` and `WGMESH_GPU_MACOS_RUNNER`. Each
optional job has its own job-level `if:` guard, so an unset variable skips the
job before any runner is requested (no self-hosted job queues when
unconfigured). Skipped jobs report success, so hardware coverage is
conditional and must not be treated as a required check. Similarly,
`perf-stable.yml` is gated by `vars.WGMESH_PERF_RUNNER`.

Workflows pin runner labels (`ubuntu-24.04`, `macos-15`) and actions
(`actions/checkout@v7`, `actions-rust-lang/setup-rust-toolchain@v2`,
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
(used on local Windows MSVC reference runs) asserts exact `332`. All other
xatlas fixtures keep exact chart counts. Re-baseline explicitly if
`xatlas-rs-v2` is updated.

## Publish policy and checklist

All eight workspace crates are publishable. The manual public API checklist
review is recorded in the external M5 review artifact rather than in this
repository. See [Release process](RELEASING.md) for versioning, metadata,
publish order and the package checklist.
