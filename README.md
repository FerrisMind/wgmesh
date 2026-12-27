# WgMesh

[![crates.io](https://img.shields.io/crates/v/wgmesh.svg)](https://crates.io/crates/wgmesh)
[![docs.rs](https://img.shields.io/docsrs/wgmesh.svg)](https://docs.rs/wgmesh)
[![MSRV 1.88](https://img.shields.io/badge/MSRV-1.88-blue.svg)](https://github.com/FerrisMind/wgmesh/blob/master/docs/DEVELOPMENT.md#requirements-and-build)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/FerrisMind/wgmesh/blob/master/LICENSE)

WgMesh is a Rust mesh inspection and processing toolkit: geometry and
connectivity analysis, mesh cleanup, QEM simplification, BVH ray and distance
queries, narrow-band remeshing, chart clustering and UV unwrap. A
deterministic CPU backend is the reference path, while a headless `wgpu`
compute backend accelerates the hot paths. CuMesh is the functional reference;
CPU and GPU results are guarded by differential, parity and golden tests.

![WgMesh CPU, WgMesh GPU and CuMesh demo](https://raw.githubusercontent.com/FerrisMind/wgmesh/master/docs/assets/wgmesh-vs-cumesh.gif)

*WgMesh CPU (left), WgMesh GPU on Vulkan (middle) and CuMesh on CUDA (right) on
the same 20,480-triangle sculpted trefoil: QEM simplification, narrow-band
dual-contouring remesh and BVH ray queries. Real outputs generated on an
RTX 3060 and rendered with the same camera for all three panes.*

## Features

- Geometry and connectivity analysis, validation and deterministic caching.
- Ordered mesh cleanup: duplicate and degenerate faces, holes, non-manifold
  repair, small components and face-orientation unification.
- QEM mesh simplification toward a target face count.
- BVH ray, unsigned-distance and signed-distance queries on CPU and GPU.
- Narrow-band dual-contouring remesh with projection back to the input.
- Normal-cone chart clustering, xatlas UV atlas packing and a robust UV
  extension; optional pure-Rust `uvunwrap` backend.
- OBJ, PLY and STL loading/writing, with UV OBJ export.
- `wgmesh` CLI for inspecting, cleaning, simplifying, remeshing, unwrapping
  and querying meshes, with JSON output.

The `wgmesh` crate is the supported public API. The other workspace crates are
implementation/support crates and are also published to crates.io because
`wgmesh` depends on them; see the
[architecture guide](https://github.com/FerrisMind/wgmesh/blob/master/docs/ARCHITECTURE.md).

## Installation

Requires Rust 1.88 or newer. The default
`xatlas` feature also requires a C++ toolchain and libclang at build time, as
described under [Requirements](#requirements).

```bash
cargo add wgmesh
```

Without the default xatlas backend (no C++ toolchain or libclang needed):

```bash
cargo add wgmesh --no-default-features
```

With the pure-Rust UV backend and no xatlas:

```bash
cargo add wgmesh --no-default-features --features uvunwrap
```

## Library quick start

```rust
use wgmesh::{Backend, GpuContext, Mesh, SimplifyOptions};

fn main() -> wgmesh::Result<()> {
    let ctx = GpuContext::new(Backend::Cpu)?;
    let vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let faces = [0, 1, 2];
    let mut mesh = Mesh::from_cpu(&ctx, &vertices, &faces)?;

    let area = mesh.geometry()?.face_areas()[0];
    assert!((area - 0.5).abs() < 1e-6);

    let _stats = mesh.simplify(SimplifyOptions::default().with_target_faces(1))?;
    let data = mesh.to_cpu()?;
    assert_eq!(data.num_faces(), 1);
    Ok(())
}
```

`Backend::Auto` uses a GPU adapter when one is available and falls back to the
deterministic CPU path. Use `Backend::Gpu(AdapterPreference::Auto)` to require
the GPU path.

## CLI quick start

Install the published CLI with `cargo install wgmesh-cli`, or build it from the
repository with `cargo build -p wgmesh-cli --locked`; the build output is
`target/debug/wgmesh` (`wgmesh.exe` on Windows).

```bash
# Inspect a mesh (text, or one JSON object on stdout)
wgmesh info mesh.obj
wgmesh --json info mesh.obj

# Cleanup stages
wgmesh clean in.obj out.obj --remove-duplicate-faces --fill-holes 0.1

# QEM simplification toward a target face count
wgmesh simplify in.obj out.obj --target-faces 10000

# Narrow-band dual-contouring remesh
wgmesh remesh in.obj out.obj --resolution 128 --band 1 --project-back 0.9

# UV unwrap into a packed atlas; output must be .obj
wgmesh unwrap in.obj out.obj --page-size 1024 --padding 2

# BVH queries (points.txt: "x y z"; rays.txt: "ox oy oz dx dy dz")
wgmesh bvh mesh.obj --query points.txt --mode unsigned
wgmesh bvh mesh.obj --query rays.txt --mode ray
```

Global options are accepted before or after the subcommand: `--backend
auto|gpu|cpu`, `--adapter auto|high-performance|low-power` (only with
`--backend gpu`), `--json` and `-v`/`--verbose`. See the
[CLI guide](https://github.com/FerrisMind/wgmesh/blob/master/docs/CLI.md) for
all subcommands, flags, the `wgmesh info` diagnostic contract and backend
selection limits.

## Requirements

- Rust **1.88** MSRV, edition 2024. CI uses current stable Rust.
- C++ toolchain and libclang for the default `xatlas` feature (MSVC on
  Windows, `clang` on Unix; set `LIBCLANG_PATH` if bindgen cannot find
  libclang).
- No Python or CUDA is required or used. Tests and benchmarks never download
  data; the Stanford bunny fixture is opt-in locally.
- No-xatlas builds work without a C++ toolchain or libclang via
  `--no-default-features` or the `uvunwrap` feature.

## Cargo features

| Feature | Default | Enables | Notes |
|---|---|---|---|
| `xatlas` | Yes | `wgmesh-uv/xatlas`, `xatlas-rs-v2` | Default UV backend; needs a C++ toolchain and libclang. Enables `UvAtlas`, `uv_unwrap_with_charts`, `uv_unwrap_robust`, `Mesh::uv_unwrap`, `wgmesh unwrap` and the `wgmesh::stages` benchmark. |
| `serde` | No | `wgmesh-core/serde` | `Serialize`/`Deserialize` for core value types that support it (`MeshData`). |
| `uvunwrap` | No | `wgmesh-uv/uvunwrap` (pure-Rust `uvunwrap` 0.3) | Alternative UV backend without xatlas, a C++ compiler or libclang. Can be combined with `xatlas` or used with `--no-default-features`. |

`--all-features` enables `xatlas`, `serde` and `uvunwrap`. A CLI built with
`--no-default-features --features uvunwrap` omits the `unwrap` subcommand.

## Benchmarks and performance gate

Criterion targets cover GPU primitives and mesh pipeline stages; see
[Benchmarks](https://github.com/FerrisMind/wgmesh/blob/master/docs/BENCHMARKS.md),
the perf gate policy and the
[performance report](https://github.com/FerrisMind/wgmesh/blob/master/PERFORMANCE.md).

## Documentation

- [CLI guide](https://github.com/FerrisMind/wgmesh/blob/master/docs/CLI.md)
- [Architecture](https://github.com/FerrisMind/wgmesh/blob/master/docs/ARCHITECTURE.md)
- [Development, tests and CI](https://github.com/FerrisMind/wgmesh/blob/master/docs/DEVELOPMENT.md)
- [Benchmarks and performance gate](https://github.com/FerrisMind/wgmesh/blob/master/docs/BENCHMARKS.md)
- [Release process](https://github.com/FerrisMind/wgmesh/blob/master/docs/RELEASING.md)
- [Performance report](https://github.com/FerrisMind/wgmesh/blob/master/PERFORMANCE.md)
- [API documentation](https://docs.rs/wgmesh)
- [Changelog](https://github.com/FerrisMind/wgmesh/blob/master/CHANGELOG.md)
- [Contributing](https://github.com/FerrisMind/wgmesh/blob/master/CONTRIBUTING.md)

## License

Licensed under the Apache License, Version 2.0. See
[LICENSE](https://github.com/FerrisMind/wgmesh/blob/master/LICENSE).
