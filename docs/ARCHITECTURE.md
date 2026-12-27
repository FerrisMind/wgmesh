# Architecture

WgMesh is an eight-crate Rust workspace. The `wgmesh` facade is the supported
public API; the other crates are internal implementation and support crates.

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

## Constraints

- All workspace crates use `#![forbid(unsafe_code)]`.
- `wgmesh-cpu` and `wgmesh-uv` stay `wgpu`-free.
- `wgmesh-cli` depends only on `wgmesh`.
- `wgmesh` is the only supported public API; other crates may change without
  compatibility guarantees.
- CPU is the deterministic reference backend; GPU paths are guarded by
  differential, parity and golden tests.
- `wgmesh-core` uses `FxHashMap`/`FxHashSet`; standard `HashMap`/`HashSet` are
  denied in production source by the hygiene gate.

## Licensing and release

All crates share workspace metadata (edition 2024, `rust-version = "1.88"`,
Apache-2.0) and are publishable. See [Development](DEVELOPMENT.md) and
[Release process](RELEASING.md).
