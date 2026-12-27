# Changelog

All notable changes to WgMesh are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-27

First public crates.io release under the Apache License, Version 2.0. This is
the initial development release (`0.1.0` was already the unreleased scaffold
value; there was no prior tagged or published release).

### Added

- `wgmesh` public facade with backend policy (`Backend::Auto`, explicit CPU or
  GPU, adapter preference), `GpuContext`, `Mesh` handle and caches, re-exports
  and mesh I/O module.
- Core mesh data, options, errors, validation and shared contracts, including
  `#![forbid(unsafe_code)]` across the workspace.
- Deterministic CPU reference backend: geometry and connectivity analysis,
  ordered mesh cleanup, QEM simplification, BVH ray and distance queries,
  narrow-band dual-contouring remesh, chart clustering and normal cones.
- Headless `wgpu` compute backend with context, reusable buffer pool, shared
  pipeline cache, WGSL primitives and GPU implementations of cleanup,
  simplification, BVH queries, remesh and charts, guarded by differential and
  parity tests.
- Safe `xatlas-rs-v2` wrapper, chart/UV host assembly, robust UV unwrap
  extension, and an optional pure-Rust `uvunwrap` backend; no-xatlas builds
  and feature gating (`xatlas`, `serde`, `uvunwrap`).
- OBJ, PLY (ASCII/binary) and STL loading/writing, plus UV OBJ export.
- `wgmesh` CLI with `info`, `clean`, `simplify`, `remesh`, `unwrap` and `bvh`
  subcommands, global backend options, JSON report output and a reserved
  `bench` stub.
- Shared exact-math WGSL arithmetic, 2D workgroup dispatch grids for large
  workloads, and GPU buffer-pool release after mesh operations.
- Criterion benchmarks for GPU primitives and facade pipeline stages, stage
  metadata artifacts, size controls, and the `record`/`compare` performance
  regression gate.
- Test infrastructure: golden parity fixtures, opt-in bunny fixture
  verification, test environment selection, coverage policy and thresholds,
  manual CI workflows, backend matrix, and a hardware-optional benchmark gate.

### Changed

- Workspace version is `0.1.0`; all eight workspace crates are publishable,
  with `wgmesh` as the supported public API.
- Documentation was split into focused guides under `docs/`, with a concise
  root README suitable for GitHub and crates.io.
- Minimum supported Rust version is 1.88 (edition 2024).

