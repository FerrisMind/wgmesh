# Contributing

Thanks for contributing to WgMesh.

## Setup

- Install Rust 1.88 or newer (MSRV 1.88, edition 2024).
- Install a C++ toolchain and libclang/LLVM headers for the default `xatlas`
  feature; set `LIBCLANG_PATH` if bindgen cannot locate libclang. No-xatlas
  builds need neither.
- Building without Python or CUDA is expected. Tests and benchmarks never
  download fixtures.

See [Development](docs/DEVELOPMENT.md) for requirements, feature details,
environment variables and the CI matrix.

## Checks

Run these from the repository root before sending a change:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked
cargo test --workspace --all-features --doc --locked
cargo test --workspace --all-features --locked
bash scripts/ci/feature_matrix.sh
bash scripts/ci/check_hygiene.sh
```

For GPU changes, also run the local smoke test for your backend once an
adapter is available:

```bash
WGMESH_TEST_BACKEND=vulkan bash scripts/ci/run_gpu_matrix.sh
```

Tests live in `crates/<crate>/tests/` or `src/<module>/tests.rs` (or
`src/<module>/tests/*.rs`), not in inline `#[cfg(test)] mod` blocks in
production source. Use `FxHashMap`/`FxHashSet`, not standard
`HashMap`/`HashSet`; all workspace crates forbid `unsafe`.

## Commits and releases

Follow [cbea.ms/git-commit](https://cbea.ms/git-commit/): a blank line before
the body; an imperative, capitalized subject without a trailing period, target
50 characters (hard limit 72); wrap the body at 72 characters; explain what and
why, not how.

Do not push commits or create tags by default. See
[Release process](docs/RELEASING.md) for versioning and publish policy.
