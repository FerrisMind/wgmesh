# Release process

## Version and semver policy

The workspace version is **0.1.0**, the initial public crates.io release.
There is no prior tagged or published release: `0.1.0` was already the
unreleased scaffold value, and all 215 commits are part of this initial
development release. Per SemVer, `0.y.z` is initial development and no version
increment is required for unreleased commits. Start initial development at
`0.1.0`, then increment the minor component (`0.2.0`, etc.) for subsequent
incompatible releases and the patch component (`0.1.1`) for compatible fixes;
Cargo treats `0.1.x` as compatible and `0.2.0` as a new incompatible line.
Document breaking changes in `CHANGELOG.md` before bumping.

The `wgmesh` facade is the supported public API and carries compatibility
guarantees. The other seven crates are support crates published for the
workspace and may change without compatibility guarantees.

## Workspace metadata

- Version `0.1.0`, edition 2024, `rust-version = "1.88"`.
- License `Apache-2.0`; the root `LICENSE` is the single source and contains
  the complete, unmodified standard Apache License 2.0 text. Every crate
  manifest inherits both `license = "Apache-2.0"` and
  `license-file = "LICENSE"` from workspace metadata; Cargo automatically
  places the root `LICENSE` at the package root of every `.crate`, and no
  per-crate `LICENSE` copies exist.
- Authors `FerrisMind`.
- Repository `https://github.com/FerrisMind/wgmesh`.

All eight workspace crates are publishable. Every crate carries a package
description, and the `wgmesh` facade README is the root `README.md`; its
documentation links use absolute GitHub URLs because Cargo packages the root
README without the `docs/` directory.

## Publish order

Publish in dependency order so each crate resolves its siblings on crates.io:

1. `wgmesh-core`
2. `wgmesh-cpu`
3. `wgmesh-io`
4. `wgmesh-uv`
5. `wgmesh-gpu-testkit`
6. `wgmesh-gpu`
7. `wgmesh`
8. `wgmesh-cli`

`wgmesh-gpu-testkit` comes before `wgmesh-gpu` (and before `wgmesh`) because
`wgmesh-gpu` has dev-dependencies on `wgmesh-cpu` and `wgmesh-gpu-testkit`,
and `wgmesh` also has a dev-dependency on `wgmesh-gpu-testkit`.
`wgmesh-uv` depends on `wgmesh-core` and optionally `wgmesh-cpu`; `wgmesh`
depends on `core`, `cpu`, `gpu`, `io` and optionally `uv`; `wgmesh-cli`
depends only on the `wgmesh` facade.

## Package checklist

Before a future release, from a clean working tree on `master`:

- Confirm workspace version `0.1.0` is consistent across manifests and
  `CHANGELOG.md`.
- Review crates.io metadata for every crate: name, version, description,
  license, authors, repository, rust-version, readme and package contents.
- Run the quality gates in [Development](DEVELOPMENT.md#tests-and-quality-gates):
  format, Clippy, rustdoc, doctests, tests, feature matrix and hygiene.
- Inspect package contents with `cargo package -p <crate> --locked --list`
  for each crate, and use `cargo package -p <crate> --locked --no-verify` for
  manifest-only checks when needed. Confirm every packaged `.crate` contains
  `LICENSE` (Cargo places the root Apache-2.0 license at the package root),
  confirm the packaged `wgmesh` README renders its absolute links, and
  confirm no docs or test fixtures are unintentionally missing.
- Before the first release, verify all packages together against a local
  temporary registry with `cargo package --workspace --all-features --locked`
  (verified working). This resolves sibling dependencies inside the workspace.
  Per-crate `cargo package -p <crate>` or `cargo publish --dry-run -p <crate>`
  from a clean tree cannot verify a sibling dependency until that sibling
  version is actually published on crates.io; use `--workspace` before the
  first release, then per-crate checks and publish in dependency order after
  the earlier siblings are available on crates.io.
- Check that no-xatlas packaging and feature metadata still resolve without
  `xatlas-rs-v2`.
- Review `git status` and `git diff --stat`; do not include generated or local
  artifacts.

During a future release, after approval and a clean package check, publish
each crate in the order above with a dry run first (`cargo publish -p <crate>
--dry-run --locked`) and then the publish command for that crate. Do not run
`cargo publish` as part of the current documentation or version change.

## Tagging and changelog practice

- Keep `CHANGELOG.md` in Keep a Changelog style with an `Unreleased` section;
  move entries under the dated version heading at release time.
- Tag future releases as `v<version>` (for example `v0.1.0`) on `master`
  after the crates are published and verification passes.
- Do not push or create tags by default; push and tag only when explicitly
  requested.
- Record any manual public API checklist review with the release notes; the
  M5 review is recorded in the external verification artifact rather than in
  this repository.
