#!/usr/bin/env bash
# CPU test matrix (plan D3): builds the CLI first, then runs CPU, facade and
# CLI tests. GPU adapter selection is disabled (WGMESH_TEST_BACKEND=none) so
# GPU-dependent tests print explicit skips even on hosts with a software GPU
# adapter (for example D3D12 WARP). No external interpreters or downloads are
# used.

set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

# CLI tests invoke the built binary; never let a missing binary pass silently.
export WGMESH_REQUIRE_CLI=1
# This matrix is CPU-only; do not let an inherited selector or require flag
# route GPU differential tests into a software adapter.
export WGMESH_TEST_BACKEND=none
unset WGMESH_REQUIRE_GPU WGMESH_TEST_ADAPTER

step() {
    printf '\n==> %s\n' "$*"
}

step "cargo build -p wgmesh-cli --all-features --locked"
cargo build -p wgmesh-cli --all-features --locked

step "cargo test -p wgmesh-core -p wgmesh-cpu -p wgmesh-io -p wgmesh-uv --all-features --locked"
cargo test -p wgmesh-core -p wgmesh-cpu -p wgmesh-io -p wgmesh-uv --all-features --locked

step "cargo test -p wgmesh --all-features --locked --test api --test m3_api --test cumesh_parity --test cumesh_examples --test remesh_parity --test bvh_parity --test m4_cumesh_goldens"
cargo test -p wgmesh --all-features --locked --test api --test m3_api --test cumesh_parity --test cumesh_examples --test remesh_parity --test bvh_parity --test m4_cumesh_goldens

step "cargo test -p wgmesh-cli --all-features --locked --test cli_info --test cli_errors"
cargo test -p wgmesh-cli --all-features --locked --test cli_info --test cli_errors

step "CPU matrix passed"
