#!/usr/bin/env bash
# GPU test matrix (plan D3): fail closed when no adapter is available. The
# caller selects the backend with WGMESH_TEST_BACKEND (dx12, vulkan, metal or
# primary) and optionally filters adapters with WGMESH_TEST_ADAPTER. No external interpreters or
# downloads are used.

set -euo pipefail

if [ -z "${WGMESH_TEST_BACKEND:-}" ]; then
    printf 'run_gpu_matrix: WGMESH_TEST_BACKEND must be set (dx12, vulkan, metal or primary)\n' >&2
    exit 1
fi

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

# Fail closed: never let missing/unsupported adapters skip as green, and
# require the CLI binary for CLI tests.
export WGMESH_REQUIRE_GPU=1
export WGMESH_REQUIRE_CLI=1

step() {
    printf '\n==> %s\n' "$*"
}

step "cargo build -p wgmesh-cli --all-features --locked"
cargo build -p wgmesh-cli --all-features --locked

step "cargo test -p wgmesh-gpu --all-features --locked --test mesh_geometry --test mesh_connectivity --test mesh_simplify --test bvh_build --test bvh_distance --test remesh_gpu -- --nocapture"
cargo test -p wgmesh-gpu --all-features --locked --test mesh_geometry --test mesh_connectivity --test mesh_simplify --test bvh_build --test bvh_distance --test remesh_gpu -- --nocapture

step "cargo test -p wgmesh --all-features --locked --test gpu_parity --test uv_unwrap_parity --test m4_facade --test hostile_gpu --test cumesh_examples -- --nocapture"
cargo test -p wgmesh --all-features --locked --test gpu_parity --test uv_unwrap_parity --test m4_facade --test hostile_gpu --test cumesh_examples -- --nocapture

step "cargo test -p wgmesh-cli --all-features --locked --test cli_info -- --nocapture"
cargo test -p wgmesh-cli --all-features --locked --test cli_info -- --nocapture

step "GPU matrix passed for WGMESH_TEST_BACKEND=${WGMESH_TEST_BACKEND}"
