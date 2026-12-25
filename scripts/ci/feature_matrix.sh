#!/usr/bin/env bash
# Feature-matrix checks for the M5 feature contract (plan D3).
#
# Every command uses --locked so Cargo.lock is never rewritten. No external interpreters or
# downloads are used.

set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

step() {
    printf '\n==> %s\n' "$*"
}

step "cargo check --workspace --all-targets --locked"
cargo check --workspace --all-targets --locked

step "cargo check --workspace --all-targets --all-features --locked"
cargo check --workspace --all-targets --all-features --locked

step "cargo test -p wgmesh-core --no-default-features --locked"
cargo test -p wgmesh-core --no-default-features --locked

step "cargo test -p wgmesh-core --features serde --locked"
cargo test -p wgmesh-core --features serde --locked

step "cargo check -p wgmesh --no-default-features --all-targets --locked"
cargo check -p wgmesh --no-default-features --all-targets --locked

step "cargo test -p wgmesh --no-default-features --test m4_facade --locked"
cargo test -p wgmesh --no-default-features --test m4_facade --locked

step "cargo test -p wgmesh --no-default-features --features serde --test api --locked"
cargo test -p wgmesh --no-default-features --features serde --test api --locked

step "cargo test -p wgmesh --no-default-features --features uvunwrap --test uvunwrap_feature --locked"
cargo test -p wgmesh --no-default-features --features uvunwrap --test uvunwrap_feature --locked

step "cargo test -p wgmesh --all-features --test m4_facade --locked"
cargo test -p wgmesh --all-features --test m4_facade --locked

step "cargo check -p wgmesh-uv --no-default-features --locked"
cargo check -p wgmesh-uv --no-default-features --locked

step "cargo test -p wgmesh-uv --no-default-features --features uvunwrap --locked"
cargo test -p wgmesh-uv --no-default-features --features uvunwrap --locked

step "cargo test -p wgmesh-uv --features uvunwrap --locked"
cargo test -p wgmesh-uv --features uvunwrap --locked

step "cargo check -p wgmesh-cli --no-default-features --features uvunwrap --all-targets --locked"
cargo check -p wgmesh-cli --no-default-features --features uvunwrap --all-targets --locked

step "cargo test -p wgmesh-cli --no-default-features --features uvunwrap --test cli_info --locked"
cargo test -p wgmesh-cli --no-default-features --features uvunwrap --test cli_info --locked

step "feature matrix passed"
