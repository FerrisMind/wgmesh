#!/usr/bin/env bash
# Repository hygiene gate for CI (plan D3):
#   1. no inline `#[cfg(test)] mod <name> { ... }` blocks under crates/*/src;
#   2. `#[test]` under crates/*/src lives only in */tests.rs or */tests/*.rs;
#   3. no std::collections HashMap/HashSet under crates/*/src;
#   4. `xatlas` does not resolve in the six feature-gated dependency trees.
#
# No external interpreters or downloads are used; cargo commands are --locked.

set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

fail=0

note_fail() {
    printf 'hygiene: FAIL: %s\n' "$*" >&2
    fail=1
}

# 1-2. Inline test-module blocks and #[test] placement under crates/*/src.
for src_dir in crates/*/src; do
    [ -d "$src_dir" ] || continue
    while IFS= read -r file; do
        same_line="$(grep -nE '#\[cfg\(test\)\][[:space:]]*(pub(\([^)]*\))?[[:space:]]+)?mod[[:space:]]+[A-Za-z_][A-Za-z0-9_]*[[:space:]]*\{' "$file" || true)"
        if [ -n "$same_line" ]; then
            note_fail "inline #[cfg(test)] mod block in ${file}: ${same_line}"
        fi
        multiline="$(grep -n -E -A 1 '^[[:space:]]*#\[cfg\(test\)\][[:space:]]*$' "$file" 2>/dev/null \
            | grep -E '^[0-9]+-[[:space:]]*(pub(\([^)]*\))?[[:space:]]+)?mod[[:space:]]+[A-Za-z_][A-Za-z0-9_]*[[:space:]]*\{' || true)"
        if [ -n "$multiline" ]; then
            note_fail "inline #[cfg(test)] mod block in ${file}: ${multiline}"
        fi

        case "$file" in
            */tests.rs | */tests/*.rs)
                ;;
            *)
                if grep -q '#\[test\]' "$file"; then
                    note_fail "#[test] outside */tests.rs or */tests/*.rs in ${file}"
                fi
                ;;
        esac
    done < <(find "$src_dir" -type f -name '*.rs' | sort)
done

# 3. std::collections HashMap/HashSet must not appear under crates/*/src.
collections_hits="$(find crates/*/src -type f -name '*.rs' -exec grep -nHE 'std::collections[^;]*(HashMap|HashSet)([^A-Za-z0-9_]|$)' {} + 2>/dev/null || true)"
if [ -n "$collections_hits" ]; then
    note_fail "std::collections HashMap/HashSet under crates/*/src: ${collections_hits}"
fi

# 4. Feature-gated trees must not resolve xatlas.
check_no_xatlas() {
    local label="$1"
    shift
    local out
    if ! out="$(cargo tree --locked "$@" -e normal --prefix none 2>&1)"; then
        note_fail "cargo tree failed for ${label}: ${out}"
        return
    fi
    local matches
    matches="$(printf '%s\n' "$out" | grep -i 'xatlas' || true)"
    if [ -n "$matches" ]; then
        note_fail "xatlas resolved in gated tree ${label}: ${matches}"
    else
        printf 'hygiene: ok: xatlas absent for %s\n' "$label"
    fi
}

check_no_xatlas "wgmesh --no-default-features" -p wgmesh --no-default-features
check_no_xatlas "wgmesh --no-default-features --features uvunwrap" -p wgmesh --no-default-features --features uvunwrap
check_no_xatlas "wgmesh --no-default-features --features serde" -p wgmesh --no-default-features --features serde
check_no_xatlas "wgmesh-uv --no-default-features" -p wgmesh-uv --no-default-features
check_no_xatlas "wgmesh-uv --no-default-features --features uvunwrap" -p wgmesh-uv --no-default-features --features uvunwrap
check_no_xatlas "wgmesh-cli --no-default-features --features uvunwrap" -p wgmesh-cli --no-default-features --features uvunwrap

if [ "$fail" -ne 0 ]; then
    printf 'hygiene: FAILED\n' >&2
    exit 1
fi
printf 'hygiene: passed\n'
