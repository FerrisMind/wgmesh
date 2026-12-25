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
        inline_hits="$(awk '
function blanks(n,    s, i) {
    s = ""
    for (i = 0; i < n; i++) s = s " "
    return s
}
# Blank out comments and string/char literals, preserving line breaks.
function strip(s,    i, n, c, nxt, out, j, k, hashes) {
    n = length(s)
    out = ""
    i = 1
    while (i <= n) {
        c = substr(s, i, 1)
        if (block_depth > 0) {
            if (c == "/" && i < n && substr(s, i + 1, 1) == "*") {
                block_depth++
                out = out "  "
                i += 2
            } else if (c == "*" && i < n && substr(s, i + 1, 1) == "/") {
                block_depth--
                out = out "  "
                i += 2
            } else {
                out = out " "
                i++
            }
            continue
        }
        if (raw_hashes >= 0) {
            if (c == "\"") {
                k = 1
                while (k <= raw_hashes && substr(s, i + k, 1) == "#") k++
                if (k > raw_hashes) {
                    out = out blanks(raw_hashes + 1)
                    i += raw_hashes + 1
                    raw_hashes = -1
                } else {
                    out = out " "
                    i++
                }
            } else {
                out = out " "
                i++
            }
            continue
        }
        if (in_string) {
            if (c == "\\") {
                out = out blanks(2)
                i += 2
                continue
            }
            if (c == "\"") in_string = 0
            out = out " "
            i++
            continue
        }
        if (c == "/" && i < n) {
            nxt = substr(s, i + 1, 1)
            if (nxt == "/") {
                out = out blanks(n - i + 1)
                i = n + 1
                continue
            }
            if (nxt == "*") {
                block_depth = 1
                out = out "  "
                i += 2
                continue
            }
        }
        if (c == "\"") {
            in_string = 1
            out = out " "
            i++
            continue
        }
        if (c == "\047") {
            if (i + 2 <= n && substr(s, i + 2, 1) == "\047") {
                out = out blanks(3)
                i += 3
                continue
            }
            if (i + 1 <= n && substr(s, i + 1, 1) == "\\") {
                j = i + 3
                while (j <= n && j <= i + 16 && substr(s, j, 1) != "\047") j++
                if (j <= n && substr(s, j, 1) == "\047") {
                    out = out blanks(j - i + 1)
                    i = j + 1
                    continue
                }
            }
        }
        if (c == "r") {
            k = i + 1
            hashes = 0
            while (k <= n && substr(s, k, 1) == "#") {
                hashes++
                k++
            }
            if (k <= n && substr(s, k, 1) == "\"") {
                raw_hashes = hashes
                out = out blanks(k - i + 1)
                i = k + 1
                continue
            }
        }
        out = out c
        i++
    }
    return out
}
function test_attribute(text,    s, toks, m, k) {
    if (text ~ /^#\[[[:space:]]*cfg[[:space:]]*\([[:space:]]*test[[:space:]]*\)[[:space:]]*\]$/) return 1
    if (text ~ /^#\[[[:space:]]*cfg_attr[[:space:]]*\(/) {
        s = text
        sub(/^[^(]*\(/, "", s)
        sub(/\)[^)]*$/, "", s)
        m = split(s, toks, /[^A-Za-z0-9_]+/)
        for (k = 1; k <= m; k++) {
            if (toks[k] == "test") return 1
        }
    }
    return 0
}
BEGIN {
    block_depth = 0
    raw_hashes = -1
    in_string = 0
    pending = 0
    in_attr = 0
    attr_depth = 0
    attr_text = ""
}
{
    line = strip($0)
    len = length(line)
    pos = 1
    while (pos <= len) {
        if (in_attr) {
            c = substr(line, pos, 1)
            attr_text = attr_text c
            if (c == "[") {
                attr_depth++
            } else if (c == "]") {
                attr_depth--
                if (attr_depth == 0) {
                    if (test_attribute(attr_text)) pending = 1
                    in_attr = 0
                    attr_text = ""
                }
            }
            pos++
            continue
        }
        rest = substr(line, pos)
        idx = index(rest, "#[")
        if (idx == 0) {
            seg = rest
            pos = len + 1
        } else {
            seg = substr(rest, 1, idx - 1)
            pos = pos + idx - 1
        }
        if (seg ~ /[^[:space:]]/) {
            if (pending && seg ~ /^[[:space:]]*(pub([[:space:]]*\([^)]*\))?[[:space:]]+)?mod[[:space:]]+[A-Za-z_][A-Za-z0-9_]*[[:space:]]*\{/) {
                printf "%d:%s\n", NR, $0
            }
            pending = 0
        }
        if (idx != 0) {
            in_attr = 1
            attr_depth = 1
            attr_text = "#["
            pos += 2
        }
    }
    if (in_attr) attr_text = attr_text " "
}
' "$file")"
        if [ -n "$inline_hits" ]; then
            note_fail "inline #[cfg(test)] mod block in ${file}: ${inline_hits}"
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
