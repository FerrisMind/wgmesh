#!/usr/bin/env bash
# Coverage report and per-crate threshold gate (plan D3/D4).
#
# Requires cargo-llvm-cov 0.9.4, the llvm-tools-preview component and jq.
# CI runs this on ubuntu-24.04 with Mesa lavapipe and WGMESH_REQUIRE_GPU=1 so
# GPU code executes. cargo-llvm-cov excludes tests by default; doctests are
# not enabled on stable.
#
# Writes target/coverage/cov.json, target/coverage/lcov.info,
# target/coverage/coverage-by-crate.tsv and target/coverage/gate.txt.
# Thresholds live in scripts/ci/coverage-thresholds.txt (`overall=` plus one
# line per crate). Measured values at or above thresholds pass; anything below
# fails the script after printing measured vs threshold.
#
# Optional global backstop once the baseline is recorded:
#   WGMESH_COV_FAIL_UNDER_LINES=<overall> bash scripts/ci/coverage.sh
# adds --fail-under-lines to cargo-llvm-cov; the per-crate jq gate below stays
# authoritative and always runs.

set -euo pipefail

die() {
    printf 'coverage: %s\n' "$*" >&2
    exit 1
}

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

THRESHOLDS_FILE="$REPO_ROOT/scripts/ci/coverage-thresholds.txt"
COVERAGE_DIR="target/coverage"
JQ="${JQ:-jq}"

[ -f "$THRESHOLDS_FILE" ] || die "missing thresholds file $THRESHOLDS_FILE"

if ! command -v "$JQ" >/dev/null 2>&1; then
    die "jq is required (Ubuntu runner provides jq; set JQ=/path/to/jq locally)"
fi

if ! command -v cargo >/dev/null 2>&1; then
    die "cargo not found"
fi

llvm_cov_version="$(cargo llvm-cov --version 2>&1 || true)"
if ! printf '%s\n' "$llvm_cov_version" | grep -q '0\.9\.4'; then
    die "cargo-llvm-cov 0.9.4 is required (found: ${llvm_cov_version:-not installed})"
fi

mkdir -p "$COVERAGE_DIR"

if [ -n "${WGMESH_COV_FAIL_UNDER_LINES:-}" ]; then
    cargo llvm-cov --workspace --all-features --locked --json --summary-only --output-path target/coverage/cov.json --fail-under-lines "$WGMESH_COV_FAIL_UNDER_LINES"
else
    cargo llvm-cov --workspace --all-features --locked --json --summary-only --output-path target/coverage/cov.json
fi

cargo llvm-cov report --lcov --output-path target/coverage/lcov.info

[ -s target/coverage/cov.json ] || die "cov.json was not produced"

# Group file summaries by crates/<crate>/ into crate, pct, covered/count.
"$JQ" -r '
  [.data[].files[] | select(.filename | test("crates[/\\\\][^/\\\\]+[/\\\\]"))]
  | map({crate: (.filename | capture("crates[/\\\\](?<c>[^/\\\\]+)[/\\\\]").c),
         count: .summary.lines.count,
         covered: .summary.lines.covered})
  | group_by(.crate)[]
  | {crate: .[0].crate,
     count: (map(.count) | add),
     covered: (map(.covered) | add)}
  | . + {pct: (if .count == 0 then 0 else (.covered * 100 / .count) end)}
  | "\(.crate)\t\(.pct)\t\(.covered)/\(.count)"
' target/coverage/cov.json | sort > target/coverage/coverage-by-crate.tsv

overall_row="$("$JQ" -r '
  [.data[].files[] | {count: .summary.lines.count, covered: .summary.lines.covered}]
  | {count: (map(.count) | add // 0), covered: (map(.covered) | add // 0)}
  | . + {pct: (if .count == 0 then 0 else (.covered * 100 / .count) end)}
  | "\(.pct)\t\(.covered)/\(.count)"
' target/coverage/cov.json)"
overall_pct="${overall_row%%$'\t'*}"
overall_cov="${overall_row#*$'\t'}"

GATE_FILE="$COVERAGE_DIR/gate.txt"
: > "$GATE_FILE"

gate() {
    printf '%s\n' "$*" >> "$GATE_FILE"
    printf '%s\n' "$*"
}

fmt_pct() {
    awk -v p="$1" 'BEGIN { printf "%.2f", p + 0 }'
}

threshold_for() {
    awk -F= -v key="$1" '
        /^[[:space:]]*#/ { next }
        NF >= 2 {
            k = $1
            gsub(/[[:space:]]/, "", k)
            if (k == key) {
                v = $2
                gsub(/[[:space:]]/, "", v)
                print v
            }
        }
    ' "$THRESHOLDS_FILE" | tail -n 1
}

fail=0
gate "coverage gate: measured vs threshold"

overall_threshold="$(threshold_for overall)"
if [ -z "$overall_threshold" ]; then
    die "missing overall= threshold in $THRESHOLDS_FILE"
fi
if awk -v p="$overall_pct" -v m="$overall_threshold" 'BEGIN { exit !(p + 0 < m + 0) }'; then
    gate "FAIL overall: measured $(fmt_pct "$overall_pct")% (${overall_cov}) < threshold ${overall_threshold}%"
    fail=1
else
    gate "ok   overall: measured $(fmt_pct "$overall_pct")% (${overall_cov}) >= threshold ${overall_threshold}%"
fi

while IFS=$'\t' read -r crate pct cov; do
    [ -n "$crate" ] || continue
    threshold="$(threshold_for "$crate")"
    if [ -z "$threshold" ]; then
        gate "WARN ${crate}: measured $(fmt_pct "$pct")% (${cov}) [no threshold configured]"
        continue
    fi
    if awk -v p="$pct" -v m="$threshold" 'BEGIN { exit !(p + 0 < m + 0) }'; then
        gate "FAIL ${crate}: measured $(fmt_pct "$pct")% (${cov}) < threshold ${threshold}%"
        fail=1
    else
        gate "ok   ${crate}: measured $(fmt_pct "$pct")% (${cov}) >= threshold ${threshold}%"
    fi
done < target/coverage/coverage-by-crate.tsv

# Every configured crate threshold must have a measured entry.
while IFS= read -r key; do
    [ -n "$key" ] || continue
    [ "$key" = "overall" ] && continue
    if ! awk -F '\t' -v k="$key" '$1 == k { found = 1 } END { exit !found }' target/coverage/coverage-by-crate.tsv; then
        gate "FAIL ${key}: no measured coverage entry (threshold $(threshold_for "$key")%)"
        fail=1
    fi
done < <(awk -F= '
    /^[[:space:]]*#/ { next }
    NF >= 2 {
        k = $1
        gsub(/[[:space:]]/, "", k)
        if (k != "") print k
    }
' "$THRESHOLDS_FILE")

if [ "$fail" -ne 0 ]; then
    printf 'coverage: FAILED (see %s/gate.txt)\n' "$COVERAGE_DIR" >&2
    exit 1
fi
gate "coverage: passed"
