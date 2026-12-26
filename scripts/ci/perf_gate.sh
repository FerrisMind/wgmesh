#!/usr/bin/env bash
# Performance baseline gate for the Criterion benchmarks (plan D5).
#
#   perf_gate.sh record   run benchmarks and save the named baseline
#   perf_gate.sh compare  run benchmarks against the named baseline and fail
#                         when mean performance regresses by more than
#                         PERF_THRESHOLD (default 0.10, i.e. +10 %)
#
# Criterion itself does not fail on a regression. This script reads every
# */change/estimates.json under PERF_CRITERION_ROOT (default: CRITERION_HOME if
# set, else target/criterion) and fails only when both the mean point estimate
# and the mean confidence interval lower bound exceed PERF_THRESHOLD. jq is
# used when available (stable-runner prerequisite) with a POSIX awk fallback
# for local runs.
#
# In compare mode the gate fails closed: a missing baseline/comparison
# (zero */change/estimates.json files checked) is an error, never a pass.
# This keeps record-to-compare baseline persistence honest; point
# PERF_CRITERION_ROOT and CRITERION_HOME at the same persistent directory so
# Criterion writes and this script reads the same tree.
#
# No Python, CUDA or downloads are used; cargo commands use --locked.
# Benchmark sizes are pinned to 5000,50000,500000 by default (override with
# WGMESH_BENCH_SIZES); the stage bench defaults also include 1000000 faces,
# which is outside the gate's time budget.

set -euo pipefail

usage() {
    printf 'usage: %s record|compare\n' "${0##*/}" >&2
}

if [ "$#" -ne 1 ]; then
    usage
    exit 2
fi

mode="$1"
case "$mode" in
    record | compare) ;;
    *)
        usage
        exit 2
        ;;
esac

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

baseline="${PERF_BASELINE:-perf-baseline}"
criterion_root="${PERF_CRITERION_ROOT:-${CRITERION_HOME:-target/criterion}}"
threshold="${PERF_THRESHOLD:-0.10}"
# The stage bench's default sizes now include 1,000,000 faces, which is outside
# the gate's time budget; pin the sizes but let a caller override them.
export WGMESH_BENCH_SIZES="${WGMESH_BENCH_SIZES:-5000,50000,500000}"

if ! awk -v t="$threshold" 'BEGIN { exit !(t ~ /^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/) }'; then
    printf 'perf_gate: PERF_THRESHOLD must be a decimal number, got %q\n' "$threshold" >&2
    exit 2
fi

if [ "$mode" = "record" ]; then
    cargo bench --workspace --all-features --locked --bench primitives --bench stages -- --noplot --save-baseline "$baseline"
    printf 'perf_gate: recorded baseline %s\n' "$baseline"
    exit 0
fi

cargo bench --workspace --all-features --locked --bench primitives --bench stages -- --noplot --baseline "$baseline" --baseline-lenient

if [ ! -d "$criterion_root" ]; then
    printf 'perf_gate: criterion output directory not found: %s\n' "$criterion_root" >&2
    exit 1
fi

if command -v jq >/dev/null 2>&1; then
    have_jq=1
else
    have_jq=0
    printf 'perf_gate: jq not found; using POSIX awk fallback\n' >&2
fi

extract_with_awk() {
    awk '
    function find_object(s, key,    k, p, i, ch, start, depth, in_str, esc) {
        k = "\"" key "\""
        p = index(s, k)
        if (p == 0) return ""
        p += length(k)
        while (p <= length(s)) {
            ch = substr(s, p, 1)
            if (ch == "{") break
            if (ch != ":" && ch != " " && ch != "\t" && ch != "\r" && ch != "\n") return ""
            p++
        }
        if (p > length(s)) return ""
        start = p
        depth = 0
        in_str = 0
        esc = 0
        for (i = start; i <= length(s); i++) {
            ch = substr(s, i, 1)
            if (in_str) {
                if (esc) {
                    esc = 0
                } else if (ch == "\\") {
                    esc = 1
                } else if (ch == "\"") {
                    in_str = 0
                }
                continue
            }
            if (ch == "\"") {
                in_str = 1
            } else if (ch == "{") {
                depth++
            } else if (ch == "}") {
                depth--
                if (depth == 0) return substr(s, start, i - start + 1)
            }
        }
        return ""
    }
    function find_number(obj, key,    k, p, tail) {
        k = "\"" key "\""
        p = index(obj, k)
        if (p == 0) return ""
        tail = substr(obj, p + length(k))
        if (!match(tail, /^[ \t\r\n]*:[ \t\r\n]*-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?/)) return ""
        tail = substr(tail, RSTART, RLENGTH)
        sub(/^[^:]*:[ \t\r\n]*/, "", tail)
        return tail
    }
    { buf = buf $0 "\n" }
    END {
        mean = find_object(buf, "mean")
        if (mean == "") {
            print "perf_gate: mean object missing" > "/dev/stderr"
            exit 2
        }
        point = find_number(mean, "point_estimate")
        lower = find_number(mean, "lower_bound")
        if (point == "" || lower == "") {
            print "perf_gate: mean.point_estimate or mean.confidence_interval.lower_bound missing" > "/dev/stderr"
            exit 2
        }
        print point, lower
    }
    ' "$1"
}

fail=0
checked=0

while IFS= read -r -d '' file; do
    checked=$((checked + 1))
    if [ "$have_jq" -eq 1 ]; then
        if ! point=$(jq -er '.mean.point_estimate' "$file"); then
            printf 'perf_gate: failed to read mean.point_estimate from %s\n' "$file" >&2
            fail=1
            continue
        fi
        if ! lower=$(jq -er '.mean.confidence_interval.lower_bound' "$file"); then
            printf 'perf_gate: failed to read mean.confidence_interval.lower_bound from %s\n' "$file" >&2
            fail=1
            continue
        fi
    else
        if ! values=$(extract_with_awk "$file"); then
            printf 'perf_gate: failed to parse %s with awk fallback\n' "$file" >&2
            fail=1
            continue
        fi
        read -r point lower <<< "$values"
        if [ -z "${point:-}" ] || [ -z "${lower:-}" ]; then
            printf 'perf_gate: missing change estimates in %s\n' "$file" >&2
            fail=1
            continue
        fi
    fi

    if awk -v p="$point" -v l="$lower" -v t="$threshold" \
        'BEGIN { exit !((p + 0 > t + 0) && (l + 0 > t + 0)) }'; then
        printf 'perf_gate: REGRESSION file=%s point_estimate=%s lower_bound=%s threshold=%s\n' \
            "$file" "$point" "$lower" "$threshold"
        fail=1
    else
        printf 'perf_gate: ok file=%s point_estimate=%s lower_bound=%s threshold=%s\n' \
            "$file" "$point" "$lower" "$threshold"
    fi
done < <(find "$criterion_root" -type f -path '*/change/estimates.json' -print0)

if [ "$fail" -ne 0 ]; then
    printf 'perf_gate: FAILED (%d change estimate file(s) checked)\n' "$checked" >&2
    exit 1
fi
if [ "$checked" -eq 0 ]; then
    printf 'perf_gate: FAILED: no change/estimates.json files found under %s; no baseline comparison was performed (record the baseline first or check PERF_CRITERION_ROOT/CRITERION_HOME)\n' "$criterion_root" >&2
    printf 'perf_gate: FAILED (0 change estimate file(s) checked)\n' >&2
    exit 1
fi
printf 'perf_gate: passed (%d change estimate file(s) checked)\n' "$checked"
