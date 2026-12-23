#!/usr/bin/env bash
# Downloads the Stanford bunny PLY used by the CuMesh parity examples.
#
# The archive is fetched once into the test cache, the reconstruction slice is
# extracted, Bun Zipper's SHA-256 is verified, and the final file path is
# printed on stdout. Tests never download; they read the path from the cache or
# WGMESH_BUNNY_PATH. Progress and errors go to stderr.

set -euo pipefail

BUNNY_URL_HTTPS="https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz"
BUNNY_URL_HTTP="http://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz"
BUNNY_SHA256="b1acc63bece78444aa2e15bdcc72371a201279b98c6f5d4b74c993d02f0566fe"

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"
CACHE_ROOT="${WGMESH_TEST_CACHE:-$REPO_ROOT/target/test-cache}"
BUNNY_DIR="$CACHE_ROOT/bunny"
FINAL_PATH="$BUNNY_DIR/bun_zipper.ply"

note() {
    printf '%s\n' "$*" >&2
}

die() {
    printf 'fetch_bunny: %s\n' "$*" >&2
    exit 1
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        die "sha256sum or shasum is required"
    fi
}

verify_checksum() {
    local file="$1"
    local actual
    actual="$(sha256_of "$file")"
    if [ "$actual" != "$BUNNY_SHA256" ]; then
        die "checksum mismatch for $file: expected $BUNNY_SHA256, got $actual"
    fi
}

if [ -f "$FINAL_PATH" ]; then
    verify_checksum "$FINAL_PATH"
    note "cached: $FINAL_PATH"
    printf '%s\n' "$FINAL_PATH"
    exit 0
fi

command -v curl >/dev/null 2>&1 || die "curl is required"
command -v tar >/dev/null 2>&1 || die "tar is required"

mkdir -p "$BUNNY_DIR"
WORK_DIR="$(mktemp -d "$BUNNY_DIR/download.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

ARCHIVE="$WORK_DIR/bunny.tar.gz"
note "downloading: $BUNNY_URL_HTTPS"
if ! curl -fsSL --retry 3 --retry-delay 2 -o "$ARCHIVE" "$BUNNY_URL_HTTPS"; then
    note "https download failed; trying: $BUNNY_URL_HTTP"
    curl -fsSL --retry 3 --retry-delay 2 -o "$ARCHIVE" "$BUNNY_URL_HTTP" \
        || die "unable to download Stanford bunny archive"
fi

# Extract from inside the work directory: some tar builds (notably Git Bash's
# GNU tar on Windows) reject drive-letter paths passed to tar itself.
mkdir -p "$WORK_DIR/extract"
if ! (cd "$WORK_DIR/extract" && tar -xzf ../bunny.tar.gz bunny/reconstruction/bun_zipper.ply 2>/dev/null); then
    (cd "$WORK_DIR/extract" && tar -xzf ../bunny.tar.gz) \
        || die "unable to extract Stanford bunny archive"
fi

EXTRACTED="$WORK_DIR/extract/bunny/reconstruction/bun_zipper.ply"
if [ ! -f "$EXTRACTED" ]; then
    EXTRACTED="$(find "$WORK_DIR/extract" -type f -name bun_zipper.ply -print -quit)"
fi
[ -n "$EXTRACTED" ] && [ -f "$EXTRACTED" ] \
    || die "bun_zipper.ply not found in Stanford bunny archive"

verify_checksum "$EXTRACTED"

mkdir -p "$BUNNY_DIR"
STAGED="$WORK_DIR/bun_zipper.ply"
cp "$EXTRACTED" "$STAGED"
mv -f "$STAGED" "$FINAL_PATH"

verify_checksum "$FINAL_PATH"
note "saved: $FINAL_PATH"
printf '%s\n' "$FINAL_PATH"
