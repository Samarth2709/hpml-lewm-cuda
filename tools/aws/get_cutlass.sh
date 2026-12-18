#!/usr/bin/env bash
# Fetch the CUTLASS C++ headers for the T09 CUTLASS SIMT GEMM candidates (lewm/cutlass_gemm.py) on the GPU instance.
# tools/aws/remote_setup.sh calls it. It never fails the setup: on any problem it prints a warning and exits 0, and
# the CUTLASS candidates are then simply unavailable (every config still runs, with the cuBLASLt candidates only).
#
# Usage: bash tools/aws/get_cutlass.sh [destination]
#   destination: default $CUTLASS_HOME, else ~/cutlass (both are where lewm/cutlass_gemm.py looks for include/).
# Pinned: CUTLASS tag v3.5.1 (LEWM_CUTLASS_TAG overrides it). Only the header-only include/ tree is used; nothing is
# built here (lewm/cutlass_gemm.py JIT-builds lewm/csrc/cutlass_simt.cu at its first use).
#
# The destination is only replaced when this script made it (it holds a .lewm_cutlass_tag file). An existing CUTLASS
# checkout made otherwise is used as it is; a non-empty directory without the headers is left alone (warning).
set -uo pipefail

CUTLASS_TAG="${LEWM_CUTLASS_TAG:-v3.5.1}"
CUTLASS_REPO="https://github.com/NVIDIA/cutlass"
DEST="${1:-${CUTLASS_HOME:-$HOME/cutlass}}"
CHECK_HEADER="include/cutlass/gemm/device/gemm.h"
TAG_FILE=".lewm_cutlass_tag"
FETCH_SECONDS=600

warn() {
  echo "[cutlass] WARNING: $*; the CUTLASS GEMM candidates will be unavailable" >&2
}

# Run a command with a time limit when `timeout` exists.
limited() {
  if command -v timeout >/dev/null 2>&1; then
    timeout "$FETCH_SECONDS" "$@"
  else
    "$@"
  fi
}

# Fetch CUTLASS $CUTLASS_TAG into the empty directory $1: a shallow git clone, else the release tarball.
fetch_into() {
  local target="$1"
  if command -v git >/dev/null 2>&1; then
    if limited git clone --quiet --depth 1 --branch "$CUTLASS_TAG" "$CUTLASS_REPO" "$target/src"; then
      return 0
    fi
    echo "[cutlass] git clone failed; trying the release tarball" >&2
    rm -rf "$target/src"
  fi
  if ! command -v curl >/dev/null 2>&1 || ! command -v tar >/dev/null 2>&1; then
    return 1
  fi
  mkdir -p "$target/src" || return 1
  limited curl -fsSL "$CUTLASS_REPO/archive/refs/tags/$CUTLASS_TAG.tar.gz" -o "$target/cutlass.tar.gz" || return 1
  tar -xzf "$target/cutlass.tar.gz" -C "$target/src" --strip-components=1 || return 1
  rm -f "$target/cutlass.tar.gz"
  return 0
}

if [ -f "$DEST/$CHECK_HEADER" ]; then
  if [ ! -f "$DEST/$TAG_FILE" ]; then
    echo "[cutlass] using the existing CUTLASS headers at $DEST (not fetched by this script)"
    exit 0
  fi
  if [ "$(cat "$DEST/$TAG_FILE")" = "$CUTLASS_TAG" ]; then
    echo "[cutlass] CUTLASS $CUTLASS_TAG headers already at $DEST"
    exit 0
  fi
  echo "[cutlass] $DEST has CUTLASS $(cat "$DEST/$TAG_FILE"); fetching $CUTLASS_TAG"
elif [ -d "$DEST" ] && [ -n "$(ls -A "$DEST" 2>/dev/null)" ]; then
  warn "$DEST exists but has no $CHECK_HEADER (left alone)"
  exit 0
fi

PARENT="$(dirname "$DEST")"
mkdir -p "$PARENT" || { warn "cannot create $PARENT"; exit 0; }
WORK="$(mktemp -d "$PARENT/.cutlass_fetch.XXXXXX")" || { warn "cannot create a temporary directory in $PARENT"; exit 0; }
echo "[cutlass] fetching CUTLASS $CUTLASS_TAG from $CUTLASS_REPO"
if ! fetch_into "$WORK"; then
  rm -rf "$WORK"
  warn "could not download CUTLASS $CUTLASS_TAG"
  exit 0
fi
if [ ! -f "$WORK/src/$CHECK_HEADER" ]; then
  rm -rf "$WORK"
  warn "the download has no $CHECK_HEADER"
  exit 0
fi
echo "$CUTLASS_TAG" > "$WORK/src/$TAG_FILE"
# Replace the old copy (made by this script, see the checks above) only now that the new one is complete.
rm -rf "$DEST"
if ! mv "$WORK/src" "$DEST"; then
  rm -rf "$WORK"
  warn "could not move the download to $DEST"
  exit 0
fi
rm -rf "$WORK"
echo "[cutlass] CUTLASS $CUTLASS_TAG headers at $DEST/include"
exit 0
