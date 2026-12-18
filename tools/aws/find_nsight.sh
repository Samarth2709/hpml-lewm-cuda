#!/usr/bin/env bash
# Find Nsight Systems (nsys) and Nsight Compute (ncu) on a GPU instance.
# Usage: bash tools/aws/find_nsight.sh [versions-file]
# Prints "NSYS=<path>" and "NCU=<path>" on stdout (empty path when not found); logs go to stderr.
# Search order: PATH, CUDA toolkit dirs, /opt/nvidia/nsight-* dirs. If a tool is still missing it tries
# `sudo -n apt-get install` (nsight-systems-cli / nsight-compute) when apt-get and passwordless sudo exist.
# Never fails: a missing tool just leaves its variable empty.
set -u

VERSIONS_FILE="${1:-}"
NSYS_DIRS="/usr/local/cuda/bin /usr/local/cuda-*/bin /opt/nvidia/nsight-systems/*/bin /opt/nvidia/nsight-systems-cli/*/bin /usr/local/cuda*/nsight-systems-*/bin"
NCU_DIRS="/usr/local/cuda/bin /usr/local/cuda-*/bin /opt/nvidia/nsight-compute/* /usr/local/cuda*/nsight-compute-*"

log() { echo "[nsight] $*" >&2; }

# find_tool <name> "<space-separated dir globs>": PATH first, then the newest match of the first glob
# that has one.
find_tool() {
  local name="$1"
  local patterns="$2"
  local found
  found="$(command -v "$name" 2>/dev/null || true)"
  if [ -n "$found" ]; then
    echo "$found"
    return 0
  fi
  local pattern dir
  set -f  # split the glob list into words without expanding it yet
  local pattern_list=($patterns)
  set +f
  for pattern in "${pattern_list[@]}"; do
    found=""
    for dir in $pattern; do
      if [ -x "$dir/$name" ] && [ ! -d "$dir/$name" ]; then
        found="$dir/$name"  # globs sort by name, so the last match is usually the newest version
      fi
    done
    if [ -n "$found" ]; then
      echo "$found"
      return 0
    fi
  done
  return 1
}

apt_install() {
  local package="$1"
  if ! command -v apt-get >/dev/null 2>&1; then
    log "apt-get not available; not installing $package"
    return 1
  fi
  if ! command -v timeout >/dev/null 2>&1; then
    log "timeout not available; not installing $package"
    return 1
  fi
  if ! sudo -n true 2>/dev/null; then
    log "passwordless sudo not available; not installing $package"
    return 1
  fi
  log "Trying: sudo apt-get install -y $package (refreshing package lists once if needed)"
  timeout 600 sudo -n env DEBIAN_FRONTEND=noninteractive bash -c '
    apt-get install -y -q -o DPkg::Lock::Timeout=120 "$1" ||
      { apt-get update -q -o DPkg::Lock::Timeout=120 && apt-get install -y -q -o DPkg::Lock::Timeout=120 "$1"; }
  ' _ "$package" </dev/null >&2
}

# find_or_install <name> <apt package> "<dir globs>"
find_or_install() {
  local name="$1"
  local package="$2"
  local patterns="$3"
  local path
  if path="$(find_tool "$name" "$patterns")"; then
    echo "$path"
    return 0
  fi
  log "$name not found; trying apt package $package"
  if apt_install "$package"; then
    if path="$(find_tool "$name" "$patterns")"; then
      echo "$path"
      return 0
    fi
  fi
  log "WARNING: $name not available; its profiling steps will be skipped"
  echo ""
}

tool_version() {
  if [ -z "$1" ]; then
    echo "not found"
    return 0
  fi
  "$1" --version 2>&1 | tr '\n' ' ' | sed 's/  */ /g'
}

NSYS_PATH="$(find_or_install nsys nsight-systems-cli "$NSYS_DIRS")"
NCU_PATH="$(find_or_install ncu nsight-compute "$NCU_DIRS")"
log "nsys: ${NSYS_PATH:-not found}"
log "ncu: ${NCU_PATH:-not found}"

if [ -n "$VERSIONS_FILE" ]; then
  {
    echo "nsys_path=${NSYS_PATH}"
    echo "nsys_version=$(tool_version "$NSYS_PATH")"
    echo "ncu_path=${NCU_PATH}"
    echo "ncu_version=$(tool_version "$NCU_PATH")"
  } > "$VERSIONS_FILE"
fi

echo "NSYS=$NSYS_PATH"
echo "NCU=$NCU_PATH"
exit 0
