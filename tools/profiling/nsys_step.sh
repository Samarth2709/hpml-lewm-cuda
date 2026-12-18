#!/usr/bin/env bash
# Nsight Systems profile of a few requests of one config, plus CSV exports.
# Usage (from lewm/, run by tools/aws/run_queue.sh): bash $REPO/tools/profiling/nsys_step.sh <config> <requests> [R]
# Needs OUT, PY and NSYS from run_queue.sh. Exits 0 with a SKIPPED message when NSYS is empty.
# Outputs: $OUT/nsys_<config>.nsys-rep, $OUT/nsys_<config>_<report>.csv, $OUT/profile_nsys_<config>.json
# With R > 1 it profiles batched requests of R planning requests and adds '_r<R>' to every output name.
#
# Optional environment variables (default off):
#   NSYS_GPU_METRICS=1   sample GPU metrics at NSYS_GPU_METRICS_HZ (default 100000), optional NSYS_GPU_METRICS_SET.
#                        Outputs get a '_gm' suffix and the profile JSON goes to $OUT/nsys_gm/.
#   NSYS_SUDO=1          run nsys under passwordless sudo (GPU metrics may need admin rights). The profiled
#                        process does not get root's home, so it uses the shared world-writable $NSYS_SUDO_HOME
#                        (default /tmp/lewm_nsys_home) for HOME and the compile caches.
#   NSYS_NAME_SUFFIX     appended to every output name, so two traces of one config keep separate files.
set -uo pipefail

CONFIG="${1:?usage: nsys_step.sh <config> <requests> [batch_size]}"
REQUESTS="${2:-3}"
BATCH="${3:-1}"
REPORTS="cuda_gpu_kern_sum cuda_gpu_trace nvtx_sum nvtx_pushpop_trace cuda_api_sum"

case "$BATCH" in
  ''|*[!0-9]*|0*) echo "[nsys] ERROR: batch size must be a positive integer, got '$BATCH'"; exit 2 ;;
esac
NAME="$CONFIG"
BATCH_ARGS=()
if [ "$BATCH" != 1 ]; then
  NAME="${CONFIG}_r${BATCH}"
  BATCH_ARGS=(--batch-size "$BATCH")
fi

# Optional GPU-metrics sampling (I55).
GPU_METRICS="${NSYS_GPU_METRICS:-0}"
GPU_METRICS_HZ="${NSYS_GPU_METRICS_HZ:-100000}"
GPU_METRICS_SET="${NSYS_GPU_METRICS_SET:-}"
USE_SUDO="${NSYS_SUDO:-0}"
NAME_SUFFIX="${NSYS_NAME_SUFFIX:-}"
SUDO_HOME="${NSYS_SUDO_HOME:-/tmp/lewm_nsys_home}"
case "$GPU_METRICS" in
  0|1) ;;
  *) echo "[nsys] ERROR: NSYS_GPU_METRICS must be 0 or 1, got '$GPU_METRICS'"; exit 2 ;;
esac
case "$GPU_METRICS_HZ" in
  ''|*[!0-9]*|0*) echo "[nsys] ERROR: NSYS_GPU_METRICS_HZ must be a positive integer, got '$GPU_METRICS_HZ'"; exit 2 ;;
esac
case "$USE_SUDO" in
  0|1) ;;
  *) echo "[nsys] ERROR: NSYS_SUDO must be 0 or 1, got '$USE_SUDO'"; exit 2 ;;
esac
case "$NAME_SUFFIX" in
  *[!A-Za-z0-9_-]*) echo "[nsys] ERROR: NSYS_NAME_SUFFIX may only use letters, digits, '_' and '-', got '$NAME_SUFFIX'"
                    exit 2 ;;
esac
case "$SUDO_HOME" in
  /?*) ;;
  *) echo "[nsys] ERROR: NSYS_SUDO_HOME must be an absolute path, got '$SUDO_HOME'"; exit 2 ;;
esac
METRIC_ARGS=()
PROFILE_DIR="$OUT"
if [ "$GPU_METRICS" = 1 ]; then
  NAME="${NAME}_gm"
  METRIC_ARGS=(--gpu-metrics-devices=0 "--gpu-metrics-frequency=$GPU_METRICS_HZ")
  if [ -n "$GPU_METRICS_SET" ]; then
    METRIC_ARGS+=("--gpu-metrics-set=$GPU_METRICS_SET")
  fi
  # profile_request.py names its JSON after the config only: keep it apart from a normal trace's JSON.
  PROFILE_DIR="$OUT/nsys_gm${NAME_SUFFIX}"
elif [ -n "$NAME_SUFFIX" ]; then
  PROFILE_DIR="$OUT/nsys${NAME_SUFFIX}"
fi
NAME="${NAME}${NAME_SUFFIX}"
if [ "$PROFILE_DIR" != "$OUT" ]; then
  mkdir -p "$PROFILE_DIR"
fi

if [ -z "${NSYS:-}" ]; then
  echo "SKIPPED: nsys not found (NSYS is empty); no Nsight Systems profile for $CONFIG"
  exit 0
fi

PREFIX="$OUT/nsys_$NAME"
if [ "$BATCH" = 1 ]; then
  echo "[nsys] Profiling $CONFIG ($REQUESTS requests) -> $PREFIX.nsys-rep"
else
  echo "[nsys] Profiling $CONFIG ($REQUESTS batched requests of R=$BATCH) -> $PREFIX.nsys-rep"
fi
if [ "$GPU_METRICS" = 1 ]; then
  echo "[nsys] GPU metrics: ${METRIC_ARGS[*]}"
fi
# ${BATCH_ARGS[@]+...}: an empty array is an unbound variable under `set -u` in bash < 4.4 (METRIC_ARGS too).
NSYS_CMD=("$NSYS" profile
          --capture-range=cudaProfilerApi --capture-range-end=stop
          --trace=cuda,nvtx,osrt --cuda-graph-trace=node
          ${METRIC_ARGS[@]+"${METRIC_ARGS[@]}"}
          --force-overwrite=true -o "$PREFIX"
          "$PY" profile_request.py --device cuda --mode nsys --configs "$CONFIG"
          --nsys-requests "$REQUESTS" --output-dir "$PROFILE_DIR" ${BATCH_ARGS[@]+"${BATCH_ARGS[@]}"})
USED_SUDO=0
if [ "$USE_SUDO" = 1 ] && sudo -n true 2>/dev/null; then
  USED_SUDO=1
  echo "[nsys] Running nsys under sudo (NSYS_SUDO=1)"
  # The profiled process may run without root rights: give it a shared home made by the normal user (see the header).
  SUDO_CACHE="$SUDO_HOME/.cache"
  SUDO_EXTENSIONS="$SUDO_CACHE/torch_extensions"
  SUDO_INDUCTOR="$SUDO_HOME/inductor"
  SUDO_TRITON="$SUDO_HOME/triton"
  echo "[nsys] Shared home for the profiled process: $SUDO_HOME"
  for directory in "$SUDO_HOME" "$SUDO_CACHE" "$SUDO_EXTENSIONS" "$SUDO_INDUCTOR" "$SUDO_TRITON"; do
    mkdir -p "$directory" || echo "[nsys] WARNING: cannot create $directory"
    chmod 1777 "$directory" || echo "[nsys] WARNING: cannot make $directory world-writable"
  done
  # Folders the process writes into ($OUT belongs to the normal user). 777, not 1777: lt_gemm replaces its
  # exhaustive cache file with os.replace, which the sticky bit forbids for a file owned by another user.
  WRITABLE_DIRS=("$PROFILE_DIR")
  if [ -n "${LEWM_LT_REPORT_DIR:-}" ] && [ -d "$LEWM_LT_REPORT_DIR" ]; then
    WRITABLE_DIRS+=("$LEWM_LT_REPORT_DIR")
  fi
  for directory in "${WRITABLE_DIRS[@]}"; do
    chmod 777 "$directory" || echo "[nsys] WARNING: cannot make $directory world-writable"
  done
  sudo -n -E env "PATH=$PATH" "HOME=$SUDO_HOME" PYTHONDONTWRITEBYTECODE=1 \
    "XDG_CACHE_HOME=$SUDO_CACHE" "TORCH_EXTENSIONS_DIR=$SUDO_EXTENSIONS" \
    "TORCHINDUCTOR_CACHE_DIR=$SUDO_INDUCTOR" "TRITON_CACHE_DIR=$SUDO_TRITON" \
    "${NSYS_CMD[@]}"
  status=$?
else
  if [ "$USE_SUDO" = 1 ]; then
    echo "[nsys] WARNING: passwordless sudo unavailable; running nsys as $(id -un)"
  fi
  "${NSYS_CMD[@]}"
  status=$?
fi
# Files written as root must stay readable and movable by the normal user (later steps, rsync back).
if [ "$USED_SUDO" = 1 ]; then
  sudo -n chown -R "$(id -u):$(id -g)" "$OUT" || echo "[nsys] WARNING: chown of $OUT failed"
  # Back to the normal folder mode now that the profiled process is done.
  for directory in "${WRITABLE_DIRS[@]}"; do
    chmod 755 "$directory" || echo "[nsys] WARNING: cannot restore the mode of $directory"
  done
fi
if [ "$status" -ne 0 ]; then
  echo "[nsys] nsys profile failed with exit code $status"
  exit "$status"
fi

# One `nsys stats` call per report: a report name this nsys version does not know only loses its own CSV.
# The first call exports the .sqlite file (--force-export=true); later calls reuse it.
echo "[nsys] Exporting CSV reports"
force_export="--force-export=true"
for report in $REPORTS; do
  if ! "$NSYS" stats --report "$report" --format csv "$force_export" --output "$PREFIX" "$PREFIX.nsys-rep"; then
    echo "[nsys] WARNING: nsys stats failed for report $report"
  fi
  force_export="--force-export=false"
done

# nsys names each file <prefix>_<report>.csv; older versions may add report arguments. Rename if needed.
for report in $REPORTS; do
  want="${PREFIX}_${report}.csv"
  if [ -f "$want" ]; then
    continue
  fi
  found=""
  for candidate in "${PREFIX}_${report}"*.csv; do
    if [ -f "$candidate" ]; then
      found="$candidate"
      break
    fi
  done
  if [ -n "$found" ]; then
    mv "$found" "$want"
    echo "[nsys] Renamed $(basename "$found") -> $(basename "$want")"
  else
    echo "[nsys] WARNING: no CSV for report $report"
  fi
done

# The kernel trace is the one export the analysis cannot do without.
if [ ! -f "${PREFIX}_cuda_gpu_trace.csv" ]; then
  echo "[nsys] ERROR: ${PREFIX}_cuda_gpu_trace.csv is missing"
  exit 1
fi
exit 0
