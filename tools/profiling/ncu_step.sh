#!/usr/bin/env bash
# Nsight Compute profile of one CEM round (round index 1) of one whole-search graph replay.
# Usage (from lewm/, run by tools/aws/run_queue.sh): bash $REPO/tools/profiling/ncu_step.sh <config> [R]
# Needs OUT, PY, REPO and NCU from run_queue.sh, and the nsys_step.sh output for <config>, which is used to
# count kernels per round. Exits 0 with a SKIPPED message when ncu or that count is missing.
# Outputs: $OUT/ncu_<config>.ncu-rep, $OUT/ncu_<config>_raw.csv, $OUT/profile_ncu_<config>.json
# With R > 1 it profiles the batched R-request graph and adds '_r<R>' to every output name.
set -uo pipefail

CONFIG="${1:?usage: ncu_step.sh <config> [batch_size]}"
BATCH="${2:-1}"
ROUND=1
METRICS="smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum"
METRICS="$METRICS,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,dram__bytes.sum.per_second"
METRICS="$METRICS,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active"
METRICS="$METRICS,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed"

case "$BATCH" in
  ''|*[!0-9]*|0*) echo "[ncu] ERROR: batch size must be a positive integer, got '$BATCH'"; exit 2 ;;
esac
NAME="$CONFIG"
BATCH_ARGS=()
if [ "$BATCH" != 1 ]; then
  NAME="${CONFIG}_r${BATCH}"
  BATCH_ARGS=(--batch-size "$BATCH")
fi

if [ -z "${NCU:-}" ]; then
  echo "SKIPPED: ncu not found (NCU is empty); no Nsight Compute profile for $CONFIG"
  exit 0
fi

# ${BATCH_ARGS[@]+...}: an empty array is an unbound variable under `set -u` in bash < 4.4.
if ! K="$("$PY" "$REPO/tools/profiling/kernels_per_round.py" "$OUT" "$CONFIG" ${BATCH_ARGS[@]+"${BATCH_ARGS[@]}"})"; then
  echo "SKIPPED: could not count kernels per round for $NAME (needs the nsys step's CSV exports)"
  exit 0
fi
SKIP=$((K * ROUND))
REP="$OUT/ncu_$NAME"
echo "[ncu] $NAME: kernels_per_round=$K, launch-skip=$SKIP, launch-count=$K -> $REP.ncu-rep"

# ncu needs GPU performance counters, which are root-only by default: use passwordless sudo when possible.
# Root gets its own HOME and compile caches, and writes no .pyc files into the repository.
NCU_CMD=("$NCU" --profile-from-start off --graph-profiling node --set full --metrics "$METRICS"
         --launch-skip "$SKIP" --launch-count "$K" -f -o "$REP"
         "$PY" profile_request.py --device cuda --mode ncu --configs "$CONFIG"
         --kernels-per-round "$K" --ncu-round "$ROUND" --output-dir "$OUT"
         ${BATCH_ARGS[@]+"${BATCH_ARGS[@]}"})
USED_SUDO=0
if sudo -n true 2>/dev/null; then
  USED_SUDO=1
  sudo -n -E env "PATH=$PATH" HOME=/root PYTHONDONTWRITEBYTECODE=1 \
    TORCHINDUCTOR_CACHE_DIR=/tmp/lewm_ncu_inductor TRITON_CACHE_DIR=/tmp/lewm_ncu_triton \
    "${NCU_CMD[@]}"
  status=$?
else
  echo "[ncu] WARNING: passwordless sudo unavailable; running ncu as $(id -un) (needs counter access)"
  "${NCU_CMD[@]}"
  status=$?
fi

# Files written as root must stay readable and movable by the normal user (later steps, rsync back).
if [ "$USED_SUDO" = 1 ]; then
  sudo -n chown -R "$(id -u):$(id -g)" "$OUT" || echo "[ncu] WARNING: chown of $OUT failed"
fi
if [ "$status" -ne 0 ]; then
  echo "[ncu] ncu failed with exit code $status"
  exit "$status"
fi

"$NCU" --import "$REP.ncu-rep" --csv --page raw --print-units base > "$OUT/ncu_${NAME}_raw.csv"
