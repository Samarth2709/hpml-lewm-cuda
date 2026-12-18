#!/usr/bin/env bash
# Run a queue of experiment steps on the GPU instance (tools/aws/launch_gpu_eval.sh calls it for
# EVAL_MODE=queue and EVAL_MODE=profile, after remote_setup.sh).
#
# Usage: bash tools/aws/run_queue.sh <queue-file> <results-dir>
#   Relative paths are relative to the repository root; absolute paths are used as given.
#
# Queue file: one step per line. Empty lines and lines starting with '#' are skipped. Each step runs
# with `bash -c` inside lewm/ and can use these environment variables:
#   OUT   absolute results directory      PY    absolute venv python      REPO  repository root
#   NSYS  nsys path (empty if missing)    NCU   ncu path (empty if missing)
#   SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
# Each step's output goes to $OUT/queue_logs/step_NN.log (and the terminal). After each step a line
# "step, start_utc, end_utc, seconds, exit_code, command" (tab-separated) is added to $OUT/queue_status.tsv.
# A failing step does not stop the queue, and the script exits 0 after printing a summary.
#
# Compile cache: every step gets TORCHINDUCTOR_CACHE_DIR=$HOME/lewm_compile_cache/inductor and
# TRITON_CACHE_DIR=$HOME/lewm_compile_cache/triton. Before the first step, $REPO/.compile_cache/inductor_cache.tar.gz
# (uploaded by the launcher from the last launch) is extracted there if it exists. After the last step the cache
# is archived to $OUT/compile_cache/inductor_cache.tar.gz and a one-line record goes to
# $OUT/compile_cache/cache_record.txt (saved=yes/no/skipped). Archiving is skipped when the file
# $REPO/.compile_cache/NO_SAVE exists, or when the cache folder is larger than LEWM_CACHE_MAX_MB
# (default 1500, measured with du -sm). Restoring is not affected by either. Cache problems only print
# warnings. Steps under sudo (tools/profiling/ncu_step.sh) set their own cache dirs.
#
# cuBLASLt choice table (T08, lewm/lt_gemm.py): every step gets LEWM_LT_CHOICES=$REPO/lewm/assets/lt_choices_l4.json
# (only if that committed table exists) and LEWM_LT_CHOICES_OUT=$OUT/lt_choices_l4.json. Every runner build then
# uses the committed algorithm choices (no re-timing), tunes only the shapes the table lacks, and writes the merged
# table to $OUT (later steps read it too, so the whole launch shares one choice per shape). Without a committed table
# the launch tunes every shape and writes a fresh table. Copy $OUT/lt_choices_l4.json to lewm/assets/ to commit it.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [ "$#" -ne 2 ]; then
  echo "Usage: bash tools/aws/run_queue.sh <queue-file> <results-dir>" >&2
  exit 2
fi

absolute_path() {
  case "$1" in
    /*) echo "$1" ;;
    *) echo "$REPO/$1" ;;
  esac
}

QUEUE_PATH="$(absolute_path "$1")"
OUT="$(absolute_path "$2")"
if [ ! -f "$QUEUE_PATH" ]; then
  echo "[queue] ERROR: queue file not found: $QUEUE_PATH" >&2
  exit 2
fi
mkdir -p "$OUT/queue_logs" || { echo "[queue] ERROR: cannot create $OUT" >&2; exit 2; }
cp "$QUEUE_PATH" "$OUT/queue_file.queue"

PY="$REPO/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "[queue] WARNING: $PY not found; steps using \$PY will fail" >&2
fi

echo "[queue] Repository: $REPO"
echo "[queue] Queue file: $QUEUE_PATH"
echo "[queue] Results: $OUT"
NSIGHT_OUTPUT="$(bash "$REPO/tools/aws/find_nsight.sh" "$OUT/nsight_versions.txt")"
NSYS="$(printf '%s\n' "$NSIGHT_OUTPUT" | sed -n 's/^NSYS=//p')"
NCU="$(printf '%s\n' "$NSIGHT_OUTPUT" | sed -n 's/^NCU=//p')"
echo "[queue] NSYS=${NSYS:-<not found>}"
echo "[queue] NCU=${NCU:-<not found>}"

export OUT PY REPO NSYS NCU
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy

# ---- cuBLASLt choice table (T08) ----
LT_CHOICES_COMMITTED="$REPO/lewm/assets/lt_choices_l4.json"
if [ -f "$LT_CHOICES_COMMITTED" ]; then
  export LEWM_LT_CHOICES="$LT_CHOICES_COMMITTED"
  echo "[queue] cuBLASLt choice table: $LEWM_LT_CHOICES"
else
  unset LEWM_LT_CHOICES
  echo "[queue] cuBLASLt choice table: none at $LT_CHOICES_COMMITTED; every GEMM shape is tuned"
fi
export LEWM_LT_CHOICES_OUT="$OUT/lt_choices_l4.json"
echo "[queue] cuBLASLt choice table out: $LEWM_LT_CHOICES_OUT"
# ---- end cuBLASLt choice table ----

# ---- Inductor / Triton compile cache (kept across launches) ----
CACHE_ROOT="$HOME/lewm_compile_cache"
CACHE_ARCHIVE_IN="$REPO/.compile_cache/inductor_cache.tar.gz"
CACHE_OUT_DIR="$OUT/compile_cache"
CACHE_ARCHIVE_OUT="$CACHE_OUT_DIR/inductor_cache.tar.gz"
CACHE_RECORD="$CACHE_OUT_DIR/cache_record.txt"
CACHE_NO_SAVE_MARKER="$REPO/.compile_cache/NO_SAVE"
CACHE_MAX_MB="${LEWM_CACHE_MAX_MB:-1500}"
case "$CACHE_MAX_MB" in
  ''|*[!0-9]*)
    echo "[queue] WARNING: LEWM_CACHE_MAX_MB='$CACHE_MAX_MB' is not a whole number of MB; using 1500" >&2
    CACHE_MAX_MB=1500
    ;;
esac
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"

cache_restored="no"
cache_restored_bytes=0
cache_restore_seconds=0
cache_saved="no"          # yes, no (archiving failed) or skipped
cache_skip_reason=""      # no_save_marker or over_max_mb when skipped
cache_mb=""               # size of $CACHE_ROOT in MB (du -sm), when measured
cache_saved_bytes=0
cache_save_seconds=0

file_bytes() {
  wc -c < "$1" | tr -d '[:space:]'
}

# Size of a directory in whole MB (du -sm), or nothing when du fails.
dir_megabytes() {
  local size
  size="$(du -sm "$1" 2>/dev/null | cut -f1)"
  case "$size" in
    ''|*[!0-9]*) return 0 ;;
  esac
  echo "$size"
}

restore_compile_cache() {
  mkdir -p "$CACHE_ROOT"
  if [ ! -f "$CACHE_ARCHIVE_IN" ]; then
    echo "[queue] Compile cache: no archive at $CACHE_ARCHIVE_IN; starting with an empty cache"
    return 0
  fi
  cache_restored_bytes="$(file_bytes "$CACHE_ARCHIVE_IN")"
  echo "[queue] Compile cache: extracting $CACHE_ARCHIVE_IN ($cache_restored_bytes bytes) into $CACHE_ROOT"
  local start_s
  start_s="$(date +%s)"
  if tar -xzf "$CACHE_ARCHIVE_IN" -C "$CACHE_ROOT"; then
    cache_restored="yes"
  else
    # A partly extracted cache may hold broken files: start empty instead.
    echo "[queue] WARNING: compile cache archive could not be extracted; starting with an empty cache" >&2
    rm -rf "$CACHE_ROOT"
    mkdir -p "$CACHE_ROOT"
  fi
  cache_restore_seconds=$(( $(date +%s) - start_s ))
  echo "[queue] Compile cache: restored=$cache_restored in ${cache_restore_seconds}s"
}

# Archives $CACHE_ROOT into the results, unless the NO_SAVE marker exists or the cache is larger than
# CACHE_MAX_MB (copying a 2+ GB archive back took ~20 min of instance time). Sets cache_saved.
archive_compile_cache() {
  if [ -e "$CACHE_NO_SAVE_MARKER" ]; then
    echo "[queue] Compile cache: NO_SAVE marker found; not archiving"
    cache_saved="skipped"
    cache_skip_reason="no_save_marker"
    return 0
  fi

  cache_mb="$(dir_megabytes "$CACHE_ROOT")"
  if [ -n "$cache_mb" ] && [ "$cache_mb" -gt "$CACHE_MAX_MB" ]; then
    echo "[queue] Compile cache: $CACHE_ROOT is ${cache_mb} MB, over LEWM_CACHE_MAX_MB=${CACHE_MAX_MB}; not archiving"
    cache_saved="skipped"
    cache_skip_reason="over_max_mb"
    return 0
  fi

  local partial="$CACHE_ARCHIVE_OUT.partial"
  local start_s
  start_s="$(date +%s)"
  echo "[queue] Compile cache: archiving $CACHE_ROOT (${cache_mb:-?} MB) to $CACHE_ARCHIVE_OUT"
  if [ -d "$CACHE_ROOT" ] && tar -czf "$partial" -C "$CACHE_ROOT" . && mv "$partial" "$CACHE_ARCHIVE_OUT"; then
    cache_saved="yes"
    cache_saved_bytes="$(file_bytes "$CACHE_ARCHIVE_OUT")"
    cache_save_seconds=$(( $(date +%s) - start_s ))
    echo "[queue] Compile cache: saved $cache_saved_bytes bytes in ${cache_save_seconds}s"
  else
    echo "[queue] WARNING: could not archive the compile cache; the next launch compiles from scratch" >&2
    rm -f "$partial"
  fi
}

write_cache_record() {
  local record="restored=$cache_restored restored_archive_bytes=$cache_restored_bytes"
  record="$record restore_seconds=$cache_restore_seconds saved=$cache_saved"
  record="$record saved_archive_bytes=$cache_saved_bytes save_seconds=$cache_save_seconds"
  record="$record cache_mb=${cache_mb:-unknown} max_mb=$CACHE_MAX_MB"
  if [ -n "$cache_skip_reason" ]; then
    record="$record skip_reason=$cache_skip_reason"
  fi
  if ! echo "$record" > "$CACHE_RECORD"; then
    echo "[queue] WARNING: could not write $CACHE_RECORD" >&2
  fi
}

save_compile_cache() {
  if ! mkdir -p "$CACHE_OUT_DIR"; then
    echo "[queue] WARNING: cannot create $CACHE_OUT_DIR; compile cache not saved" >&2
    return 0
  fi
  archive_compile_cache
  write_cache_record
}

restore_compile_cache
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
echo "[queue] TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR"
echo "[queue] TRITON_CACHE_DIR=$TRITON_CACHE_DIR"
echo "[queue] Compile cache: archived at the end only if at most $CACHE_MAX_MB MB (LEWM_CACHE_MAX_MB)"

STATUS_FILE="$OUT/queue_status.tsv"
printf 'step\tstart_utc\tend_utc\tseconds\texit_code\tcommand\n' > "$STATUS_FILE"

step=0
failed=0
SUMMARY=""
while IFS= read -r line <&3 || [ -n "$line" ]; do
  # Strip leading/trailing whitespace; skip blanks and comments.
  step_cmd="$(printf '%s' "$line" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
  if [ -z "$step_cmd" ]; then
    continue
  fi
  case "$step_cmd" in
    \#*) continue ;;
  esac

  step=$((step + 1))
  number="$(printf '%02d' "$step")"
  log_file="$OUT/queue_logs/step_$number.log"
  start_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  start_s="$(date +%s)"
  echo ""
  echo "[queue] ===== step $number: $step_cmd"

  (cd "$REPO/lewm" && bash -c "$step_cmd") </dev/null 2>&1 | tee "$log_file"
  exit_code="${PIPESTATUS[0]}"

  end_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  seconds=$(( $(date +%s) - start_s ))
  one_line="$(printf '%s' "$step_cmd" | tr '\t' ' ')"
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$number" "$start_utc" "$end_utc" "$seconds" "$exit_code" "$one_line" >> "$STATUS_FILE"
  if [ "$exit_code" -ne 0 ]; then
    failed=$((failed + 1))
    result="FAILED (exit $exit_code)"
  else
    result="ok"
  fi
  echo "[queue] step $number finished: $result in ${seconds}s"
  SUMMARY="${SUMMARY}  step $number: $result, ${seconds}s: $one_line
"
done 3< "$QUEUE_PATH"

echo ""
save_compile_cache

echo ""
echo "[queue] Summary: $step steps, $failed failed (details in $STATUS_FILE)"
printf '%s' "$SUMMARY"
exit 0
