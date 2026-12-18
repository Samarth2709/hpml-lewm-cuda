#!/usr/bin/env bash
# Self-test for fetch_results and check_instance_reachable (tools/aws/fetch.sh).
# rsync, ssh and sleep are stub functions, so this makes no network calls and does not wait.
# Usage: bash tools/aws/test_fetch_retry.sh   (exits 0 when every check passes)
set -uo pipefail   # no -e: some checks expect a failing return code

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/fetch.sh"

TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hpml-fetch-test.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
FAILED=0

log() { echo "[launch] $*"; }

# Values the launcher would normally set.
DRY_RUN=0
SSH_USER="ubuntu"
PUBLIC_IP="192.0.2.10"
REMOTE_DIR="HPML-final-project"
RUN_NAME="test-run"
RESULTS_REL="results/$RUN_NAME"
INSTANCE_ID="i-0123456789abcdef0"
MAX_MINUTES=180
SSH_OPTS=(-o BatchMode=yes)
RSYNC_SSH="ssh -o BatchMode=yes"
EVAL_MODE="queue"
LOCAL_RESULTS=""

# Stub settings. new_case resets them.
RSYNC_FAILS=0        # rsync fails this many times, then succeeds; "always" = never succeeds
COPY_FILES=""        # files a successful rsync "copies" into LOCAL_RESULTS
SSH_OK=1             # 0 = every ssh call fails
REMOTE_FILE_COUNT=0  # what the remote "find ... | wc -l" prints

# The stubs log to files, because fetch.sh calls rsync inside $(...) (a subshell).
rsync() {
  echo "rsync $*" >> "$RSYNC_LOG"
  local calls
  calls="$(wc -l < "$RSYNC_LOG" | tr -d ' ')"
  if [ "$RSYNC_FAILS" = "always" ] || [ "$calls" -le "$RSYNC_FAILS" ]; then
    echo "rsync: open: Interrupted system call (stub failure $calls)" >&2
    return 23
  fi
  local name
  for name in $COPY_FILES; do
    touch "$LOCAL_RESULTS/$name"
  done
  return 0
}

ssh() {
  local last=""
  local arg
  for arg in "$@"; do
    last="$arg"
  done
  echo "ssh $last" >> "$SSH_LOG"
  if [ "$SSH_OK" != 1 ]; then
    echo "ssh: connect to host $PUBLIC_IP port 22: Operation timed out" >&2
    return 255
  fi
  case "$last" in
    *find*) echo "      $REMOTE_FILE_COUNT" ;;
  esac
  return 0
}

sleep() {
  echo "$1" >> "$SLEEP_LOG"
}

# new_case NAME: fresh folders, logs and default stub settings.
new_case() {
  CASE_DIR="$TEST_DIR/$1"
  mkdir -p "$CASE_DIR"
  LOCAL_RESULTS="$CASE_DIR/results/$RUN_NAME"
  RSYNC_LOG="$CASE_DIR/rsync.log"
  SSH_LOG="$CASE_DIR/ssh.log"
  SLEEP_LOG="$CASE_DIR/sleep.log"
  OUT_FILE="$CASE_DIR/out.txt"
  : > "$RSYNC_LOG"
  : > "$SSH_LOG"
  : > "$SLEEP_LOG"
  DRY_RUN=0
  EVAL_MODE="queue"
  RSYNC_FAILS=0
  COPY_FILES="queue_status.tsv step_01.log"
  SSH_OK=1
  REMOTE_FILE_COUNT=2
  FETCH_LAST_ERROR=""
}

line_count() {
  wc -l < "$1" | tr -d ' '
}

# The sleep calls on one line, e.g. "15 30".
sleeps() {
  tr '\n' ' ' < "$SLEEP_LOG" | sed 's/ *$//'
}

# check NAME EXPECTED ACTUAL
check() {
  if [ "$2" = "$3" ]; then
    echo "ok   - $1"
  else
    echo "FAIL - $1"
    echo "  expected: [$2]"
    echo "  actual:   [$3]"
    FAILED=1
  fi
}

# check_contains NAME FILE TEXT
check_contains() {
  if [ -f "$2" ] && grep -qF -- "$3" "$2"; then
    echo "ok   - $1"
  else
    echo "FAIL - $1 ($2 does not contain [$3])"
    FAILED=1
  fi
}

# check_exists NAME PATH
check_exists() {
  if [ -e "$2" ]; then
    echo "ok   - $1"
  else
    echo "FAIL - $1 ($2 is missing)"
    FAILED=1
  fi
}

# check_missing NAME PATH
check_missing() {
  if [ -e "$2" ]; then
    echo "FAIL - $1 ($2 exists)"
    FAILED=1
  else
    echo "ok   - $1"
  fi
}

MARKER_NAME="RESULTS_COPY_FAILED.txt"

# 1. Success on the first try.
new_case first_try
fetch_results 6 final > "$OUT_FILE" 2>&1
check "first try: returns 0" 0 "$?"
check "first try: one rsync call" 1 "$(line_count "$RSYNC_LOG")"
check "first try: no waits" "" "$(sleeps)"
check_contains "first try: rsync uses --timeout=120" "$RSYNC_LOG" "--timeout=120"
check_exists "first try: queue_status.tsv copied" "$LOCAL_RESULTS/queue_status.tsv"
check_contains "first try: remote file count compared" "$SSH_LOG" "find HPML-final-project/results/test-run -type f | wc -l"
check_missing "first try: no failure marker" "$LOCAL_RESULTS/$MARKER_NAME"

# 2. Fails twice, then succeeds.
new_case fail_twice
RSYNC_FAILS=2
fetch_results 6 final > "$OUT_FILE" 2>&1
check "fail twice: returns 0" 0 "$?"
check "fail twice: three rsync calls" 3 "$(line_count "$RSYNC_LOG")"
check "fail twice: waits 15 then 30" "15 30" "$(sleeps)"
check_contains "fail twice: logs try 3/6" "$OUT_FILE" "Results copy try 3/6 succeeded"
check_missing "fail twice: no failure marker" "$LOCAL_RESULTS/$MARKER_NAME"

# 3. Always fails (normal path, 6 tries).
new_case always_fail
RSYNC_FAILS="always"
fetch_results 6 final > "$OUT_FILE" 2>&1
check "always fail: returns 1" 1 "$?"
check "always fail: six rsync calls" 6 "$(line_count "$RSYNC_LOG")"
check "always fail: backoff waits" "15 30 60 120 240" "$(sleeps)"
check_contains "always fail: marker has run name" "$LOCAL_RESULTS/$MARKER_NAME" "run_name=test-run"
check_contains "always fail: marker has instance id" "$LOCAL_RESULTS/$MARKER_NAME" "instance_id=i-0123456789abcdef0"
check_contains "always fail: marker has time" "$LOCAL_RESULTS/$MARKER_NAME" "time_utc="
check_contains "always fail: marker has last rsync error" "$LOCAL_RESULTS/$MARKER_NAME" "Interrupted system call (stub failure 6)"
check_contains "always fail: loud warning" "$OUT_FILE" "WARNING: RESULTS COPY FAILED after 6 tries."

# 4. Cleanup copy: 3 tries, always fails.
new_case cleanup_fail
RSYNC_FAILS="always"
fetch_results 3 partial > "$OUT_FILE" 2>&1
check "cleanup fail: returns 1" 1 "$?"
check "cleanup fail: three rsync calls" 3 "$(line_count "$RSYNC_LOG")"
check "cleanup fail: waits 15 then 30" "15 30" "$(sleeps)"
check_contains "cleanup fail: marker written" "$LOCAL_RESULTS/$MARKER_NAME" "tries=3"

# 5. Cleanup copy does not need queue_status.tsv (a failed run may not have it).
new_case cleanup_partial
COPY_FILES="step_01.log"
REMOTE_FILE_COUNT=1
fetch_results 3 partial > "$OUT_FILE" 2>&1
check "cleanup partial: returns 0" 0 "$?"
check "cleanup partial: one rsync call" 1 "$(line_count "$RSYNC_LOG")"

# 6. rsync succeeds but queue_status.tsv is missing.
new_case no_status
COPY_FILES="step_01.log"
REMOTE_FILE_COUNT=1
fetch_results 2 final > "$OUT_FILE" 2>&1
check "missing queue_status.tsv: returns 1" 1 "$?"
check "missing queue_status.tsv: two rsync calls" 2 "$(line_count "$RSYNC_LOG")"
check_contains "missing queue_status.tsv: marker says why" "$LOCAL_RESULTS/$MARKER_NAME" "queue_status.tsv is missing"

# 7. rsync succeeds but fewer files than on the remote.
new_case count_mismatch
REMOTE_FILE_COUNT=5
fetch_results 2 final > "$OUT_FILE" 2>&1
check "file count mismatch: returns 1" 1 "$?"
check_contains "file count mismatch: marker says why" "$LOCAL_RESULTS/$MARKER_NAME" "local file count 2 < remote file count 5"

# 8. The remote count fails: trust the rsync exit status.
new_case count_unavailable
SSH_OK=0
fetch_results 6 final > "$OUT_FILE" 2>&1
check "remote count unavailable: returns 0" 0 "$?"
check_contains "remote count unavailable: logged" "$OUT_FILE" "Could not count remote files"

# 9. Non-queue mode: any result file is enough, and no remote count.
new_case bench_mode
EVAL_MODE="bench"
COPY_FILES="benchmark.json"
fetch_results 6 final > "$OUT_FILE" 2>&1
check "bench mode: returns 0" 0 "$?"
check "bench mode: no ssh calls" 0 "$(line_count "$SSH_LOG")"

# 10. Non-queue mode: only the local launch record, nothing copied.
new_case bench_empty
EVAL_MODE="bench"
COPY_FILES=""
mkdir -p "$LOCAL_RESULTS"
touch "$LOCAL_RESULTS/aws_launch.txt"
fetch_results 2 final > "$OUT_FILE" 2>&1
check "bench mode, nothing copied: returns 1" 1 "$?"
check_contains "bench mode, nothing copied: marker says why" "$LOCAL_RESULTS/$MARKER_NAME" "no result files were copied"

# 11. Dry run: prints the plan, no calls, no folder.
new_case dry_run
DRY_RUN=1
fetch_results 6 final > "$OUT_FILE" 2>&1
check "dry run: returns 0" 0 "$?"
check "dry run: no rsync calls" 0 "$(line_count "$RSYNC_LOG")"
check "dry run: no ssh calls" 0 "$(line_count "$SSH_LOG")"
check "dry run: no waits" "" "$(sleeps)"
check_missing "dry run: no results folder" "$LOCAL_RESULTS"
check_contains "dry run: prints retry plan" "$OUT_FILE" "waits between tries (s): 15 30 60 120 240"

# 12. Reachability check before the final copy.
new_case reachable
check_instance_reachable > "$OUT_FILE" 2>&1
check "reachable: returns 0" 0 "$?"
check_contains "reachable: runs ssh true" "$SSH_LOG" "ssh true"

new_case unreachable
SSH_OK=0
check_instance_reachable > "$OUT_FILE" 2>&1
check "unreachable: returns 1" 1 "$?"
check_contains "unreachable: mentions safety-net shutdown" "$OUT_FILE" "safety-net shutdown"

if [ "$FAILED" = 1 ]; then
  echo "test_fetch_retry: FAILED"
  exit 1
fi
echo "test_fetch_retry: all checks passed"
