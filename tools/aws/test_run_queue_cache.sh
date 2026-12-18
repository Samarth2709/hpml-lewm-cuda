#!/usr/bin/env bash
# Self-test for the compile cache handling of tools/aws/run_queue.sh (restore, NO_SAVE marker, size limit).
# Each case copies run_queue.sh into a fake repository with a stub find_nsight.sh and a fake $HOME,
# so it needs no GPU, no Python, no network and does not touch the real .compile_cache/.
# Usage: bash tools/aws/test_run_queue_cache.sh   (exits 0 when every check passes)
set -uo pipefail   # no -e: the checks report failures themselves

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hpml-queue-cache-test.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
FAILED=0

# new_case NAME: fresh fake repository, fake $HOME and output file.
new_case() {
  CASE_DIR="$TEST_DIR/$1"
  FAKE_REPO="$CASE_DIR/repo"
  FAKE_HOME="$CASE_DIR/home"
  OUT_FILE="$CASE_DIR/out.txt"
  RESULTS="$FAKE_REPO/results/test"
  CACHE_ROOT="$FAKE_HOME/lewm_compile_cache"
  mkdir -p "$FAKE_REPO/tools/aws" "$FAKE_REPO/lewm" "$FAKE_HOME"
  cp "$HERE/run_queue.sh" "$FAKE_REPO/tools/aws/run_queue.sh"
  # Stub: no Nsight tools (the real script may try sudo apt-get).
  printf '#!/usr/bin/env bash\necho "NSYS="\necho "NCU="\n' > "$FAKE_REPO/tools/aws/find_nsight.sh"
}

# write_queue KB: a one-step queue that writes a random KB-sized file into the Inductor cache.
write_queue() {
  local step='mkdir -p "$TORCHINDUCTOR_CACHE_DIR/fake" && head -c '"$(( $1 * 1024 ))"' /dev/urandom > "$TORCHINDUCTOR_CACHE_DIR/fake/kernel.bin"'
  printf '# test queue\n%s\n' "$step" > "$FAKE_REPO/test.queue"
}

# add_input_archive: the archive the launcher would upload from the last launch.
add_input_archive() {
  local src="$CASE_DIR/archive_src"
  mkdir -p "$src/inductor" "$FAKE_REPO/.compile_cache"
  echo "from the last launch" > "$src/inductor/restored.txt"
  tar -czf "$FAKE_REPO/.compile_cache/inductor_cache.tar.gz" -C "$src" .
}

# run_queue MAX_MB: runs the copied run_queue.sh. An empty MAX_MB leaves LEWM_CACHE_MAX_MB unset.
run_queue() {
  if [ -n "$1" ]; then
    HOME="$FAKE_HOME" LEWM_CACHE_MAX_MB="$1" \
      bash "$FAKE_REPO/tools/aws/run_queue.sh" test.queue results/test > "$OUT_FILE" 2>&1
  else
    HOME="$FAKE_HOME" env -u LEWM_CACHE_MAX_MB \
      bash "$FAKE_REPO/tools/aws/run_queue.sh" test.queue results/test > "$OUT_FILE" 2>&1
  fi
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

# check_not_contains NAME FILE TEXT
check_not_contains() {
  if [ -f "$2" ] && grep -qF -- "$3" "$2"; then
    echo "FAIL - $1 ($2 contains [$3])"
    FAILED=1
  else
    echo "ok   - $1"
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

ARCHIVE_NAME="compile_cache/inductor_cache.tar.gz"
RECORD_NAME="compile_cache/cache_record.txt"

# 1. Normal: small cache, default limit. Restores the input archive and archives the cache.
new_case normal
add_input_archive
write_queue 64
run_queue ""
check "normal: exits 0" 0 "$?"
check_contains "normal: default limit is 1500 MB" "$OUT_FILE" "at most 1500 MB"
check_exists "normal: input archive restored" "$CACHE_ROOT/inductor/restored.txt"
check_exists "normal: archive written" "$RESULTS/$ARCHIVE_NAME"
check_missing "normal: no partial archive left" "$RESULTS/$ARCHIVE_NAME.partial"
tar -tzf "$RESULTS/$ARCHIVE_NAME" > "$CASE_DIR/archive_list.txt" 2>&1
check_contains "normal: archive has the new cache file" "$CASE_DIR/archive_list.txt" "fake/kernel.bin"
check_contains "normal: record says restored=yes" "$RESULTS/$RECORD_NAME" "restored=yes"
check_contains "normal: record says saved=yes" "$RESULTS/$RECORD_NAME" "saved=yes"
check_contains "normal: record has max_mb=1500" "$RESULTS/$RECORD_NAME" "max_mb=1500"
check_not_contains "normal: record has no skip reason" "$RESULTS/$RECORD_NAME" "skip_reason="
check_not_contains "normal: no NO_SAVE log line" "$OUT_FILE" "NO_SAVE marker found"

# 2. NO_SAVE marker: restore still happens, archiving is skipped.
new_case marker
add_input_archive
touch "$FAKE_REPO/.compile_cache/NO_SAVE"
write_queue 64
run_queue ""
check "marker: exits 0" 0 "$?"
check_contains "marker: logs the marker" "$OUT_FILE" "[queue] Compile cache: NO_SAVE marker found; not archiving"
check_exists "marker: input archive still restored" "$CACHE_ROOT/inductor/restored.txt"
check_missing "marker: no archive written" "$RESULTS/$ARCHIVE_NAME"
check_missing "marker: no partial archive left" "$RESULTS/$ARCHIVE_NAME.partial"
check_contains "marker: record says restored=yes" "$RESULTS/$RECORD_NAME" "restored=yes"
check_contains "marker: record says saved=skipped" "$RESULTS/$RECORD_NAME" "saved=skipped"
check_contains "marker: record gives the reason" "$RESULTS/$RECORD_NAME" "skip_reason=no_save_marker"
check_contains "marker: queue step still ran" "$RESULTS/queue_status.tsv" "kernel.bin"

# 3. Too big: a 3 MB cache with LEWM_CACHE_MAX_MB=1 is not archived.
new_case too_big
write_queue 3072
run_queue 1
check "too big: exits 0" 0 "$?"
check_contains "too big: logs the size limit" "$OUT_FILE" "over LEWM_CACHE_MAX_MB=1; not archiving"
check_missing "too big: no archive written" "$RESULTS/$ARCHIVE_NAME"
check_missing "too big: no partial archive left" "$RESULTS/$ARCHIVE_NAME.partial"
check_contains "too big: record says restored=no" "$RESULTS/$RECORD_NAME" "restored=no"
check_contains "too big: record says saved=skipped" "$RESULTS/$RECORD_NAME" "saved=skipped"
check_contains "too big: record gives the reason" "$RESULTS/$RECORD_NAME" "skip_reason=over_max_mb"
check_contains "too big: record has max_mb=1" "$RESULTS/$RECORD_NAME" "max_mb=1"

# 4. Under a custom limit: the same 3 MB cache with LEWM_CACHE_MAX_MB=50 is archived.
new_case under_limit
write_queue 3072
run_queue 50
check "under limit: exits 0" 0 "$?"
check_exists "under limit: archive written" "$RESULTS/$ARCHIVE_NAME"
check_contains "under limit: record says saved=yes" "$RESULTS/$RECORD_NAME" "saved=yes"

# 5. A bad LEWM_CACHE_MAX_MB falls back to 1500 with a warning.
new_case bad_limit
write_queue 64
run_queue "2GB"
check "bad limit: exits 0" 0 "$?"
check_contains "bad limit: warns" "$OUT_FILE" "LEWM_CACHE_MAX_MB='2GB' is not a whole number"
check_exists "bad limit: archive written" "$RESULTS/$ARCHIVE_NAME"
check_contains "bad limit: record has max_mb=1500" "$RESULTS/$RECORD_NAME" "max_mb=1500"

if [ "$FAILED" = 1 ]; then
  echo "test_run_queue_cache: FAILED"
  exit 1
fi
echo "test_run_queue_cache: all checks passed"
