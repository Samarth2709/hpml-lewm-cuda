#!/usr/bin/env bash
# Self-test for save_git_state (tools/aws/git_state.sh).
# git is a stub function in most checks; the last check uses real git in a temporary repository.
# Usage: bash tools/aws/test_git_state.sh   (exits 0 when every check passes)
set -uo pipefail   # no -e: some checks run failing commands on purpose

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/git_state.sh"

TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hpml-git-state-test.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
FAILED=0

log() { echo "[launch] $*"; }

# Values the launcher would normally set.
DRY_RUN=0
REPO_ROOT="/fake/repo"
LOCAL_RESULTS=""

# Stub settings. new_case resets them.
GIT_FAILS=0   # 1 = every git call fails like "not a git repository"

# The stub logs to a file, because git_state.sh calls git inside $(...) (a subshell).
git() {
  echo "GIT_OPTIONAL_LOCKS=${GIT_OPTIONAL_LOCKS:-unset} git $*" >> "$GIT_LOG"
  if [ "$GIT_FAILS" = 1 ]; then
    echo "fatal: not a git repository (stub)" >&2
    return 128
  fi
  case "$*" in
    *"rev-parse HEAD"*) echo "0123456789abcdef0123456789abcdef01234567" ;;
    *"status --porcelain"*) echo " M lewm/benchmark.py" ;;
    *"diff --stat"*) echo " lewm/benchmark.py | 2 +-" ;;
  esac
  return 0
}

# new_case NAME: fresh run folder with an aws_launch.txt, and default stub settings.
new_case() {
  CASE_DIR="$TEST_DIR/$1"
  LOCAL_RESULTS="$CASE_DIR/results/test-run"
  mkdir -p "$LOCAL_RESULTS"
  echo "run_name=test-run" > "$LOCAL_RESULTS/aws_launch.txt"
  GIT_LOG="$CASE_DIR/git.log"
  OUT_FILE="$CASE_DIR/out.txt"
  : > "$GIT_LOG"
  DRY_RUN=0
  GIT_FAILS=0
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
  if [ -f "$2" ] && ! grep -qF -- "$3" "$2"; then
    echo "ok   - $1"
  else
    echo "FAIL - $1 ($2 is missing or contains [$3])"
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

# 1. Normal case: three git commands, file written, launch record updated.
new_case normal
save_git_state > "$OUT_FILE" 2>&1
check "normal: returns 0" "0" "$?"
STATE="$LOCAL_RESULTS/git_state.txt"
check_contains "normal: has captured_utc" "$STATE" "captured_utc="
check_contains "normal: has HEAD" "$STATE" "0123456789abcdef0123456789abcdef01234567"
check_contains "normal: has status section" "$STATE" "## git status --porcelain"
check_contains "normal: has status output" "$STATE" " M lewm/benchmark.py"
check_contains "normal: has diff --stat output" "$STATE" "lewm/benchmark.py | 2 +-"
check_contains "normal: git runs in REPO_ROOT" "$GIT_LOG" "git -C /fake/repo rev-parse HEAD"
check_contains "normal: git status skips the index lock" "$GIT_LOG" "GIT_OPTIONAL_LOCKS=0 git -C /fake/repo status --porcelain"
check "normal: three git calls" "3" "$(wc -l < "$GIT_LOG" | tr -d ' ')"
check_contains "normal: launch record line" "$LOCAL_RESULTS/aws_launch.txt" "git_state_file=git_state.txt"

# 2. Every git command fails: still returns 0 and records the failure.
new_case git_fails
GIT_FAILS=1
save_git_state > "$OUT_FILE" 2>&1
check "git fails: returns 0" "0" "$?"
check_contains "git fails: exit status recorded" "$LOCAL_RESULTS/git_state.txt" "(failed with exit status 128)"
check_contains "git fails: error text recorded" "$LOCAL_RESULTS/git_state.txt" "fatal: not a git repository (stub)"

# 3. git is not installed: no stub function, and PATH only has date.
new_case no_git
NO_GIT_BIN="$CASE_DIR/bin"
mkdir -p "$NO_GIT_BIN"
ln -s "$(command -v date)" "$NO_GIT_BIN/date"
(
  unset -f git
  PATH="$NO_GIT_BIN"
  save_git_state
) > "$OUT_FILE" 2>&1
check "no git: returns 0" "0" "$?"
check_contains "no git: says so" "$LOCAL_RESULTS/git_state.txt" "git is not available on this machine"
check_contains "no git: launch record line" "$LOCAL_RESULTS/aws_launch.txt" "git_state_file=git_state.txt"

# 4. The run folder is missing: warns, returns 0, adds nothing.
new_case no_folder
rm -rf "$LOCAL_RESULTS"
save_git_state > "$OUT_FILE" 2>&1
check "no folder: returns 0" "0" "$?"
check_contains "no folder: warning printed" "$OUT_FILE" "WARNING: could not write"
check_missing "no folder: nothing created" "$LOCAL_RESULTS"

# 5. Dry run: prints the content, writes nothing.
new_case dry_run
DRY_RUN=1
save_git_state > "$OUT_FILE" 2>&1
check "dry run: returns 0" "0" "$?"
check_contains "dry run: says what it would write" "$OUT_FILE" "DRY-RUN: write $LOCAL_RESULTS/git_state.txt"
check_contains "dry run: shows HEAD" "$OUT_FILE" "DRY-RUN:   0123456789abcdef0123456789abcdef01234567"
check_contains "dry run: mentions launch record line" "$OUT_FILE" "DRY-RUN: append git_state_file=git_state.txt"
check_missing "dry run: no git_state.txt" "$LOCAL_RESULTS/git_state.txt"
check_not_contains "dry run: launch record unchanged" "$LOCAL_RESULTS/aws_launch.txt" "git_state_file"

# 6. Real git: the new file must not list itself in its own "git status" output.
unset -f git
if command -v git >/dev/null 2>&1; then
  new_case real_git
  REAL_REPO="$CASE_DIR/repo"
  git init -q "$REAL_REPO"
  REPO_ROOT="$REAL_REPO"
  LOCAL_RESULTS="$REAL_REPO"
  echo "run_name=test-run" > "$LOCAL_RESULTS/aws_launch.txt"
  save_git_state > "$OUT_FILE" 2>&1
  check "real git: returns 0" "0" "$?"
  check_contains "real git: other untracked file listed" "$LOCAL_RESULTS/git_state.txt" "?? aws_launch.txt"
  check_not_contains "real git: git_state.txt not listed" "$LOCAL_RESULTS/git_state.txt" "?? git_state.txt"
else
  echo "skip - real git check (git not installed)"
fi

if [ "$FAILED" = 1 ]; then
  echo "test_git_state: FAILED"
  exit 1
fi
echo "test_git_state: all checks passed"
