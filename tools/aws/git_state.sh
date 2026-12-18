# Helper for launch_gpu_eval.sh: save the local checkout's git state into the run directory.
# Sourced by launch_gpu_eval.sh and tools/aws/test_git_state.sh.
#
# The caller sets: DRY_RUN, LOCAL_RESULTS, REPO_ROOT, and defines log().
# Nothing here stops the launch: if git is missing or a git command fails,
# the file says so and the launch goes on.

GIT_STATE_NAME="git_state.txt"

# git_state_section TITLE REPO_ROOT GIT_ARGS...
#   Prints "## TITLE" and then the output of "git -C REPO_ROOT GIT_ARGS...".
#   Always returns 0.
git_state_section() {
  local title="$1"
  local repo_root="$2"
  shift 2
  echo "## $title"
  local output=""
  local status=0
  # GIT_OPTIONAL_LOCKS=0: "git status" does not take the index lock, so it
  # cannot get in the way of another git command running at the same time.
  output="$(GIT_OPTIONAL_LOCKS=0 git -C "$repo_root" "$@" 2>&1)" || status=$?
  if [ "$status" -ne 0 ]; then
    echo "(failed with exit status $status)"
  fi
  if [ -n "$output" ]; then
    printf '%s\n' "$output"
  else
    echo "(no output)"
  fi
  echo
  return 0
}

# git_state_text REPO_ROOT
#   Prints the git state report. Always returns 0.
git_state_text() {
  local repo_root="$1"
  local now
  now="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "captured_utc=$now"
  echo
  if ! command -v git >/dev/null 2>&1; then
    echo "git is not available on this machine; no git state recorded."
    return 0
  fi
  git_state_section "git rev-parse HEAD" "$repo_root" rev-parse HEAD
  git_state_section "git status --porcelain" "$repo_root" status --porcelain
  git_state_section "git diff --stat" "$repo_root" diff --stat
  return 0
}

# save_git_state
#   Writes $LOCAL_RESULTS/git_state.txt and adds git_state_file=git_state.txt
#   to aws_launch.txt. With DRY_RUN=1 it only prints what it would write.
#   Always returns 0.
save_git_state() {
  local git_state_path="$LOCAL_RESULTS/$GIT_STATE_NAME"
  local launch_record="$LOCAL_RESULTS/aws_launch.txt"

  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY-RUN: write $git_state_path (git run in $REPO_ROOT), content:"
    git_state_text "$REPO_ROOT" | sed 's/^/DRY-RUN:   /'
    echo "DRY-RUN: append git_state_file=$GIT_STATE_NAME to $launch_record"
    return 0
  fi

  # Collect the text before creating the file, so the new file does not
  # show up in its own "git status" output.
  local text
  text="$(git_state_text "$REPO_ROOT")"
  if ! printf '%s\n' "$text" > "$git_state_path"; then
    log "WARNING: could not write $git_state_path; continuing without it."
    return 0
  fi
  if ! echo "git_state_file=$GIT_STATE_NAME" >> "$launch_record"; then
    log "WARNING: could not add git_state_file to $launch_record; continuing."
  fi
  log "Saved local git state to $git_state_path"
  return 0
}
