# Helper for launch_gpu_eval.sh: copy the results folder back from the instance, with retries.
# Sourced by launch_gpu_eval.sh and tools/aws/test_fetch_retry.sh.
#
# The caller sets: DRY_RUN, LOCAL_RESULTS, RSYNC_SSH, SSH_OPTS (array), SSH_USER, PUBLIC_IP,
# REMOTE_DIR, RESULTS_REL, EVAL_MODE, RUN_NAME, INSTANCE_ID, MAX_MINUTES, and defines log().
# With DRY_RUN=1 these functions only print the plan. They make no rsync or ssh calls then.

FETCH_TRIES_FINAL=6              # normal path: first try + up to 5 retries
FETCH_TRIES_CLEANUP=3            # partial copy in cleanup (errors / Ctrl-C)
FETCH_WAITS=(15 30 60 120 240)   # seconds to wait after failed try 1, 2, 3, ...
FETCH_RSYNC_TIMEOUT=120          # rsync --timeout: give up after this many seconds without I/O
FETCH_LAST_ERROR=""              # why the most recent try failed

# fetch_wait_seconds TRY
#   Prints how long to wait after failed try number TRY (1-based).
#   Tries past the end of FETCH_WAITS reuse its last value.
fetch_wait_seconds() {
  local index=$(( $1 - 1 ))
  local last_index=$(( ${#FETCH_WAITS[@]} - 1 ))
  if [ "$index" -gt "$last_index" ]; then
    index="$last_index"
  fi
  echo "${FETCH_WAITS[$index]}"
}

fetch_is_queue_mode() {
  [ "$EVAL_MODE" = "queue" ] || [ "$EVAL_MODE" = "profile" ]
}

# fetch_check_description KIND
#   Prints, in words, what fetch_check_complete checks.
fetch_check_description() {
  local kind="$1"
  if [ "$kind" = "final" ] && fetch_is_queue_mode; then
    echo "queue_status.tsv exists locally, and local file count >= remote file count"
  elif [ "$kind" = "final" ]; then
    echo "at least one result file (besides aws_launch.txt) exists locally"
  elif fetch_is_queue_mode; then
    echo "local file count >= remote file count"
  else
    echo "rsync exit status only"
  fi
}

# fetch_check_complete KIND
#   Runs after a successful rsync. Returns 1 (and sets FETCH_LAST_ERROR) when the
#   local copy looks incomplete. KIND "final" also checks for an expected file;
#   KIND "partial" (cleanup) does not, because a failed run may not have written it.
fetch_check_complete() {
  local kind="$1"

  if [ "$kind" = "final" ]; then
    if fetch_is_queue_mode; then
      if [ ! -f "$LOCAL_RESULTS/queue_status.tsv" ]; then
        FETCH_LAST_ERROR="completeness check failed: queue_status.tsv is missing locally"
        return 1
      fi
    else
      local first_file
      first_file="$(find "$LOCAL_RESULTS" -type f ! -name aws_launch.txt ! -name RESULTS_COPY_FAILED.txt | head -n 1)"
      if [ -z "$first_file" ]; then
        FETCH_LAST_ERROR="completeness check failed: no result files were copied"
        return 1
      fi
    fi
  fi

  if ! fetch_is_queue_mode; then
    return 0
  fi

  # Queue modes: compare file counts. Local may have more files (aws_launch.txt).
  local count_command="find $REMOTE_DIR/$RESULTS_REL -type f | wc -l"
  local remote_count
  remote_count="$(ssh "${SSH_OPTS[@]}" "$SSH_USER@$PUBLIC_IP" "$count_command" 2>/dev/null | tr -d '[:space:]')"
  local number_pattern='^[0-9]+$'
  if ! [[ "$remote_count" =~ $number_pattern ]]; then
    # rsync already exited 0, so it copied every file it saw. Do not fail on this.
    log "Could not count remote files; trusting the rsync exit status."
    return 0
  fi
  local local_count
  local_count="$(find "$LOCAL_RESULTS" -type f | wc -l | tr -d '[:space:]')"
  if [ "$local_count" -lt "$remote_count" ]; then
    FETCH_LAST_ERROR="completeness check failed: local file count $local_count < remote file count $remote_count"
    return 1
  fi
  log "File count check passed: local $local_count, remote $remote_count"
  return 0
}

# fetch_one_try KIND
#   One rsync (a new ssh connection) plus the completeness check.
fetch_one_try() {
  local kind="$1"
  local remote="$SSH_USER@$PUBLIC_IP:$REMOTE_DIR/$RESULTS_REL/"
  local output=""
  local status=0
  output="$(rsync --timeout="$FETCH_RSYNC_TIMEOUT" -az -e "$RSYNC_SSH" "$remote" "$LOCAL_RESULTS/" 2>&1)" || status=$?
  if [ "$status" -ne 0 ]; then
    local last_lines
    last_lines="$(printf '%s\n' "$output" | tail -n 20)"
    FETCH_LAST_ERROR="rsync exit status $status: $last_lines"
    return 1
  fi
  fetch_check_complete "$kind"
}

# fetch_print_plan TRIES KIND
#   Dry-run output: what fetch_results would do.
fetch_print_plan() {
  local tries="$1"
  local kind="$2"
  local remote="$SSH_USER@$PUBLIC_IP:$REMOTE_DIR/$RESULTS_REL/"
  local waits=""
  local try=1
  while [ "$try" -lt "$tries" ]; do
    waits="$waits $(fetch_wait_seconds "$try")"
    try=$((try + 1))
  done
  echo "DRY-RUN: mkdir -p $LOCAL_RESULTS"
  printf 'DRY-RUN: '
  printf '%q ' rsync --timeout="$FETCH_RSYNC_TIMEOUT" -az -e "$RSYNC_SSH" "$remote" "$LOCAL_RESULTS/"
  echo
  echo "DRY-RUN: retry plan: up to $tries tries, each a new rsync and ssh connection; waits between tries (s):${waits:- none}"
  echo "DRY-RUN: completeness check ($kind): $(fetch_check_description "$kind")"
  echo "DRY-RUN: if every try fails: write $LOCAL_RESULTS/RESULTS_COPY_FAILED.txt and warn (the instance is still terminated)"
}

# fetch_write_failure_marker TRIES
#   Writes RESULTS_COPY_FAILED.txt and prints a loud warning.
fetch_write_failure_marker() {
  local tries="$1"
  local marker="$LOCAL_RESULTS/RESULTS_COPY_FAILED.txt"
  local now
  now="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  mkdir -p "$LOCAL_RESULTS"
  cat > "$marker" <<EOF
RESULTS COPY FAILED: results were NOT copied back completely.
time_utc=$now
run_name=$RUN_NAME
instance_id=$INSTANCE_ID
public_ip=$PUBLIC_IP
remote_path=$SSH_USER@$PUBLIC_IP:$REMOTE_DIR/$RESULTS_REL/
eval_mode=$EVAL_MODE
tries=$tries
last_error:
$FETCH_LAST_ERROR
EOF
  log "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
  log "WARNING: RESULTS COPY FAILED after $tries tries." >&2
  log "Marker file: $marker" >&2
  log "Last error: $FETCH_LAST_ERROR" >&2
  log "The instance will still be terminated (cost guardrail)." >&2
  log "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
}

# fetch_results [TRIES] [final|partial]
#   Copies $REMOTE_DIR/$RESULTS_REL/ from the instance into $LOCAL_RESULTS/.
#   Tries up to TRIES times (default FETCH_TRIES_FINAL) and waits FETCH_WAITS seconds
#   between tries. Returns 0 as soon as one try copies and passes the completeness check.
#   If every try fails, writes $LOCAL_RESULTS/RESULTS_COPY_FAILED.txt, warns, and returns 1.
fetch_results() {
  local tries="${1:-$FETCH_TRIES_FINAL}"
  local kind="${2:-final}"

  if [ "$DRY_RUN" = 1 ]; then
    fetch_print_plan "$tries" "$kind"
    return 0
  fi

  log "Copying results back to $LOCAL_RESULTS (up to $tries tries)"
  mkdir -p "$LOCAL_RESULTS"
  local try=1
  while [ "$try" -le "$tries" ]; do
    log "Results copy try $try/$tries (rsync --timeout=$FETCH_RSYNC_TIMEOUT, new ssh connection)"
    if fetch_one_try "$kind"; then
      rm -f "$LOCAL_RESULTS/RESULTS_COPY_FAILED.txt"
      log "Results copy try $try/$tries succeeded"
      return 0
    fi
    log "Results copy try $try/$tries failed: $FETCH_LAST_ERROR"
    if [ "$try" -lt "$tries" ]; then
      local wait_seconds
      wait_seconds="$(fetch_wait_seconds "$try")"
      log "Waiting $wait_seconds s before the next try"
      sleep "$wait_seconds"
    fi
    try=$((try + 1))
  done

  fetch_write_failure_marker "$tries"
  return 1
}

# check_instance_reachable
#   One quick "ssh ... true" before the final copy. Returns 1 if it fails.
#   ssh keeps the first value it sees for an option, so the short keep-alive
#   settings go before SSH_OPTS (which also sets ConnectTimeout=10).
check_instance_reachable() {
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY-RUN: ssh $SSH_USER@$PUBLIC_IP true (quick reachability check before the final copy)"
    return 0
  fi
  if ssh -o ServerAliveInterval=5 -o ServerAliveCountMax=3 "${SSH_OPTS[@]}" "$SSH_USER@$PUBLIC_IP" true 2>/dev/null; then
    log "Instance $INSTANCE_ID is reachable over ssh"
    return 0
  fi
  log "WARNING: instance $INSTANCE_ID is not reachable over ssh. The safety-net shutdown (MAX_MINUTES=$MAX_MINUTES) may already have terminated it. Trying the copy anyway."
  return 1
}
