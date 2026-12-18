#!/usr/bin/env bash
# Launch one NVIDIA GPU instance on AWS, run the unified strict-FP32 LeWM benchmark
# and/or closed-loop PushT evaluation, copy results back, and terminate the instance.
#
# Usage: tools/aws/launch_gpu_eval.sh [--dry-run]
#
# Environment overrides:
#   AWS_PROFILE    AWS CLI profile (default: hpml)
#   INSTANCE_TYPE  EC2 instance type (default: g6.xlarge; also allowed: g6.2xlarge, g5.xlarge)
#   MAX_MINUTES    safety-net shutdown (= terminate) after this many minutes (default: 180, max: 720)
#   EVAL_MODE      what to run: quick | bench | eval96 | final | all | queue | profile (default: bench)
#   BENCH_ARGS     extra arguments appended to benchmark.py
#   EVAL_ARGS      extra arguments appended to evaluate.py
#   QUEUE_FILE     repo-relative queue file for EVAL_MODE=queue (run by tools/aws/run_queue.sh);
#                  EVAL_MODE=profile defaults it to tools/aws/queues/profile_default.queue
#
# Tags: Project=hpml, Owner=<caller>, MaxHours=<hours>, Name=hpml-gpu-eval, hpml-run=<run>.
# SSH resources are per caller: key pair hpml-<caller>-key (~/.ssh/hpml-<caller>-key.pem)
# and security group hpml-<caller>-ssh, both tagged Project=hpml, Owner=<caller>.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: tools/aws/launch_gpu_eval.sh [--dry-run]

  --dry-run   Print the commands that would run. Makes no AWS, curl, ssh or rsync calls.

Environment:
  AWS_PROFILE    AWS CLI profile (default: hpml)
  INSTANCE_TYPE  EC2 instance type (default: g6.xlarge; ~0.80/hr on-demand in us-east-1)
  MAX_MINUTES    Safety shutdown limit in minutes (default: 180, max: 720)
  EVAL_MODE      quick | bench | eval96 | final | all | queue | profile (default: bench)
  BENCH_ARGS     Extra args for lewm/benchmark.py
  EVAL_ARGS      Extra args for lewm/evaluate.py
  QUEUE_FILE     Repo-relative queue file, required for EVAL_MODE=queue (one step per line,
                 run by tools/aws/run_queue.sh). EVAL_MODE=profile defaults it to
                 tools/aws/queues/profile_default.queue.
EOF
}

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

export AWS_PROFILE="${AWS_PROFILE:-hpml}"
export AWS_PAGER=""
REGION="us-east-1"
INSTANCE_TYPE="${INSTANCE_TYPE:-g6.xlarge}"
MAX_MINUTES="${MAX_MINUTES:-180}"
MAX_MINUTES_LIMIT=720
EVAL_MODE="${EVAL_MODE:-bench}"
BENCH_ARGS="${BENCH_ARGS:-}"
EVAL_ARGS="${EVAL_ARGS:-}"
QUEUE_FILE="${QUEUE_FILE:-}"
DEFAULT_PROFILE_QUEUE="tools/aws/queues/profile_default.queue"
QUEUE_SHA256=""
LAUNCH_UTC=""

# Per-caller names. set_ssh_names fills these in once check_identity knows OWNER.
KEY_NAME=""
KEY_PATH=""
SG_NAME=""
AMI_PARAMETER="/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id"
SSH_USER="ubuntu"
REMOTE_DIR="HPML-final-project"
SSH_ATTEMPTS=40
SSH_WAIT_SECONDS=15

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
COHORT_NPZ="$REPO_ROOT/lewm/assets/cohort/pusht_96_episode_evaluation_cohort.npz"
RUN_NAME="$(date -u +%Y%m%dT%H%M%SZ)-${INSTANCE_TYPE//./_}-cuda"
RESULTS_REL="results/$RUN_NAME"
LOCAL_RESULTS="$REPO_ROOT/$RESULTS_REL"
RUN_TAG="$RUN_NAME"

# classify_sg_rules: decides which security-group inbound rules to keep.
source "$REPO_ROOT/tools/aws/sg_rules.sh"
# fetch_results (copy results back with retries) and check_instance_reachable.
source "$REPO_ROOT/tools/aws/fetch.sh"
# save_git_state: writes results/<run>/git_state.txt (HEAD, status, diff --stat).
source "$REPO_ROOT/tools/aws/git_state.sh"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hpml-aws.XXXXXX")"
KNOWN_HOSTS="$WORK_DIR/known_hosts"
USER_DATA_FILE="$WORK_DIR/user-data.sh"

# Filled in by set_ssh_names after the key path is known.
SSH_OPTS=()
RSYNC_SSH=""

MAX_HOURS=""
ACCOUNT=""
CALLER_ARN=""
OWNER=""
INSTANCE_TAGS=""
VOLUME_TAGS=""
KEY_TAGS=""
SG_TAGS=""
AMI_ID=""
AMI_NAME=""
ROOT_DEVICE=""
MY_IP=""
VPC_ID=""
SG_ID=""
INSTANCE_ID=""
PUBLIC_IP=""
LAUNCH_STARTED=0
SSH_READY=0
RESULTS_FETCHED=0
FINAL_FETCH_TRIED=0

log() { echo "[launch] $*"; }
die() { echo "[launch] ERROR: $*" >&2; exit 1; }
show() { printf '%q ' "$@"; }

run() {
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY-RUN: $(show "$@")"
    return 0
  fi
  "$@"
}

capture() {
  local placeholder="$1"; shift
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY-RUN: $(show "$@")" >&2
    echo "$placeholder"
    return 0
  fi
  "$@"
}

price_reminder() {
  log "Price reminder (us-east-1 on-demand): g6.xlarge ~\$0.80/hr, g6.2xlarge ~\$0.98/hr, g5.xlarge ~\$1.01/hr."
  log "Check current pricing: https://aws.amazon.com/ec2/pricing/on-demand/"
}

terminate_instance() {
  local ids="$INSTANCE_ID"
  if [ -z "$ids" ] && [ "$DRY_RUN" = 0 ]; then
    log "Instance ID unknown; looking it up by tags hpml-run=$RUN_TAG, Owner=$OWNER, Project=hpml"
    ids="$(aws ec2 describe-instances --region "$REGION" \
      --filters "Name=tag:hpml-run,Values=$RUN_TAG" "Name=tag:Owner,Values=$OWNER" "Name=tag:Project,Values=hpml" \
        "Name=instance-state-name,Values=pending,running,stopping,stopped" \
      --query 'Reservations[].Instances[].InstanceId' --output text)"
  fi
  if [ -z "$ids" ] || [ "$ids" = "None" ]; then
    log "No instance found for tags hpml-run=$RUN_TAG, Owner=$OWNER, Project=hpml."
    return 0
  fi
  log "Terminating instance(s): $ids"
  if ! run aws ec2 terminate-instances --region "$REGION" --instance-ids $ids \
      --query 'TerminatingInstances[].CurrentState.Name' --output text; then
    log "WARNING: terminate-instances failed. Terminate manually NOW: aws ec2 terminate-instances --region $REGION --instance-ids $ids"
    return 0
  fi
  if run aws ec2 wait instance-terminated --region "$REGION" --instance-ids $ids; then
    record_terminate_time
  else
    log "WARNING: did not see termination finish for $ids."
  fi
}

cleanup() {
  local status=$?
  set +e
  trap - EXIT
  trap '' INT TERM
  # Skip this if the final copy already ran all its tries (it wrote RESULTS_COPY_FAILED.txt).
  if [ "$SSH_READY" = 1 ] && [ "$RESULTS_FETCHED" = 0 ] && [ "$FINAL_FETCH_TRIED" = 0 ]; then
    log "Trying to copy partial results back (up to $FETCH_TRIES_CLEANUP tries)"
    fetch_results "$FETCH_TRIES_CLEANUP" partial || log "Could not copy partial results."
  fi
  if [ "$LAUNCH_STARTED" = 1 ]; then
    terminate_instance
  fi
  rm -rf "$WORK_DIR"
  if [ "$status" -ne 0 ]; then
    log "Stopped with exit status $status."
  fi
  exit "$status"
}

trap cleanup EXIT
trap 'exit 130' INT TERM

file_sha256() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    echo "unavailable"
  fi
}

# QUEUE_FILE is interpolated into the remote ssh command, so only allow plain repo-relative paths.
validate_queue_file() {
  if [ "$EVAL_MODE" = "profile" ] && [ -z "$QUEUE_FILE" ]; then
    QUEUE_FILE="$DEFAULT_PROFILE_QUEUE"
  fi
  [ -n "$QUEUE_FILE" ] || die "EVAL_MODE=$EVAL_MODE needs QUEUE_FILE=<repo-relative queue file>"
  local queue_pattern='^[A-Za-z0-9._/-]+$'
  [[ "$QUEUE_FILE" =~ $queue_pattern ]] || die "QUEUE_FILE may only use letters, digits, '.', '_', '/', '-' (got '$QUEUE_FILE')"
  case "$QUEUE_FILE" in
    /*) die "QUEUE_FILE must be relative to the repository root, not absolute (got '$QUEUE_FILE')" ;;
  esac
  local queue_path="$REPO_ROOT/$QUEUE_FILE"
  [ ! -L "$queue_path" ] || die "QUEUE_FILE must not be a symbolic link: $QUEUE_FILE"
  [ -f "$queue_path" ] || die "QUEUE_FILE is not a regular file in the repository: $QUEUE_FILE"
  local real_root real_dir
  real_root="$(cd "$REPO_ROOT" && pwd -P)"
  real_dir="$(cd "$(dirname "$queue_path")" && pwd -P)" || die "Cannot resolve QUEUE_FILE: $QUEUE_FILE"
  case "$real_dir/" in
    "$real_root"/*) ;;
    *) die "QUEUE_FILE must resolve inside the repository (got '$QUEUE_FILE' -> $real_dir)" ;;
  esac
  QUEUE_SHA256="$(file_sha256 "$queue_path")"
  log "Queue file: $QUEUE_FILE (sha256 $QUEUE_SHA256)"
}

preflight() {
  [ ! -e "$LOCAL_RESULTS" ] || die "Local results folder already exists: $LOCAL_RESULTS"
  [ -f "$REPO_ROOT/lewm/benchmark.py" ] || die "lewm/benchmark.py not found under $REPO_ROOT"
  [ -f "$REPO_ROOT/lewm/evaluate.py" ] || die "lewm/evaluate.py not found under $REPO_ROOT"
  [ -f "$REPO_ROOT/tools/aws/remote_setup.sh" ] || die "tools/aws/remote_setup.sh not found"
  [ -f "$REPO_ROOT/lewm/requirements.txt" ] || die "lewm/requirements.txt not found"
  [ -f "$COHORT_NPZ" ] || die "96-episode cohort npz not found: $COHORT_NPZ"
  case "$EVAL_MODE" in
    quick|bench|eval96|final|all) ;;
    queue|profile) validate_queue_file ;;
    *) die "EVAL_MODE must be quick, bench, eval96, final, all, queue, or profile (got '$EVAL_MODE')" ;;
  esac
  local number_pattern='^[1-9][0-9]*$'
  if ! [[ "$MAX_MINUTES" =~ $number_pattern ]] || [ "$MAX_MINUTES" -gt "$MAX_MINUTES_LIMIT" ]; then
    die "MAX_MINUTES must be 1..$MAX_MINUTES_LIMIT, got '$MAX_MINUTES'"
  fi
  MAX_HOURS=$(( (MAX_MINUTES + 59) / 60 ))
  if [ "$DRY_RUN" = 0 ]; then
    for tool in aws curl ssh rsync; do
      command -v "$tool" >/dev/null 2>&1 || die "Missing required command: $tool"
    done
  fi
}

check_identity() {
  ACCOUNT="$(capture '<account-id>' aws sts get-caller-identity --query Account --output text)"
  CALLER_ARN="$(capture 'arn:aws:iam::<account-id>:user/<iam-user>' aws sts get-caller-identity --query Arn --output text)"
  OWNER="${CALLER_ARN##*/}"
  case "$CALLER_ARN" in
    *:assumed-role/*) local r="${CALLER_ARN#*:assumed-role/}"; OWNER="${r%%/*}" ;;
    *:root) OWNER="root" ;;
  esac
  [ -n "$OWNER" ] || die "Could not parse Owner from $CALLER_ARN"
  log "AWS account: $ACCOUNT | Caller: $CALLER_ARN (Owner=$OWNER)"
}

set_ssh_names() {
  # OWNER goes into AWS resource names, tag shorthand, a file path and the
  # rsync ssh string. Allow IAM name characters, except ',' and '=' which
  # would break the AWS CLI tag shorthand.
  local owner_pattern='^[A-Za-z0-9.@_+-]+$'
  if [ "$DRY_RUN" = 0 ] && ! [[ "$OWNER" =~ $owner_pattern ]]; then
    die "Owner '$OWNER' has characters that are not allowed in resource names"
  fi
  KEY_NAME="hpml-$OWNER-key"
  KEY_PATH="$HOME/.ssh/hpml-$OWNER-key.pem"
  SG_NAME="hpml-$OWNER-ssh"
  SSH_OPTS=(
    -F /dev/null
    -i "$KEY_PATH"
    -o IdentitiesOnly=yes
    -o BatchMode=yes
    -o UserKnownHostsFile="$KNOWN_HOSTS"
    -o StrictHostKeyChecking=accept-new
    -o ConnectTimeout=10
    -o ServerAliveInterval=30
    -o ServerAliveCountMax=10
  )
  RSYNC_SSH="ssh ${SSH_OPTS[*]}"
  log "SSH key pair: $KEY_NAME ($KEY_PATH) | Security group: $SG_NAME"
}

build_tags() {
  INSTANCE_TAGS="ResourceType=instance,Tags=[{Key=Project,Value=hpml},{Key=Owner,Value=$OWNER},{Key=MaxHours,Value=$MAX_HOURS},{Key=Name,Value=hpml-gpu-eval},{Key=hpml-run,Value=$RUN_TAG}]"
  VOLUME_TAGS="ResourceType=volume,Tags=[{Key=Project,Value=hpml},{Key=Owner,Value=$OWNER},{Key=MaxHours,Value=$MAX_HOURS},{Key=hpml-run,Value=$RUN_TAG}]"
  KEY_TAGS="ResourceType=key-pair,Tags=[{Key=Project,Value=hpml},{Key=Owner,Value=$OWNER}]"
  SG_TAGS="ResourceType=security-group,Tags=[{Key=Project,Value=hpml},{Key=Owner,Value=$OWNER}]"
}

lookup_ami() {
  AMI_ID="$(capture '<ami-id>' aws ssm get-parameter --region "$REGION" --name "$AMI_PARAMETER" --query Parameter.Value --output text)"
  AMI_NAME="$(capture '<ami-name>' aws ec2 describe-images --region "$REGION" --image-ids "$AMI_ID" --query 'Images[0].Name' --output text)"
  ROOT_DEVICE="$(capture '/dev/sda1' aws ec2 describe-images --region "$REGION" --image-ids "$AMI_ID" --query 'Images[0].RootDeviceName' --output text)"
  log "AMI: $AMI_ID ($AMI_NAME), root=$ROOT_DEVICE"
}

ensure_key_pair() {
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY-RUN: ensure key pair $KEY_NAME ($KEY_PATH) tagged Project=hpml, Owner=$OWNER"
    return 0
  fi
  local remote_count
  remote_count="$(aws ec2 describe-key-pairs --region "$REGION" --filters "Name=key-name,Values=$KEY_NAME" --query 'length(KeyPairs)' --output text)"
  if [ "$remote_count" != "0" ]; then
    # Only reuse a key pair that carries this caller's ownership tags.
    local owned_count
    owned_count="$(aws ec2 describe-key-pairs --region "$REGION" --filters "Name=key-name,Values=$KEY_NAME" "Name=tag:Project,Values=hpml" "Name=tag:Owner,Values=$OWNER" --query 'length(KeyPairs)' --output text)"
    [ "$owned_count" != "0" ] || die "Key pair $KEY_NAME exists but is not tagged Project=hpml, Owner=$OWNER. Not using it."
  fi
  if [ "$remote_count" != "0" ] && [ -e "$KEY_PATH" ]; then
    chmod 600 "$KEY_PATH"
    log "Using existing key pair $KEY_NAME ($KEY_PATH)"
    return 0
  fi
  [ "$remote_count" = "0" ] || die "AWS has $KEY_NAME but $KEY_PATH is missing."
  [ ! -e "$KEY_PATH" ] || die "$KEY_PATH exists but AWS has no $KEY_NAME."
  mkdir -p -m 700 "$HOME/.ssh"
  local partial="$KEY_PATH.partial.$$"
  (umask 077; aws ec2 create-key-pair --region "$REGION" --key-name "$KEY_NAME" --key-type ed25519 --tag-specifications "$KEY_TAGS" --query KeyMaterial --output text > "$partial")
  chmod 600 "$partial"
  mv "$partial" "$KEY_PATH"
  log "Created $KEY_PATH"
}

ensure_security_group() {
  MY_IP="$(capture '203.0.113.10' curl -fsS --max-time 20 https://checkip.amazonaws.com | tr -d '[:space:]')"
  if ! [[ "$MY_IP" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    die "Could not get this machine's public IPv4 address (got '$MY_IP'). Not changing the security group."
  fi
  VPC_ID="$(capture '<default-vpc-id>' aws ec2 describe-vpcs --region "$REGION" --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)"
  SG_ID="$(capture 'None' aws ec2 describe-security-groups --region "$REGION" --filters "Name=group-name,Values=$SG_NAME" "Name=vpc-id,Values=$VPC_ID" --query 'SecurityGroups[0].GroupId' --output text)"
  if [ -z "$SG_ID" ] || [ "$SG_ID" = "None" ]; then
    SG_ID="$(capture '<sg-id>' aws ec2 create-security-group --region "$REGION" --group-name "$SG_NAME" --description "HPML SSH from one IP" --vpc-id "$VPC_ID" --tag-specifications "$SG_TAGS" --query GroupId --output text)"
  else
    # Only reuse or change a security group that carries this caller's ownership tags.
    local owned_id
    owned_id="$(capture "$SG_ID" aws ec2 describe-security-groups --region "$REGION" --filters "Name=group-id,Values=$SG_ID" "Name=tag:Project,Values=hpml" "Name=tag:Owner,Values=$OWNER" --query 'SecurityGroups[0].GroupId' --output text)"
    [ "$owned_id" = "$SG_ID" ] || die "Security group $SG_NAME ($SG_ID) is not tagged Project=hpml, Owner=$OWNER. Not using or changing it."
  fi
  # Several launches from the same machine (same public IP) share this group, and other runs may still be
  # using SSH. Keep a rule that already allows tcp 22 from this IP, add it first when it is missing, and only
  # then revoke the rules that do not match it, so this IP never loses access.
  local my_cidr="$MY_IP/32"
  local rule_lines
  rule_lines="$(capture "<rule-id> tcp 22 22 $my_cidr" aws ec2 describe-security-group-rules --region "$REGION" --filters "Name=group-id,Values=$SG_ID" --query 'SecurityGroupRules[?IsEgress==`false`].[SecurityGroupRuleId,IpProtocol,FromPort,ToPort,CidrIpv4]' --output text)"
  local decisions
  decisions="$(classify_sg_rules "$my_cidr" <<< "$rule_lines")"

  local has_match=0
  local revoke_ids=""
  local revoke_count=0
  local action rule_id
  while read -r action rule_id; do
    if [ "$action" = "keep" ]; then
      has_match=1
    elif [ "$action" = "revoke" ]; then
      revoke_ids="$revoke_ids $rule_id"
      revoke_count=$((revoke_count + 1))
    fi
  done <<< "$decisions"

  # The only inbound rule already is tcp 22 from this IP: change nothing.
  if [ "$has_match" = 1 ] && [ "$revoke_count" = 0 ]; then
    log "Security group $SG_ID: port 22 from $my_cidr is already its only inbound rule; leaving it unchanged"
    return 0
  fi

  # Add our rule before revoking others, so this IP never loses access.
  if [ "$has_match" = 1 ]; then
    log "Security group $SG_ID: kept existing rule tcp 22 from $my_cidr"
  else
    run aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$SG_ID" --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$my_cidr,Description=hpml-current-ip}]" --output text
    log "Security group $SG_ID: added rule tcp 22 from $my_cidr"
  fi
  if [ "$revoke_count" -gt 0 ]; then
    # Rule ids look like sgr-0123abcd, so word splitting here is safe.
    run aws ec2 revoke-security-group-ingress --region "$REGION" --group-id "$SG_ID" --security-group-rule-ids $revoke_ids --output text
    log "Security group $SG_ID: revoked $revoke_count other inbound rule(s):$revoke_ids"
  else
    log "Security group $SG_ID: no other inbound rules to revoke"
  fi
  log "Security group $SG_ID: port 22 open only from $my_cidr"
}

launch_instance() {
  cat > "$USER_DATA_FILE" <<EOF
#!/bin/bash
shutdown -h +$MAX_MINUTES
EOF
  local mapping="[{\"DeviceName\":\"$ROOT_DEVICE\",\"Ebs\":{\"VolumeSize\":100,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]"
  LAUNCH_STARTED=1
  INSTANCE_ID="$(capture '<instance-id>' aws ec2 run-instances --region "$REGION" \
    --image-id "$AMI_ID" --instance-type "$INSTANCE_TYPE" --count 1 \
    --key-name "$KEY_NAME" --security-group-ids "$SG_ID" \
    --instance-initiated-shutdown-behavior terminate \
    --block-device-mappings "$mapping" \
    --user-data "file://$USER_DATA_FILE" \
    --tag-specifications "$INSTANCE_TAGS" "$VOLUME_TAGS" \
    --query 'Instances[0].InstanceId' --output text)"
  LAUNCH_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  log "Launched $INSTANCE_TYPE ($INSTANCE_ID), auto-shutdown in $MAX_MINUTES min (MaxHours=$MAX_HOURS)"
  write_launch_record
  price_reminder
  run aws ec2 wait instance-running --region "$REGION" --instance-ids "$INSTANCE_ID"
  PUBLIC_IP="$(capture '<public-ip>' aws ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE_ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)"
  log "Public IP: $PUBLIC_IP"
}

wait_for_ssh() {
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY-RUN: wait for ssh $SSH_USER@$PUBLIC_IP"
    SSH_READY=1
    return 0
  fi
  local attempt=1
  while [ "$attempt" -le "$SSH_ATTEMPTS" ]; do
    if ssh "${SSH_OPTS[@]}" "$SSH_USER@$PUBLIC_IP" true 2>/dev/null; then
      SSH_READY=1
      log "SSH is up"
      return 0
    fi
    log "Waiting for SSH ($attempt/$SSH_ATTEMPTS)..."
    sleep "$SSH_WAIT_SECONDS"
    attempt=$((attempt + 1))
  done
  die "SSH did not come up"
}

copy_repo() {
  # Record the local git state right before the sync, so the run shows what was shipped.
  save_git_state
  log "Syncing repository to ~/$REMOTE_DIR"
  # .compile_cache/ (the compile cache of the last launch) is uploaded on purpose; the per-run copies
  # under results/*/compile_cache/ are not. git_state.txt stays local: on the instance it would be an
  # untracked file and make the remote checkout look dirty.
  run rsync -az \
    --exclude=.venv --exclude=.local --exclude=.runs --exclude=__pycache__ \
    --exclude=/studies --exclude=/lewm/assets/weights.pt \
    '--exclude=/results/**/compile_cache/' \
    --exclude="/$RESULTS_REL/$GIT_STATE_NAME" \
    -e "$RSYNC_SSH" "$REPO_ROOT/" "$SSH_USER@$PUBLIC_IP:$REMOTE_DIR/"
}

# run_queue.sh archives the Inductor/Triton compile cache into the results. Keep it in .compile_cache/,
# which copy_repo uploads on the next launch so that launch skips most torch.compile work.
keep_compile_cache() {
  local archive="$LOCAL_RESULTS/compile_cache/inductor_cache.tar.gz"
  local cache_dir="$REPO_ROOT/.compile_cache"
  local target="$cache_dir/inductor_cache.tar.gz"
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY-RUN: if $archive exists, copy it to $target (compile cache for the next launch)"
    return 0
  fi
  if [ ! -f "$archive" ]; then
    log "No compile cache archive in the results; leaving $cache_dir unchanged"
    return 0
  fi
  local partial="$target.partial.$$"
  if mkdir -p "$cache_dir" && cp "$archive" "$partial" && mv "$partial" "$target"; then
    log "Compile cache kept for the next launch: $target ($(wc -c < "$target" | tr -d '[:space:]') bytes)"
  else
    rm -f "$partial"
    log "WARNING: could not copy the compile cache to $target; the next launch compiles from scratch"
  fi
}

run_remote_workload() {
  log "Running tools/aws/remote_setup.sh"
  run ssh "${SSH_OPTS[@]}" "$SSH_USER@$PUBLIC_IP" "cd $REMOTE_DIR && bash tools/aws/remote_setup.sh"

  local env_prefix="cd \$HOME/$REMOTE_DIR/lewm && mkdir -p ../$RESULTS_REL && SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy"
  local py="../.venv/bin/python"
  local cmd=""
  case "$EVAL_MODE" in
    quick)
      cmd="$env_prefix $py benchmark.py --device cuda --scenes 12 --repeats 5 --warmups 2 --bootstrap-resamples 1000 --output ../$RESULTS_REL/benchmark.json $BENCH_ARGS && $env_prefix $py evaluate.py --device cuda --set eval96 --max-rows 2 --bootstrap-resamples 1000 --output ../$RESULTS_REL/eval_quick.json $EVAL_ARGS"
      ;;
    bench)
      cmd="$env_prefix $py benchmark.py --device cuda --scenes 12 --seed 47 --repeats 100 --warmups 3 --energy --output ../$RESULTS_REL/benchmark.json $BENCH_ARGS"
      ;;
    eval96)
      cmd="$env_prefix $py evaluate.py --device cuda --set eval96 --output ../$RESULTS_REL/eval96.json $EVAL_ARGS"
      ;;
    final)
      cmd="$env_prefix $py benchmark.py --device cuda --scenes 12 --seed 47 --configs optimized_cuda optimized_tree_cuda --repeats 10 --warmups 3 --batch-sizes 1 2 4 8 --batch-repeats 15 --output ../$RESULTS_REL/batch_sweep.json $BENCH_ARGS && $env_prefix $py evaluate.py --device cuda --set eval96 --policies baseline optimized_cuda optimized_tree_cuda --output ../$RESULTS_REL/eval96.json $EVAL_ARGS"
      ;;
    all)
      cmd="$env_prefix $py benchmark.py --device cuda --scenes 12 --seed 47 --repeats 100 --warmups 3 --energy --output ../$RESULTS_REL/benchmark.json $BENCH_ARGS && $env_prefix $py evaluate.py --device cuda --set eval96 --output ../$RESULTS_REL/eval96.json $EVAL_ARGS"
      ;;
    queue|profile)
      # QUEUE_FILE was checked in preflight (plain repo-relative path inside the repository).
      cmd="cd \$HOME/$REMOTE_DIR && bash tools/aws/run_queue.sh $QUEUE_FILE $RESULTS_REL"
      ;;
  esac
  log "Running workload (EVAL_MODE=$EVAL_MODE)"
  run ssh "${SSH_OPTS[@]}" "$SSH_USER@$PUBLIC_IP" "$cmd"
}

# Written once, right after run-instances returns the instance ID. save_git_state (just before
# the repo sync) appends git_state_file; terminate_instance appends terminate_utc.
write_launch_record() {
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY-RUN: write $LOCAL_RESULTS/aws_launch.txt (launch record, launch_utc, queue file + sha256)"
    return 0
  fi
  mkdir -p "$LOCAL_RESULTS"
  cat > "$LOCAL_RESULTS/aws_launch.txt" <<EOF
run_name=$RUN_NAME
region=$REGION
instance_type=$INSTANCE_TYPE
instance_id=$INSTANCE_ID
ami_id=$AMI_ID
ami_name=$AMI_NAME
owner=$OWNER
max_minutes=$MAX_MINUTES
max_hours=$MAX_HOURS
eval_mode=$EVAL_MODE
bench_args=$BENCH_ARGS
eval_args=$EVAL_ARGS
launch_utc=$LAUNCH_UTC
queue_file=$QUEUE_FILE
queue_file_sha256=$QUEUE_SHA256
EOF
}

record_terminate_time() {
  if [ "$DRY_RUN" = 0 ] && [ -d "$LOCAL_RESULTS" ]; then
    echo "terminate_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOCAL_RESULTS/aws_launch.txt"
  fi
}

main() {
  preflight
  check_identity
  set_ssh_names
  build_tags
  log "Run=$RUN_NAME | Instance=$INSTANCE_TYPE | Mode=$EVAL_MODE | Queue=${QUEUE_FILE:-none} | Out=$LOCAL_RESULTS"
  lookup_ami
  ensure_key_pair
  ensure_security_group
  launch_instance
  wait_for_ssh
  copy_repo
  run_remote_workload
  check_instance_reachable || true
  local fetch_ok=1
  fetch_results "$FETCH_TRIES_FINAL" final || fetch_ok=0
  FINAL_FETCH_TRIED=1
  if [ "$fetch_ok" = 0 ]; then
    # die exits; the EXIT trap (cleanup) still terminates the instance.
    die "Results copy failed after $FETCH_TRIES_FINAL tries. See $LOCAL_RESULTS/RESULTS_COPY_FAILED.txt"
  fi
  RESULTS_FETCHED=1
  keep_compile_cache
  log "Done. Results saved to $LOCAL_RESULTS"
}

main
