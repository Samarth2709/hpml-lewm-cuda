# Running on an AWS GPU

`launch_gpu_eval.sh` runs our benchmarks on one NVIDIA GPU in AWS `us-east-1`. It starts an EC2 instance, copies the repository, sets up Python, runs the chosen job, copies the results to `results/<run>/` and terminates the instance.

The instance costs money while it runs. On-demand prices: `g6.xlarge` (1 L4) about $0.80/hour, `g6.2xlarge` (1 L4) about $0.98/hour, `g5.xlarge` (1 A10G) about $1.01/hour.

## Before the first run

1. Sign in to the team AWS account as your own IAM user and turn on MFA. Without MFA every launcher call is denied.
2. Create an access key and save it as the AWS CLI profile `hpml-keys` (region `us-east-1`).
3. Each day, run `aws sts get-session-token` with `hpml-keys` and your MFA code. Save the result as profile `hpml`. It lasts up to 12 hours.
4. Check it: `aws sts get-caller-identity --profile hpml` should show your user.

Never share passwords, access keys or `.pem` files.

## Run

From the repository root:

```bash
# Dry-run (prints commands, makes no AWS/SSH calls)
tools/aws/launch_gpu_eval.sh --dry-run

# Quick end-to-end CUDA smoke test (~10-15 min on g6.xlarge)
EVAL_MODE=quick MAX_MINUTES=45 tools/aws/launch_gpu_eval.sh

# Full strict-FP32 latency (n=100) + GPU energy benchmark on L4
EVAL_MODE=bench MAX_MINUTES=120 tools/aws/launch_gpu_eval.sh

# Full 96-episode x 3-seed (288 paired episodes) quality gate on L4
EVAL_MODE=eval96 MAX_MINUTES=180 tools/aws/launch_gpu_eval.sh

# Everything (latency + energy + 288-pair quality gate)
EVAL_MODE=all MAX_MINUTES=240 tools/aws/launch_gpu_eval.sh

# Run on A10G instead of L4
INSTANCE_TYPE=g5.xlarge EVAL_MODE=bench tools/aws/launch_gpu_eval.sh

# Profiling queue (components, stages, nsys, ncu, bottleneck table, reference benchmark)
EVAL_MODE=profile MAX_MINUTES=150 tools/aws/launch_gpu_eval.sh

# Any queue file inside the repository
EVAL_MODE=queue QUEUE_FILE=tools/aws/queues/profile_default.queue tools/aws/launch_gpu_eval.sh
```

`EVAL_MODE=final` runs the throughput sweep and the 288-episode task check.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `AWS_PROFILE` | `hpml` | AWS CLI profile to use |
| `INSTANCE_TYPE` | `g6.xlarge` | Also `g6.2xlarge` or `g5.xlarge` |
| `MAX_MINUTES` | 180 | The instance shuts down and terminates after this time (max 720) |
| `EVAL_MODE` | `bench` | `quick`, `bench`, `eval96`, `final`, `all`, `queue` or `profile` |
| `QUEUE_FILE` | none | Queue file for `queue` mode |

## Queue mode

A queue file lists one shell command per line. Lines starting with `#` are skipped. `run_queue.sh` runs each line inside `lewm/`, logs it, and keeps going if a line fails. Each line can use `$OUT` (results folder), `$PY` (Python), `$REPO` (repository root), and `$NSYS` and `$NCU` (Nsight tools, empty if missing).

The run writes `queue_status.tsv` (one row per step with time and exit code) and `queue_logs/step_NN.log`, plus whatever the steps save.

## Safety

- Every instance is tagged `Project=hpml` and `Owner=<you>`.
- SSH is open only to your current IP, through your own key pair `hpml-<you>-key` and security group `hpml-<you>-ssh`.
- The instance terminates when the run ends, fails or is stopped with Ctrl-C. If your machine disconnects, it still terminates after `MAX_MINUTES`.
- The account allows 8 GPU vCPUs in total: two `g6.xlarge` runs at once, or one `g6.2xlarge`. If a launch fails with `VcpuLimitExceeded`, wait for another run to finish.

## Speed-ups between runs

- Compile cache: `torch.compile` takes 2-5 minutes per runner on a fresh instance. `run_queue.sh` saves the Inductor and Triton caches to `results/<run>/compile_cache/`. The launcher copies that archive to `.compile_cache/`, and the next run restores it. Delete `.compile_cache/` to start clean, or create `.compile_cache/NO_SAVE` to skip saving.
- cuBLASLt choices (step T08): tuning picks can differ between runs. `run_queue.sh` reuses the saved table in `lewm/assets/lt_choices_l4.json` and writes the updated table to `results/<run>/lt_choices_l4.json`. To keep new choices, merge them:

```bash
cd lewm && python lt_gemm.py merge-choices assets/lt_choices_l4.json ../results/<run>/lt_choices_l4.json
```

## Files

| File | Runs on | Purpose |
| --- | --- | --- |
| `launch_gpu_eval.sh` | Your machine | Starts the instance, runs the job, copies results, terminates |
| `remote_setup.sh` | Instance | Python 3.12 environment, CUTLASS headers, CUDA and simulator checks, tests |
| `run_queue.sh` | Instance | Runs a queue file |
| `get_cutlass.sh` | Instance | Downloads CUTLASS 3.5.1 headers for the CUTLASS kernels (step T09) |
| `find_nsight.sh` | Instance | Finds or installs `nsys` and `ncu` |
| `fetch.sh` | Your machine | Copies results back, with retries |
| `sg_rules.sh` | Your machine | Decides which SSH rules to keep or remove |
| `git_state.sh` | Your machine | Records the local Git commit and changes in `git_state.txt` |
| `queues/profile_default.queue` | Instance | Default profiling queue |
| `test_*.sh` | Your machine | Self-tests, for example `bash tools/aws/test_sg_rules.sh` |
