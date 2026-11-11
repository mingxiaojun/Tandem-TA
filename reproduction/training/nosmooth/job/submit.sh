#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
mode="${1:---dry-run}"
[[ $# -le 1 ]] || die 'Usage: bash job/submit.sh [--dry-run|--submit]'
[[ "$mode" == --dry-run || "$mode" == --submit ]] || die 'Usage: bash job/submit.sh [--dry-run|--submit]'
print_plan
if [[ "$mode" == --dry-run ]]; then
  echo 'PLAN ONLY: no directories created and no jobs submitted. Use --submit to execute.'
  exit 0
fi
check_paths
command -v sbatch >/dev/null || die 'sbatch is not available'
[[ ! -e "$RUN_ROOT" ]] || die 'RUN_ROOT already exists; inspect it, choose a new run name, or use submit_resume.sh for interrupted training'
mkdir -p "$(dirname "$RUN_ROOT")"
mkdir "$RUN_ROOT" || die 'Cannot atomically reserve the new RUN_ROOT'
mkdir "$RUN_ROOT/logs" "$RUN_ROOT/preflight" "$RUN_ROOT/models" "$RUN_ROOT/locks"
printf 'utc\tlabel\tjob_id\tafterok\n' > "$RUN_ROOT/submissions.tsv"
print_plan > "$RUN_ROOT/submission_plan.txt"
export RESUME=0
preflight_id=$(submit_job preflight preflight.sh)
for SEED in 2026 2027 2028; do
  check_seed
  id=$(submit_job "$MODEL_NAME" train.sh "$preflight_id")
  printf 'Submitted %s: %s (afterok:%s)\n' "$MODEL_NAME" "$id" "$preflight_id"
done
printf 'Preflight job: %s. Submission receipt: %s/submissions.tsv\n' "$preflight_id" "$RUN_ROOT"
