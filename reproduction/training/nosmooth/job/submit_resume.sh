#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
mode=--dry-run
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) [[ $# -ge 2 ]] || die '--seed requires a value'; SEED="$2"; shift 2 ;;
    --dry-run|--submit) mode="$1"; shift ;;
    *) die 'Usage: bash job/submit_resume.sh --seed 2026 [--dry-run|--submit]' ;;
  esac
done
check_seed
printf 'Resume %s from %s/last.pt with one GPU.\n' "$MODEL_NAME" "$MODEL_ROOT/$MODEL_NAME"
if [[ "$mode" == --dry-run ]]; then
  echo 'PLAN ONLY: no directories created and no jobs submitted. Use --submit to execute.'
  exit 0
fi
check_paths
require_preflight
[[ -f "$MODEL_ROOT/$MODEL_NAME/last.pt" && -f "$MODEL_ROOT/$MODEL_NAME/best.pt" ]] || die 'Resume requires existing last.pt and best.pt'
[[ ! -f "$MODEL_ROOT/$MODEL_NAME/training_complete.json" ]] || die 'Training already completed'
command -v sbatch >/dev/null || die 'sbatch is not available'
command -v squeue >/dev/null || die 'squeue is required to rule out concurrent jobs'
lock="$RUN_ROOT/.resume_$SEED.lock"
mkdir "$lock" || die 'Another resume submission holds the seed lock; inspect before retrying'
trap 'rmdir "$lock"' EXIT
# Refuse duplicate pending/running submissions, including the initial job.
active=$(unset SLURM_CLUSTERS; squeue --noheader --format='%i') || die 'Cannot read the active Slurm job list'
while IFS=$'\t' read -r _ label job_id _; do
  if [[ "$label" == "$MODEL_NAME" || "$label" == "resume_$MODEL_NAME" ]]; then
    [[ "$job_id" =~ ^[0-9]+$ ]] || continue
    [[ $'\n'"$active"$'\n' != *$'\n'"$job_id"$'\n'* ]] || die "Job $job_id is still queued/running; do not duplicate training"
  fi
done < "$RUN_ROOT/submissions.tsv"
export RESUME=1
id=$(submit_job "resume_$MODEL_NAME" train.sh)
printf 'Submitted resume for %s: %s. Existing checkpoints remain in place.\n' "$MODEL_NAME" "$id"
