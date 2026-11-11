#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-/online1/linxin_group/wangmingming/AI/TandemDA_ThreeBranch_4Fold}"
RUN_TAG="${RUN_TAG:?Set RUN_TAG to the completed run tag}"
export PROJECT_DIR RUN_TAG
source "$PROJECT_DIR/job/_common.sh"
command -v sbatch >/dev/null || { echo 'sbatch unavailable' >&2; exit 2; }
require_file "$PROJECT_DIR/paper_analysis/job/08_build_paper_analysis_cache.sh"
mkdir -p "$PROJECT_DIR/logs" "$WORKFLOW_ROOT"

reply=$(sbatch --parsable \
  --export="ALL,PROJECT_DIR=$PROJECT_DIR,RUN_TAG=$RUN_TAG" \
  --chdir="$PROJECT_DIR" \
  "$PROJECT_DIR/paper_analysis/job/08_build_paper_analysis_cache.sh")
job_id="${reply%%;*}"
[[ "$job_id" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $reply" >&2; exit 2; }
receipt="$WORKFLOW_ROOT/paper_analysis_v1/submitted_job.txt"
mkdir -p "$(dirname "$receipt")"
printf 'job_id=%s\nrun_tag=%s\nsubmitted_at=%s\n' "$job_id" "$RUN_TAG" "$(date -Is)" > "$receipt"
echo "Submitted paper-analysis cache job: $job_id"
echo "Output: $WORKFLOW_ROOT/paper_analysis_v1"
echo "Receipt: $receipt"
