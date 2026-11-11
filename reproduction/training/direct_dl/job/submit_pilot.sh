#!/usr/bin/env bash
# Submit preparation, GPU checks and the first paired A/B seed only.
set -euo pipefail
export RESET_RUN_TAG="${RESET_RUN_TAG:-reset_v1_$(date +%Y%m%d_%H%M%S)}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
[[ ! -e "$RUN_ROOT" ]] || { echo 'Use a new RESET_RUN_TAG; existing runs are never replaced.' >&2; exit 2; }
command -v sbatch >/dev/null
mkdir -p "$RUN_ROOT/logs" "$MODEL_ROOT"
printf 'step\tjob_id\tdepends_on\n' > "$RUN_ROOT/submissions.tsv"
prep=$(submit_job prepare prepare.sh '' 0)
check=$(submit_job preflight preflight.sh "$prep" 1)
export SEED=2026 CANDIDATE=0 NO_BACKGROUND=0 RESUME=0
for EXPERIMENT in A_eq B; do
  export EXPERIMENT MODEL_NAME="${EXPERIMENT}_seed2026"
  job=$(submit_job "$MODEL_NAME" train.sh "$check" 1)
  echo "$MODEL_NAME: $job"
done
echo "RESET_RUN_TAG=$RESET_RUN_TAG"
echo 'Training only. Inspect the two completed pilot runs before submitting the remaining matrix.'
