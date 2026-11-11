#!/usr/bin/env bash
# Reuse retained full Stage-1 train fields; queue only one downstream sensitivity fit.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
activate
state=$(python inspect_insample_submission.py --run-root "$RUN_ROOT")
state=${state//$'\r'/}
if [[ "$state" != new ]]; then
  echo "B_inSample already has $state records; no duplicate jobs submitted."
  exit 0
fi
python check_installation.py
python -m tandem_reset.insample verify-source --config "$DATA_CONFIG" --run-root "$RUN_ROOT"
mkdir -p "$RUN_ROOT/logs"
touch "$RUN_ROOT/B_inSample_submission.started"
export EXPERIMENT=B_inSample SEED=2026 MODEL_NAME=B_inSample_seed2026 NO_BACKGROUND=0 CANDIDATE=0 RESUME=0
prepare=$(submit_job B_inSample_prepare prepare.sh '' 0)
preflight=$(submit_job B_inSample_preflight preflight_insample.sh "$prepare" 1)
job=$(submit_job B_inSample_seed2026 train_insample.sh "$preflight" 1)
printf '%s\n' "$job" > "$RUN_ROOT/B_inSample.submitted"
echo "B_inSample queued: prepare=$prepare -> preflight=$preflight -> train=$job"
