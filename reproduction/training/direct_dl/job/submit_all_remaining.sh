#!/usr/bin/env bash
# Queue the remaining matrix, A_std and the one-seed training-background sensitivity.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
activate
BASE_CODE_DIR="${BASE_CODE_DIR:-$PROJECT_DIR/reset_training_v1}"
BASE_DATA_CONFIG="${BASE_DATA_CONFIG:-$BASE_CODE_DIR/configs/server.json}"
[[ -f "$BASE_CODE_DIR/job/submit_remaining.sh" && -f "$BASE_DATA_CONFIG" ]] || { echo 'Original v1.0.3 code/config is required.' >&2; exit 2; }
INSAMPLE_CODE_DIR="${INSAMPLE_CODE_DIR:-$PROJECT_DIR/reset_training_insample_v1}"
INSAMPLE_DATA_CONFIG="${INSAMPLE_DATA_CONFIG:-$INSAMPLE_CODE_DIR/configs/server.json}"
[[ -f "$INSAMPLE_CODE_DIR/job/submit_insample.sh" && -f "$INSAMPLE_DATA_CONFIG" ]] || { echo 'Upload the complete reset_training_insample_v1 supplement beside the existing code.' >&2; exit 2; }
[[ -d "$CACHE_ROOT" && -d "$MODEL_ROOT" ]] || { echo 'Reuse the existing cache/model run.' >&2; exit 2; }
submission_lock="$RUN_ROOT/.all_remaining_submission.lock"
mkdir -- "$submission_lock" || { echo 'Another all-remaining submission holds the run lock.' >&2; exit 2; }
trap 'rmdir -- "$submission_lock"' EXIT
plan=$(python inspect_submissions.py --run-root "$RUN_ROOT" --shell)
plan=${plan//$'\r'/}
mapfile -t fields <<< "$plan"
[[ ${#fields[@]} == 4 ]] || { echo 'Invalid submission plan.' >&2; exit 2; }
insample_state=$(python "$INSAMPLE_CODE_DIR/inspect_insample_submission.py" --run-root "$RUN_ROOT")
insample_state=${insample_state//$'\r'/}
[[ "$insample_state" == new || "$insample_state" == submitted || "$insample_state" == complete ]] || { echo 'Invalid B_inSample submission state.' >&2; exit 2; }
python check_installation.py
python -m tandem_reset.supplement --config "$DATA_CONFIG" --run-root "$RUN_ROOT"
if [[ "$insample_state" == new ]]; then
  python "$INSAMPLE_CODE_DIR/check_installation.py"
  (cd "$INSAMPLE_CODE_DIR"; python -m tandem_reset.insample verify-source --config "$INSAMPLE_DATA_CONFIG" --run-root "$RUN_ROOT")
fi
if [[ "${fields[0]}" == new ]]; then
  env CODE_DIR="$BASE_CODE_DIR" DATA_CONFIG="$BASE_DATA_CONFIG" \
    bash "$BASE_CODE_DIR/job/submit_remaining.sh"
else
  echo 'Original remaining matrix is already recorded; it will not be resubmitted.'
fi
if [[ -n "${fields[1]}" ]]; then
  export SEEDS="${fields[1]}" A_STD_SERIAL_FIRST=1 A_STD_FIRST_SEED_DONE="${fields[3]}"
  export A_STD_FIRST_SEED_DEPENDENCY=''
  if [[ "${fields[2]}" != '-' ]]; then A_STD_FIRST_SEED_DEPENDENCY="${fields[2]}"; fi
  bash "$CODE_DIR/job/submit_A_std.sh"
else
  echo 'All A_std seeds already have valid completion/submission records.'
fi
if [[ "$insample_state" == new ]]; then
  env CODE_DIR="$INSAMPLE_CODE_DIR" DATA_CONFIG="$INSAMPLE_DATA_CONFIG" \
    bash "$INSAMPLE_CODE_DIR/job/submit_insample.sh"
else
  echo "B_inSample already has $insample_state records; it will not be resubmitted."
fi
echo 'All remaining planned jobs are now queued or have existing records. Slurm schedules their dependencies.'
