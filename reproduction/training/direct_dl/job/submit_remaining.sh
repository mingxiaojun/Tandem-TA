#!/usr/bin/env bash
# Continue the frozen 21-fit design after both first-seed pilot runs complete.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
activate
python -m tandem_reset.workflow verify-pilot --run-root "$RUN_ROOT"
[[ ! -e "$RUN_ROOT/remaining_submission.started" ]] || { echo 'Remaining matrix already submitted.' >&2; exit 2; }
touch "$RUN_ROOT/remaining_submission.started"
export SEED=2026 EXPERIMENT=S CANDIDATE=1 NO_BACKGROUND=0 RESUME=0
scale_dependencies=()
for SINGLE_SCALE in 5 15 30 50 100; do
  export SINGLE_SCALE MODEL_NAME="S_scale${SINGLE_SCALE}_seed2026"
  scale_dependencies+=("$(submit_job "$MODEL_NAME" train.sh '' 1)")
done
dependency=$(IFS=:; echo "${scale_dependencies[*]}")
selection=$(submit_job select_scale select_scale.sh "$dependency" 0)
export CANDIDATE=0
export EXPERIMENT=D MODEL_NAME=D_seed2026
submit_job "$MODEL_NAME" train.sh '' 1
export EXPERIMENT=F MODEL_NAME=F_seed2026
submit_job "$MODEL_NAME" train.sh "$selection" 1
export NO_BACKGROUND=1
for EXPERIMENT in A_eq B; do
  export EXPERIMENT MODEL_NAME="${EXPERIMENT}_noBG_seed2026"
  submit_job "$MODEL_NAME" train.sh '' 1
done
export NO_BACKGROUND=0
for SEED in 2027 2028; do
  export SEED
  for EXPERIMENT in A_eq B D S F; do
    export EXPERIMENT MODEL_NAME="${EXPERIMENT}_seed${SEED}"
    dep=''; if [[ "$EXPERIMENT" == S || "$EXPERIMENT" == F ]]; then dep="$selection"; fi
    submit_job "$MODEL_NAME" train.sh "$dep" 1
  done
done
echo 'Remaining training matrix submitted. S/2026 uses the chosen scale-candidate checkpoint.'
