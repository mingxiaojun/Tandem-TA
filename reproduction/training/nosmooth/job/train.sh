#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --mem=120G
#SBATCH -t 7-00:00:00
set -euo pipefail
source "${CODE_DIR:?}/job/_common.sh"
check_paths
check_seed
require_preflight
acquire_training_lock
sha256sum --check "$RUN_ROOT/preflight/reference_metadata.sha256"
activate
check_frozen_settings
gpu_check
runtime_check
train_args
extra=()
if [[ "${RESUME:-0}" == 1 ]]; then
  [[ -f "$MODEL_ROOT/$MODEL_NAME/last.pt" && -f "$MODEL_ROOT/$MODEL_NAME/best.pt" ]] || die 'Resume requires existing last.pt and best.pt'
  [[ ! -f "$MODEL_ROOT/$MODEL_NAME/training_complete.json" ]] || die 'Training already completed; do not resume a completed model'
  extra+=(--resume "$MODEL_ROOT/$MODEL_NAME/last.pt")
elif [[ -e "$MODEL_ROOT/$MODEL_NAME" ]]; then
  die 'Output exists; use submit_resume.sh for an interrupted model'
fi
# Python runs a single process; the sampler retains effective batch size 12.
# train.py checks full model/data/code/precision/ablation/world-size identity on resume.
python -m tandem_reset.train "${TRAIN_ARGS[@]}" --seed "$SEED" \
  --output "$MODEL_ROOT/$MODEL_NAME" "${extra[@]}"
