#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=300G
#SBATCH -t 7-00:00:00
set -euo pipefail
source "${CODE_DIR:?}/job/_common.sh"
activate
gpu_check
train_args
: "${EXPERIMENT:?}" "${SEED:?}" "${MODEL_NAME:?}"
extra=()
if [[ "$EXPERIMENT" == S || "$EXPERIMENT" == F ]]; then
  if [[ "${CANDIDATE:-0}" == 1 ]]; then
    extra+=(--single-scale "${SINGLE_SCALE:?}" --single-scale-candidate)
  else
    SINGLE_SCALE=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["scale_km"])' "$RUN_ROOT/selected_scale.json")
    extra+=(--single-scale "$SINGLE_SCALE" --scale-selection "$RUN_ROOT/selected_scale.json")
  fi
fi
if [[ "${NO_BACKGROUND:-0}" == 1 ]]; then extra+=(--no-background); fi
if [[ "${RESUME:-0}" == 1 ]]; then extra+=(--resume "$MODEL_ROOT/$MODEL_NAME/last.pt"); fi
torchrun --standalone --nnodes=1 --nproc_per_node="$GPUS" -m tandem_reset.train \
  "${TRAIN_ARGS[@]}" --experiment "$EXPERIMENT" --seed "$SEED" --output "$MODEL_ROOT/$MODEL_NAME" "${extra[@]}"
