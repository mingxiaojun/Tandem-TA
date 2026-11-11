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
SENSITIVITY_ROOT="$RUN_ROOT/sensitivities/B_inSample"
export DATA_CONFIG="$SENSITIVITY_ROOT/config.json" CACHE_ROOT="$SENSITIVITY_ROOT/cache"
train_args
extra=()
if [[ "${RESUME:-0}" == 1 ]]; then extra+=(--resume "$MODEL_ROOT/B_inSample_seed2026/last.pt"); fi
torchrun --standalone --nnodes=1 --nproc_per_node="$GPUS" -m tandem_reset.train \
  "${TRAIN_ARGS[@]}" --experiment B_inSample --seed 2026 --output "$MODEL_ROOT/B_inSample_seed2026" "${extra[@]}"
