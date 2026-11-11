#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=120G
#SBATCH -t 06:00:00
set -euo pipefail
source "${CODE_DIR:?}/job/_common.sh"
activate
gpu_check
SENSITIVITY_ROOT="$RUN_ROOT/sensitivities/B_inSample"
export DATA_CONFIG="$SENSITIVITY_ROOT/config.json" CACHE_ROOT="$SENSITIVITY_ROOT/cache"
train_args
python check_installation.py
python -m tandem_reset.insample verify-cache --cache "$CACHE_ROOT"
python -m tandem_reset.profile_insample --config "$DATA_CONFIG" --cache "$CACHE_ROOT" \
  --device cuda --output "$SENSITIVITY_ROOT/model_profile.json"
torchrun --standalone --nnodes=1 --nproc_per_node="$GPUS" -m tandem_reset.train \
  "${TRAIN_ARGS[@]}" --experiment B_inSample --seed 2026 --dry-run --output "$SENSITIVITY_ROOT/preflight"
