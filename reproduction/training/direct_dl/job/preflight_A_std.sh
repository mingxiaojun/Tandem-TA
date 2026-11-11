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
train_args
: "${A_STD_PREFLIGHT_NAME:?}"
python check_installation.py --config "$DATA_CONFIG" --workers "$AUDIT_WORKERS"
python -m tandem_reset.supplement --config "$DATA_CONFIG" --run-root "$RUN_ROOT"
python -m tandem_reset.profile_model --config "$DATA_CONFIG" --cache "$CACHE_ROOT" --device cuda \
  --experiments A_std --output "$RUN_ROOT/model_profile_${A_STD_PREFLIGHT_NAME}.json"
torchrun --standalone --nnodes=1 --nproc_per_node="$GPUS" -m tandem_reset.train \
  "${TRAIN_ARGS[@]}" --experiment A_std --seed 2026 --dry-run --output "$RUN_ROOT/preflight/$A_STD_PREFLIGHT_NAME"
