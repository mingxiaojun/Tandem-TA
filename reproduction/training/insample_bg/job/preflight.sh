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
python -m tandem_reset.profile_model --config "$DATA_CONFIG" --cache "$CACHE_ROOT" --device cuda --output "$RUN_ROOT/model_profile.json"
for experiment in A_eq B; do
  torchrun --standalone --nnodes=1 --nproc_per_node="$GPUS" -m tandem_reset.train \
    "${TRAIN_ARGS[@]}" --experiment "$experiment" --seed 2026 --dry-run --output "$RUN_ROOT/preflight/$experiment"
done
