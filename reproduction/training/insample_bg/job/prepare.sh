#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -t 2-00:00:00
set -euo pipefail
source "${CODE_DIR:?}/job/_common.sh"
activate
echo "Preparation processes=$PREPARE_WORKERS; audit processes=$AUDIT_WORKERS; allocated CPUs=${SLURM_CPUS_PER_TASK:-unknown}"
python check_installation.py
python -m tandem_reset.insample prepare --config "$DATA_CONFIG" --run-root "$RUN_ROOT" \
  --sensitivity-root "$RUN_ROOT/sensitivities/B_inSample" --workers "$PREPARE_WORKERS"
