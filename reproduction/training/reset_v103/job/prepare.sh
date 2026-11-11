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
python check_installation.py --config "$DATA_CONFIG" --workers "$PREPARE_WORKERS" --output "$RUN_ROOT/source_precheck.json"
python -m tandem_reset.prepare --config "$DATA_CONFIG" --output "$CACHE_ROOT" --workers "$PREPARE_WORKERS"
python -m tandem_reset.audit --cache "$CACHE_ROOT" --deep --workers "$AUDIT_WORKERS"
