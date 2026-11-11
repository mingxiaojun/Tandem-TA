#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 00:30:00
set -euo pipefail
source "${CODE_DIR:?}/job/_common.sh"
activate
python -m tandem_reset.select_scale --runs "$MODEL_ROOT" --cache "$CACHE_ROOT" --output "$RUN_ROOT/selected_scale.json"
