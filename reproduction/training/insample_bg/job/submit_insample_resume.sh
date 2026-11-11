#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
activate
[[ -f "$MODEL_ROOT/B_inSample_seed2026/last.pt" ]] || { echo 'No resumable B_inSample last.pt.' >&2; exit 2; }
[[ ! -f "$MODEL_ROOT/B_inSample_seed2026/training_complete.json" ]] || { echo 'B_inSample is already complete.' >&2; exit 2; }
python check_installation.py
python -m tandem_reset.insample verify-cache --cache "$RUN_ROOT/sensitivities/B_inSample/cache"
export EXPERIMENT=B_inSample SEED=2026 MODEL_NAME=B_inSample_seed2026 RESUME=1 NO_BACKGROUND=0 CANDIDATE=0
submit_job B_inSample_resume train_insample.sh '' 1
