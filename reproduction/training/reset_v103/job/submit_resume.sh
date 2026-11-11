#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
: "${EXPERIMENT:?}" "${SEED:?}" "${MODEL_NAME:?}"
[[ -f "$MODEL_ROOT/$MODEL_NAME/last.pt" ]] || { echo 'No last.pt to resume' >&2; exit 2; }
export RESUME=1 EXPERIMENT SEED MODEL_NAME
submit_job "resume_$MODEL_NAME" train.sh '' 1
