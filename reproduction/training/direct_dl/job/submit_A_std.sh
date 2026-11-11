#!/usr/bin/env bash
# Add A_std to the existing run, defaulting to the first seed only.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
activate
[[ -d "$CACHE_ROOT" && -d "$MODEL_ROOT" ]] || { echo 'Existing v1.0.3 cache and model directories are required.' >&2; exit 2; }
read -r -a requested_seeds <<< "${SEEDS:-2026}"
(( ${#requested_seeds[@]} > 0 )) || { echo 'Specify at least one seed.' >&2; exit 2; }
declare -A seen=()
for seed in "${requested_seeds[@]}"; do
  [[ "$seed" =~ ^202[678]$ && -z "${seen[$seed]:-}" ]] || { echo 'Use distinct frozen seeds: 2026, 2027, 2028.' >&2; exit 2; }
  seen[$seed]=1
  [[ ! -e "$MODEL_ROOT/A_std_seed${seed}" && ! -e "$RUN_ROOT/A_std_seed${seed}.submitted" ]] || { echo "A_std seed $seed already has an output/submission; use the resume script after inspecting it." >&2; exit 2; }
done
first_job="${A_STD_FIRST_SEED_DEPENDENCY:-}"
[[ -z "$first_job" || "$first_job" =~ ^[0-9]+$ ]] || { echo 'Invalid first-seed dependency.' >&2; exit 2; }
if [[ "${A_STD_SERIAL_FIRST:-0}" == 1 && -n "${seen[2026]:-}" && "${requested_seeds[0]}" != 2026 ]]; then
  echo 'In serial-first mode list seed2026 before the other seeds.' >&2; exit 2
fi
if [[ "${A_STD_SERIAL_FIRST:-0}" == 1 && -z "${seen[2026]:-}" && -z "$first_job" && "${A_STD_FIRST_SEED_DONE:-0}" != 1 ]]; then
  echo 'Serial-first submission requires seed2026, its existing job dependency, or verified completion.' >&2; exit 2
fi
python check_installation.py
python -m tandem_reset.supplement --config "$DATA_CONFIG" --run-root "$RUN_ROOT"
joined=$(IFS=_; echo "${requested_seeds[*]}")
export A_STD_PREFLIGHT_NAME="${A_STD_PREFLIGHT_NAME:-A_std_${joined}}"
[[ "$A_STD_PREFLIGHT_NAME" =~ ^A_std_[A-Za-z0-9_]+$ ]] || { echo 'Invalid A_STD_PREFLIGHT_NAME.' >&2; exit 2; }
[[ ! -e "$RUN_ROOT/preflight/$A_STD_PREFLIGHT_NAME" && ! -e "$RUN_ROOT/$A_STD_PREFLIGHT_NAME.preflight_submitted" ]] || { echo 'Preflight output/submission already exists. Inspect it; choose a fresh A_STD_PREFLIGHT_NAME for a retry.' >&2; exit 2; }
mkdir -p "$RUN_ROOT/logs"
export EXPERIMENT=A_std CANDIDATE=0 NO_BACKGROUND=0 RESUME=0
preflight=$(submit_job "${A_STD_PREFLIGHT_NAME}_preflight" preflight_A_std.sh '' 1)
printf '%s\n' "$preflight" > "$RUN_ROOT/$A_STD_PREFLIGHT_NAME.preflight_submitted"
for SEED in "${requested_seeds[@]}"; do
  export SEED MODEL_NAME="A_std_seed${SEED}"
  dependency="$preflight"
  if [[ "${A_STD_SERIAL_FIRST:-0}" == 1 && "$SEED" != 2026 && -n "$first_job" ]]; then dependency="$dependency:$first_job"; fi
  job=$(submit_job "$MODEL_NAME" train.sh "$dependency" 1)
  if [[ "$SEED" == 2026 ]]; then first_job="$job"; fi
  printf '%s\n' "$job" > "$RUN_ROOT/A_std_seed${SEED}.submitted"
  echo "$MODEL_NAME submitted as $job; afterok:$dependency"
done
