#!/usr/bin/env bash
# Independent Single15 ablation jobs. This file does not create directories.
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-/online1/linxin_group/wangmingming/AI/TandemDA_ThreeBranch_4Fold}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}"
REFERENCE_RUN="${REFERENCE_RUN:-$PROJECT_DIR/reset_runs/grs_reset_parallel_20261007_v103}"
CACHE_ROOT="$REFERENCE_RUN/cache"
SCALE_SELECTION="$REFERENCE_RUN/selected_scale.json"
RUN_ROOT="${RUN_ROOT:-$PROJECT_DIR/reset_runs/single15_nosmooth_20261023_v2}"
MODEL_ROOT="$RUN_ROOT/models"
CONDA_SH="${CONDA_SH:-/online1/linxin_group/wangmingming/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-ddpm}"
DATA_CONFIG="${DATA_CONFIG:-$CODE_DIR/configs/server.json}"
GPU_PARTITION="${GPU_PARTITION:-gpu_4090}"
WORKERS="${WORKERS:-6}"
PRECISION="${PRECISION:-bf16}"
COMPILE="${COMPILE:-1}"
COMPILE_MODE="${COMPILE_MODE:-default}"
# One independent GPU per seed; GlobalBatchSampler accumulates 12 microbatches.
GPUS=1
MICROBATCH=1
[[ "$WORKERS" == 6 ]] || { echo 'Keep WORKERS=6 to match the original training configuration' >&2; exit 2; }
[[ "$PRECISION" == bf16 && "$COMPILE" == 1 && "$COMPILE_MODE" == default ]] || {
  echo 'Keep PRECISION=bf16, COMPILE=1 and COMPILE_MODE=default to match the original model' >&2; exit 2;
}
TRAIN_CPUS=$((WORKERS + 1))
export PROJECT_DIR CODE_DIR REFERENCE_RUN CACHE_ROOT SCALE_SELECTION RUN_ROOT MODEL_ROOT
export CONDA_SH CONDA_ENV DATA_CONFIG GPU_PARTITION WORKERS PRECISION COMPILE COMPILE_MODE GPUS MICROBATCH TRAIN_CPUS

die() { echo "ERROR: $*" >&2; exit 2; }

check_paths() {
  command -v realpath >/dev/null || die 'realpath is required for output-path protection'
  local name reset_base child
  for name in PROJECT_DIR CODE_DIR REFERENCE_RUN RUN_ROOT DATA_CONFIG CONDA_SH; do
    printf -v "$name" '%s' "$(realpath -m -- "${!name}")"
  done
  reset_base=$(realpath -m -- "$PROJECT_DIR/reset_runs")
  CACHE_ROOT=$(realpath -m -- "$REFERENCE_RUN/cache")
  SCALE_SELECTION=$(realpath -m -- "$REFERENCE_RUN/selected_scale.json")
  MODEL_ROOT="$RUN_ROOT/models"
  [[ "$RUN_ROOT" == "$reset_base/"* ]] || die 'Resolved RUN_ROOT must be a child of PROJECT_DIR/reset_runs'
  [[ "$RUN_ROOT" != "$REFERENCE_RUN" && "$RUN_ROOT" != "$REFERENCE_RUN/"* && "$REFERENCE_RUN" != "$RUN_ROOT/"* ]] ||
    die 'Resolved RUN_ROOT must be separate from the original reference run and its ancestors/descendants'
  [[ "$RUN_ROOT" != "$CACHE_ROOT" && "$RUN_ROOT" != "$CACHE_ROOT/"* && "$CACHE_ROOT" != "$RUN_ROOT/"* ]] ||
    die 'Resolved RUN_ROOT must be separate from the original cache, including a relocated cache'
  for name in logs preflight models locks; do
    child=$(realpath -m -- "$RUN_ROOT/$name")
    [[ "$child" == "$RUN_ROOT/$name" ]] || die "Output subdirectory $name must not be a symbolic-link alias"
  done
  [[ -d "$CODE_DIR/tandem_reset" && -f "$DATA_CONFIG" && -f "$CONDA_SH" ]] || die 'Missing code, data config or Conda activation script'
  [[ -d "$CACHE_ROOT" && -f "$CACHE_ROOT/dataset_contract.json" && -f "$CACHE_ROOT/cache_audit.json" ]] || die 'Missing original audited cache'
  [[ -f "$SCALE_SELECTION" ]] || die 'Missing original selected_scale.json'
  export PROJECT_DIR CODE_DIR REFERENCE_RUN RUN_ROOT CACHE_ROOT SCALE_SELECTION MODEL_ROOT DATA_CONFIG CONDA_SH
}

activate() {
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
  cd "$CODE_DIR"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
  export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  # Do not inherit ranks from a previous interactive torchrun session.
  export WORLD_SIZE=1 RANK=0 LOCAL_RANK=0
}

gpu_check() {
  python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1, "Exactly one visible GPU is required per seed"; assert torch.cuda.is_bf16_supported(), "BF16 is required"; print(torch.__version__, torch.cuda.get_device_name(), "one GPU per seed")'
}

runtime_check() {
  python - "$RUN_ROOT/preflight/identity_check.json" "$SEED" <<'PY'
import json, pathlib, sys
import torch

receipt = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
seed = int(sys.argv[2])
if receipt.get('status') != 'PASS':
    raise SystemExit('Missing successful environment preflight receipt')
rows = receipt.get('baselines', [])
if len(rows) != 3 or {row.get('seed') for row in rows} != {2026, 2027, 2028}:
    raise SystemExit('Preflight must identify all three original seeds exactly once')
expected = next(row for row in rows if row['seed'] == seed).get('environment_matches_baseline', {})
current = {'torch_version': str(torch.__version__), 'cuda_version': torch.version.cuda,
           'gpu_name': torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}
for key, value in current.items():
    if not isinstance(expected.get(key), str) or not expected[key] or expected[key] != value:
        raise SystemExit(f'Runtime differs from preflight/baseline for seed {seed}: '
                         f'{key}={value!r}, expected {expected.get(key)!r}; training refused')
print({'runtime_environment': 'PASS', 'seed': seed, **current}, flush=True)
PY
}

train_args() {
  TRAIN_ARGS=(--config "$DATA_CONFIG" --cache "$CACHE_ROOT" --device cuda --precision "$PRECISION"
    --microbatch 1 --workers "$WORKERS" --compile-mode "$COMPILE_MODE"
    --experiment S --single-scale 15 --scale-selection "$SCALE_SELECTION"
    --observation-ablation zero_single15)
  if [[ "$COMPILE" == 1 ]]; then TRAIN_ARGS+=(--compile); fi
}

check_seed() {
  case "${SEED:-}" in 2026|2027|2028) ;; *) die 'SEED must be 2026, 2027 or 2028' ;; esac
  MODEL_NAME="S_noSmooth_seed$SEED"
  [[ "$(realpath -m -- "$MODEL_ROOT/$MODEL_NAME")" == "$MODEL_ROOT/$MODEL_NAME" ]] || die 'The model output must not be a symbolic-link alias'
  export SEED MODEL_NAME
}

settings_snapshot() {
  local name
  for name in PROJECT_DIR CODE_DIR REFERENCE_RUN CACHE_ROOT SCALE_SELECTION RUN_ROOT MODEL_ROOT DATA_CONFIG \
      CONDA_SH CONDA_ENV GPU_PARTITION WORKERS PRECISION COMPILE COMPILE_MODE GPUS MICROBATCH TRAIN_CPUS; do
    printf '%s=%q\n' "$name" "${!name}"
  done
}

check_frozen_settings() {
  [[ -f "$RUN_ROOT/preflight/settings.env" ]] || die 'Missing preflight settings receipt'
  cmp -s <(settings_snapshot) "$RUN_ROOT/preflight/settings.env" || die 'Runtime settings differ from the successful preflight; use the original settings'
}

require_preflight() {
  [[ -f "$RUN_ROOT/preflight/PASS" ]] || die 'The GPU preflight has not passed'
  check_frozen_settings
  # The manifest also covers submission scripts/configuration, independently of
  # the module-only code hash used by train.py for resume identity checking.
  (cd "$CODE_DIR" && sha256sum --check "$RUN_ROOT/preflight/package.sha256") || die 'Code/config changed after preflight'
}

acquire_training_lock() {
  command -v flock >/dev/null || die 'flock is required to prevent concurrent writes for the same seed'
  [[ -d "$RUN_ROOT/locks" ]] || die 'Missing reserved locks directory'
  [[ ! -L "$RUN_ROOT/locks/$MODEL_NAME.lock" ]] || die 'The seed lock must not be a symbolic link'
  exec 9>"$RUN_ROOT/locks/$MODEL_NAME.lock"
  flock --nonblock 9 || die "Another process is already using the output for $MODEL_NAME"
  # Descriptor 9 remains open for the entire script and training subprocess.
  # The OS releases the lock on process exit, including termination by a signal.
}

submit_job() {
  local label="$1" script="$2" dependency="${3:-}" reply id
  local opts=(--parsable --export=ALL --chdir="$CODE_DIR" --job-name="nosmooth_$label"
    --partition="$GPU_PARTITION" --nodes=1 --ntasks=1 --gpus=1 --cpus-per-task="$TRAIN_CPUS"
    --output="$RUN_ROOT/logs/%x-%j.out" --error="$RUN_ROOT/logs/%x-%j.err")
  [[ -z "$dependency" ]] || opts+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes)
  # Preserve each raw response before parsing. A partial submission never
  # triggers deletion, cancellation or replacement of already submitted jobs.
  if ! reply=$(
    # sbatch environment options override #SBATCH lines. Keep only optional
    # account/QoS/reservation routing; remove inherited arrays, topology and
    # cluster switches in this child process, without changing the caller.
    for name in "${!SBATCH_@}"; do
      case "$name" in SBATCH_ACCOUNT|SBATCH_QOS|SBATCH_RESERVATION) ;; *) unset "$name" ;; esac
    done
    unset SLURM_CLUSTERS
    for name in "${!SLURM_ARRAY_@}"; do unset "$name"; done
    sbatch "${opts[@]}" "$CODE_DIR/job/$script" 2>>"$RUN_ROOT/submission_errors.log"
  ); then
    printf '%s\t%s\tFAILED\t%s\n' "$(date -u +%FT%TZ)" "$label" "${dependency:--}" >> "$RUN_ROOT/submissions.tsv"
    echo "sbatch failed for $label; see $RUN_ROOT/submission_errors.log" >&2
    return 1
  fi
  printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$label" "$reply" >> "$RUN_ROOT/sbatch_responses.tsv"
  id="${reply%%;*}"
  [[ "$id" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response; raw response retained: $reply" >&2; return 2; }
  printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$label" "$id" "${dependency:--}" >> "$RUN_ROOT/submissions.tsv"
  printf '%s\n' "$id"
}

print_plan() {
  printf 'Code: %s\nRead-only reference: %s\nRead-only cache: %s\nSelected scale receipt: %s\nNew output: %s\n' \
    "$CODE_DIR" "$REFERENCE_RUN" "$CACHE_ROOT" "$SCALE_SELECTION" "$RUN_ROOT"
  printf 'Preflight: one GPU, identity/data checks + 2 optimizer updates + 1 validation batch.\n'
  printf 'Training afterok preflight: seeds 2026, 2027, 2028; ONE GPU EACH (up to three GPUs simultaneously).\n'
  printf 'Settings: partition=%s workers=%s microbatch=1 effective_batch=12 precision=%s compile=%s mode=%s\n' \
    "$GPU_PARTITION" "$WORKERS" "$PRECISION" "$COMPILE" "$COMPILE_MODE"
  printf 'Ablation: standardized 15 km smooth innovation channel fixed to zero; remaining inputs retained.\n'
}
