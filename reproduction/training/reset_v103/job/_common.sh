#!/usr/bin/env bash
set -euo pipefail
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PROJECT_DIR="${PROJECT_DIR:-/online1/linxin_group/wangmingming/AI/TandemDA_ThreeBranch_4Fold}"
CONDA_SH="${CONDA_SH:-/online1/linxin_group/wangmingming/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-ddpm}"
DATA_CONFIG="${DATA_CONFIG:-$CODE_DIR/configs/server.json}"
GPU_PARTITION="${GPU_PARTITION:-gpu_4090}"
CPU_PARTITION="${CPU_PARTITION:-intel}"
GPUS="${GPUS:-2}"
MICROBATCH="${MICROBATCH:-1}"
WORKERS="${WORKERS:-6}"
PREPARE_WORKERS="${PREPARE_WORKERS:-12}"
AUDIT_WORKERS="${AUDIT_WORKERS:-$PREPARE_WORKERS}"
for value in "$GPUS" "$PREPARE_WORKERS" "$AUDIT_WORKERS"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo 'GPUS/PREPARE_WORKERS/AUDIT_WORKERS must be positive integers' >&2; exit 2; }
done
[[ "$WORKERS" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'WORKERS must be a nonnegative integer' >&2; exit 2; }
PREPARE_CPUS="$PREPARE_WORKERS"
if (( AUDIT_WORKERS > PREPARE_CPUS )); then PREPARE_CPUS="$AUDIT_WORKERS"; fi
TRAIN_CPUS=$(( GPUS * (WORKERS + 1) ))
PRECISION="${PRECISION:-bf16}"
COMPILE="${COMPILE:-1}"
COMPILE_MODE="${COMPILE_MODE:-default}"
: "${RESET_RUN_TAG:?Set RESET_RUN_TAG to a new reset experiment name}"
RUN_ROOT="${RUN_ROOT:-$PROJECT_DIR/reset_runs/$RESET_RUN_TAG}"
CACHE_ROOT="$RUN_ROOT/cache"
MODEL_ROOT="$RUN_ROOT/models"
export CODE_DIR PROJECT_DIR CONDA_SH CONDA_ENV DATA_CONFIG RESET_RUN_TAG RUN_ROOT CACHE_ROOT MODEL_ROOT
export GPU_PARTITION CPU_PARTITION GPUS MICROBATCH WORKERS PRECISION COMPILE COMPILE_MODE
export PREPARE_WORKERS AUDIT_WORKERS PREPARE_CPUS TRAIN_CPUS

activate() {
  [[ -f "$CONDA_SH" && -f "$DATA_CONFIG" ]] || { echo 'Missing Conda/config path' >&2; exit 2; }
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
  cd "$CODE_DIR"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONUNBUFFERED=1
  export PYTHONDONTWRITEBYTECODE=1
}

gpu_check() {
  python -c 'import torch,sys; n=int(sys.argv[1]); assert torch.cuda.is_available() and torch.cuda.device_count()>=n; print(torch.__version__,torch.cuda.get_device_name(),"ranks",n)' "$GPUS"
}

train_args() {
  TRAIN_ARGS=(--config "$DATA_CONFIG" --cache "$CACHE_ROOT" --device cuda --precision "$PRECISION"
    --microbatch "$MICROBATCH" --workers "$WORKERS" --compile-mode "$COMPILE_MODE")
  if [[ "$COMPILE" == 1 ]]; then TRAIN_ARGS+=(--compile); fi
}

submit_job() {
  local label="$1" script="$2" dependency="${3:-}" gpu="${4:-0}" reply id
  local opts=(--parsable --export=ALL --chdir="$CODE_DIR" --job-name="reset_$label"
    --output="$RUN_ROOT/logs/%x-%j.out" --error="$RUN_ROOT/logs/%x-%j.err")
  [[ -z "$dependency" ]] || opts+=(--dependency="afterok:$dependency")
  if [[ "$gpu" == 1 ]]; then
    opts+=(--partition="$GPU_PARTITION" --gpus="$GPUS" --cpus-per-task="$TRAIN_CPUS")
  else
    opts+=(--partition="$CPU_PARTITION")
    if [[ "$script" == prepare.sh ]]; then opts+=(--cpus-per-task="$PREPARE_CPUS"); fi
  fi
  reply=$(sbatch "${opts[@]}" "$CODE_DIR/job/$script")
  id="${reply%%;*}"
  [[ "$id" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $reply" >&2; return 2; }
  printf '%s\t%s\t%s\n' "$label" "$id" "${dependency:--}" >> "$RUN_ROOT/submissions.tsv"
  echo "$id"
}
