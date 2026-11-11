#!/usr/bin/env bash
# Local shell-only tests. All sbatch/squeue calls below are test doubles.
set -euo pipefail
package=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
test_base=$(cd "${TMPDIR:-/tmp}" && pwd -P)
fixture=$(mktemp -d "$test_base/nosmooth-job-test.XXXXXXXX")
trap '[[ "$fixture" == "$test_base"/nosmooth-job-test.* && "$fixture" != "$test_base" ]] && rm -rf -- "$fixture"' EXIT
export PROJECT_DIR="$fixture/project" CODE_DIR="$package" REFERENCE_RUN="$fixture/project/reset_runs/reference"
export RUN_ROOT="$PROJECT_DIR/reset_runs/new" DATA_CONFIG="$fixture/server.json" CONDA_SH="$fixture/conda.sh"
export MOCK_STATE="$fixture" WORKERS=6 PRECISION=bf16 COMPILE=1 COMPILE_MODE=default
mkdir -p "$REFERENCE_RUN/cache" "$fixture/bin"
printf '{}' > "$REFERENCE_RUN/cache/dataset_contract.json"
printf '{}' > "$REFERENCE_RUN/cache/cache_audit.json"
printf '{"scale_km":15}' > "$REFERENCE_RUN/selected_scale.json"
printf '{}' > "$DATA_CONFIG"
printf 'conda() { [[ "$1" == activate ]]; }\n' > "$CONDA_SH"
cat > "$fixture/bin/sbatch" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
n=1000
[[ ! -f "$MOCK_STATE/counter" ]] || n=$(cat "$MOCK_STATE/counter")
n=$((n+1))
printf '%s\n' "$n" > "$MOCK_STATE/counter"
printf '%s\t%s\t%s\t%s\n' "$n" "${SEED:-none}" "${RESUME:-0}" "$*" >> "$MOCK_STATE/calls.tsv"
printf '%s|%s|%s|%s|%s|%s\n' "${SBATCH_ARRAY_INX:-unset}" "${SBATCH_GPUS_PER_TASK:-unset}" "${SBATCH_NTASKS:-unset}" \
  "${SBATCH_CLUSTERS:-unset}" "${SLURM_CLUSTERS:-unset}" "${SBATCH_ACCOUNT:-unset}" >> "$MOCK_STATE/scheduler_env.tsv"
[[ "${MOCK_FAIL_ID:-none}" != "$n" ]] || exit 1
printf '%s;mockcluster\n' "$n"
SH
cat > "$fixture/bin/squeue" <<'SH'
#!/usr/bin/env bash
printf '%s' "${MOCK_ACTIVE:-}"
SH
cat > "$fixture/bin/flock" <<'SH'
#!/usr/bin/env bash
[[ "$1" == --nonblock && "$2" == 9 ]] || exit 2
printf '%s\n' "$*" >> "$MOCK_STATE/flock_calls.txt"
exit "${MOCK_FLOCK_DENY:-0}"
SH
cat > "$fixture/bin/python" <<'SH'
#!/usr/bin/env bash
exec "${TEST_PYTHON:-python3}" "$@"
SH
chmod +x "$fixture/bin/sbatch" "$fixture/bin/squeue" "$fixture/bin/flock" "$fixture/bin/python"
export PATH="$fixture/bin:$PATH"
for script in "$package"/job/*.sh; do bash -n "$script"; done
echo 'PASS: bash syntax for all six job scripts.'
(
  unset CODE_DIR RUN_ROOT
  source "$package/job/_common.sh"
  [[ "$CODE_DIR" == "$package" && "$RUN_ROOT" == "$PROJECT_DIR/reset_runs/single15_nosmooth_20261023_v2" ]]
)
echo 'PASS: default CODE_DIR follows the installed package; default output uses the distinct v2 run directory.'
if COMPILE=0 bash "$package/job/submit.sh" --dry-run > /dev/null 2>&1; then echo 'ERROR: disabled compile accepted' >&2; exit 1; fi
if WORKERS=0 bash "$package/job/submit.sh" --dry-run > /dev/null 2>&1; then echo 'ERROR: worker-count drift accepted' >&2; exit 1; fi
(
  source "$package/job/_common.sh"
  export WORLD_SIZE=3 RANK=2 LOCAL_RANK=2
  activate
  [[ "$WORLD_SIZE" == 1 && "$RANK" == 0 && "$LOCAL_RANK" == 0 ]]
)
echo 'PASS: COMPILE=0 and WORKERS!=6 rejected; activation resets stale WORLD_SIZE/RANK/LOCAL_RANK to 1/0/0.'
bash "$package/job/submit.sh" > "$fixture/plan.txt"
[[ ! -e "$RUN_ROOT" && ! -e "$fixture/counter" ]]
echo 'PASS: default dry plan creates no RUN_ROOT and makes no sbatch call.'
export SBATCH_ARRAY_INX=0-2 SBATCH_GPUS_PER_TASK=3 SBATCH_NTASKS=3 SBATCH_CLUSTERS=other SLURM_CLUSTERS=other SBATCH_ACCOUNT=mock-account
bash "$package/job/submit.sh" --submit > "$fixture/submit.txt"
[[ $(wc -l < "$fixture/calls.tsv") -eq 4 && $(wc -l < "$RUN_ROOT/submissions.tsv") -eq 5 ]]
[[ $(grep -c -- '--gpus=1' "$fixture/calls.tsv") -eq 4 ]]
[[ $(grep -c -- '--nodes=1 --ntasks=1' "$fixture/calls.tsv") -eq 4 ]]
[[ $(grep -c -- '--dependency=afterok:1001' "$fixture/calls.tsv") -eq 3 ]]
[[ $(grep -c -F 'unset|unset|unset|unset|unset|mock-account' "$fixture/scheduler_env.tsv") -eq 4 ]]
[[ "$SBATCH_ARRAY_INX" == 0-2 && "$SBATCH_GPUS_PER_TASK" == 3 && "$SBATCH_NTASKS" == 3 && "$SBATCH_CLUSTERS" == other && "$SLURM_CLUSTERS" == other ]]
for seed in 2026 2027 2028; do grep -F $'\t'"$seed"$'\t0\t' "$fixture/calls.tsv" > /dev/null; done
echo 'PASS: one preflight plus three seeds, one GPU each, three afterok dependencies and four recorded job IDs.'
echo 'PASS: inherited Slurm array/topology/cluster switches removed only in submission child; account preserved; parent environment unchanged.'
if bash "$package/job/submit.sh" --submit > /dev/null 2>&1; then echo 'ERROR: duplicate RUN_ROOT accepted' >&2; exit 1; fi
[[ $(wc -l < "$fixture/calls.tsv") -eq 4 ]]
echo 'PASS: existing RUN_ROOT rejected without additional submission.'
mkdir "$RUN_ROOT/models/S_noSmooth_seed2026"
touch "$RUN_ROOT/models/S_noSmooth_seed2026/last.pt" "$RUN_ROOT/models/S_noSmooth_seed2026/best.pt" "$RUN_ROOT/preflight/PASS"
(cd "$package" && sha256sum job/train.sh) > "$RUN_ROOT/preflight/package.sha256"
(
  source "$package/job/_common.sh"
  check_paths
  settings_snapshot
) > "$RUN_ROOT/preflight/settings.env"
printf '{"replacement":true}' > "$fixture/replacement.json"
if DATA_CONFIG="$fixture/replacement.json" bash "$package/job/submit_resume.sh" --seed 2026 --submit > /dev/null 2>&1; then echo 'ERROR: preflight config binding bypassed' >&2; exit 1; fi
if (
  source "$package/job/_common.sh"
  check_paths
  CACHE_ROOT="$fixture/changed_cache"
  check_frozen_settings
) > /dev/null 2>&1; then echo 'ERROR: preflight cache binding bypassed' >&2; exit 1; fi
if (
  source "$package/job/_common.sh"
  check_paths
  SCALE_SELECTION="$fixture/changed_selection.json"
  check_frozen_settings
) > /dev/null 2>&1; then echo 'ERROR: preflight scale-receipt binding bypassed' >&2; exit 1; fi
echo 'PASS: replacement config, cache and scale-selection paths fail frozen-settings checks.'
if SEED=2027 RESUME=0 MOCK_FLOCK_DENY=1 bash "$package/job/train.sh" > /dev/null 2>&1; then echo 'ERROR: conflicting same-seed lock accepted' >&2; exit 1; fi
[[ $(wc -l < "$fixture/flock_calls.txt") -eq 1 && ! -e "$RUN_ROOT/models/S_noSmooth_seed2027" ]]
echo 'PASS: train.sh invokes a nonblocking seed lock and stops before model output on conflict (flock test double).'
mkdir "$fixture/mock_torch"
cat > "$fixture/mock_torch/torch.py" <<'PY'
import os
__version__ = os.environ.get('MOCK_TORCH_VERSION', 'mock-torch')
class version:
    cuda = os.environ.get('MOCK_CUDA_VERSION', 'mock-cuda')
class cuda:
    @staticmethod
    def is_available(): return True
    @staticmethod
    def device_count(): return 1
    @staticmethod
    def is_bf16_supported(): return True
    @staticmethod
    def get_device_name(): return os.environ.get('MOCK_GPU_NAME', 'Mock GPU')
PY
mock_torch_path="$fixture/mock_torch"
if [[ "$OSTYPE" == msys* ]]; then mock_torch_path=$(cygpath -m "$mock_torch_path"); fi
cat > "$RUN_ROOT/preflight/identity_check.json" <<'JSON'
{"status":"PASS","baselines":[
{"seed":2026,"environment_matches_baseline":{"torch_version":"mock-torch","cuda_version":"mock-cuda","gpu_name":"Mock GPU"}},
{"seed":2027,"environment_matches_baseline":{"torch_version":"mock-torch","cuda_version":"mock-cuda","gpu_name":"Mock GPU"}},
{"seed":2028,"environment_matches_baseline":{"torch_version":"mock-torch","cuda_version":"mock-cuda","gpu_name":"Mock GPU"}}]}
JSON
sha256sum "$DATA_CONFIG" "$REFERENCE_RUN/selected_scale.json" "$REFERENCE_RUN/cache/dataset_contract.json" "$REFERENCE_RUN/cache/cache_audit.json" > "$RUN_ROOT/preflight/reference_metadata.sha256"
for runtime_seed in 2026 2027 2028; do
  (
    source "$package/job/_common.sh"
    check_paths
    SEED="$runtime_seed"
    PYTHONPATH="$mock_torch_path" runtime_check
  ) > "$fixture/runtime_match_$runtime_seed.log"
done
echo 'PASS: exact torch/CUDA/GPU matches accepted for each of three seed receipts (simulated torch module; no GPU accessed).'
for runtime_variable in MOCK_TORCH_VERSION MOCK_CUDA_VERSION MOCK_GPU_NAME; do
  if env "$runtime_variable=changed" PYTHONPATH="$mock_torch_path" SEED=2027 RESUME=0 \
      bash "$package/job/train.sh" > "$fixture/runtime_mismatch.log" 2>&1; then
    echo "ERROR: runtime drift accepted: $runtime_variable" >&2; exit 1
  fi
  grep -F 'Runtime differs from preflight/baseline for seed 2027' "$fixture/runtime_mismatch.log" > /dev/null
  [[ ! -e "$RUN_ROOT/models/S_noSmooth_seed2027" ]]
done
echo 'PASS: train.sh rejects torch, CUDA and GPU-name changes individually before creating model output (simulated runtime).'
export MOCK_ACTIVE=1002
if bash "$package/job/submit_resume.sh" --seed 2026 --submit > /dev/null 2>&1; then echo 'ERROR: active-job duplicate accepted' >&2; exit 1; fi
[[ $(wc -l < "$fixture/calls.tsv") -eq 4 ]]
echo 'PASS: resume refused while an earlier job is pending/running.'
unset MOCK_ACTIVE
bash "$package/job/submit_resume.sh" --seed 2026 --submit > "$fixture/resume.txt"
[[ $(wc -l < "$fixture/calls.tsv") -eq 5 ]]
grep -F $'\t2026\t1\t' "$fixture/calls.tsv" > /dev/null
echo 'PASS: inactive interrupted run resumes with the same seed, directory and RESUME=1.'
touch "$RUN_ROOT/models/S_noSmooth_seed2026/training_complete.json"
if bash "$package/job/submit_resume.sh" --seed 2026 --submit > /dev/null 2>&1; then echo 'ERROR: completed run accepted' >&2; exit 1; fi
echo 'PASS: completed training cannot be resumed.'
export RUN_ROOT="$PROJECT_DIR/reset_runs/partial" MOCK_FAIL_ID=1007
if bash "$package/job/submit.sh" --submit > /dev/null 2>&1; then echo 'ERROR: partial failure not propagated' >&2; exit 1; fi
grep -F $'S_noSmooth_seed2026\tFAILED\t1006' "$RUN_ROOT/submissions.tsv" > /dev/null
[[ -f "$RUN_ROOT/sbatch_responses.tsv" ]]
echo 'PASS: partial sbatch failure propagates and preserves prior job ID and failure receipt.'
export RUN_ROOT="$REFERENCE_RUN/unsafe"
if bash "$package/job/submit.sh" --submit > /dev/null 2>&1; then echo 'ERROR: nested reference output accepted' >&2; exit 1; fi
[[ ! -e "$RUN_ROOT" ]]
echo 'PASS: output nested inside the original reference run is rejected without creating a directory.'
if REFERENCE_RUN="$PROJECT_DIR/reset_runs/./reference" RUN_ROOT="$PROJECT_DIR/reset_runs/reference/alias_escape" \
    bash "$package/job/submit.sh" --submit > /dev/null 2>&1; then echo 'ERROR: /./ reference alias accepted' >&2; exit 1; fi
if RUN_ROOT="$PROJECT_DIR/reset_runs/nonexistent/../reference/dotdot_escape" \
    bash "$package/job/submit.sh" --submit > /dev/null 2>&1; then echo 'ERROR: .. output alias accepted' >&2; exit 1; fi
[[ ! -e "$REFERENCE_RUN/alias_escape" && ! -e "$REFERENCE_RUN/dotdot_escape" ]]
echo 'PASS: /./ and .. aliases into the original reference run are resolved and rejected.'
if MSYS=winsymlinks:nativestrict ln -s "$REFERENCE_RUN" "$PROJECT_DIR/reset_runs/reference_link" 2>/dev/null && [[ -L "$PROJECT_DIR/reset_runs/reference_link" ]]; then
  if RUN_ROOT="$PROJECT_DIR/reset_runs/reference_link/symlink_escape" bash "$package/job/submit.sh" --submit > /dev/null 2>&1; then echo 'ERROR: symbolic-link output alias accepted' >&2; exit 1; fi
  [[ ! -e "$REFERENCE_RUN/symlink_escape" ]]
  echo 'PASS: symbolic-link alias into the original reference run is rejected.'
else
  echo 'SKIP: native symlink creation unavailable on this host; /./ and .. canonical-path tests passed.'
fi
echo 'All shell/mock checks passed; real GPU preflight remains a server-side step.'
