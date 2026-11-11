#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --mem=120G
#SBATCH -t 06:00:00
set -euo pipefail
source "${CODE_DIR:?}/job/_common.sh"
check_paths
[[ -d "$RUN_ROOT/preflight" && ! -e "$RUN_ROOT/preflight/PASS" ]] || die 'Missing reserved output, or this preflight already completed'
[[ ! -e "$RUN_ROOT/preflight/settings.env" ]] || die 'Preflight settings already recorded; inspect the incomplete run before retrying'
settings_snapshot > "$RUN_ROOT/preflight/settings.env"
activate
check_frozen_settings
gpu_check
# Snapshot inputs to the software check; never write into the reference cache.
find tandem_reset stage1_reference -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$RUN_ROOT/preflight/package.sha256"
find job configs -type f \( -name '*.sh' -o -name '*.json' \) -print0 | sort -z | xargs -0 sha256sum >> "$RUN_ROOT/preflight/package.sha256"
sha256sum "$DATA_CONFIG" "$SCALE_SELECTION" "$CACHE_ROOT/dataset_contract.json" "$CACHE_ROOT/cache_audit.json" > "$RUN_ROOT/preflight/reference_metadata.sha256"
python -m tandem_reset.ablation_preflight --config "$DATA_CONFIG" --cache "$CACHE_ROOT" \
  --reference-run "$REFERENCE_RUN" --output "$RUN_ROOT/preflight/identity_check.json"
train_args
# --dry-run uses the original audited training/validation cache. Do NOT use
# --smoke: that switch is reserved for synthetic fixtures in the original code.
python -m tandem_reset.train "${TRAIN_ARGS[@]}" --seed 2026 --dry-run \
  --output "$RUN_ROOT/preflight/gpu_smoke_seed2026"
python - "$RUN_ROOT/preflight/gpu_smoke_seed2026" <<'PY'
import csv, json, pathlib, sys
p = pathlib.Path(sys.argv[1])
result = json.loads((p / 'dry_run.json').read_text())
assert result['status'] == 'PASS' and result['world_size'] == 1
assert result['finite_forward_backward'] and result['test_opened'] is False
assert result['precision'] == 'bf16'
with (p / 'step_losses.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 2, 'Expected exactly two optimizer updates'
assert not (p / 'best.pt').exists() and not (p / 'last.pt').exists(), 'Dry run must not create training checkpoints'
print('GPU preflight PASS: 2 optimizer updates and validation subset only.')
PY
sha256sum --check "$RUN_ROOT/preflight/package.sha256"
sha256sum --check "$RUN_ROOT/preflight/reference_metadata.sha256"
printf '%s\n' "$(date -u +%FT%TZ)" > "$RUN_ROOT/preflight/PASS"
