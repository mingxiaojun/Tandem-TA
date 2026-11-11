# Training and the Stage 1–Stage 2 connection

The repository preserves four original training releases under
`reproduction/training/`. Their scientific code, frozen station roles, protocol
files, and provenance references are retained byte for byte. The public method
names map to the original command-line identifiers as follows.

| Paper method | Core directory | Original training arguments |
| --- | --- | --- |
| Single15 | `reset_v103` | `--experiment S --single-scale 15` |
| FiveScale | `reset_v103` | `--experiment B` |
| Direct-DL | `direct_dl` | `--experiment A_std` |
| NoTerrain | `reset_v103` | `--experiment D` |
| Single15-NoTerrain | `reset_v103` | `--experiment F --single-scale 15` |
| NoBGReg | `reset_v103` | `--experiment B --no-background --seed 2026` |
| InSampleBG | `insample_bg` | `--experiment B_inSample --seed 2026` |
| Single15-NoSmooth | `nosmooth` | `--experiment S --single-scale 15 --observation-ablation zero_single15` |

The original packages use internal historical identifiers in code and metadata.
Those identifiers are not additional methods recommended for the current paper.
In particular, the expanded historical pilot is not Direct-DL; Direct-DL uses
`A_std` with the unexpanded analysis-network backbone.

## External inputs and path configuration

Training requires the prepared common-grid GFS/HRRR arrays and their manifests,
the terrain array, the GHCNh station-contract files, and the Stage 1 statistics
and background sources. Checkpoints, production caches, and source observations
are external assets; they are not included in this code repository.

Each original core accepts a JSON file with these keys:

```text
project_root
dataset_root
station_root
background_root
stage1_stats
terrain_npy
stage1_best
path_map
```

The first four keys identify directories; the next three identify files.
`path_map` explicitly relocates prefixes stored in original manifests. It does
not perform a filename-only search or authorize changing arrays, station roles,
fold membership, or numerical statistics. The portable launcher can generate a
relocated data configuration:

```bash
python tools/tandem_ta.py configure --paths /external/paths.local.json --dry-run
python tools/tandem_ta.py configure --paths /external/paths.local.json
```

Its dry run displays configuration only. It does not prepare data or train a
model. Set a new work directory outside the original data and result locations.
The commands below use symbolic absolute paths that must be replaced by the
corresponding external assets.

## Stage 1: full fit, temporal cross-fitting, and backgrounds

The first-stage implementation is in
`reproduction/training/reset_v103/stage1_reference/`. Run the following commands
from that directory so its original local imports resolve correctly.

Create the four temporal fold manifests from the prepared common-grid manifest:

```bash
python prepare_folds.py \
  --source-manifest /external/common-grid/manifest.csv \
  --out-root /new-work/stage1/fold_plan \
  --embargo-hours 24 --val-fraction 0.10
```

For the paper's frozen evaluation, use the preserved fold references and verify
their membership rather than drawing a new split. If Stage 1 is retrained for a
new experiment, all downstream backgrounds and statistics must be regenerated
and assigned new provenance; new weights cannot be relabeled as the original
frozen source.

The monthly correction-magnitude thresholds for a fold use only its fitting
records:

```bash
python compute_fold_physics_stats.py \
  --dataset-root /external/common-grid \
  --manifest-csv /new-work/stage1/fold_plan/F1/manifest_train.csv \
  --out-json /new-work/stage1/F1/physics_loss_stats.json
```

The following illustrates the original full-fit training interface. The paper's
recorded Stage 1 execution used two GPUs, a per-GPU microbatch of one and eight
accumulation steps, giving an effective batch size of 16, with seed 2026,
BF16, and `torch.compile` in `default` mode.

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 train_stage1.py \
  --dataset-root /external/common-grid \
  --terrain-index-npy /external/terrain/glo30_terrain_indices_common_grid.npy \
  --stats-json /external/stage1/biasnet_normalization_stats.json \
  --physics-stats-json /external/stage1/physics_loss_stats.json \
  --out-dir /new-work/stage1/full \
  --batch-size 1 --grad-accum-steps 8 --num-workers 6 \
  --seed 2026 --device cuda --amp-dtype bf16 \
  --compile --compile-mode default \
  --target-sign hrrr_minus_gfs --time-feature-mode spatial
```

For a fold fit, additionally pass `--manifest-root` for that fold and use its own
training-only normalization and physics statistics. `--compute-stats` requests
the training-normalization calculation. It must not reuse statistics fitted to
the fold's held-out records.

Generate first-stage background fields with the corresponding fit and statistics:

```bash
python infer_stage1.py \
  --checkpoint /external/stage1/full/best.pt \
  --dataset-root /external/common-grid \
  --terrain-index-npy /external/terrain/glo30_terrain_indices_common_grid.npy \
  --stats-json /external/stage1/biasnet_normalization_stats.json \
  --output-root /new-work/stage1/full/inference --device cuda --splits train,val
```

The inference script defaults to training/validation splits. Test-field
generation is a separate, explicit action after model selection is fixed.
After full-fit and fold-specific inference, assemble the background manifests:

```bash
python assemble_backgrounds.py \
  --full-root /new-work/stage1/full/inference \
  --folds-root /new-work/stage1/folds \
  --out-root /new-work/stage1/backgrounds
```

The `hybrid` output uses out-of-fold backgrounds for training and the full-fit
background for validation and testing. The assembly script also accepts repeated
`--path-map SERVER=LOCAL` arguments for explicit manifest relocation.

## Stage 2: prepare, audit, fit, and select a scale

Use `reproduction/training/reset_v103/` as the working directory for the base
two-stage configurations. The following commands prepare and audit a new cache;
they do not evaluate the final holdout set.

```bash
python -m tandem_reset.prepare \
  --config /external/work/configs/data.json \
  --output /new-work/cache/reset_v103 --workers 1
python -m tandem_reset.audit \
  --cache /new-work/cache/reset_v103 --deep --workers 1
```

Cache preparation expects valid source arrays and Stage 1 provenance; it is not
a downloader. The original cache contains raw-GFS and corrected-background
representations with the same observation partitions. Do not modify its source
contract or pass marker to accept a different dataset.

For example, train FiveScale using the original analysis-network interface:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  -m tandem_reset.train \
  --config /external/work/configs/data.json \
  --cache /new-work/cache/reset_v103 \
  --output /new-work/runs/FiveScale_seed2026 \
  --experiment B --seed 2026 --device cuda \
  --precision bf16 --compile --compile-mode default \
  --microbatch 1 --workers 6
```

The effective analysis-network batch size is 12. Final fitting uses seeds 2026,
2027, and 2028 unless the table above specifies the single-seed control. Use
separate output directories. The default training precision is BF16; compilation
requires the explicit `--compile` switch. A portable launch plan is not evidence
that the original CUDA, distributed, or compilation settings have been validated
on a new machine.

The original scale-selection procedure first fits the five seed-2026 `S`
candidates. For each scale in 5, 15, 30, 50, and 100 km, replace the FiveScale
arguments by:

```text
--experiment S --seed 2026 --single-scale SCALE --single-scale-candidate
```

Name those candidate directories `S_scale5_seed2026`, `S_scale15_seed2026`, and so
on beneath a common model directory. Select using only validation query-station
RMSE:

```bash
python -m tandem_reset.select_scale \
  --runs /new-work/runs/scale_candidates \
  --cache /new-work/cache/reset_v103 \
  --output /new-work/selected_scale.json
```

Production Single15 and Single15-NoTerrain fits then use `--single-scale 15
--scale-selection /new-work/selected_scale.json`; they do not use
`--single-scale-candidate`. The selected seed-2026 candidate is reused as that
seed's Single15 model rather than fitted again.

## Controls with dedicated source checks

### Direct-DL

Run from `reproduction/training/direct_dl/` with `--experiment A_std`. Its
analysis network uses the unexpanded backbone, raw GFS as the background, and
the same five innovation smoothing scales as FiveScale.

The preserved historical release has an additional source gate:

Use an independent, writable copy of the reference run at
`/new-work/reference-run-copy`, preserving the original cache/model/preflight
layout and immutable file bytes. Keep the unique original run read-only.
`supplement` writes `A_std_source_verification.json` into its `--run-root`, so
that argument must not point to the only original archive. Subsequent Direct-DL
training must use the copied run's `cache` directory and the matching source and
CUDA preflight receipts in that run. Do not hard-link receipts that are rewritten
back to the original archive.

```bash
python -m tandem_reset.supplement \
  --config /external/work/configs/data.json \
  --run-root /new-work/reference-run-copy
```

This command verifies the original base-code and cache identity, historical
paired-pilot records, and execution policy. **The gate is also checked by
`tandem_reset.train`; it is not only a scheduler precheck.** A bare production
`train --experiment A_std` cannot replace those records. Exact historical replay
therefore requires the original companion metadata and matching preflight.
Do not fabricate a receipt, change code hashes, or use `--smoke` with real data
to bypass it. A different public retraining protocol would need its own explicit
provenance and validation rather than pretending to be the old production run.

This historical training gate is not required by `infer_local`: existing
Direct-DL weights can be used with the matching frozen core, checkpoint
metadata, grid, and external data. The inference code retains those identity
checks.

### InSampleBG

Run the following dedicated operations from
`reproduction/training/insample_bg/`, using the same independent writable
reference-run copy. The frozen implementation requires the sensitivity output
at `sensitivities/B_inSample` directly below that run root:

```bash
python -m tandem_reset.insample verify-source \
  --config /external/work/configs/data.json \
  --run-root /new-work/reference-run-copy --workers 1
python -m tandem_reset.insample prepare \
  --config /external/work/configs/data.json \
  --run-root /new-work/reference-run-copy \
  --sensitivity-root /new-work/reference-run-copy/sensitivities/B_inSample --workers 1
python -m tandem_reset.insample verify-cache \
  --cache /new-work/reference-run-copy/sensitivities/B_inSample/cache
```

Its production training arguments are `--experiment B_inSample --seed 2026`.
The release requires the dedicated paired-cache comparison and preflight, with
the same execution policy as its FiveScale reference. It changes the Stage 2
training backgrounds and refits Stage 2 standardization statistics; the
validation physical samples remain matched.

Both the cache comparison and production training write the comparison receipt
inside this sensitivity directory. Its `cache/`, `cache_comparison.json`, and
`preflight/{dry_run,run_config}.json` must therefore remain together under
`/new-work/reference-run-copy/sensitivities/B_inSample`, with that area writable.
Do not redirect these outputs into the unique original reference archive.

### Single15-NoSmooth

Run from `reproduction/training/nosmooth/`. This control retains the four-channel
Single15 observation representation and fixes only the standardized 15 km
smoothed innovation channel to zero. The sparse innovation field, mask,
distance, targets, static inputs, and cache remain unchanged.

```bash
python -m tandem_reset.ablation_preflight \
  --config /external/work/configs/data.json \
  --cache /external/original-reset-run/cache \
  --reference-run /external/original-reset-run \
  --output /new-work/nosmooth/identity_check.json
python -m tandem_reset.train \
  --config /external/work/configs/data.json \
  --cache /external/original-reset-run/cache \
  --output /new-work/nosmooth/S_noSmooth_seed2026 \
  --experiment S --single-scale 15 \
  --scale-selection /external/original-reset-run/selected_scale.json \
  --observation-ablation zero_single15 --seed 2026 \
  --device cuda --precision bf16 --compile --compile-mode default \
  --microbatch 1 --workers 6
```

The original NoSmooth job script includes additional runtime/preflight checks.
After those checks, three independent one-GPU processes use seeds 2026, 2027,
and 2028. Their effective batch size remains 12. This is a retrained input
ablation, distinct from the physical zero-innovation evaluation control.

## Help, synthetic tests, and validation scope

The `job/` directories preserve the original Slurm scripts as historical source.
They are not the default public interface. Their cluster partitions, environment
activation, and original absolute-path aliases describe the original execution
site; configure the corresponding settings for your own HPC installation before
using them. The public entrypoint is `tools/tandem_ta.py`, which displays plans
and launches the unchanged scientific cores. Copying an archived job script does
not submit a job, and its inclusion is not a claim of scheduler portability.

Every CLI shown above supports `--help` without opening production arrays or
checkpoints. The original `tests.test_contracts`, `tests.test_provenance`,
`tests.test_fold_provenance`, and `tests.test_parallel` use synthetic fixtures;
the three supplement cores also include dedicated control tests.

For example, from a core directory:

```bash
python -B -m unittest tests.test_contracts tests.test_provenance \
  tests.test_fold_provenance tests.test_parallel -v
```

Set `TEMP` and `TMP` to a writable work directory before testing. These are CPU
contract checks, not real training, CUDA validation, or a full-test replay.
Never interpret their pass status as reproducing the paper's numerical scores.
