# Tandem-TA

Research code for **A Two-Stage Deep Learning Framework for Surface Air Temperature Analysis Over Complex Terrain**.

Tandem-TA learns forecast-background correction and observation updating in two stages. Single15 is the main configuration; FiveScale is the companion scale comparison. This repository collects the result-matched frozen implementations, station splits, diagnostic geometry, evaluation programs, and figure source code used in the manuscript.

The manuscript code is publicly available at [mingxiaojun/Tandem-TA](https://github.com/mingxiaojun/Tandem-TA). The version used in the paper is [commit `dcd5a50`](https://github.com/mingxiaojun/Tandem-TA/tree/dcd5a5075d8ec252d4fcbbf47cb622e61fa1e16c).

## Start here

```bash
python tools/check_release.py
python reproduction/fixed_splits/verify_package.py
python -m unittest discover -s tests -v
python tools/tandem_ta.py list
```

These commands require only the Python standard library. They do not train a network, open weather observations, or start a GPU job. See [docs/VALIDATION.md](docs/VALIDATION.md) for the checks actually performed for this release.

For training and inference, use Python 3.10 or newer and install a PyTorch build appropriate for your hardware from the [official PyTorch installation page](https://pytorch.org/get-started/locally/). Then install the appropriate requirements:

```bash
python -m pip install -r requirements.txt
# Additional RTMA evaluation dependencies:
python -m pip install -r requirements-evaluation.txt
# Additional plotting dependencies:
python -m pip install -r requirements-figures.txt
```

PyTorch is installed separately so that the requirements do not silently select a CUDA build for a different GPU. The historical training minimum was PyTorch 2.5; that is not a statement that every newer GPU is supported by every 2.5 build.

## Configure external resources

Copy `configs/paths.example.json` to `configs/paths.local.json` and set its paths to your existing data and weights. Paths in that file are relative to the file itself; native absolute paths are also accepted. No machine-specific configuration is committed.

```bash
python tools/tandem_ta.py configure --paths configs/paths.local.json --dry-run
python tools/tandem_ta.py configure --paths configs/paths.local.json
python tools/tandem_ta.py run --method Single15 --operation infer --paths configs/paths.local.json --checkpoint /path/to/Single15/best.pt --output work/inference/Single15 --device cuda --coverage 1 --condition real --save-fields --final-evaluation --dry-run
```

Replace the example checkpoint path with a real native path. Remove `--dry-run` only after checking the printed command and supplying the required resources. The checkpoint directory must include its original `run_config.json`; `training_complete.json`, when present, also enables a checkpoint checksum check. The unchanged core performs its own internal identity checks.

All production training plans preserve BF16, compilation in the default mode, microbatch 1, and six workers by default. The default GPU count is two for the original configurations and one for Single15-NoSmooth. GPU availability is never silently replaced with CPU execution. See [training instructions](docs/training.md) for data preparation, Stage 1, candidate-scale selection, distributed training, and the frozen prerequisites of Direct-DL and InSampleBG.

## What can be reproduced

| Task | Entry point | External resources |
| --- | --- | --- |
| Verify frozen station roles and package identity | `reproduction/fixed_splits/` | None for integrity; NumPy/pandas for split replay |
| Prepare/train Stage 1 and Stage 2 | `tools/tandem_ta.py`, `reproduction/training/` | Prepared meteorological/station data, terrain, and the appropriate provenance records |
| Run the trained configurations | `tools/tandem_ta.py run --operation infer` | Matching weights, their metadata, inputs, and Stage 1 resources |
| Recompute RTMA scores, paired intervals, and terrain diagnostics | `reproduction/analysis/` | The frozen prediction/reference/statistical assets named by each program |
| Recompute the final Single15 SNOTEL and NoSmooth evaluations | `reproduction/snotel_single15/`, `reproduction/nosmooth_evaluation/` | Their matching frozen data contracts and external weights/assets |
| Inspect released summary results | `paper_results/`, `tools/result_index.py` | None |
| Recreate scientific plots | `reproduction/figures/`, `reproduction/figure_support/` | Matching figure-input files and the plotting dependencies |

The source is complete as a collection of the identified paper implementations; it is **not a data-free, one-command rerun of the entire study**. Raw data, checkpoints, full prediction fields, large reference fields, and full training caches are not distributed here. Some exact-replay programs intentionally retain strict historical source checks. Do not fabricate a receipt or disable a check to substitute different inputs.

Read [the paper-to-code index](docs/paper_reproduction.md), [external data and assets](docs/data_and_assets.md), and [the reproduction overview](docs/REPRODUCING.md) before launching an expensive job.

## Source preservation

`reproduction/training/` contains four separate frozen cores. They are not interchangeable: original checkpoints validate the hash of their training code. The launcher changes paths and process invocation outside these cores. It does not rename checkpoint keys, alter observations, change normalization, or bypass source verification.

`provenance/source_inventory.json` records original file hashes and source-relative paths. Historical path prefixes inside frozen code and manifests are retained as relocation/provenance identifiers, not recommended local defaults. Current scientific claims are defined by the manuscript and supplement; internal labels such as `A_eq` in historical control code are not additional methods claimed in the paper.

## Availability and licensing

The repository includes the model implementation, fixed station splits, and evaluation scripts. Raw meteorological data, trained weights, and full gridded fields are excluded. See [the reproduction guide](docs/paper_reproduction.md) for the external inputs required for each experiment.

No project-wide code license has been granted. See [LICENSE_STATUS.md](LICENSE_STATUS.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.
