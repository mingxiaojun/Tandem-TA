# Validation of the local source release

Checks were performed on Windows on 2026-11-08. No real model training, real-data
inference, GPU job, full-year evaluation, OI retuning, or scientific figure
regeneration was launched while assembling this release.

## Completed checks

| Check | Observed result |
| --- | --- |
| Frozen training-code identities | All four core hashes equal their original source hashes |
| Frozen station protocols | All 29 manifest entries in each of the four cores pass SHA-256 checks (116 entries) |
| Original CLI help | 29 of 29 selected commands execute `--help` successfully without production data |
| Original CPU synthetic tests | 195 unique tests satisfied: 191 passed initially; four packaging assertions passed on targeted recheck after the original Slurm sources were included |
| New portable-launcher and path-relocation tests | 23 of 23 tests passed |
| Fixed-split companion | 28 manifest-covered files match; the package has 29 files including its manifest |
| Release-source syntax and hashes | All inventoried copies match; all distributed Python files parse |
| Distribution exclusions | No model checkpoint, raw weather array, NetCDF/GRIB field, Word manuscript, full prediction field, or log is included in the source release |
| Credential-pattern scan | No matches to the checked high-confidence private-key/token patterns; this is not a guarantee about all possible secrets or permissions |
| Path-only research staging | Materialized to a separate ignored work directory; only path-string AST values changed, and no input assets were copied or computations executed |
| Paper tables | Four main and four supplementary tables exported from the current English documents, with source-document SHA-256 records |
| Figure source index | Scientific entry points for Figures 1–10 present; final Figure 10 score sources match the completed Single15 SNOTEL evaluation |

The initial packaging failure reports and original logs were preserved in the
local, non-distributed `validation` directory. Tests were not changed to hide a
failure. The four rechecked assertions concerned the presence of original Slurm
source files, not numerical differences.

## Observed CPU environment

The original-core tests used Python from an existing scientific environment with
PyTorch 2.5.1, NumPy 2.2.6, SciPy 1.15.2, pandas 2.3.3, and Matplotlib 3.10.9.
CUDA was unavailable on that machine. The new launcher tests also passed in the
bundled Python runtime without importing PyTorch.

These observations do not establish CUDA, NCCL, compiler, or large-grid runtime
compatibility on another machine. Install an appropriate PyTorch build and run
the original frozen preflight before production training. The repository
includes a data-free GitHub Actions workflow; remote CI has not been run because
the repository has not been published.

## What was preserved

Original datasets, weights, predictions, figures, and manuscripts were not
changed. Frozen code and protocol bytes are protected by `.gitattributes` against
automatic newline conversion on checkout. The public launcher changes invocation
and data-path configuration outside the core. Historical receipts remain required
where the original code requires them.

Reproduce the data-free checks with the four commands under “Start here” in the
root README. Scientific replay additionally requires the assets documented in
[data_and_assets.md](data_and_assets.md); missing external files must not be
treated as a successful reproduction.
