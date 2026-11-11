# Reproduction overview

Use [training.md](training.md) for the actual Stage 1/Stage 2 command sequence and [paper_reproduction.md](paper_reproduction.md) for the manuscript-to-code index. [data_and_assets.md](data_and_assets.md) describes the external inputs.

## Three distinct activities

1. **Data-free inspection and checks:** verify release hashes, inspect the frozen protocol, replay station partitions with the stated availability arrays, run the launcher's tests, and read the included aggregate result tables.
2. **Frozen-result replay:** provide the matching checkpoint, normalization, station, background, RTMA, prediction, and statistical assets required by the selected original program. Retain all identity checks. Some programs also compare against archived sufficient statistics.
3. **Retraining:** prepare the original data layout and run the original fitting and selection procedure. Stage 1, the five single-scale candidates, companion ablations, and source-verification prerequisites are separate steps. A source-code package alone does not supply the historical data or weights.

These activities should not be reported interchangeably. Passing a CPU unit test is not full-year validation; reading a result CSV is not a rerun of inference.

## Paths and outputs

`tools/tandem_ta.py` creates relocated core configurations and prints exact subprocess commands. Use `--dry-run` before executing. It protects configured data locations and the frozen source directory from being used as output folders. Use a fresh, separate work directory. File paths given as command options are relative to the calling directory; paths inside a paths JSON are relative to that JSON.

The analysis and plotting sources retain their original folder organization and hash checks. `tools/research_plan.py` lists their entry points, necessary external roots, and a path-relocated staging recipe. It does not automatically launch a full-year job or bypass a frozen contract. Read each program's declared prerequisites before using its staged command.

## Training identities

- Single15: standardized four-channel observation representation, with the 15 km smoothed innovation field.
- Single15-NoSmooth: the same representation and network, with only that channel fixed to zero after standardization in training, validation, and inference.
- FiveScale, NoTerrain, and Single15-NoTerrain retain their original model specifications.
- Direct-DL and InSampleBG use their own frozen code releases. Their historical source and preflight receipts are real prerequisites; do not create dummy receipts.
- OI is deterministic, with the paper's selected parameters held fixed across input coverages. Its source and scripts are indexed in the paper-to-code document.

## Release and citation

The manuscript and supplement retain the scientific definitions and interpretation. The code supplies fixed splits, implementation details, exact historical entry points, and provenance. The authors should add the final repository and release identifier when a public release exists. No publication DOI, repository URL, author list, or public weights endpoint has been fabricated.
