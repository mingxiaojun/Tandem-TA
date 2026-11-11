# Included aggregate results

This directory contains small released score tables and manuscript-table exports, not weather fields or individual temperature observations. Original result files are copied without numerical edits. `provenance/source_inventory.json` records hashes and any explicit table extraction.

- `paper_tables/`: the current English manuscript's four tables and four supplementary tables exported as CSV, with their notes. Values retain the rounding and mean ± standard-deviation notation of the manuscript.
- `rtma_grid/`: the frozen RTMA scores for Single15, FiveScale, Direct-DL, and Stage1+OI, including seed/subset scores and paired comparisons. The grid reference is RTMA; these are not errors of RTMA against an independent truth.
- `relief/`: the original terrain-relief group score tables.
- `snotel_single15/`: the completed three-seed Single15 evaluation, not the earlier FiveScale SNOTEL experiment. `scores.csv` and `scores_by_seed.csv` match the source used by the final Figure 10.
- `nosmooth/`: the completed CUDA-run aggregate score files. The failed/incomplete CPU run is excluded.
- `multisource/` and `oi_terrain/`: supported source-station summaries and the matched Stage1+OI comparison.

**Difference directions must be read from the specific file.** The NoSmooth evaluation CSVs use `NoSmooth minus Single15` in `difference_K`. The manuscript's Table S1 uses `Single15 minus comparator`, so its point estimates and interval endpoints have the opposite sign for this comparison. SNOTEL `paired_intervals.csv` and RTMA paired tables explicitly identify left and right methods. Bias is signed; a negative bias difference is not automatically an accuracy improvement.

The files contain different uncertainty summaries: seed standard deviations and paired time-block confidence intervals must not be treated as the same quantity. Scoring pools records within each actual seed/subset, then averages the resulting scores; it does not score an ensemble-mean temperature field.

To list the available CSVs without scientific packages:

```bash
python tools/result_index.py
python tools/result_index.py --show snotel_single15/scores.csv
```
