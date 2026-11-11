# Figure 4: overall, grouped, and spatial errors

Complete historical assembly entry: [`build_figure4.py`](build_figure4.py). Its retained base renderer is [`plot_source.py`](plot_source.py). The assembly combines monthly curves, elevation-group boxplots, the four-method local-relief bars, and RTMA difference maps. The base renderer alone does not add the full relief-bar row.

External inputs include `figure04_data.npz`, `boxplot_data.npz`, `figure_metadata.json`, `relief_four_methods.csv`, `AGGREGATION_QA.json`, the accepted base-figure geometry/SVG, and companion style/label/layout JSON files. The assembly retains its original layout assumptions and needs the corresponding external workspace assets; it is not a standalone current-directory launcher. No scientific arrays or figure images are distributed here. The [RTMA diagnostics](../../analysis/rtma_paper_diagnostics_20261022_v1/) and [terrain-strata code](../../analysis/terrain_accuracy_strata_20261021_v1/) identify the scoring inputs.

## Execution and rendering boundary

Only source code is included here. Stage the named external inputs and the companion style/audit JSON files in a separate writable work directory, preserving the historical relative layout expected by the entry point. The copied Python helpers are retained for inspection and staging; paths to `../_support_fig456` or other historical companion directories are not automatically populated by copying this folder. Resolve external paths through the release configuration; do not replace missing audit records with fabricated PASS files.

The retained code has not been run against the external paper datasets while preparing this directory. Final manuscript images also underwent vector-font and label editing, including editable panel labels in Word. These scientific plotting sources do not claim byte-for-byte reproduction of the final typeset images.

See the [paper-reproduction map](../../../docs/paper_reproduction.md) and [data and assets](../../../docs/data_and_assets.md) for the complete data roles, workflow prerequisites, and release boundaries.
