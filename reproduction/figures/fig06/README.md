# Figure 6: distance dependence

Scientific plotting entry: [`plot.py`](plot.py). It draws joint observation-response magnitude, second-stage RTMA MAE change relative to the corrected background, holdout RMSE change relative to the same-geometry zero-innovation analysis, and final RTMA MAE. The grid-error and station-error differences have different comparison objects.

External inputs include `figure06_plot_data.npz`, `STATISTICS_VERIFIED.json`, `figure_metadata.json`, and shared `_support_fig456` style/label/layout JSON files. Use the final RTMA diagnostic data and the retained zero-innovation station statistics. The source helpers are included, but the historical relative companion layout must be staged externally. See the [RTMA paper diagnostics](../../analysis/rtma_paper_diagnostics_20261022_v1/) and [runtime sources](../../project_runtime/).

## Execution and rendering boundary

Only source code is included here. Stage the named external inputs and the companion style/audit JSON files in a separate writable work directory, preserving the historical relative layout expected by the entry point. The copied Python helpers are retained for inspection and staging; paths to `../_support_fig456` or other historical companion directories are not automatically populated by copying this folder. Resolve external paths through the release configuration; do not replace missing audit records with fabricated PASS files.

The retained code has not been run against the external paper datasets while preparing this directory. Final manuscript images also underwent vector-font and label editing, including editable panel labels in Word. These scientific plotting sources do not claim byte-for-byte reproduction of the final typeset images.

See the [paper-reproduction map](../../../docs/paper_reproduction.md) and [data and assets](../../../docs/data_and_assets.md) for the complete data roles, workflow prerequisites, and release boundaries.
