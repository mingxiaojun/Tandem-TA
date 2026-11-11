# Figure 9: four input-coverage levels

Scientific plotting entry: [`plot_figure09.py`](plot_figure09.py). It draws the four-method comparison including Stage1+OI, using RTMA as the grid reference and permanent holdout stations as the station reference. This entry is the retained four-method RTMA version; older six-method plotting scripts are not used here.

External inputs include `figure09_data.npz`, `DATA_VERIFIED.json`, and companion style/layout metadata. The data must contain the separately scored and then averaged RMSEs for the four coverage levels, not an ensemble-mean prediction score. Prepare these through the [RTMA comparison](../../analysis/rtma_grid_comparison_20261022_v1/) and [frozen input-subset rules](../../fixed_splits/README_fixed_splits.md). OI parameters remain fixed at 100 km, 500 m, and 1.5 K.

## Execution and rendering boundary

Only source code is included here. Stage the named external inputs and the companion style/audit JSON files in a separate writable work directory, preserving the historical relative layout expected by the entry point. The copied Python helpers are retained for inspection and staging; paths to `../_support_fig456` or other historical companion directories are not automatically populated by copying this folder. Resolve external paths through the release configuration; do not replace missing audit records with fabricated PASS files.

The retained code has not been run against the external paper datasets while preparing this directory. Final manuscript images also underwent vector-font and label editing, including editable panel labels in Word. These scientific plotting sources do not claim byte-for-byte reproduction of the final typeset images.

See the [paper-reproduction map](../../../docs/paper_reproduction.md) and [data and assets](../../../docs/data_and_assets.md) for the complete data roles, workflow prerequisites, and release boundaries.
