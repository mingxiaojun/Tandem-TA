# Figure 7: single-source terrain-response diagnostic

Scientific plotting entry: [`plot_figure07.py`](plot_figure07.py), with [`uniform_colors.py`](uniform_colors.py) and the retained `style/` Python helper. This version includes Single15, FiveScale, their terrain controls, and the adapted OI comparison named Stage1+OI.

External inputs include `figure07_plot_data.npz`, `REQUEST_FROZEN.json`, `RESULTS_AGGREGATED.json`, and companion style/layout data. They must refer to the same perturbation source, paths, and qualified times. The [diagnostic geometry](../../fixed_splits/config/diagnostic_geometry.json) records source and path identity; the [OI terrain-response implementation](../../analysis/adapted_oi_terrain_response_20261020_v1/) provides the corresponding comparison computation. The plotted normalized directional contrast is distinct from the unnormalized multisource statistic.

## Execution and rendering boundary

Only source code is included here. Stage the named external inputs and the companion style/audit JSON files in a separate writable work directory, preserving the historical relative layout expected by the entry point. The copied Python helpers are retained for inspection and staging; paths to `../_support_fig456` or other historical companion directories are not automatically populated by copying this folder. Resolve external paths through the release configuration; do not replace missing audit records with fabricated PASS files.

The retained code has not been run against the external paper datasets while preparing this directory. Final manuscript images also underwent vector-font and label editing, including editable panel labels in Word. These scientific plotting sources do not claim byte-for-byte reproduction of the final typeset images.

See the [paper-reproduction map](../../../docs/paper_reproduction.md) and [data and assets](../../../docs/data_and_assets.md) for the complete data roles, workflow prerequisites, and release boundaries.
