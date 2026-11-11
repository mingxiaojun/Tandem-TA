# Figure 3: RTMA-minus-background differences

Scientific plotting entry: [`plot_figure03.py`](plot_figure03.py). This is the retained RTMA version with annual spatial means and month–UTC-hour means, an equally spaced discrete map colorbar, and a discrete heatmap colorbar. The subtraction order is RTMA minus background.

External inputs include `figure03_data.npz`, `figure_metadata.json`, the style/layout companion JSON files read by the helpers, and the Cartopy geographic assets. The gridded fields are not included. Prepare the statistics using the [RTMA paper diagnostics](../../analysis/rtma_paper_diagnostics_20261022_v1/).

## Execution and rendering boundary

Only source code is included here. Stage the named external inputs and the companion style/audit JSON files in a separate writable work directory, preserving the historical relative layout expected by the entry point. The copied Python helpers are retained for inspection and staging; paths to `../_support_fig456` or other historical companion directories are not automatically populated by copying this folder. Resolve external paths through the release configuration; do not replace missing audit records with fabricated PASS files.

The retained code has not been run against the external paper datasets while preparing this directory. Final manuscript images also underwent vector-font and label editing, including editable panel labels in Word. These scientific plotting sources do not claim byte-for-byte reproduction of the final typeset images.

See the [paper-reproduction map](../../../docs/paper_reproduction.md) and [data and assets](../../../docs/data_and_assets.md) for the complete data roles, workflow prerequisites, and release boundaries.
