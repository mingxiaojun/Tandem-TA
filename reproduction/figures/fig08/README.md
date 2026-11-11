# Figure 8: Direct-DL and Single15 illustrative cases

Scientific plotting entry: [`plot.py`](plot.py), copied from the Single15 case replacement. It uses **Single15**, not the older FiveScale case renderer. The model curves retain the approved blue color in this figure.

External inputs include `inputs/cold_plot_data.npz`, `inputs/warm_plot_data.npz`, `CASE_AUDIT.json`, `PLOT_LIMITS.json`, and `paper_style_contract.json` in the location expected by the code. The historical `cold` and `warm` filenames label the two illustrative negative- and positive-innovation cases; they do not establish a classified cold-pool or foehn event. Fixed cases, endpoints, and selection rules are in [diagnostic_geometry.json](../../fixed_splits/config/diagnostic_geometry.json). These arrays, containing temperature fields and profiles, are external and are not distributed here.

## Execution and rendering boundary

Only source code is included here. Stage the named external inputs and the companion style/audit JSON files in a separate writable work directory, preserving the historical relative layout expected by the entry point. The copied Python helpers are retained for inspection and staging; paths to `../_support_fig456` or other historical companion directories are not automatically populated by copying this folder. Resolve external paths through the release configuration; do not replace missing audit records with fabricated PASS files.

The retained code has not been run against the external paper datasets while preparing this directory. Final manuscript images also underwent vector-font and label editing, including editable panel labels in Word. These scientific plotting sources do not claim byte-for-byte reproduction of the final typeset images.

See the [paper-reproduction map](../../../docs/paper_reproduction.md) and [data and assets](../../../docs/data_and_assets.md) for the complete data roles, workflow prerequisites, and release boundaries.
