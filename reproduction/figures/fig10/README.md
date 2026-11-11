# Figure 10: frozen Single15 with SNOTEL inputs

Scientific plotting entry: [`plot_figure10.py`](plot_figure10.py). This is the final **Single15** four-panel renderer: a SNOTEL terrain/station map and three evaluation targets, with the corrected background, SNOTEL zero-innovation control, GHCNh-only, SNOTEL-only, and joint input.

The source renderer's `scores.csv` and `scores_by_seed.csv` were checked byte-for-byte against the corresponding files in [paper_results/snotel_single15](../../../paper_results/snotel_single15/). They match. No older FiveScale SNOTEL renderer is used as this figure's entry point.

External inputs include `source_manifest.json` and its named `source_data/` files: the station roster, `terrain_plot_data.npz`, score CSVs, paired intervals, protocol, final verification, and independent-review records. Only the small result tables are distributed under `paper_results`; the full terrain/observation plotting inputs and historical audit records must be supplied separately. Cartopy/Natural Earth assets and the required font are also needed. Use the [final Single15 SNOTEL implementation](../../snotel_single15/) to trace the experiment, rather than the older FiveScale scenarios retained elsewhere for source history.

## Execution and rendering boundary

Only source code is included here. Stage the named external inputs and the companion style/audit JSON files in a separate writable work directory, preserving the historical relative layout expected by the entry point. The copied Python helpers are retained for inspection and staging; paths to `../_support_fig456` or other historical companion directories are not automatically populated by copying this folder. Resolve external paths through the release configuration; do not replace missing audit records with fabricated PASS files.

The retained code has not been run against the external paper datasets while preparing this directory. Final manuscript images also underwent vector-font and label editing, including editable panel labels in Word. These scientific plotting sources do not claim byte-for-byte reproduction of the final typeset images.

See the [paper-reproduction map](../../../docs/paper_reproduction.md) and [data and assets](../../../docs/data_and_assets.md) for the complete data roles, workflow prerequisites, and release boundaries.
