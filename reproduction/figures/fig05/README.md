# Figure 5: background and observation contributions

Scientific plotting entry: [`plot_figure05.py`](plot_figure05.py). It consumes verified scores for the background, same-geometry zero-innovation analysis, and actual-innovation analysis, plus input- and holdout-station comparisons. It retains the Direct-DL and Single15 comparison.

External inputs include `figure05_data.npz`, `STATISTICS_VERIFIED.json`, `figure_metadata.json`, and the shared `_support_fig456` style/label JSON files. The helper Python sources are copied alongside this entry point; the external compatibility work directory must still provide the historical companion layout and configuration. Error summaries must correspond to the same station records and reference products as in the manuscript.

## Execution and rendering boundary

Only source code is included here. Stage the named external inputs and the companion style/audit JSON files in a separate writable work directory, preserving the historical relative layout expected by the entry point. The copied Python helpers are retained for inspection and staging; paths to `../_support_fig456` or other historical companion directories are not automatically populated by copying this folder. Resolve external paths through the release configuration; do not replace missing audit records with fabricated PASS files.

The retained code has not been run against the external paper datasets while preparing this directory. Final manuscript images also underwent vector-font and label editing, including editable panel labels in Word. These scientific plotting sources do not claim byte-for-byte reproduction of the final typeset images.

See the [paper-reproduction map](../../../docs/paper_reproduction.md) and [data and assets](../../../docs/data_and_assets.md) for the complete data roles, workflow prerequisites, and release boundaries.
