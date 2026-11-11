# Reproducing the paper

This document maps the manuscript and supplementary material to the source code and frozen metadata in this repository. The release brings together code used in separate stages of the study. It does not include the meteorological datasets, trained weights, training cache, or full prediction archives needed to rerun the experiments.

The repository has been prepared for a future public release. It does not assert a public repository URL, archived DOI, or checkpoint download address. Repository checks and any small synthetic tests are distinct from a new execution of the full scientific workflow.

## Configurations and comparisons

Tandem-TA is the two-stage framework. **Single15** is the main configuration: it uses sparse innovations, an observation-location mask, nearest-observation distance, and a 15 km smoothed innovation field. **FiveScale** is a companion scale configuration. Its comparison with **Direct-DL**, which uses the same five smoothing scales, evaluates the overall two-stage workflow. It is not a capacity-isolated comparison of task decomposition alone.

The **Single15-NoSmooth** control fixes only the standardized 15 km smoothed innovation channel to zero during training, validation, and inference. It retains the channel, network structure, sparse innovations, mask, distance, other inputs, and the Single15 standardization statistics, and is retrained for the three seeds. This operation differs from setting physical observation innovations to zero and then reconstructing and standardizing the observation fields.

**Stage1+OI** uses the corrected background and the same actual input stations as the neural comparison. Its validation-selected horizontal scale, elevation scale, and effective observation-error standard deviation are **100 km, 500 m, and 1.5 K**, respectively. These settings remain frozen across the coverage comparisons; they are not reselected on the test set.

## Where to start

1. Read [data_and_assets.md](data_and_assets.md) and the repository [README](../README.md). Obtain the external data and checkpoints needed for the intended part of the workflow.
2. Check the frozen station roles and input subsets in [reproduction/fixed_splits](../reproduction/fixed_splits/README.md). This is the data-independent starting point for checking sampling identity.
3. Prepare the source-data layout, fold manifests, normalization statistics, and caches required by the selected training or inference entry point. Use a new output directory.
4. Run the intended training or frozen-inference workflow with its own prerequisites. Historical audit and compatibility checks remain part of the archived workflow.
5. Score the common records, aggregate seed and input-subset scores in the documented order, and construct paired intervals. Generate figures only from the corresponding verified outputs.

The retained scripts were originally executed in several project layouts. Their external paths must be resolved through the release configuration and relocation instructions. Copying the source tree alone does not supply the referenced data, checkpoints, or completion receipts.

## Manuscript and supplement map

Paths in this table are repository-relative. A directory link identifies the relevant implementation, not a promise that it can run without its external inputs.

| Paper material | Code or metadata entry point | Required external assets or scope |
| --- | --- | --- |
| Study area, station roles, and data splits; Fig. 1 | [Frozen splits](../reproduction/fixed_splits/README_fixed_splits.md), [Fig. 1](../reproduction/figures/fig01/) | Public source datasets and station observations are needed to recompute observation–grid temperature differences. Included metadata reproduce roles and availability, not temperature values. |
| Two-stage method and training connection; Fig. 2; S1 | [Reset v1.0.3 implementation](../reproduction/training/reset_v103/tandem_reset/), [Stage 1 reference code](../reproduction/training/reset_v103/stage1_reference/), [Fig. 2](../reproduction/figures/fig02/) | Meteorological and terrain arrays, station contracts, fold-specific statistics, and training resources; example fields additionally require the corresponding prediction outputs. |
| Background correction; Fig. 3 | [RTMA paper diagnostics](../reproduction/analysis/rtma_paper_diagnostics_20261022_v1/), [Fig. 3](../reproduction/figures/fig03/) | GFS, corrected-background predictions, RTMA, and the common land mask. |
| Overall, monthly, elevation, and relief results; Fig. 4 and Table 3 | [RTMA comparison](../reproduction/analysis/rtma_grid_comparison_20261022_v1/), [RTMA paper diagnostics](../reproduction/analysis/rtma_paper_diagnostics_20261022_v1/), [terrain strata](../reproduction/analysis/terrain_accuracy_strata_20261021_v1/), [Fig. 4](../reproduction/figures/fig04/) | Common station records and prediction fields. The NoSmooth rows additionally use the final NoSmooth evaluation listed below. |
| Current-observation contribution and distance dependence; Figs. 5–6 | [Historical inference/analysis helpers](../reproduction/project_runtime/), [RTMA paper diagnostics](../reproduction/analysis/rtma_paper_diagnostics_20261022_v1/), [Fig. 5](../reproduction/figures/fig05/), [Fig. 6](../reproduction/figures/fig06/) | Actual- and zero-innovation predictions with matched station geometry, station observations, corrected backgrounds, and RTMA. The Fig. 6 grid-error comparison is actual-innovation analysis minus corrected background; it is not the grid-error effect of observation values alone. |
| Single-source responses; Fig. 7; S2.2 | [Adapted-OI terrain response](../reproduction/analysis/adapted_oi_terrain_response_20261020_v1/), [diagnostic geometry](../reproduction/fixed_splits/config/diagnostic_geometry.json), [Fig. 7](../reproduction/figures/fig07/) | Frozen models and inputs for the prespecified source, times, and paths; perturbation inference and the stated qualified-time filter. |
| Matched multisource terrain response; Table 4 and Table S3 | [Multisource analysis](../reproduction/analysis/terrain_multisource_20261020_v1/), [OI response comparison](../reproduction/analysis/adapted_oi_terrain_response_20261020_v1/), [multisource summaries](../paper_results/multisource/), [OI summaries](../paper_results/oi_terrain/) | Matched receiver-pair response records or the external data and models needed to regenerate them. The 24-source selection and matching geometry are preserved; 23 sources support the reported pairs. |
| Illustrative actual-innovation cases; Fig. 8; S4 | [Case geometry](../reproduction/fixed_splits/config/diagnostic_geometry.json), [Fig. 8](../reproduction/figures/fig08/), [figure support](../reproduction/figure_support/figure8_single15_conclusion_20261023/) | Frozen Direct-DL and Single15 predictions, corresponding zero-innovation predictions, RTMA, terrain, and the same selected cases and paths. These are illustrative innovation-sign cases, not an independently classified cold-pool or foehn sample. |
| Four observation coverages; Fig. 9 and Table S1 | [RTMA comparison](../reproduction/analysis/rtma_grid_comparison_20261022_v1/), [OI coverage](../reproduction/analysis/oi_coverage_adapted_20261020_v1/), [fixed input-subset rules](../reproduction/fixed_splits/README_fixed_splits.md), [Fig. 9](../reproduction/figures/fig09/) | The three neural seeds, the frozen OI configuration, shared input subsets, and common evaluation records. Full coverage has one unique input pool; lower coverages have five subset replicates. |
| Frozen Single15 SNOTEL experiment; Fig. 10 and Table S4 | [Final Single15 SNOTEL implementation](../reproduction/snotel_single15/), [summary tables](../paper_results/snotel_single15/), [Fig. 10](../reproduction/figures/fig10/) | Final Single15 weights and standardization, the corrected background, frozen GHCNh and SNOTEL roles, observations, and RTMA. |
| Single15-NoSmooth rows and intervals | [NoSmooth training](../reproduction/training/nosmooth/tandem_reset/), [final evaluation](../reproduction/nosmooth_evaluation/), [summary tables](../paper_results/nosmooth/) | The original Single15 reference assets, independently trained NoSmooth checkpoints, shared inputs, and common RTMA/station evaluation records. |
| OI search and calibration; S2.1 | [OI adaptation](../reproduction/analysis/oi_adaptation_20261020_v1/), [test replay](../reproduction/analysis/oi_full_test_replay_20261020_v1/), [OI provenance](../reproduction/analysis/oi_provenance_20261020_v1/) | Training out-of-fold innovations and validation query observations for calibration and selection; test data are used only after the configuration is frozen. |
| Paired intervals; S3 | [Resampling configuration](../reproduction/fixed_splits/config/resampling.json), [paired-comparison code](../reproduction/analysis/major_paired_comparisons_20261020_v1/), and the experiment-specific aggregation scripts | Date-indexed sufficient statistics or common prediction/observation records. Each comparison must retain its evaluation reference and aggregation order. |

## Training sources and historical checks

- [reset_v103](../reproduction/training/reset_v103/) contains the reset data pipeline, features, model, losses, cross-fitting support, and core training code.
- [direct_dl](../reproduction/training/direct_dl/) contains the historical Direct-DL addition. It retains the original audited-cache and pilot checks, including their historical internal experiment labels. Those labels do not add another main-paper baseline. The code is not a newly designed data-free training launcher; required reference files and receipts must be supplied before the historical flow can proceed.
- [insample_bg](../reproduction/training/insample_bg/) preserves the in-sample-background control. It uses the corresponding background-specific standardization statistics.
- [nosmooth](../reproduction/training/nosmooth/) preserves the post-standardization zero-channel ablation. The original Single15 cache and reference inputs remain read-only.

Select one training tree at a time when importing `tandem_reset`: the copies implement different recorded configurations. Do not combine modules from different trees through an ambiguous `PYTHONPATH`. Do not bypass a provenance check by editing a stored checksum or relabeling a synthetic fixture as real data. An independent retraining should be identified as a new run, rather than as a replay of the original frozen run.

## Keep result versions separate

The final SNOTEL analysis uses **Single15** in [reproduction/snotel_single15](../reproduction/snotel_single15/) and [paper_results/snotel_single15](../paper_results/snotel_single15/). Older scripts under `rtma_paper_diagnostics_20261022_v1` also contain **FiveScale** SNOTEL scenarios. They are retained as source history and for their other diagnostics; their SNOTEL outputs must not replace the final Single15 results.

For NoSmooth, use the completed CUDA evaluation corresponding to the reported results. Failed or incomplete CPU output, process-status files, and full prediction archives are not supplied as result evidence in this repository.

HRRR provides historical training supervision. RTMA is the test-period gridded reference, interpolated bilinearly in its native Lambert projection. Neither is a contemporaneous temperature-analysis input to inference. Agreement with RTMA, errors at permanent holdout stations, and observation-response sensitivity are separate evaluation objects.

## Scoring and uncertainty

Compute errors from common valid records separately for each neural seed and input subset, then average the scores as specified in the manuscript. Do not average prediction fields before computing the reported RMSE. In relief groups, pool valid records within a group, calculate each seed's RMSE, and then average those RMSEs across seeds.

The main paired comparisons use common date resamples and within-replicate method differences. The frozen configuration records the 7-day circular blocks, 2,000 main-comparison replicates, and separate 5,000-replicate terrain procedures. Seed standard deviations and temporal or source-resampling confidence intervals describe different variability. Follow the experiment-specific code and the supplement when a diagnostic has a different aggregation order.

## Figure reproduction

The [figure directories](../reproduction/figures/) and [figure-support sources](../reproduction/figure_support/) collect the available plotting implementations. Some final figures were produced in two steps: source-data plotting followed by vector-font and label adjustments, including editable panel labels in Word. A final vector-adjustment script is not necessarily present beside every scientific plotting script.

The release therefore supports tracing and rerunning the retained plotting computations once their inputs are supplied. It does **not** claim byte-for-byte reproduction of every final manuscript image or editable Word label. Figure data arrays are external assets unless explicitly included; a source-data path in a retained script is not evidence that the corresponding field is distributed.

## Verification boundary

Package integrity, fixed-split replay, import/CLI checks, and synthetic tests establish their stated software properties. They do not establish that full training, all 1,460 test times, or every figure has been rerun from a clean checkout. Report a full reproduction only after its actual inputs, execution records, and completion checks have been verified.
