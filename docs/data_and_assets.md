# Data and external assets

This repository distributes source code, frozen station metadata and sampling indices, diagnostic configuration, and selected small result tables. It does not distribute the raw meteorological or observation datasets, trained model weights, full training caches, full prediction fields, or execution logs.

The retained code expects prepared inputs. Downloading a source product alone does not create the arrays, station contracts, fold-specific statistics, or cached fields used by the experiments. The [paper-reproduction map](paper_reproduction.md) identifies the relevant processing and evaluation implementations.

## Path vocabulary

The following names describe external locations. They are placeholders, not literal directory names or a claim that every historical script accepts an option with that spelling. Use the release's actual configuration and relocation instructions in the [README](../README.md).

| Placeholder | Meaning |
| --- | --- |
| `{REPO_ROOT}` | This source checkout. |
| `{PROJECT_ROOT}` | Prepared project assets, including the source-data layout, station contracts, training caches, run configuration, and reference manifests required by the selected workflow. |
| `{WORKSPACE_ASSETS}` | External analysis assets referenced by retained evaluation and figure-support scripts, including prior prediction indexes or intermediate sufficient statistics. |
| `{RTMA_ROOT}` | RTMA temperature files and their projection/coordinate metadata. |
| `{WEIGHTS_ROOT}` | User-supplied Stage 1, Single15, companion-configuration, and ablation checkpoints as needed. |
| `{OUTPUT_ROOT}` | A new writable directory for a reproduction attempt. Keep original data and reference results read-only. |

Historical paths in provenance records identify where an input originated. Resolve them to corresponding external assets; do not create empty files or substitute a different dataset merely to satisfy a path check. Avoid writing generated outputs into the source checkout.

## Source datasets

| Dataset | Role in the study | Public source | Processing requirements |
| --- | --- | --- | --- |
| NCEP Global Forecast System (GFS) 0.25° | Forecast background and meteorological predictors; 12 h forecasts | [NOAA GFS archive](https://noaa-gfs-bdp-pds.s3.amazonaws.com/) | Extract the documented 25 channels, align by valid time, and interpolate to the target grid. |
| High-Resolution Rapid Refresh (HRRR), version 4 | Historical gridded training supervision and retained reference comparisons | [NOAA HRRR archive](https://noaa-hrrr-bdp-pds.s3.amazonaws.com/) | Use the documented zero-hour 2 m temperature fields and model-terrain information; preserve the manuscript's target-grid mapping. |
| Real-Time Mesoscale Analysis (RTMA), 2.5 km | Test-period gridded evaluation reference | [NOAA RTMA archive](https://noaa-rtma-pds.s3.amazonaws.com/) | Preserve the native Lambert projection and coordinate metadata for bilinear interpolation. Do not replace it with latitude–longitude interpolation, extrapolation, or an elevation correction. |
| Global Historical Climatology Network-Hourly (GHCNh) | Original station network for input observations, supervision, validation, and permanent-holdout evaluation | [NOAA/NCEI GHCNh](https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly) | Reproduce quality screening, time matching, station identities, and frozen roles before constructing model inputs. |
| Snow Telemetry (SNOTEL) | New observation source for frozen Single15 inference and evaluation | [USDA/NRCS reporting interface](https://wcc.sc.egov.usda.gov/reportGenerator/) | Preserve the eligible roster, UTC handling, source-independence screening, and frozen input/holdout roles. |
| Copernicus DEM GLO-30 | Elevation and derived terrain descriptors | [Copernicus DEM distribution information](https://registry.opendata.aws/copernicus-dem/) | Retain the target-grid interpolation and descriptor definitions. GLO-30 is a digital surface model; it is not unconditionally bare-earth elevation. |
| ETOPO 2022 | Geographic base map | [NOAA/NCEI ETOPO](https://www.ncei.noaa.gov/products/etopo-global-relief-model) | Needed for the corresponding overview figure. |
| Natural Earth land polygons, 1:50 million | Common land-mask construction | [Natural Earth land polygons](https://www.naturalearthdata.com/downloads/50m-physical-vectors/50m-land/) | Apply the target-grid-center criterion used in the study. |

These links identify upstream sources, not immutable snapshots or a guarantee that the original prepared inputs can be recreated without additional processing. Check product metadata, availability, and applicable use and redistribution terms when obtaining the data.

## Frozen identity and sampling assets included here

[reproduction/fixed_splits](../reproduction/fixed_splits/README.md) contains the original companion material:

- GHCNh station roles, candidate-input and permanent-holdout lists, and Boolean station availability by time;
- SNOTEL input and holdout roles and Boolean availability;
- deterministic partition and nested-coverage algorithms, with archived partition hashes;
- [diagnostic geometry](../reproduction/fixed_splits/config/diagnostic_geometry.json), including fixed sources, case times, paths, and selection rules;
- [implementation options](../reproduction/fixed_splits/config/implementation_options.json) and [resampling settings](../reproduction/fixed_splits/config/resampling.json);
- component checksums and integrity verification instructions.

The Boolean availability arrays contain no temperatures. A false entry means unavailable; it must not be interpreted as an observation with value zero. Station identifiers, coordinates, network metadata, and availability counts are retained for split reproducibility. Upstream station data remain subject to their own terms.

The historical internal label `development` means candidate input station. Such a station is not necessarily input at every time. Coverage percentages are fractions of the time-specific candidate input pool, not fractions of all regional stations. Neural-network seeds, input-subset replicates, and bootstrap resamples are different indices.

## Prepared inputs required for full execution

| External asset | Used by | Important identity checks |
| --- | --- | --- |
| Target-grid geometry, static terrain arrays, and land mask | All training, inference, and scoring | Match coordinates, grid shape, terrain definitions, and interpolation conventions. The paper's RTMA evaluation uses 346,174 land grid points. |
| Prepared forecast and HRRR arrays, station contracts, and time manifests | Training and feature construction | Match channel order, valid times, station identities, split membership, finite-value screening, and units. |
| Fold fitting/selection manifests and Stage 1 statistics | Out-of-fold background generation | Use the recorded fitting samples and temporal separation. Do not use held-out-block observations to estimate fitting statistics. |
| Stage 1 checkpoints and corrected backgrounds | Stage 2 training or frozen inference | Match the fold or final model, background version, and corresponding normalization statistics. |
| Stage 2 checkpoints and standardization statistics | Frozen neural inference | Match configuration and seed. A differently trained checkpoint is not the archived paper checkpoint. |
| RTMA temperature files with native coordinates/projection | RTMA evaluation | Match test valid times and the native-projection interpolation stencil. The retained evaluator expects prepared temperature files rather than downloading them automatically. |
| Prediction fields or date-indexed sufficient statistics | Error aggregation and paired intervals | Match method, seed, coverage/subset, observation scenario, evaluation reference, and common valid sample. |
| Zero-innovation and source-perturbation fields | Observation-response diagnostics | Retain the same background and observation geometry and distinguish physical zero innovations from post-standardization channel zeroing. |
| Scientific plotting inputs | Figure generation | Use the result version corresponding to the current manuscript. Some arrays contain field or station values and are not included in this code release. |

The paper's training, validation, and test sets contain 2,922, 724, and 1,460 valid times, respectively. The test period runs from July 1, 2025, through June 30, 2026, at 6 h intervals. These counts identify the reported experiment; a partial or synthetic run must not be described as a full test-year reproduction.

## Weights and historical reference checks

No trained weights are bundled, and no public weight-download URL is asserted. Obtain the required checkpoints from an authorized source or train new models. Record the model, seed, selected epoch, normalization statistics, and checksums for either route.

Some training additions retain historical checks against a specific audited cache, source-code identity, pilot completion records, and paired execution settings. In particular, the Direct-DL addition preserves that historical gate flow. Those conditions require the corresponding external reference assets; they are not a newly supplied public bootstrap process. Do not fabricate receipts or modify checksum constants to make an unrelated run appear to be the original experiment.

The retained source supports inspecting the original operations and executing workflows when their prerequisites are available. A fresh independent retraining may require preparing a new compatible asset set and must be documented as such. The release does not claim that an arbitrary machine can reproduce the reported numbers from source code alone.

## Included result summaries

The small tables under [paper_results](../paper_results/) preserve selected existing outputs for inspection:

| Directory | Contents |
| --- | --- |
| [nosmooth](../paper_results/nosmooth/) | Per-seed/subset scores and paired Single15–NoSmooth coverage comparisons. |
| [snotel_single15](../paper_results/snotel_single15/) | Final Single15 scores and paired changes for GHCNh-only, SNOTEL-only, zero-innovation SNOTEL, and joint-input scenarios. |
| [multisource](../paper_results/multisource/) | Source roster, source support, and time/source interval summaries. |
| [oi_terrain](../paper_results/oi_terrain/) | Single-source and multisource OI response summaries and method contrasts. |

These summaries are existing results, not evidence that the upload preparation reran the experiments. Full fields, observation records, bootstrap draws, training logs, and failure-state process files are excluded. The manuscript and supplement define the scientific quantities and their interpretation.

## Licensing and release status

This staging version does not assign a new project license. Retain existing third-party notices and check upstream permissions before public redistribution. A code license, when selected by the rights holders, will not automatically license external datasets, model weights, maps, or other third-party assets.

No GitHub repository or data archive is claimed to be public at this stage. Before citing a public release in the paper, publish the intended materials, verify their links and version identity, and update the availability statement with the actual repository or archive information.
