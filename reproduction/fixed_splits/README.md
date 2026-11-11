# TandemDA manuscript reproducibility companion

This package accompanies the Chinese manuscript *A two-stage deep learning framework for surface air temperature analysis over complex terrain*, revised on 2026-10-26. It is prepared locally for a future GitHub upload and **has not been published**. No public repository URL or archived release identifier is asserted here.

Its purpose is to make the frozen station roles, observation-input sampling, diagnostic geometry, and implementation details inspectable without repeating file lists and low-level settings in the paper. It does not contain model weights, meteorological fields, observation temperature values, or a complete training-data cache. It is a reproducibility companion, not a standalone release of the full training and evaluation system.

## Entry points

| Material | Entry point | Contents |
| --- | --- | --- |
| Fixed GHCNh and SNOTEL splits | [README_fixed_splits.md](README_fixed_splits.md) | Station roles, per-time Boolean availability, deterministic sampling algorithms, exact seeds, and replay commands. |
| Frozen selection provenance | [fixed_splits_manifest.json](fixed_splits_manifest.json) | Original source-relative checksums, transformations, array shapes, and verification results. |
| Implementation details moved out of Word | [docs/implementation_details.md](docs/implementation_details.md) | Exact retained source passages and the mapping from manuscript/supplement locations. |
| Figure and diagnostic geometry | [config/diagnostic_geometry.json](config/diagnostic_geometry.json) | Figure 7 bearings, Figure 8 endpoints and case dates, fixed diagnostic source IDs, tie rules, and bootstrap seed/order. |
| Numerical and model implementation | [config/implementation_options.json](config/implementation_options.json) | Layer options, filter support recovery, terrain boundaries, temporal constants, RTMA file naming, and precision options. |
| Package integrity | [MANIFEST.sha256](MANIFEST.sha256) and [verify_package.py](verify_package.py) | Per-file integrity checks for this exact staged package. |

The main manuscript and supplement retain the scientific definitions, training and selection rules, loss terms and weights, OI search and calibration assumptions, matching thresholds, statistical estimands, uncertainty methods, and result tables. Those documents are the authority for scientific claims. This package preserves the implementation detail underlying them.

## Verify locally

From this directory, run:

```bash
python verify_package.py
```

This integrity check uses Python's standard library and requires no GPU or network access. The split-replay commands in [README_fixed_splits.md](README_fixed_splits.md) additionally require NumPy and pandas. They regenerate indices and roles, not model predictions or new experimental results.

## Scope and publication status

- Station-availability arrays contain Boolean flags. They must not be interpreted as temperature observations or zero-valued missing observations.
- All splits and sampling rules refer to the reset v1.0.3 results used in the manuscript. Internal legacy labels are explained in the split README.
- The migrated notes preserve the exact original implementation statements. The corrected gradient-loss and effective observation-error definitions in the revised supplement govern their interpretation.
- No new training, inference, OI search, or performance experiment was conducted while assembling this package.
- Before a public release, add the actual repository/release URL to the paper's availability statement and archive the matching version of this package. The local staging status must not be described as an already public release.

## 2026-10-26 editorial update

Exact diagnostic day selection, path sampling, and the primary paired-comparison random seed moved out of Word are retained in [docs/editorial_migration_20261026.md](docs/editorial_migration_20261026.md), [config/diagnostic_geometry.json](config/diagnostic_geometry.json), and [config/resampling.json](config/resampling.json). The original frozen split arrays, station rosters and algorithms are unchanged. Historical migration excerpts remain available; the current manuscript/supplement govern scientific definitions.
