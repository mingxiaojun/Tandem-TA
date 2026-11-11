# Frozen station roles and sampling indices

This local staging package reproduces the fixed station roles and observation-input sampling used with the manuscript's reset `v1.0.3` experiments. It has not been published. It contains station metadata, identifiers, Boolean availability indices, and deterministic selection code. It contains **no observation temperatures, forecast or analysis fields, model weights, or training cache**. It is a split-reproduction companion, not a complete training-data release.

The scientific implementation details and diagnostic settings are documented separately in [implementation details](docs/implementation_details.md), [diagnostic geometry](config/diagnostic_geometry.json), and [implementation options](config/implementation_options.json).

## Files and terminology

| File or directory | Purpose |
| --- | --- |
| `splits/ghcnh_station_roles.csv` | Exact frozen roster of 559 GHCNh stations: 447 candidate input stations and 112 permanent holdout stations. The original internal label `development` means candidate input station, across training, validation, and test; it does not mean a station is input at every time. |
| `splits/ghcnh_candidate_input_ids.txt` | Exact original 447-ID list, with a manuscript-facing filename. |
| `splits/ghcnh_permanent_holdout_ids.txt` | Exact original 112-ID list. |
| `splits/ghcnh_catalog_holdout_guard_ids.txt` | The 120 catalog identifiers covered by the conservative same-role proximity guard; this list is not a list of 120 evaluation stations. |
| `metadata/ghcnh_training_universe.csv` and `metadata/ghcnh_regional_catalog.csv` | Original metadata inputs to the permanent-role selection. Training availability counts are metadata; temperature values are absent. |
| `splits/ghcnh_available_{train,val,test}.npz` | Per-time station availability after the original finite-temperature-and-coordinate check, stored only as Boolean values. All files use the same ordered 559-station axis. |
| `splits/ghcnh_validation_partition_hashes.csv` | Original cached validation partition hashes, with private source paths removed. All 724 partitions were regenerated and matched. |
| `splits/ghcnh_test_input_subset_hashes.npz` | Original Figure 9 input-set hashes and counts for 16 conditions at 1,460 times. All 23,360 hashes and counts were replayed and matched; no error statistics are included. |
| `splits/snotel_station_roles.csv` | Exact original eligible SNOTEL roster, reused unchanged by reset: 528 input stations (`U`) and 226 holdout stations (`V`). `external_station_key` is the model-facing identifier, such as `SNTL:1000`; `station_id` is the source network identifier. |
| `splits/snotel_available_test.npz` | Boolean availability for 754 SNOTEL stations and 1,460 UTC times; fixed U/V masks are included. |
| `metadata/ghcnh_source_checksums.csv` | Checksums of the original 5,106 station-contract files, with project-relative paths. Source observation files themselves are not distributed. |
| `fixed_splits_manifest.json` | Release identity, file hashes, source-relative provenance, transformations, array shapes, seeds, and verification results for this component. |

The GHCNh NPZ fields are `valid_time` (UTC `YYYYMMDDHH`), `station_id`, `available`, `candidate_mask`, and `permanent_holdout_mask`. For SNOTEL, the last two masks are named `input_mask` and `holdout_mask`. The availability array has shape `(time, station)`. A false entry must not be treated as an observation with value zero. These arrays reproduce sampling identity and valid-sample membership; they do not reproduce temperature errors without the separately obtained meteorological data.

## Exact selection rules

GHCNh permanent roles use the frozen metadata-only selection with seed `20261007`, 3-degree spatial cells, elevation bands with boundaries at 500, 1,500, and 2,500 m, training availability, and a conservative 1 km same-role guard. The included GHCNh generator preserves the original selection logic. Its output directory is explicit and must be new, so it cannot overwrite the frozen lists.

For each time, only currently available candidate stations enter `station_partition`. The deterministic SHA256 ordering uses data seed `20260819`, the UTC time, and the realization number. Approximately 70% form the candidate input pool; the remainder are query stations. Permanent holdout stations are excluded from both groups. The precise count uses Python's `round` and the bounds in the original function.

The coverage percentages refer to this approximately 70% candidate input pool, **not to all 447 candidate stations**. Test coverage uses realization 0. At each time and replicate, 25%, 50%, and 75% subsets are nested through a common hash ranking; five coverage replicates (0–4) are used below full coverage. The 100% input pool is unique and labelled replicate 0. These coverage replicates are different from neural-network seeds (2026, 2027, and 2028).

Training uses four realizations per time. The original global assignment fixes 10% of time-realization pairs at zero input and cycles the remainder through 25%, 50%, 75%, and 100%. Validation uses realization 0 at 100%. The original hash serialization and function bodies are retained, including Python rounding; changing string representations, the time format, or ordering can change the split.

SNOTEL U/V assignment uses seed `20260921`, not the date of a later diagnostic analysis. The 30% holdout count is allocated across the existing geographic/elevation strata by the largest-remainder rule, and stations within each stratum are ranked by `SHA256(seed|external_station_key)`. The eligible roster and strata were frozen before model evaluation and reused by reset. The included function reproduces assignments on that eligible roster; it does not rerun the full original upstream quality-control and duplicate-screening pipeline. Eligibility required the audited source-independence checks, at least 80% valid test times, the interpolation-domain condition, and land at all four interpolation corners. This does not establish independence from upstream analysis products or verify a uniform 2 m SNOTEL sensor height.

## Run locally

Use Python 3 with NumPy and pandas. No GPU, PyTorch, model checkpoint, or observation temperatures are needed for these commands.

```bash
python algorithms/snotel_role_assignment.py
python algorithms/replay_partitions.py --split val --time 2025010100
python algorithms/replay_partitions.py --split test --time 2025070100 --coverage 0.25 --replicate 0
python algorithms/replay_partitions.py --split train --time 2023010112 --realization 0
python algorithms/rebuild_ghcnh_roles.py --output-dir ../ghcnh_role_replay
```

The replay command prints the candidate pool, selected input IDs, query IDs, available permanent holdout IDs, and a partition hash. For training and validation, its partition hash uses the original cache serialization. For test, the hash is a reproducibility digest generated from the same rules; it is not claimed to be an archived training-cache hash.

Compare the generated GHCNh role assignments and ID lists against the frozen files; the role names in the generator's original output remain `development` and `permanent_holdout`. The exact original file checksums and extraction locations are listed in `fixed_splits_manifest.json`. Paths in that manifest are relative to the original project root; no local drive, server mount, or private user directory is required by the public algorithms. The original source scripts containing machine-specific paths are retained only in the internal audit and are not copied into this package.

Public weather-station identifiers, names, coordinates, network metadata, and availability counts are retained to reproduce the splits. No personal contact information, credentials, or account identifiers were found in these selected metadata files. This local technical inspection does not replace checking upstream dataset redistribution terms before an eventual public release.
