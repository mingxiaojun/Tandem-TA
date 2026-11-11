from __future__ import annotations

import argparse
import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Sampler

from biasnet_normalization import (
    array_channel_mean_std,
    get_channel_stats,
    load_stats,
    normalize_latlon,
    running_channel_mean_std,
    save_stats,
)


try:
    pd.options.future.infer_string = False
except Exception:
    pass

try:
    pd.options.mode.string_storage = "python"
except Exception:
    pass


PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_ROOT = Path(
    os.environ.get(
        "BIASNET_DATASET_ROOT",
        "/online1/linxin_group/wangmingming/data/gfs_hrrr_t2m_dataset_common_grid_f012",
    )
)
TERRAIN_INDEX_NPY = PROJECT_ROOT / "glo30_terrain_indices_common_grid.npy"
DEFAULT_STATS_JSON = PROJECT_ROOT / "biasnet_normalization_stats.json"


TargetSign = Literal["hrrr_minus_gfs", "gfs_minus_hrrr"]
SplitName = Literal["train", "val", "test", "all"]
StatsSplit = Literal["train", "all"]
LonConvention = Literal["west_positive", "east_positive", "auto"]
TimeFeatureMode = Literal["spatial", "global"]

DEFAULT_TRAIN_START = "2023-01-01"
DEFAULT_TRAIN_END = "2024-12-31 23:59:59"
DEFAULT_VAL_START = "2025-01-01"
DEFAULT_VAL_END = "2025-06-30 23:59:59"
DEFAULT_TEST_START = "2025-07-01"
DEFAULT_TEST_END = "2026-06-30 23:59:59"


@dataclass(frozen=True)
class BiasNetBatch:
    gfs: torch.Tensor
    gfs_t2m: torch.Tensor
    terrain: torch.Tensor
    latlon: torch.Tensor
    time_features: torch.Tensor
    target: torch.Tensor
    target_valid: torch.Tensor
    month_index: torch.Tensor
    meta: dict[str, list]


def safe_read_manifest_csv(path: str | Path) -> pd.DataFrame:
    # Pandas/Arrow string handling has caused native access violations in this
    # environment while reading manifest.csv.  Use the stdlib CSV reader for
    # this small metadata table, then build an object-dtype DataFrame.
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = [
            {str(k).strip(): str(v).strip() for k, v in row.items() if k is not None}
            for row in reader
        ]
        columns = [str(name).strip() for name in (reader.fieldnames or [])]
    return pd.DataFrame(rows, columns=columns, dtype=object)


def stamp_to_datetime(stamps: pd.Series) -> pd.Series:
    text = stamps.astype(str).str.strip()
    dt = pd.to_datetime(text, format="%Y%m%d%H", utc=True, errors="coerce")
    bad = dt.isna()
    if bad.any():
        dt.loc[bad] = pd.to_datetime(text[bad], utc=True, errors="coerce")
    return dt


def _local_path_candidates(path_text: str, dataset_root: Path) -> list[Path]:
    """Resolve manifests created on Windows after moving the dataset to Linux."""
    text = str(path_text).strip()
    p = Path(text)
    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p)

    normalized = text.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    lower_parts = [part.lower() for part in parts]
    idx = next(
        (i for i, part in enumerate(lower_parts) if part.startswith("gfs_hrrr_t2m_dataset_common_grid")),
        None,
    )
    if idx is not None:
        candidates.append(dataset_root.joinpath(*parts[idx + 1 :]))
    elif not p.is_absolute() and not re.match(r"^[A-Za-z]:[/\\]", text):
        candidates.append(dataset_root / p)

    # Keep order while removing duplicates.
    return list(dict.fromkeys(candidates))


def resolve_manifest_path(path_value: object, dataset_root: Path, must_exist: bool = True) -> str:
    text = str(path_value).strip()
    for candidate in _local_path_candidates(text, dataset_root):
        if candidate.exists():
            return str(candidate)
    if must_exist:
        tried = ", ".join(str(c) for c in _local_path_candidates(text, dataset_root))
        raise FileNotFoundError(f"Could not resolve manifest path {text!r}. Tried: {tried}")
    p = Path(text)
    return str(p if p.is_absolute() else dataset_root / p)


def load_manifest(dataset_root: Path = DATASET_ROOT, manifest_csv: Path | None = None) -> pd.DataFrame:
    dataset_root = Path(dataset_root)
    manifest_path = Path(manifest_csv) if manifest_csv is not None else dataset_root / "manifest.csv"
    manifest = safe_read_manifest_csv(manifest_path)

    required = {"valid_time", "gfs_npy", "err_npy"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise KeyError(f"manifest.csv is missing required columns: {', '.join(missing)}")

    manifest["time"] = stamp_to_datetime(manifest["valid_time"])
    if manifest["time"].isna().any():
        bad = manifest.loc[manifest["time"].isna(), "valid_time"].head(5).tolist()
        raise ValueError(f"Failed to parse valid_time values, examples: {bad}")

    for col in ["gfs_npy", "err_npy", "hrrr_t2m_npy"]:
        if col in manifest.columns:
            manifest[col] = manifest[col].map(lambda value: resolve_manifest_path(value, dataset_root))

    return manifest.sort_values("time").reset_index(drop=True)


def split_manifest(
    manifest: pd.DataFrame,
    split: SplitName,
    train_fraction: float = 0.8,
    val_fraction: float = 0.1,
    train_start: str = DEFAULT_TRAIN_START,
    train_end: str = DEFAULT_TRAIN_END,
    val_start: str = DEFAULT_VAL_START,
    val_end: str = DEFAULT_VAL_END,
    test_start: str = DEFAULT_TEST_START,
    test_end: str = DEFAULT_TEST_END,
) -> pd.DataFrame:
    if split == "all":
        return manifest.reset_index(drop=True).copy()
    ranges = {
        "train": (train_start, train_end),
        "val": (val_start, val_end),
        "test": (test_start, test_end),
    }
    if split not in ranges:
        raise ValueError(f"Unknown split: {split}")
    start_text, end_text = ranges[split]
    start = pd.Timestamp(start_text, tz="UTC")
    end = pd.Timestamp(end_text, tz="UTC")
    if end < start:
        raise ValueError(f"{split} split end must be >= start")
    mask = (manifest["time"] >= start) & (manifest["time"] <= end)
    out = manifest.loc[mask]
    return out.reset_index(drop=True).copy()


def lon_to_east_degrees(lon: np.ndarray, convention: LonConvention = "west_positive") -> np.ndarray:
    lon_arr = np.asarray(lon, dtype=np.float32)
    if convention == "west_positive":
        return np.where(lon_arr > 0.0, -lon_arr, lon_arr).astype(np.float32)
    if convention == "east_positive":
        return np.where(lon_arr > 180.0, lon_arr - 360.0, lon_arr).astype(np.float32)
    if convention == "auto":
        if float(np.nanmax(lon_arr)) > 180.0:
            return np.where(lon_arr > 180.0, lon_arr - 360.0, lon_arr).astype(np.float32)
        if float(np.nanmin(lon_arr)) < 0.0:
            return lon_arr.astype(np.float32)
        return lon_arr.astype(np.float32)
    raise ValueError(f"Unknown longitude convention: {convention}")


def make_global_time_features(times: pd.Series) -> np.ndarray:
    from time_encoding import utc_time_vector
    return np.stack([utc_time_vector(t) for t in times])


def make_spatial_time_features(time: pd.Timestamp, lon_east: np.ndarray) -> np.ndarray:
    from time_encoding import spatial_time_features
    return spatial_time_features(time, lon_east)


def compute_normalization_stats(
    dataset_root: Path = DATASET_ROOT,
    terrain_index_npy: Path = TERRAIN_INDEX_NPY,
    out_json: Path = DEFAULT_STATS_JSON,
    split: StatsSplit = "train",
    train_fraction: float = 0.8,
    val_fraction: float = 0.1,
    train_start: str = DEFAULT_TRAIN_START,
    train_end: str = DEFAULT_TRAIN_END,
    val_start: str = DEFAULT_VAL_START,
    val_end: str = DEFAULT_VAL_END,
    test_start: str = DEFAULT_TEST_START,
    test_end: str = DEFAULT_TEST_END,
    max_samples: int | None = None,
    target_sign: TargetSign = "hrrr_minus_gfs",
    gfs_channels: int = 25,
    manifest_csv: Path | None = None,
) -> dict:
    manifest = load_manifest(dataset_root, manifest_csv)
    if split == "train" and manifest_csv is None:
        manifest = split_manifest(
            manifest,
            "train",
            train_fraction,
            val_fraction,
            train_start,
            train_end,
            val_start,
            val_end,
            test_start,
            test_end,
        )
    elif split not in ("train", "all"):
        raise ValueError(f"Unknown stats split: {split}")
    if max_samples is not None:
        manifest = manifest.iloc[:max_samples].copy()

    print(f"Computing stats from {len(manifest)} {split} samples", flush=True)
    gfs_stats = running_channel_mean_std(manifest["gfs_npy"].tolist(), channels=gfs_channels)
    target_stats = running_channel_mean_std(manifest["err_npy"].tolist(), channels=None)
    if target_sign == "hrrr_minus_gfs":
        target_stats.mean = -target_stats.mean

    terrain = np.load(terrain_index_npy, mmap_mode="r")
    terrain_stats = array_channel_mean_std(np.asarray(terrain, dtype=np.float32))

    stats = {
        "description": "Normalization statistics for BiasNet GFS-HRRR T2m pipeline.",
        "dataset_root": str(Path(dataset_root)),
        "terrain_index_npy": str(Path(terrain_index_npy)),
        "split_for_stats": split,
        "split_method": "date_range",
        "train_fraction": train_fraction,
        "val_fraction": val_fraction,
        "split_ranges_utc": {
            "train": [train_start, train_end],
            "val": [val_start, val_end],
            "test": [test_start, test_end],
        },
        "max_samples": max_samples,
        "manifest_csv": str(manifest_csv) if manifest_csv is not None else None,
        "target_sign": target_sign,
        "gfs": {"method": "per-channel z-score", **gfs_stats.as_json()},
        "terrain": {"method": "per-channel z-score on fixed terrain stack", **terrain_stats.as_json()},
        "latlon": {"method": "min-max to [-1, 1] using target grid extent"},
        "time": {
            "method": "periodic encoding",
            "global_order": ["hour_sin", "hour_cos", "doy_sin", "doy_cos"],
            "spatial_order": [
                "hour_sin",
                "hour_cos",
                "doy_sin",
                "doy_cos",
                "local_hour_sin",
                "local_hour_cos",
            ],
        },
        "target": {"method": "single-channel z-score", **target_stats.as_json()},
    }
    save_stats(out_json, stats)
    print(f"Saved stats to {out_json}", flush=True)
    return stats


class BiasNetDataset(Dataset):
    def __init__(
        self,
        dataset_root: Path = DATASET_ROOT,
        terrain_index_npy: Path = TERRAIN_INDEX_NPY,
        stats_json: Path = DEFAULT_STATS_JSON,
        split: SplitName = "train",
        train_fraction: float = 0.8,
        val_fraction: float = 0.1,
        train_start: str = DEFAULT_TRAIN_START,
        train_end: str = DEFAULT_TRAIN_END,
        val_start: str = DEFAULT_VAL_START,
        val_end: str = DEFAULT_VAL_END,
        test_start: str = DEFAULT_TEST_START,
        test_end: str = DEFAULT_TEST_END,
        target_sign: TargetSign = "hrrr_minus_gfs",
        normalize_target: bool = True,
        time_feature_mode: TimeFeatureMode = "spatial",
        lon_convention: LonConvention = "west_positive",
        manifest_csv: Path | None = None,
    ):
        self.dataset_root = Path(dataset_root)
        self.terrain_index_npy = Path(terrain_index_npy)
        self.stats_json = Path(stats_json)
        self.stats = load_stats(self.stats_json)
        self.target_sign = target_sign
        self.normalize_target = normalize_target
        self.time_feature_mode = time_feature_mode

        manifest = load_manifest(self.dataset_root, manifest_csv)
        self.manifest = manifest if manifest_csv is not None else split_manifest(
            manifest, split, train_fraction, val_fraction,
            train_start, train_end, val_start, val_end, test_start, test_end,
        )

        terrain = np.load(self.terrain_index_npy, mmap_mode="r").astype(np.float32)
        terrain_stats = get_channel_stats(self.stats, "terrain")
        self.terrain = terrain_stats.normalize(terrain)

        lat = np.load(self.dataset_root / "target_lat.npy", mmap_mode="r").astype(np.float32)
        lon = np.load(self.dataset_root / "target_lon_west.npy", mmap_mode="r").astype(np.float32)
        self.latlon = normalize_latlon(lat, lon)
        self.lon_east = lon_to_east_degrees(lon, lon_convention)

        self.global_time_features = make_global_time_features(self.manifest["time"])
        self.gfs_stats = get_channel_stats(self.stats, "gfs")
        self.target_mean = float(np.asarray(self.stats["target"]["mean"], dtype=np.float32).reshape(-1)[0])
        self.target_std = float(np.asarray(self.stats["target"]["std"], dtype=np.float32).reshape(-1)[0])
        stats_target_sign = self.stats.get("target_sign")
        if stats_target_sign is not None and stats_target_sign != self.target_sign:
            raise ValueError(
                f"Stats target_sign={stats_target_sign!r} does not match requested target_sign={self.target_sign!r}"
            )
        if self.manifest.empty:
            raise ValueError(f"No samples found for split={split}")

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict:
        row = self.manifest.iloc[idx]

        gfs_raw = np.load(row["gfs_npy"], mmap_mode="r").astype(np.float32)
        if gfs_raw.ndim != 3 or gfs_raw.shape[0] != len(self.gfs_stats.mean):
            raise ValueError(f"Unexpected GFS shape {gfs_raw.shape} in {row['gfs_npy']}")
        gfs = self.gfs_stats.normalize(gfs_raw)

        target = np.load(row["err_npy"], mmap_mode="r").astype(np.float32)
        if self.target_sign == "hrrr_minus_gfs":
            target = -target
        target_valid = np.isfinite(target)
        if self.normalize_target:
            target = (target - self.target_mean) / self.target_std
        target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        if self.time_feature_mode == "global":
            time_features = self.global_time_features[idx]
        elif self.time_feature_mode == "spatial":
            time_features = make_spatial_time_features(row["time"], self.lon_east)
        else:
            raise ValueError(f"Unknown time_feature_mode: {self.time_feature_mode}")

        meta = {
            "gfs_init_time": str(row.get("gfs_init_time", "")),
            "gfs_fxx": str(row.get("gfs_fxx", "")),
            "valid_time": str(row.get("valid_time", "")),
            "gfs_npy": str(row["gfs_npy"]),
            "err_npy": str(row["err_npy"]),
            "hrrr_t2m_npy": str(row.get("hrrr_t2m_npy", "")),
        }

        return {
            "gfs": torch.from_numpy(np.asarray(gfs, dtype=np.float32)),
            "gfs_t2m": torch.from_numpy(gfs_raw[0:1]),
            "terrain": torch.from_numpy(np.asarray(self.terrain, dtype=np.float32)),
            "latlon": torch.from_numpy(np.asarray(self.latlon, dtype=np.float32)),
            "time_features": torch.from_numpy(np.asarray(time_features, dtype=np.float32)),
            "target": torch.from_numpy(target[None, ...].astype(np.float32)),
            "target_valid": torch.from_numpy(target_valid[None, ...]),
            "month_index": int(row["time"].month) - 1,
            "meta": meta,
        }

    def denormalize_target(self, y: torch.Tensor) -> torch.Tensor:
        if not self.normalize_target:
            return y
        return y * self.target_std + self.target_mean


def biasnet_collate(batch: list[dict]) -> BiasNetBatch:
    meta_keys = batch[0]["meta"].keys()
    return BiasNetBatch(
        gfs=torch.stack([item["gfs"] for item in batch], dim=0),
        gfs_t2m=torch.stack([item["gfs_t2m"] for item in batch], dim=0),
        terrain=torch.stack([item["terrain"] for item in batch], dim=0),
        latlon=torch.stack([item["latlon"] for item in batch], dim=0),
        time_features=torch.stack([item["time_features"] for item in batch], dim=0),
        target=torch.stack([item["target"] for item in batch], dim=0),
        target_valid=torch.stack([item["target_valid"] for item in batch], dim=0),
        month_index=torch.tensor([item["month_index"] for item in batch], dtype=torch.long),
        meta={key: [item["meta"][key] for item in batch] for key in meta_keys},
    )


class DistributedEvalSampler(Sampler[int]):
    """Shard evaluation data without padding or duplicated samples."""

    def __init__(self, dataset: Dataset, rank: int, world_size: int) -> None:
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self) -> int:
        return (len(self.dataset) + self.world_size - 1 - self.rank) // self.world_size


def make_dataloader(
    split: SplitName = "train",
    batch_size: int = 2,
    num_workers: int = 0,
    shuffle: bool | None = None,
    distributed_rank: int = 0,
    distributed_world_size: int = 1,
    drop_last: bool = False,
    **dataset_kwargs,
) -> DataLoader:
    if shuffle is None:
        shuffle = split == "train"
    ds = BiasNetDataset(split=split, **dataset_kwargs)
    sampler = None
    if distributed_world_size > 1:
        if split == "train":
            sampler = DistributedSampler(
                ds,
                num_replicas=distributed_world_size,
                rank=distributed_rank,
                shuffle=shuffle,
                drop_last=drop_last,
            )
        else:
            sampler = DistributedEvalSampler(ds, distributed_rank, distributed_world_size)
        shuffle = False
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=drop_last,
        collate_fn=biasnet_collate,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect BiasNet data pipeline or compute normalization stats.")
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--terrain-index-npy", type=Path, default=TERRAIN_INDEX_NPY)
    parser.add_argument("--stats-json", type=Path, default=DEFAULT_STATS_JSON)
    parser.add_argument("--compute-stats", action="store_true")
    parser.add_argument("--max-stat-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--train-start", default=DEFAULT_TRAIN_START)
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    parser.add_argument("--val-start", default=DEFAULT_VAL_START)
    parser.add_argument("--val-end", default=DEFAULT_VAL_END)
    parser.add_argument("--test-start", default=DEFAULT_TEST_START)
    parser.add_argument("--test-end", default=DEFAULT_TEST_END)
    parser.add_argument("--time-feature-mode", choices=["spatial", "global"], default="spatial")
    parser.add_argument("--target-sign", choices=["hrrr_minus_gfs", "gfs_minus_hrrr"], default="hrrr_minus_gfs")
    args = parser.parse_args()

    if args.compute_stats or not args.stats_json.exists():
        compute_normalization_stats(
            dataset_root=args.dataset_root,
            terrain_index_npy=args.terrain_index_npy,
            out_json=args.stats_json,
            max_samples=args.max_stat_samples,
            train_start=args.train_start,
            train_end=args.train_end,
            val_start=args.val_start,
            val_end=args.val_end,
            test_start=args.test_start,
            test_end=args.test_end,
            target_sign=args.target_sign,
        )

    loader = make_dataloader(
        split="train",
        batch_size=args.batch_size,
        dataset_root=args.dataset_root,
        terrain_index_npy=args.terrain_index_npy,
        stats_json=args.stats_json,
        train_start=args.train_start,
        train_end=args.train_end,
        val_start=args.val_start,
        val_end=args.val_end,
        test_start=args.test_start,
        test_end=args.test_end,
        target_sign=args.target_sign,
        time_feature_mode=args.time_feature_mode,
        shuffle=False,
    )
    batch = next(iter(loader))
    print("Batch shapes:")
    print(f"  gfs           {tuple(batch.gfs.shape)}")
    print(f"  terrain       {tuple(batch.terrain.shape)}")
    print(f"  latlon        {tuple(batch.latlon.shape)}")
    print(f"  time_features {tuple(batch.time_features.shape)}")
    print(f"  target        {tuple(batch.target.shape)}")
    print(f"  valid_time    {batch.meta['valid_time'][:3]}")


if __name__ == "__main__":
    main()
