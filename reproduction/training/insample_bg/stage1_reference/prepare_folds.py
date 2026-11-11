"""Freeze four half-year out-of-fold Stage-1 training/selection manifests."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

FOLD_STARTS = (
    datetime(2023, 1, 1, tzinfo=timezone.utc), datetime(2023, 7, 1, tzinfo=timezone.utc),
    datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 7, 1, tzinfo=timezone.utc),
    datetime(2025, 1, 1, tzinfo=timezone.utc),
)


def stamp(value: str) -> datetime:
    return datetime.strptime(value, "%Y%m%d%H").replace(tzinfo=timezone.utc)


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        return list(reader), list(reader.fieldnames or [])


def write_rows(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    if not rows:
        raise ValueError(f"Refusing empty manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_folds(rows: list[dict[str, str]], embargo_hours: int = 24, val_fraction: float = 0.1):
    if not 0 < val_fraction < 0.5:
        raise ValueError("Validation fraction must be between 0 and 0.5")
    train_rows = sorted((r for r in rows if FOLD_STARTS[0] <= stamp(r["valid_time"]) < FOLD_STARTS[-1]), key=lambda r: r["valid_time"])
    ids = [r["valid_time"] for r in train_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Source manifest contains duplicate training valid_time")
    outputs = {}
    for fold in range(4):
        begin, end = FOLD_STARTS[fold:fold + 2]
        heldout = [r for r in train_rows if begin <= stamp(r["valid_time"]) < end]
        eligible = [r for r in train_rows if not begin - timedelta(hours=embargo_hours) <= stamp(r["valid_time"]) < end + timedelta(hours=embargo_hours)]
        selected_train, selected_val = [], []
        # Last 10% of each remaining half-year is an internal selection set.
        for block in range(4):
            if block == fold:
                continue
            block_rows = [r for r in eligible if FOLD_STARTS[block] <= stamp(r["valid_time"]) < FOLD_STARTS[block + 1]]
            n_val = max(1, round(len(block_rows) * val_fraction))
            selected_train.extend(block_rows[:-n_val])
            selected_val.extend(block_rows[-n_val:])
        if not heldout or not selected_train or not selected_val:
            raise ValueError(f"Fold {fold+1} is empty")
        h = {r["valid_time"] for r in heldout}
        t = {r["valid_time"] for r in selected_train}
        v = {r["valid_time"] for r in selected_val}
        if h & t or h & v or t & v:
            raise AssertionError(f"Fold {fold+1} leakage")
        outputs[f"F{fold+1}"] = {"train": selected_train, "val": selected_val, "heldout": heldout}
    union = [r["valid_time"] for item in outputs.values() for r in item["heldout"]]
    if len(union) != len(train_rows) or set(union) != set(ids):
        raise AssertionError("Held-out blocks do not partition the full training period")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--embargo-hours", type=int, default=24)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    args = parser.parse_args()
    if args.embargo_hours < 0:
        raise ValueError("Embargo hours must be nonnegative")
    rows, cols = read_rows(args.source_manifest)
    folds = build_folds(rows, args.embargo_hours, args.val_fraction)
    summary = {"source_manifest": str(args.source_manifest), "embargo_hours": args.embargo_hours,
               "internal_val_fraction_per_other_block": args.val_fraction, "folds": {}}
    for name, groups in folds.items():
        folder = args.out_root / name
        for role, entries in groups.items():
            write_rows(folder / f"manifest_{role}.csv", entries, cols)
        summary["folds"][name] = {role: {"n": len(entries), "start": entries[0]["valid_time"],
                                          "end": entries[-1]["valid_time"]} for role, entries in groups.items()}
    (args.out_root / "fold_plan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
