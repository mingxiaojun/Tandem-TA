"""Assemble train OOF and val/test four-fold ensemble backgrounds."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path, PurePosixPath

import numpy as np

from prepare_folds import FOLD_STARTS, stamp

SPLITS = ("train", "val", "test")
PathMap = tuple[str, Path]


def parse_path_maps(values: list[str] | None) -> tuple[PathMap, ...]:
    mappings = []
    for value in values or []:
        if "=" not in value:
            raise ValueError(f"Path map must be SERVER_PREFIX=LOCAL_PREFIX: {value}")
        server, local = value.split("=", 1)
        server = server.rstrip("/")
        if not server.startswith("/") or not local:
            raise ValueError(f"Invalid path map: {value}")
        mappings.append((server, Path(local).resolve()))
    return tuple(mappings)


def resolve_data_path(value: str, path_maps: tuple[PathMap, ...] = ()) -> Path:
    raw = Path(value)
    if raw.exists():
        return raw
    normalized = value.replace("\\", "/")
    for server, local in path_maps:
        if normalized == server or normalized.startswith(server + "/"):
            relative = PurePosixPath(normalized[len(server):].lstrip("/"))
            candidate = local.joinpath(*relative.parts)
            if candidate.exists():
                return candidate
            raise FileNotFoundError(f"Mapped path does not exist: {value} -> {candidate}")
    raise FileNotFoundError(f"Path does not exist and no path map matched: {value}")


def manifest_path(path: Path, path_maps: tuple[PathMap, ...] = ()) -> str:
    resolved = path.resolve()
    for server, local in path_maps:
        try:
            relative = resolved.relative_to(local)
        except ValueError:
            continue
        suffix = relative.as_posix()
        return server if not suffix else f"{server}/{suffix}"
    return str(resolved)


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    keys = [row["valid_time"] for row in rows]
    if not rows or len(keys) != len(set(keys)):
        raise ValueError(f"Empty or duplicate valid_time in {path}")
    return {row["valid_time"]: row for row in rows}


def save_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def fold_for_time(value: str) -> str:
    time = stamp(value)
    for fold in range(4):
        if FOLD_STARTS[fold] <= time < FOLD_STARTS[fold + 1]:
            return f"F{fold+1}"
    raise ValueError(f"Training time outside four held-out blocks: {value}")


def build(full_root: Path, folds_root: Path, out_root: Path,
          path_maps: tuple[PathMap, ...] = ()) -> dict:
    summaries = {}
    for split in SPLITS:
        full = read_manifest(full_root / f"manifest_{split}.csv")
        folds = {
            f"F{i}": read_manifest(
                folds_root / f"F{i}" / "inference" / f"manifest_{split}.csv"
            )
            for i in range(1, 5)
        }
        for name, lookup in folds.items():
            if set(lookup) != set(full):
                raise ValueError(f"Incomplete {name} {split} inference: {len(lookup)} versus {len(full)}")
        hybrid, ensemble, mean_all = [], [], []
        for time, formal_row in full.items():
            paths = [
                resolve_data_path(folds[f"F{i}"][time]["corrected_t2m_npy"], path_maps)
                for i in range(1, 5)
            ]
            arrays = [np.load(path, mmap_mode="r") for path in paths]
            shape = arrays[0].shape
            if any(a.shape != shape for a in arrays):
                raise ValueError(f"Fold grid mismatch: {split} {time}")
            means = np.mean(np.stack(arrays, axis=0).astype(np.float64), axis=0).astype(np.float32)
            path = out_root / "fold_mean_all" / "fields" / split / f"fourfold-mean-{time}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(path)
            np.save(path, means)
            mean_row = formal_row.copy()
            mean_row["corrected_t2m_npy"] = manifest_path(path, path_maps)
            mean_row["predicted_bias_npy"] = ""
            mean_row["source_model"] = "mean(F1,F2,F3,F4)"
            mean_all.append(mean_row)
            if split == "train":
                name = fold_for_time(time)
                oof_row = folds[name][time].copy()
                oof_row["source_model"] = name
                hybrid.append(oof_row)
                ensemble.append(oof_row.copy())
            else:
                hy_row = formal_row.copy()
                hy_row["source_model"] = "formal"
                hybrid.append(hy_row)
                ensemble.append(mean_row.copy())
        save_manifest(out_root / "hybrid" / f"manifest_{split}.csv", hybrid)
        save_manifest(out_root / "fourfold" / f"manifest_{split}.csv", ensemble)
        save_manifest(out_root / "fold_mean_all" / f"manifest_{split}.csv", mean_all)
        summaries[split] = {"n": len(full), "hybrid_source": "OOF" if split == "train" else "formal",
                            "fourfold_source": "OOF" if split == "train" else "mean(F1,F2,F3,F4)",
                            "fold_mean_all_source": "mean(F1,F2,F3,F4)"}
    summary = {"formal_root": str(full_root), "folds_root": str(folds_root), "out_root": str(out_root),
               "splits": summaries}
    (out_root / "assembly_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--full-root", type=Path, required=True)
    p.add_argument("--folds-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--path-map", action="append", default=[], metavar="SERVER=LOCAL",
                   help="Map a server absolute-path prefix to a local path; repeat as needed")
    a = p.parse_args()
    print(json.dumps(build(a.full_root, a.folds_root, a.out_root,
                           parse_path_maps(a.path_map)), indent=2), flush=True)


if __name__ == "__main__":
    main()
