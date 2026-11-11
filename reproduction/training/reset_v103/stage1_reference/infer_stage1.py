from __future__ import annotations

import argparse
import csv
import json
import os
from argparse import Namespace
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

from biasnet_data_pipeline import (
    DATASET_ROOT,
    DEFAULT_STATS_JSON,
    DEFAULT_TEST_END,
    DEFAULT_TEST_START,
    DEFAULT_TRAIN_END,
    DEFAULT_TRAIN_START,
    DEFAULT_VAL_END,
    DEFAULT_VAL_START,
    TERRAIN_INDEX_NPY,
    BiasNetBatch,
    SplitName,
    make_dataloader,
)
from train_stage1 import DEFAULT_OUT_DIR, batch_to_device, configure_torch, make_model


DEFAULT_CHECKPOINT = DEFAULT_OUT_DIR / "best.pt"
DEFAULT_OUTPUT_ROOT = DATASET_ROOT / "biasnet_corrected_t2m"


def parse_split_list(text: str) -> tuple[SplitName, ...]:
    values = tuple(item.strip() for item in text.split(",") if item.strip())
    valid = {"train", "val", "test"}
    bad = sorted(set(values) - valid)
    if bad:
        raise argparse.ArgumentTypeError(f"Unknown split(s): {', '.join(bad)}")
    if not values:
        raise argparse.ArgumentTypeError("At least one split is required")
    return values  # type: ignore[return-value]


def parse_channels(value: Any) -> tuple[int, ...]:
    if isinstance(value, str):
        return tuple(int(x.strip()) for x in value.split(",") if x.strip())
    return tuple(int(x) for x in value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BiasNet inference and save corrected T2m fields as .npy files."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--terrain-index-npy", type=Path, default=TERRAIN_INDEX_NPY)
    parser.add_argument("--stats-json", type=Path, default=DEFAULT_STATS_JSON)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--splits", type=parse_split_list, default=("train", "val"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", dest="amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16"], default=None)
    parser.add_argument("--target-sign", choices=["hrrr_minus_gfs", "gfs_minus_hrrr"], default=None)
    parser.add_argument("--time-feature-mode", choices=["spatial", "global"], default=None)
    parser.add_argument("--train-start", default=DEFAULT_TRAIN_START)
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    parser.add_argument("--val-start", default=DEFAULT_VAL_START)
    parser.add_argument("--val-end", default=DEFAULT_VAL_END)
    parser.add_argument("--test-start", default=DEFAULT_TEST_START)
    parser.add_argument("--test-end", default=DEFAULT_TEST_END)
    parser.add_argument("--save-bias", action="store_true", help="Also save predicted HRRR-GFS bias fields.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


def load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def merged_model_args(cli_args: argparse.Namespace, ckpt_args: dict) -> Namespace:
    values = {
        "gfs_channels": 25,
        "terrain_channels": 8,
        "latlon_channels": 2,
        "time_channels": 6,
        "out_channels": 1,
        "channels": (64, 128, 256, 512),
        "branch_channels": (32, 64, 128, 256),
        "down_mode": "stride_conv",
        "up_mode": "bilinear",
        "dropout": 0.0,
        "model_type": "three_branch_stage1",
        "attention_heads": 8,
        "attention_window": 8,
        "cross_attention_heads": 4,
        "cross_attention_window": 4,
        "bottleneck_attention_heads": 8,
        "bottleneck_sr_ratio": 4,
        "fusion_gate_init": 0.1,
        "film_init_std": 1.0e-3,
        "layerscale_init": 1.0e-2,
    }
    for key in list(values):
        if key in ckpt_args and ckpt_args[key] is not None:
            values[key] = ckpt_args[key]
    values["channels"] = parse_channels(values["channels"])
    values["branch_channels"] = parse_channels(values["branch_channels"])
    return Namespace(**values)


def load_model_from_checkpoint(path: Path, cli_args: argparse.Namespace, device: torch.device) -> tuple[torch.nn.Module, dict]:
    ckpt = load_checkpoint(path)
    ckpt_args = ckpt.get("args") or {}
    model_args = merged_model_args(cli_args, ckpt_args)
    model = make_model(model_args)
    if ckpt.get('backbone_spec') != model.backbone.spec:
        raise ValueError('Checkpoint time/attention contract differs; use archived code for old checkpoints')

    state = ckpt["model"]
    try:
        model.load_state_dict(state)
    except RuntimeError:
        prefixes = ("_orig_mod.module.", "module._orig_mod.", "_orig_mod.", "module.")
        stripped = state
        for prefix in prefixes:
            if stripped and all(key.startswith(prefix) for key in stripped):
                stripped = {key[len(prefix) :]: value for key, value in stripped.items()}
        model.load_state_dict(stripped)

    model.to(device)
    model.eval()
    return model, ckpt_args


def make_split_loader(split: SplitName, args: argparse.Namespace, ckpt_args: dict):
    target_sign = args.target_sign or ckpt_args.get("target_sign", "hrrr_minus_gfs")
    time_feature_mode = args.time_feature_mode or ckpt_args.get("time_feature_mode", "spatial")
    return make_dataloader(
        split=split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        dataset_root=args.dataset_root,
        terrain_index_npy=args.terrain_index_npy,
        stats_json=args.stats_json,
        train_start=args.train_start,
        train_end=args.train_end,
        val_start=args.val_start,
        val_end=args.val_end,
        test_start=args.test_start,
        test_end=args.test_end,
        target_sign=target_sign,
        time_feature_mode=time_feature_mode,
    )


def denormalize_target(loader, tensor: torch.Tensor) -> torch.Tensor:
    return loader.dataset.denormalize_target(tensor)


def corrected_output_name(meta: dict[str, list], index: int) -> str:
    init_time = meta["gfs_init_time"][index]
    fxx = meta["gfs_fxx"][index]
    valid_time = meta["valid_time"][index]
    return f"biasnet-corrected-t2m-gfs-{init_time}-{fxx}-valid-{valid_time}.npy"


def bias_output_name(meta: dict[str, list], index: int) -> str:
    init_time = meta["gfs_init_time"][index]
    fxx = meta["gfs_fxx"][index]
    valid_time = meta["valid_time"][index]
    return f"biasnet-pred-bias-hrrr-minus-gfs-{init_time}-{fxx}-valid-{valid_time}.npy"


def save_manifest(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def run_split(model: torch.nn.Module, split: SplitName, args: argparse.Namespace, ckpt_args: dict, device: torch.device) -> int:
    loader = make_split_loader(split, args, ckpt_args)
    corrected_dir = args.output_root
    bias_dir = args.output_root / "predicted_bias_hrrr_minus_gfs"
    corrected_dir.mkdir(parents=True, exist_ok=True)
    if args.save_bias:
        bias_dir.mkdir(parents=True, exist_ok=True)

    target_sign = args.target_sign or ckpt_args.get("target_sign", "hrrr_minus_gfs")
    use_amp = args.amp and device.type == "cuda"
    amp_dtype_name = args.amp_dtype or ckpt_args.get("amp_dtype", "bf16")
    autocast_dtype = torch.bfloat16 if amp_dtype_name == "bf16" else torch.float16
    rows: list[dict] = []
    saved = 0

    for batch in loader:
        batch = batch_to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
            pred_norm = model(batch.gfs, batch.terrain, batch.latlon, batch.time_features)
        # NumPy cannot represent torch.bfloat16. Autocast inference may return
        # BF16 predictions, so convert them to FP32 before exporting arrays.
        pred_bias = denormalize_target(loader, pred_norm).detach().float().cpu().numpy()[:, 0]

        for i in range(pred_bias.shape[0]):
            if args.max_samples is not None and saved >= args.max_samples:
                save_manifest(args.output_root / f"manifest_{split}.csv", rows)
                return saved

            gfs_t2m = np.load(batch.meta["gfs_npy"][i], mmap_mode="r")[0].astype(np.float32)
            correction = pred_bias[i] if target_sign == "hrrr_minus_gfs" else -pred_bias[i]
            corrected = (gfs_t2m + correction).astype(np.float32)

            corrected_path = corrected_dir / corrected_output_name(batch.meta, i)
            if corrected_path.exists() and not args.overwrite:
                raise FileExistsError(f"{corrected_path} exists. Use --overwrite to replace existing outputs.")
            np.save(corrected_path, corrected)

            bias_path = ""
            if args.save_bias:
                bias = correction.astype(np.float32)
                bias_path_obj = bias_dir / bias_output_name(batch.meta, i)
                if bias_path_obj.exists() and not args.overwrite:
                    raise FileExistsError(f"{bias_path_obj} exists. Use --overwrite to replace existing outputs.")
                np.save(bias_path_obj, bias)
                bias_path = str(bias_path_obj)

            rows.append(
                {
                    "split": split,
                    "valid_time": batch.meta["valid_time"][i],
                    "gfs_init_time": batch.meta["gfs_init_time"][i],
                    "gfs_fxx": batch.meta["gfs_fxx"][i],
                    "corrected_t2m_npy": str(corrected_path),
                    "predicted_bias_npy": bias_path,
                    "gfs_npy": batch.meta["gfs_npy"][i],
                    "hrrr_t2m_npy": batch.meta["hrrr_t2m_npy"][i],
                    "err_npy": batch.meta["err_npy"][i],
                }
            )
            saved += 1
            if saved % 100 == 0:
                print(f"{split}: saved {saved}/{len(loader.dataset)}", flush=True)

    save_manifest(args.output_root / f"manifest_{split}.csv", rows)
    return saved


def main() -> None:
    args = parse_args()
    args.output_root = Path(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    configure_torch(device)
    model, ckpt_args = load_model_from_checkpoint(args.checkpoint, args, device)

    metadata = {
        "checkpoint": str(args.checkpoint),
        "dataset_root": str(args.dataset_root),
        "stats_json": str(args.stats_json),
        "terrain_index_npy": str(args.terrain_index_npy),
        "output_root": str(args.output_root),
        "splits": list(args.splits),
        "output": "corrected_t2m = gfs_t2m + predicted_hrrr_minus_gfs_bias",
        "save_bias": args.save_bias,
        "device": str(device),
        "amp": args.amp and device.type == "cuda",
        "amp_dtype": args.amp_dtype or ckpt_args.get("amp_dtype", "bf16"),
    }
    (args.output_root / "inference_config.json").write_text(
        json.dumps(metadata, indent=2, default=str),
        encoding="utf-8",
    )

    total = 0
    for split in args.splits:
        count = run_split(model, split, args, ckpt_args, device)
        total += count
        print(f"{split}: saved {count} corrected fields", flush=True)
    print(f"Done. Saved {total} corrected fields under {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
