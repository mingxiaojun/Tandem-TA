from __future__ import annotations

import argparse
from training_support import (add_monitor_args, checkpoint_metadata, StepMonitor,
    prepare_monitor, transfer_optimizer, suppress_frozen_updates, write_runtime)
from models.tandem import unwrap, canonical_state
import contextlib
import csv
import importlib.util
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Literal

# Windows conda environments can load Intel OpenMP through both PyTorch/MKL and
# plotting dependencies.  Without this, matplotlib.savefig may abort the whole
# Python process with no ordinary traceback.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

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
    compute_normalization_stats,
    make_dataloader,
)
from models import Stage1Model
from physics_losses import PhysicalConstraintLoss, PhysicsLossWeights


DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "runs" / "stage1"
DEFAULT_PHYSICS_STATS_JSON = Path(__file__).resolve().parent / "physics_loss_stats.json"


def parse_channels(text: str) -> tuple[int, ...]:
    try:
        channels = tuple(int(x.strip()) for x in str(text).split(",") if x.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Could not parse channels: {text}") from exc
    if len(channels) < 2:
        raise argparse.ArgumentTypeError("--channels needs at least two values, e.g. 64,128")
    if any(c <= 0 for c in channels):
        raise argparse.ArgumentTypeError("--channels values must be positive")
    return channels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BiasNet for GFS-HRRR T2m bias correction.")

    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--terrain-index-npy", type=Path, default=TERRAIN_INDEX_NPY)
    parser.add_argument("--stats-json", type=Path, default=DEFAULT_STATS_JSON)
    parser.add_argument("--physics-stats-json", type=Path, default=DEFAULT_PHYSICS_STATS_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--manifest-root", type=Path, default=None,
                        help="Folder containing fold-only manifest_train.csv and manifest_val.csv")
    parser.add_argument("--compute-stats", action="store_true")
    parser.add_argument("--max-stat-samples", type=int, default=None)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size per GPU/process.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers per GPU/process.")
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dist-backend", choices=["nccl", "gloo"], default=None)
    parser.add_argument("--local-rank", "--local_rank", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--amp", dest="amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run the model through torch.compile when available.",
    )
    parser.add_argument("--compile-mode", default="default", choices=["default", "reduce-overhead", "max-autotune"])

    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--train-start", default=DEFAULT_TRAIN_START)
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    parser.add_argument("--val-start", default=DEFAULT_VAL_START)
    parser.add_argument("--val-end", default=DEFAULT_VAL_END)
    parser.add_argument("--test-start", default=DEFAULT_TEST_START)
    parser.add_argument("--test-end", default=DEFAULT_TEST_END)
    parser.add_argument("--target-sign", choices=["hrrr_minus_gfs", "gfs_minus_hrrr"], default="hrrr_minus_gfs")
    parser.add_argument("--time-feature-mode", choices=["spatial", "global"], default="spatial")
    parser.add_argument("--loss", choices=["mse", "l1", "smooth_l1"], default="smooth_l1")
    parser.add_argument("--smooth-l1-beta", type=float, default=1.0)
    parser.add_argument("--physics-loss", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-weight", type=float, default=0.10)
    parser.add_argument("--terrain-weight", type=float, default=0.05)
    parser.add_argument("--increment-weight", type=float, default=0.01)
    parser.add_argument("--spectrum-weight", type=float, default=0.0)
    parser.add_argument("--physics-warmup-epochs", type=int, default=5)
    parser.add_argument("--gradient-scale", type=float, default=0.05)
    parser.add_argument("--terrain-scale", type=float, default=0.05)
    parser.add_argument("--increment-scale", type=float, default=1.0)
    parser.add_argument("--spectrum-scale", type=float, default=1.0)

    parser.add_argument("--gfs-channels", type=int, default=25)
    parser.add_argument("--terrain-channels", type=int, default=8)
    parser.add_argument("--latlon-channels", type=int, default=2)
    parser.add_argument("--time-channels", type=int, default=6)
    parser.add_argument("--out-channels", type=int, default=1)
    parser.add_argument("--channels", type=parse_channels, default=(64, 128, 256, 512))
    parser.add_argument("--branch-channels", type=parse_channels, default=(32, 64, 128, 256))
    parser.add_argument("--down-mode", choices=["stride_conv", "maxpool"], default="stride_conv")
    parser.add_argument("--up-mode", choices=["bilinear", "transposed_conv"], default="bilinear")
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--attention-window", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--model-type",
        choices=["three_branch_stage1"],
        default="three_branch_stage1",
    )
    parser.add_argument("--cross-attention-heads", type=int, default=4)
    parser.add_argument("--cross-attention-window", type=int, default=4)
    parser.add_argument("--bottleneck-attention-heads", type=int, default=8)
    parser.add_argument("--bottleneck-sr-ratio", type=int, default=4)
    parser.add_argument("--fusion-gate-init", type=float, default=0.1)
    parser.add_argument("--film-init-std", type=float, default=1.0e-3)
    parser.add_argument("--layerscale-init", type=float, default=1.0e-2)

    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--plot-every", type=int, default=5)
    parser.add_argument("--plot-samples", type=int, default=2)
    parser.add_argument("--plot-mode", choices=["error", "forecast", "both"], default="both")
    add_monitor_args(parser)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.time_feature_mode != 'spatial' or args.time_channels != 6:
        raise ValueError('This experiment uses the original six spatial time channels')
    if args.down_mode != 'stride_conv' or args.up_mode != 'bilinear':
        raise ValueError('TandemDA uses stride_conv and bilinear')
    if args.epochs < 1 and not args.eval_only:
        raise ValueError("--epochs must be >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0")
    if args.grad_accum_steps < 1:
        raise ValueError("--grad-accum-steps must be >= 1")
    if args.lr <= 0:
        raise ValueError("--lr must be > 0")
    if args.weight_decay < 0:
        raise ValueError("--weight-decay must be >= 0")
    if len(args.channels) != len(args.branch_channels):
        raise ValueError("--channels and --branch-channels must have equal depth")
    if args.manifest_root is not None:
        for name in ("manifest_train.csv", "manifest_val.csv"):
            if not (args.manifest_root / name).is_file():
                raise FileNotFoundError(args.manifest_root / name)
    if args.model_type in {"physics_fusion", "physics_fusion_v2"} and args.time_feature_mode != "spatial":
        raise ValueError(f"{args.model_type} requires --time-feature-mode spatial")
    if args.model_type in {"physics_fusion", "physics_fusion_v2"} and tuple(args.channels) != (64, 128, 256, 512):
        raise ValueError(f"{args.model_type} currently requires --channels 64,128,256,512")
    if args.film_init_std < 0:
        raise ValueError("--film-init-std must be >= 0")
    if args.layerscale_init < 0:
        raise ValueError("--layerscale-init must be >= 0")
    for name in ("gradient_weight", "terrain_weight", "increment_weight", "spectrum_weight"):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be >= 0")
    if args.physics_loss and not args.physics_stats_json.exists():
        raise FileNotFoundError(args.physics_stats_json)
    if args.eval_only and args.resume is None:
        raise ValueError("--eval-only requires --resume")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_distributed(args: argparse.Namespace) -> tuple[torch.device, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank if args.local_rank >= 0 else 0))
    distributed = world_size > 1

    if distributed:
        backend = args.dist_backend or ("nccl" if torch.cuda.is_available() else "gloo")
        if backend == "nccl" and not torch.cuda.is_available():
            raise RuntimeError("NCCL distributed training requires CUDA GPUs")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, init_method="env://")

    if str(args.device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        device = torch.device("cuda", local_rank if distributed else 0)
    else:
        device = torch.device(args.device)
    return device, rank, local_rank, world_size


def is_main_process(rank: int) -> bool:
    return rank == 0


def print_main(rank: int, *values, **kwargs) -> None:
    if is_main_process(rank):
        print(*values, **kwargs)


def configure_torch(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def batch_to_device(batch: BiasNetBatch, device: torch.device) -> BiasNetBatch:
    return BiasNetBatch(
        gfs=batch.gfs.to(device, non_blocking=True),
        gfs_t2m=batch.gfs_t2m.to(device, non_blocking=True),
        terrain=batch.terrain.to(device, non_blocking=True),
        latlon=batch.latlon.to(device, non_blocking=True),
        time_features=batch.time_features.to(device, non_blocking=True),
        target=batch.target.to(device, non_blocking=True),
        target_valid=batch.target_valid.to(device, non_blocking=True),
        month_index=batch.month_index.to(device, non_blocking=True),
        meta=batch.meta,
    )


def make_model(args):
    return Stage1Model(gfs_channels=args.gfs_channels, terrain_channels=args.terrain_channels,
        latlon_channels=args.latlon_channels, time_channels=args.time_channels,
        out_channels=args.out_channels, channels=args.channels, dropout=args.dropout,
        attention_heads=getattr(args, 'attention_heads', 8), attention_window=getattr(args, 'attention_window', 8),
        branch_channels=getattr(args, 'branch_channels', (32, 64, 128, 256)))


def maybe_compile_model(model: nn.Module, args: argparse.Namespace, device: torch.device, rank: int = 0) -> nn.Module:
    if not args.compile:
        return model
    if not hasattr(torch, "compile"):
        print_main(rank, "torch.compile requested, but this PyTorch build does not provide it; using eager mode.", flush=True)
        args.compile = False
        return model
    if args.compile_backend == "inductor" and device.type == "cuda" and importlib.util.find_spec("triton") is None:
        print_main(rank, "torch.compile requested, but Triton is not installed; using eager mode.", flush=True)
        args.compile = False
        return model
    if args.compile_backend == "inductor" and device.type == "cpu" and os.name == "nt" and shutil.which("cl") is None:
        print_main(rank, "torch.compile requested on Windows CPU, but cl.exe is not available; using eager mode.", flush=True)
        args.compile = False
        return model
    print_main(rank, f"Compiling model with torch.compile(mode={args.compile_mode!r})", flush=True)
    try:
        return torch.compile(model, mode=args.compile_mode, backend=args.compile_backend)
    except Exception as exc:
        print_main(rank, f"torch.compile failed before training ({exc!r}); using eager mode.", flush=True)
        args.compile = False
        return model


def finite_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    name: Literal["mse", "l1", "smooth_l1"],
    smooth_l1_beta: float,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    mask = torch.isfinite(pred) & torch.isfinite(target)
    if valid_mask is not None:
        mask = mask & valid_mask.bool()
    if not mask.any():
        return pred.sum() * 0.0
    pred_valid = pred[mask]
    target_valid = target[mask]
    if name == "mse":
        return F.mse_loss(pred_valid, target_valid)
    if name == "l1":
        return F.l1_loss(pred_valid, target_valid)
    if name == "smooth_l1":
        return F.smooth_l1_loss(pred_valid, target_valid, beta=smooth_l1_beta)
    raise ValueError(name)


class MetricAccumulator:
    def __init__(self) -> None:
        self.loss_sum = 0.0
        self.loss_n = 0
        self.n = 0
        self.err_sum = 0.0
        self.abs_sum = 0.0
        self.sq_sum = 0.0
        self.component_sums: dict[str, float] = {}

    def update(
        self,
        loss: torch.Tensor,
        pred_real: torch.Tensor,
        target_real: torch.Tensor,
        batch_size: int,
        components: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.loss_sum += float(loss.detach().cpu()) * batch_size
        self.loss_n += batch_size
        err = pred_real.detach() - target_real.detach()
        err = err[torch.isfinite(err)]
        if err.numel() == 0:
            return
        self.n += int(err.numel())
        self.err_sum += float(err.sum().cpu())
        self.abs_sum += float(err.abs().sum().cpu())
        self.sq_sum += float((err * err).sum().cpu())
        for name, value in (components or {}).items():
            self.component_sums[name] = self.component_sums.get(name, 0.0) + float(value.detach().cpu()) * batch_size

    def as_dict(self, device: torch.device) -> dict[str, float]:
        component_names = sorted(self.component_sums)
        totals = torch.tensor(
            [
                self.loss_sum,
                self.loss_n,
                self.n,
                self.err_sum,
                self.abs_sum,
                self.sq_sum,
                *[self.component_sums[name] for name in component_names],
            ],
            dtype=torch.float64,
            device=device,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        values = totals.cpu().tolist()
        loss_sum, loss_n, n, err_sum, abs_sum, sq_sum = values[:6]
        denom = max(n, 1)
        result = {
            "loss": loss_sum / max(loss_n, 1),
            "bias_k": err_sum / denom,
            "mae_k": abs_sum / denom,
            "rmse_k": math.sqrt(sq_sum / denom),
        }
        for name, value in zip(component_names, values[6:]):
            result[name] = value / max(loss_n, 1)
        return result


def denormalize_target(loader, tensor: torch.Tensor) -> torch.Tensor:
    return loader.dataset.denormalize_target(tensor)


def run_one_epoch(
    model: nn.Module,
    loader,
    device: torch.device,
    args: argparse.Namespace,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    criterion: PhysicalConstraintLoss | None = None,
    epoch: int = 1,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    if not training:
        model = unwrap(model)
    metrics = MetricAccumulator()
    metrics.component_sums = {k: 0.0 for k in (criterion.component_names if criterion is not None else ["data"])}
    grad_accum_steps = max(args.grad_accum_steps, 1)

    if training:
        optimizer.zero_grad(set_to_none=True)

    monitor = StepMonitor(args) if training else None
    n_steps = 1 if args.dry_run else len(loader)
    if training and n_steps == 0:
        raise ValueError("Cannot run an epoch with an empty dataloader")
    for step, batch in enumerate(loader, 1):
        batch = batch_to_device(batch, device)
        update_now = step % grad_accum_steps == 0 or step == n_steps
        sync_context = contextlib.nullcontext()
        ddp_model = model
        if hasattr(ddp_model, "_orig_mod"):
            ddp_model = ddp_model._orig_mod
        if training and isinstance(ddp_model, DDP) and not update_now:
            sync_context = ddp_model.no_sync()
        with sync_context:
            with torch.autocast(
                device_type=device.type,
                dtype=args.autocast_dtype,
                enabled=args.use_amp,
            ):
                pred = model(batch.gfs, batch.terrain, batch.latlon, batch.time_features)
                if criterion is None:
                    loss = finite_loss(pred.float(), batch.target.float(), args.loss, args.smooth_l1_beta, batch.target_valid)
                    components = {"data": loss}
                else:
                    loss, components = criterion(
                        pred,
                        batch.target,
                        batch.gfs_t2m,
                        batch.month_index,
                        batch.target_valid,
                        epoch,
                    )
                accumulation_divisor = grad_accum_steps
                if step > n_steps - (n_steps % grad_accum_steps or grad_accum_steps):
                    accumulation_divisor = n_steps % grad_accum_steps or grad_accum_steps
                backward_loss = loss / accumulation_divisor

            if training:
                assert scaler is not None
                scaler.scale(backward_loss).backward()
            if training and update_now:
                assert scaler is not None and optimizer is not None
                if args.clip_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        if training:
            monitor.add(loss, components, batch.gfs.shape[0])
        pred_real = denormalize_target(loader, pred)
        target_real = denormalize_target(loader, batch.target)
        metrics.update(loss, pred_real, target_real, batch.gfs.shape[0], components)

        if training and update_now:
            monitor.update(batch, pred, pred_real, target_real)
        if args.dry_run:
            break

    return metrics.as_dict(device)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    args: argparse.Namespace,
    criterion: PhysicalConstraintLoss | None = None,
    epoch: int = 1,
) -> dict[str, float]:
    return run_one_epoch(model, loader, device, args, optimizer=None, scaler=None, criterion=criterion, epoch=epoch)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    epoch: int,
    best_val_rmse: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            **checkpoint_metadata(model, args),
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_val_rmse": best_val_rmse,
            "args": vars(args),
        },
        path,
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    while True:
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        elif isinstance(model, DDP):
            model = model.module
        else:
            return model


def _canonical_state_dict(state_dict: dict) -> dict:
    prefixes = ("_orig_mod.module.", "module._orig_mod.", "_orig_mod.", "module.")
    out = state_dict
    for prefix in prefixes:
        if out and all(key.startswith(prefix) for key in out):
            out = {key[len(prefix) :]: value for key, value in out.items()}
    return out


def load_checkpoint(path: Path, model: nn.Module, optimizer=None, scheduler=None, scaler=None) -> dict:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")
    if ckpt.get('backbone_spec') != unwrap(model).backbone.spec:
        raise ValueError('Checkpoint time/attention contract differs; old checkpoints require archived code')
    unwrap_model(model).load_state_dict(_canonical_state_dict(ckpt["model"]))
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def append_log(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def split_summary(loader, name: str) -> str:
    manifest = loader.dataset.manifest
    if len(manifest) == 0:
        return f"{name}: 0 samples"
    return f"{name}: {len(manifest)} samples, valid_time {manifest['valid_time'].iloc[0]} to {manifest['valid_time'].iloc[-1]}"


@torch.no_grad()
def save_prediction_plots(model: nn.Module, loader, device: torch.device, out_dir: Path, epoch: int, max_samples: int, args) -> None:
    if max_samples <= 0 or len(loader) == 0:
        return
    model.eval()
    plot_dir = out_dir / "prediction_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    batch = batch_to_device(next(iter(loader)), device)
    with torch.autocast(
        device_type=device.type,
        dtype=args.autocast_dtype,
        enabled=args.use_amp,
    ):
        pred = model(batch.gfs, batch.terrain, batch.latlon, batch.time_features)

    # NumPy cannot represent torch.bfloat16.  Autocast may therefore leave the
    # model prediction in BF16 even though plotting itself does not need BF16.
    # Convert plotting tensors to FP32 before moving them to NumPy.
    pred_real = denormalize_target(loader, pred).detach().float().cpu().numpy()
    target_real = denormalize_target(loader, batch.target).detach().float().cpu().numpy()
    if args.target_sign == "hrrr_minus_gfs":
        corrected_error = pred_real - target_real
    else:
        corrected_error = target_real - pred_real

    n = min(max_samples, pred_real.shape[0])
    for i in range(n):
        panels = []
        if args.plot_mode in {"forecast", "both"}:
            gfs_t2m = np.load(batch.meta["gfs_npy"][i], mmap_mode="r")[0].astype(np.float32)
            hrrr_t2m = np.load(batch.meta["hrrr_t2m_npy"][i], mmap_mode="r").astype(np.float32)
            correction = pred_real[i, 0] if args.target_sign == "hrrr_minus_gfs" else -pred_real[i, 0]
            corrected_t2m = gfs_t2m + correction
            temp_values = np.concatenate([gfs_t2m.ravel(), corrected_t2m.ravel(), hrrr_t2m.ravel()])
            temp_vmin = float(np.nanpercentile(temp_values, 2))
            temp_vmax = float(np.nanpercentile(temp_values, 98))
            panels.extend(
                [
                    (gfs_t2m, "GFS T2m", "viridis", temp_vmin, temp_vmax, "K"),
                    (corrected_t2m, "Corrected T2m", "viridis", temp_vmin, temp_vmax, "K"),
                    (hrrr_t2m, "HRRR T2m", "viridis", temp_vmin, temp_vmax, "K"),
                ]
            )
        if args.plot_mode in {"error", "both"}:
            bias_limit = max(float(np.nanpercentile(np.abs(np.concatenate([pred_real[i, 0].ravel(), target_real[i, 0].ravel()])), 98)), 0.5)
            error_limit = max(float(np.nanpercentile(np.abs(corrected_error[i, 0]), 98)), 0.5)
            panels.extend(
                [
                    (pred_real[i, 0], "Predicted bias", "RdBu_r", -bias_limit, bias_limit, "K"),
                    (target_real[i, 0], "Target bias", "RdBu_r", -bias_limit, bias_limit, "K"),
                    (corrected_error[i, 0], "Corrected error", "RdBu_r", -error_limit, error_limit, "K"),
                ]
            )

        fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4.2), squeeze=False)
        for ax, (data, title, cmap, vmin, vmax, label) in zip(axes.ravel(), panels):
            im = ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02, label=label)

        valid_time = batch.meta["valid_time"][i]
        fig.suptitle(f"Epoch {epoch:04d} | valid={valid_time}", fontsize=12)
        fig.subplots_adjust(left=0.035, right=0.985, bottom=0.08, top=0.84, wspace=0.20)
        fig.savefig(plot_dir / f"epoch_{epoch:04d}_{args.plot_mode}_sample_{i:02d}_valid_{valid_time}.png", dpi=160)
        plt.close(fig)


def build_loaders(args: argparse.Namespace, rank: int, world_size: int):
    common = dict(
        dataset_root=args.dataset_root,
        terrain_index_npy=args.terrain_index_npy,
        stats_json=args.stats_json,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        train_start=args.train_start,
        train_end=args.train_end,
        val_start=args.val_start,
        val_end=args.val_end,
        test_start=args.test_start,
        test_end=args.test_end,
        target_sign=args.target_sign,
        time_feature_mode=args.time_feature_mode,
        distributed_rank=rank,
        distributed_world_size=world_size,
    )
    fold = args.manifest_root
    train_loader = make_dataloader("train", args.batch_size, args.num_workers,
                                   manifest_csv=fold / "manifest_train.csv" if fold else None, **common)
    val_loader = make_dataloader("val", args.batch_size, args.num_workers, shuffle=False,
                                 manifest_csv=fold / "manifest_val.csv" if fold else None, **common)
    # Reset server training never opens the final test split.
    test_loader = None
    return train_loader, val_loader, test_loader


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.split_method = "date_range"
    device, rank, local_rank, world_size = setup_distributed(args)
    args.distributed = world_size > 1
    args.world_size = world_size
    args.global_batch_size = args.batch_size * world_size * args.grad_accum_steps
    set_seed(args.seed + rank)
    configure_torch(device)
    args.use_amp = (device.type == "cuda") if args.amp is None else (args.amp and device.type == "cuda")
    args.autocast_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16

    if is_main_process(rank):
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    if args.distributed:
        dist.barrier()

    if is_main_process(rank) and (args.compute_stats or not args.stats_json.exists()):
        compute_normalization_stats(
            dataset_root=args.dataset_root,
            terrain_index_npy=args.terrain_index_npy,
            out_json=args.stats_json,
            train_fraction=args.train_fraction,
            val_fraction=args.val_fraction,
            train_start=args.train_start,
            train_end=args.train_end,
            val_start=args.val_start,
            val_end=args.val_end,
            test_start=args.test_start,
            test_end=args.test_end,
            max_samples=args.max_stat_samples,
            target_sign=args.target_sign,
            gfs_channels=args.gfs_channels,
            manifest_csv=args.manifest_root / "manifest_train.csv" if args.manifest_root else None,
        )
    if args.distributed:
        dist.barrier()

    train_loader, val_loader, test_loader = build_loaders(args, rank, world_size)
    model = make_model(args).to(device)
    criterion = None
    if args.physics_loss:
        criterion = PhysicalConstraintLoss.from_files(
            dataset_root=args.dataset_root,
            terrain_path=args.terrain_index_npy,
            stats_path=args.stats_json,
            physics_stats_path=args.physics_stats_json,
            weights=PhysicsLossWeights(
                gradient=args.gradient_weight,
                terrain=args.terrain_weight,
                increment=args.increment_weight,
                spectrum=args.spectrum_weight,
            ),
            data_loss=args.loss,
            smooth_l1_beta=args.smooth_l1_beta,
            warmup_epochs=args.physics_warmup_epochs,
            gradient_scale=args.gradient_scale,
            terrain_scale=args.terrain_scale,
            increment_scale=args.increment_scale,
            spectrum_scale=args.spectrum_scale,
        ).to(device)
    if args.distributed:
        model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            broadcast_buffers=False,
        )
    model = maybe_compile_model(model, args, device, rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1)
    use_grad_scaler = args.use_amp and args.amp_dtype == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler) if hasattr(torch, "amp") else torch.cuda.amp.GradScaler(enabled=use_grad_scaler)

    start_epoch = 1
    best_val_rmse = float("inf")
    if args.resume is not None:
        ckpt = load_checkpoint(args.resume, model, optimizer, scheduler, scaler)
        args.global_step = int(ckpt.get("global_step", 0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_rmse = float(ckpt.get("best_val_rmse", best_val_rmse))

    print_main(
        rank,
        f"Device: {device}; AMP: {args.use_amp} ({args.amp_dtype}); DDP: {args.distributed}; world_size: {world_size}",
    )
    print_main(rank, f"Batch size: {args.batch_size} per GPU; effective global batch size: {args.global_batch_size}")
    print_main(rank, split_summary(train_loader, "Train"))
    print_main(rank, split_summary(val_loader, "Val"))
    if test_loader is not None:
        print_main(rank, split_summary(test_loader, "Test"))
    print_main(
        rank,
        f"Model channels={args.channels}; time_feature_mode={args.time_feature_mode}; "
        f"target_sign={args.target_sign}; model_type={args.model_type}; physics_loss={args.physics_loss}; compile={args.compile}"
    )

    if args.eval_only:
        if test_loader is None:
            raise ValueError("Fold models have no test loader; use infer_stage1.py for held-out output")
        metrics = evaluate(model, test_loader, device, args, criterion=criterion, epoch=max(start_epoch - 1, 1))
        print_main(rank, {"test_" + k: v for k, v in metrics.items()})
        if args.distributed:
            dist.destroy_process_group()
        return

    prepare_monitor(args)
    write_runtime(args, device)
    log_path = args.out_dir / "train_log.csv"
    for epoch in range(start_epoch, args.epochs + 1):
        args.current_epoch = epoch
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        t0 = time.time()
        train_metrics = run_one_epoch(
            model,
            train_loader,
            device,
            args,
            optimizer=optimizer,
            scaler=scaler,
            criterion=criterion,
            epoch=epoch,
        )
        val_metrics = evaluate(model, val_loader, device, args, criterion=criterion, epoch=epoch)
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - t0, 2),
            **{"train_" + k: v for k, v in train_metrics.items()},
            **{"val_" + k: v for k, v in val_metrics.items()},
        }
        improved = row["val_rmse_k"] < best_val_rmse
        if improved:
            best_val_rmse = row["val_rmse_k"]
        if is_main_process(rank):
            append_log(log_path, row)
            print(row, flush=True)
            save_checkpoint(args.out_dir / "last.pt", model, optimizer, scheduler, scaler, epoch, best_val_rmse, args)
            if improved:
                save_checkpoint(args.out_dir / "best.pt", model, optimizer, scheduler, scaler, epoch, best_val_rmse, args)

        if is_main_process(rank) and args.plot_every > 0 and (epoch % args.plot_every == 0 or args.dry_run):
            save_prediction_plots(unwrap_model(model), val_loader, device, args.out_dir, epoch, args.plot_samples, args)

        if args.dry_run:
            print_main(rank, "Dry run complete.")
            if args.distributed:
                dist.destroy_process_group()
            return

    if args.distributed:
        dist.barrier()
    if (args.out_dir / "best.pt").exists():
        load_checkpoint(args.out_dir / "best.pt", model)
    if test_loader is not None:
        test_metrics = evaluate(model, test_loader, device, args, criterion=criterion, epoch=args.epochs)
        row = {"epoch": "test_best", **{"test_" + k: v for k, v in test_metrics.items()}}
        if is_main_process(rank):
            (args.out_dir / "test_metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(row)
    if args.distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
