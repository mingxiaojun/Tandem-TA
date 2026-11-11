"""DDP-safe step monitoring and transfer fine-tuning utilities."""
import csv
import json
import math
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from models.tandem import unwrap


def add_monitor_args(parser):
    parser.add_argument('--plot-every-steps', type=int, default=100,
                        help='Prediction map interval in optimizer updates; 0 disables step maps.')
    parser.add_argument('--compile-backend', default='inductor', help='Use eager for compiler plumbing smoke tests only.')


def main_rank():
    return not dist.is_initialized() or dist.get_rank() == 0


def checkpoint_metadata(model, args):
    core = unwrap(model)
    metadata = dict(tandem_stage=core.stage, backbone_spec=core.backbone.spec,
                    global_step=getattr(args, 'global_step', 0))
    if core.stage == 2:
        metadata.update(
            feature_version=getattr(args, 'feature_version', None),
            feature_set=getattr(args, 'feature_set', None),
            feature_channel_order=getattr(args, 'feature_channel_order', None),
            background_loss_mask=getattr(args, 'background_loss_mask', None),
        )
    return metadata


def transfer_optimizer(model, args):
    core = unwrap(model)
    return torch.optim.AdamW([
        {'params': list(core.frontend.parameters()) + list(core.head.parameters()), 'lr': args.lr, 'name': 'task'},
        {'params': core.backbone.parameters(), 'lr': args.lr * args.backbone_lr_ratio, 'name': 'backbone'},
    ], betas=(0.9, 0.95), weight_decay=args.weight_decay)


def suppress_frozen_updates(model, args):
    # Keep the graph differentiable through the core and DDP parameter registration stable.
    # None gradients prevent AdamW moments and weight decay from updating frozen weights.
    if getattr(args, 'current_epoch', 1) <= getattr(args, 'freeze_backbone_epochs', 0):
        for parameter in unwrap(model).backbone.parameters():
            parameter.grad = None


def atomic_plot(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + '.tmp.png')
    fig.savefig(temporary, dpi=110, bbox_inches='tight')
    os.replace(temporary, path)
    plt.close(fig)


_history = {}


def prepare_monitor(args):
    args.global_step = getattr(args, 'global_step', 0)
    if args.plot_every_steps < 0:
        raise ValueError('--plot-every-steps must be nonnegative')
    if not main_rank():
        return
    path = Path(args.out_dir) / 'step_losses.csv'
    if path.exists():
        if args.resume is None:
            raise FileExistsError(f'{path} exists; choose a new run directory or use --resume')
        with path.open(newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        rows = [r for r in rows if int(r['step']) <= args.global_step]
        if rows:
            with path.open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        else:
            path.unlink()
        _history[str(path)] = rows


class StepMonitor:
    """Accumulate microbatch losses, then all-reduce and redraw once per update."""
    def __init__(self, args):
        self.args = args
        self.sums = None
        self.count = 0

    def add(self, loss, components, batch_size):
        self.names = ['loss'] + sorted(components)
        values = torch.stack([loss.detach().double()] + [components[n].detach().double() for n in sorted(components)])
        self.sums = values * batch_size if self.sums is None else self.sums + values * batch_size
        self.count += batch_size

    def update(self, batch, pred, pred_real, target_real):
        args = self.args
        totals = torch.cat((self.sums, self.sums.new_tensor([self.count])))
        if dist.is_initialized():
            dist.all_reduce(totals)
        values = (totals[:-1] / totals[-1]).cpu().tolist()
        self.sums, self.count = None, 0
        args.global_step = getattr(args, 'global_step', 0) + 1
        if not main_rank():
            return
        row = dict(step=args.global_step, epoch=getattr(args, 'current_epoch', 1), **dict(zip(self.names, values)))
        path = Path(args.out_dir) / 'step_losses.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.exists()
        with path.open('a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        rows = _history.setdefault(str(path), [])
        rows.append(row)
        # Keep the per-update CSV for diagnosis, but do no Matplotlib work when
        # step plotting is disabled. Stage-2 formal jobs use epoch-only plots.
        if args.plot_every_steps and args.global_step % args.plot_every_steps == 0:
            stride = max(1, math.ceil(len(rows) / 2000))
            shown = rows[::stride]
            if shown[-1] is not rows[-1]:
                shown = shown + [rows[-1]]
            fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
            steps = [int(r['step']) for r in shown]
            axes[0].plot(steps, [float(r['loss']) for r in shown], label='Global mean training objective')
            for name in self.names[1:]:
                axes[1].plot(steps, [float(r[name]) for r in shown], label=name, alpha=.8)
            for ax in axes:
                ax.legend(fontsize=8); ax.grid(alpha=.2)
            axes[1].set_xlabel('Optimizer update (all ranks)')
            axes[0].set_title(f'Training loss — epoch {row["epoch"]}, step {row["step"]}')
            atomic_plot(fig, Path(args.out_dir) / 'loss_curve.png')
            background = batch.gfs_t2m if hasattr(batch, 'gfs_t2m') else batch.background_t2m
            for i in range(min(args.plot_samples, pred.shape[0])):
                bg, delta, truth = (t[i, 0].detach().float().cpu().numpy() for t in (background, pred_real, target_real))
                fig, axes = plt.subplots(2, 3, figsize=(13, 7))
                fields = (bg, bg+delta, bg+truth, delta, truth, delta-truth)
                titles = ('Background K', 'Corrected K', 'Target K', 'Predicted increment K', 'Target increment K', 'Error K')
                low, high = np.nanpercentile(np.stack(fields[:3]), [1, 99])
                span = max(float(np.nanpercentile(np.abs(np.stack(fields[3:])), 99)), .1)
                for j, (ax, field, title) in enumerate(zip(axes.flat, fields, titles)):
                    artist = ax.imshow(field, origin='lower', cmap='coolwarm',
                                       vmin=low if j<3 else -span, vmax=high if j<3 else span)
                    ax.set_title(title); fig.colorbar(artist, ax=ax, shrink=.7)
                fig.suptitle('Current training batch (pre-update prediction)')
                atomic_plot(fig, Path(args.out_dir)/'step_predictions'/f'step_{args.global_step:08d}_{i}.png')


def write_runtime(args, device):
    if main_rank():
        (Path(args.out_dir)/'runtime.json').write_text(json.dumps({
            'torch': torch.__version__, 'device': str(device), 'amp': args.use_amp,
            'amp_dtype': args.amp_dtype, 'compile_requested_and_enabled': args.compile,
            'compile_backend': args.compile_backend, 'world_size': args.world_size,
        }, indent=2), encoding='utf-8')
