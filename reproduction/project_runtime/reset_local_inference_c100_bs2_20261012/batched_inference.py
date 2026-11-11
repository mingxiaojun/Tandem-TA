"""Batch dimension only; use frozen model, features, normalization, roles and operators."""
import csv
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
import numpy as np
import torch
import frozen_runtime as rt

def configure(threads=4):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

class Engine:
    def __init__(self, item, split='test', device='cuda', condition='real', coverage=1., replicate=0):
        self.context = rt.Context(item, device=device)
        c = self.context
        self.m, self.item, self.split = c.modules, item, split
        self.condition, self.coverage, self.replicate = condition, coverage, replicate
        self.sm, self.bm = self.m['prepare'].source_tables(c.cfg, split)
        table = self.m['common'].roles()
        self.allowed = {sid for sid, r in table.items() if r['role'] == 'development'}
        self.held = {sid for sid, r in table.items() if r['role'] == 'permanent_holdout'}
        assert len(self.allowed) == 447 and len(self.held) == 112 and not self.allowed & self.held
        self.times = sorted(self.sm)

    def prepare(self, t):
        c, m = self.context, self.m
        br = self.bm[t]
        source = m['common'].resolve_source(self.sm[t]['sample_npz'], c.cfg)
        dev = m['prepare'].read_observations(source, self.allowed)
        pool, query_ids = m['features'].station_partition(dev['ids'], t, 0)
        inputs = m['features'].nested_inputs(pool, t, 0, self.coverage, self.replicate)
        assert set(inputs) <= self.allowed
        if self.split == 'test':
            evaluation = m['prepare'].read_observations(source, self.held)
            observations = {k: np.concatenate((dev[k], evaluation[k])) for k in dev}
        else:
            mask = np.isin(dev['ids'], query_ids)
            evaluation = {k: v[mask] for k, v in dev.items()}
            observations = dev
        raw = np.load(m['common'].resolve_source(br['gfs_npy'], c.cfg), mmap_mode='r')
        bg = np.asarray(raw[0] if c.kind == 'raw' else np.load(m['common'].resolve_source(br['corrected_t2m_npy'], c.cfg)), np.float32).squeeze()
        sample = m['prepare'].build_sample(observations, inputs, evaluation['ids'].tolist(), bg,
                    np.full_like(bg, np.nan), c.lat, c.lon, self.condition == 'zero')
        row = {'valid_time': t, 'gfs_npy': br['gfs_npy']}
        tensors = m['data'].tensor_sample(sample, row, c.static, c.stats, c.cfg, c.experiment, c.obs_indices, c.terrain_n)
        return {'time': t, 'tensors': tensors, 'background': bg, 'evaluation': evaluation}

    def predict(self, prepared):
        c, m = self.context, self.m
        batch = m['train'].move(m['data'].collate([p['tensors'] for p in prepared]), c.device)
        with torch.no_grad():
            delta = m['train'].physical(m['train'].forward(c.model, batch), c.stats)[:, 0].cpu().numpy()
        outputs = [np.asarray(p['background'] + d, np.float32) for p, d in zip(prepared, delta)]
        assert len(outputs) == len(prepared)
        assert all(x.shape == (534, 701) and np.isfinite(x).all() for x in outputs)
        return outputs

def run(args, batch_size):
    assert args.final_evaluation and args.save_fields
    assert (args.condition, args.coverage, args.replicate) == ('real', 1., 0)
    assert args.max_times is None and not args.smoke
    checkpoint = Path(args.checkpoint).resolve()
    item = {'name': checkpoint.parent.name, 'checkpoint': str(checkpoint),
            'checkpoint_sha256': rt.sha256(checkpoint), 'release': Path(args.code_root).name}
    item['code_sha256'] = rt.RELEASES[item['release']]
    complete = rt.read_json(checkpoint.with_name('training_complete.json'))
    assert complete['status'] == 'complete' and complete['best_sha256'] == item['checkpoint_sha256']
    assert Path(args.config).resolve() == (rt.PROJECT / item['release'] / 'configs/local.json').resolve()
    out = Path(args.output).resolve()
    assert out.is_relative_to(rt.RUN_ROOT.resolve()) and not out.exists()
    engine = Engine(item, device=args.device)
    assert len(engine.times) == 1460
    out.mkdir(parents=True); fields = out / 'fields'; fields.mkdir()
    columns = ['valid_time','station_id','observed_K','analysis_K','background_K','coverage','replicate','condition']
    started = time.monotonic()
    with (out / 'station_predictions.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns); writer.writeheader()
        for start in range(0, len(engine.times), batch_size):
            prepared = [engine.prepare(t) for t in engine.times[start:start + batch_size]]
            outputs = engine.predict(prepared)
            for p, analysis in zip(prepared, outputs):
                ev = p['evaluation']; c = engine.context
                coords = engine.m['features'].coordinates(c.lat, c.lon, ev['lat'], ev['lon'])
                pred = engine.m['features'].sample_numpy(analysis, coords)
                background = engine.m['features'].sample_numpy(p['background'], coords)
                for j, sid in enumerate(ev['ids']):
                    writer.writerow(dict(zip(columns, [p['time'], sid, float(ev['obs'][j]), float(pred[j]),
                        float(background[j]), args.coverage, args.replicate, args.condition])))
                # Individual files retain the exact original naming and scientific representation.
                np.save(fields / f"analysis-{p['time']}.npy", analysis.astype(np.float32))
            if start // 100 != (start + len(prepared)) // 100 or start + len(prepared) == len(engine.times):
                print(f'Local inference: {start + len(prepared)}/{len(engine.times)}; batch_size={batch_size}', flush=True)
    rt.write_json(out / 'inference_receipt.json', {
        'checkpoint_sha256': item['checkpoint_sha256'], 'role_sha256': rt.ROLE_SHA,
        'experiment': engine.context.experiment, 'seed': engine.item.get('seed', rt.read_json(checkpoint.with_name('run_config.json'))['seed']),
        'condition': args.condition, 'coverage': args.coverage, 'replicate': args.replicate,
        'maximum_times': None, 'fields_saved': True, 'evaluation_roles': 'permanent_holdout',
        'synthetic_fixture': False, 'training_normalization_reused': True, 'inference_batch_size': batch_size})
    rt.write_json(out / 'execution_environment.json', {
        'completed_utc': datetime.now(timezone.utc).isoformat(), 'torch': str(torch.__version__),
        'device': args.device, 'gpu': torch.cuda.get_device_name(0), 'precision': 'FP32',
        'tf32': False, 'autocast': False, 'compile': False, 'cpu_threads': args.threads,
        'inference_batch_size': batch_size, 'inference_seconds': time.monotonic() - started})
