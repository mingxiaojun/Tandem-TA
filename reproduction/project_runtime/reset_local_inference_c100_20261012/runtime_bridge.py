"""Read-only scientific replay; save device qualification in a new audit directory."""
import os
os.environ.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
import gc
import json
from pathlib import Path
import sys
import time
import uuid
import numpy as np
import torch

PROJECT = Path('H:/TandemDA_ThreeBranch_4Fold')
OLD = PROJECT / 'reset_local_inference_v1'
OUT = PROJECT / 'reset_local_inference_c100_20261012'
sys.path.insert(0, str(OLD))
import frozen_runtime as rt
from queue_after import check_plan

def audit_write(path, value):
    path = Path(path)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.part')
    with temporary.open('xb') as stream:
        assert stream.write(data) == len(data)
    assert temporary.read_bytes() == data
    os.replace(temporary, path)

rt.write_json = audit_write

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
assert torch.cuda.is_available()
OUT.mkdir(exist_ok=True)
assert not (OUT / 'runtime_bridge.json').exists(), 'Do not overwrite qualification evidence'
inv = rt.inventory()
assert len(inv['formal_models']) == 21 and not inv['not_yet_downloaded_formal_models']
items = {m['name']: m for m in inv['formal_models']}
root = rt.RUN_ROOT / 'local_inference/coverage_matrix_20261011_v1'
plan = check_plan(root / 'focus_plan.json')
times = [plan['test_times'][i] for i in (0, 366, 730, 1094)]
report = {'status': 'running', 'python': sys.executable, 'torch': str(torch.__version__),
          'numpy': np.__version__, 'gpu': torch.cuda.get_device_name(0),
          'precision': 'eager FP32, TF32 disabled, no autocast, no compile',
          'threads': 4, 'maximum_field_difference_gate_K': 0.001,
          'rms_field_difference_gate_K': 0.0001,
          'purpose': 'Qualify execution environment only; no model selection or tuning',
          'existing_replay_times': times, 'checks': [], 'loaded_models': []}
rt.write_json(OUT / 'qualified_inventory.json', inv)

def sample_at(ctx, split, t):
    m = ctx.modules
    sm, bm = m['prepare'].source_tables(ctx.cfg, split)
    br = bm[t]
    allowed = {sid for sid, r in m['common'].roles().items() if r['role'] == 'development'}
    obs = m['prepare'].read_observations(m['common'].resolve_source(sm[t]['sample_npz'], ctx.cfg), allowed)
    inputs, queries = m['features'].station_partition(obs['ids'], t, 0)
    raw = np.asarray(np.load(m['common'].resolve_source(br['gfs_npy'], ctx.cfg), mmap_mode='r')[0], np.float32)
    bg = raw if ctx.kind == 'raw' else np.asarray(np.load(m['common'].resolve_source(br['corrected_t2m_npy'], ctx.cfg)), np.float32).squeeze()
    sample = m['prepare'].build_sample(obs, inputs, queries, bg, np.full_like(bg, np.nan), ctx.lat, ctx.lon)
    return sample, {'valid_time': t, 'gfs_npy': br['gfs_npy']}

def difference(a, b):
    e = a.astype(np.float64) - b.astype(np.float64)
    return {'max_K': float(np.abs(e).max()), 'rms_K': float(np.sqrt(np.mean(e * e)))}

representatives = ['A_std_seed2026', 'B_seed2026', 'S_scale15_seed2026',
                   'A_eq_seed2026', 'D_seed2026', 'F_seed2026', 'B_inSample_seed2026']
for name in representatives:
    ctx = rt.Context(items[name], device='cpu')
    replay = name in ('A_std_seed2026', 'B_seed2026', 'S_scale15_seed2026')
    chosen = times if replay else ['2025010100']
    for t in chosen:
        sample, row = sample_at(ctx, 'test' if replay else 'val', t)
        ctx.model.to('cpu'); ctx.device = torch.device('cpu')
        start = time.perf_counter(); cpu = ctx.predict(sample, row)
        cpu_s = time.perf_counter() - start
        ctx.model.to('cuda'); ctx.device = torch.device('cuda')
        torch.cuda.synchronize(); start = time.perf_counter()
        gpu = ctx.predict(sample, row)
        torch.cuda.synchronize(); gpu_s = time.perf_counter() - start
        gaps = {'current_cpu_vs_gpu': difference(cpu, gpu)}
        if replay:
            saved = np.load(root / name / 'real_c100_r00/fields' / f'analysis-{t}.npy')
            gaps['existing_vs_current_cpu'] = difference(saved, cpu)
            gaps['existing_vs_gpu'] = difference(saved, gpu)
        record = {'model': name, 'time': t, 'split': 'test_replay' if replay else 'validation',
                  'cpu_seconds': cpu_s, 'gpu_seconds': gpu_s, 'gaps': gaps,
                  'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated()}
        report['checks'].append(record)
        print(json.dumps(record), flush=True)
        rt.write_json(OUT / 'runtime_bridge.in_progress.json', report)
        assert all(d['max_K'] <= 0.001 and d['rms_K'] <= 0.0001 for d in gaps.values()), record
    del ctx, sample, cpu, gpu
    gc.collect(); torch.cuda.empty_cache()

for item in inv['formal_models']:
    ctx = rt.Context(item, device='cpu')
    report['loaded_models'].append(item['name'])
    del ctx
    gc.collect()
    print(json.dumps({'checkpoint_load_verified': item['name']}), flush=True)
report['status'] = 'PASS'
rt.write_json(OUT / 'runtime_bridge.json', report)
print(json.dumps({'status': 'PASS', 'checks': len(report['checks']), 'models': len(report['loaded_models'])}), flush=True)
