"""Isolated batch-two versus batch-three speed check during the planned continuation handoff."""
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = Path('H:/TandemDA_ThreeBranch_4Fold')
sys.path.insert(0, str(PROJECT / 'reset_local_inference_c100_20261012'))
import frozen_runtime as rt
sys.path.insert(0, str(HERE))
from batched_inference import Engine, configure
configure(4)
plan = rt.read_json(rt.RUN_ROOT / 'local_inference/coverage_matrix_20261011_v1/all21_c100_batch2_plan_20261012.json')
items = {m['name']: m for m in plan['models']}
report = {'status': 'running', 'scope': 'Isolated GPU forward speed; unchanged validation inputs',
          'concurrent_inference': False, 'precision': 'FP32', 'model_selection_performed': False, 'models': []}
output = HERE / 'batch23_isolated_benchmark.json'
assert not output.exists()
for name in ('A_eq_seed2026', 'A_std_seed2026', 'B_seed2026'):
    engine = Engine(items[name], split='val')
    prepared = [engine.prepare(engine.times[i]) for i in (0, 1, 2, 3, 360, 361, 720, 723)]
    baseline = []
    for i in range(0, 8, 2):
        baseline.extend(engine.predict(prepared[i:i + 2]))
    tests = []
    for size in (2, 3):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        engine.predict(prepared[:size])
        durations = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            predictions = []
            for i in range(0, 8, size):
                predictions.extend(engine.predict(prepared[i:i + size]))
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - start)
        difference = np.stack(predictions).astype(np.float64) - np.stack(baseline).astype(np.float64)
        maximum = float(np.abs(difference).max())
        rms = float(np.sqrt(np.mean(difference ** 2)))
        free, total = torch.cuda.mem_get_info()
        assert maximum <= 0.001 and rms <= 0.0001 and free > 1024**3
        row = {'batch_size': size, 'seconds_per_time': min(durations) / 8,
               'durations_seconds': durations, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
               'free_bytes': free, 'total_bytes': total, 'max_difference_K': maximum, 'rms_difference_K': rms}
        tests.append(row)
        print(json.dumps({'model': name, **row}), flush=True)
    report['models'].append({'model': name, 'tests': tests})
    del engine, prepared, baseline, predictions
    gc.collect()
    torch.cuda.empty_cache()
report['status'] = 'PASS'
output.write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps({'status': 'PASS', 'models': len(report['models'])}), flush=True)
