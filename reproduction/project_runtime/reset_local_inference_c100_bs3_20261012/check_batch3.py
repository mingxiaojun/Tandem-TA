"""Qualify batch three without stopping the active run; timings are not speed-selection evidence."""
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
models = {m['name']: m for m in plan['models']}
report = {'status': 'running', 'scope': 'Batch-three numerical and memory qualification on validation samples',
          'concurrent_inference': True, 'timings_valid_for_speed_selection': False,
          'precision': 'FP32', 'full_test_times': 1460, 'full_batches_of_three': 486, 'final_batch_size': 2,
          'models': []}
output = HERE / 'batch3_feasibility.json'
assert not output.exists()
for name in ('A_eq_seed2026', 'A_std_seed2026', 'B_seed2026', 'D_seed2026',
             'S_scale15_seed2026', 'F_seed2026', 'B_inSample_seed2026'):
    engine = Engine(models[name], split='val')
    selected_times = [engine.times[i] for i in (0, 1, 2, 3, 360, 361, 720, 723)]
    prepared = [engine.prepare(t) for t in selected_times]
    baseline = []
    for start in range(0, len(prepared), 2):
        baseline.extend(engine.predict(prepared[start:start + 2]))
    torch.cuda.reset_peak_memory_stats()
    try:
        predicted = []
        for start in range(0, len(prepared), 3):
            predicted.extend(engine.predict(prepared[start:start + 3]))
        difference = np.stack(predicted).astype(np.float64) - np.stack(baseline).astype(np.float64)
        maximum = float(np.abs(difference).max())
        rms = float(np.sqrt(np.mean(difference ** 2)))
        assert maximum <= 0.001 and rms <= 0.0001
        free, total = torch.cuda.mem_get_info()
        row = {'model': name, 'batch_size': 3, 'status': 'PASS', 'samples': len(prepared),
               'max_difference_vs_batch2_K': maximum, 'rms_difference_K': rms,
               'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
               'free_bytes_with_concurrent_job': free, 'total_bytes': total,
               'final_batch_size': 2, 'times': selected_times}
    except torch.OutOfMemoryError:
        row = {'model': name, 'batch_size': 3, 'status': 'OOM_WITH_CONCURRENT_JOB'}
    report['models'].append(row)
    print(json.dumps(row), flush=True)
    del engine, prepared, baseline
    if 'predicted' in locals():
        del predicted
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(0.5)
report['status'] = 'PASS' if all(m['status'] == 'PASS' for m in report['models']) else 'NEEDS_ISOLATED_CHECK'
output.write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps({'status': report['status'], 'models': len(report['models'])}), flush=True)
