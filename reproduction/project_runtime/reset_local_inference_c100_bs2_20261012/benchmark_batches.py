"""Select inference batch size using throughput, memory and numerical replay, never skill metrics."""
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
plan = rt.read_json(rt.RUN_ROOT / 'local_inference/coverage_matrix_20261011_v1/all21_c100_plan_20261012.json')
models = {m['name']: m for m in plan['models']}
output = HERE / 'batch_qualification.json'
assert not output.exists()
report = {'status': 'running', 'selection_basis': 'runtime throughput and memory only', 'precision': 'FP32',
          'max_abs_difference_gate_K': 0.001, 'rms_difference_gate_K': 0.0001,
          'torch': str(torch.__version__), 'gpu': torch.cuda.get_device_name(0), 'models': []}
representatives = ['A_eq_seed2026','A_std_seed2026','B_seed2026','D_seed2026','S_scale15_seed2026','F_seed2026','B_inSample_seed2026']
for name in representatives:
    engine = Engine(models[name], split='val')
    times = [engine.times[i] for i in (0,1,2,3,360,361,720,723)]
    started = time.perf_counter(); prepared = [engine.prepare(t) for t in times]
    preparation_seconds = time.perf_counter() - started
    baseline = [engine.predict([p])[0] for p in prepared]
    tests = []
    for size in (1,2,4):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            engine.predict(prepared[:size])
            durations = []
            for repeat in range(2):
                torch.cuda.synchronize(); started = time.perf_counter()
                predictions = []
                for i in range(0,len(prepared),size): predictions.extend(engine.predict(prepared[i:i+size]))
                torch.cuda.synchronize(); durations.append(time.perf_counter() - started)
            diff = np.stack(predictions).astype(np.float64) - np.stack(baseline).astype(np.float64)
            maximum, rms = float(np.abs(diff).max()), float(np.sqrt(np.mean(diff**2)))
            peak = torch.cuda.max_memory_allocated()
            free, total = torch.cuda.mem_get_info()
            assert maximum <= 0.001 and rms <= 0.0001
            row = {'batch_size':size, 'status':'PASS', 'seconds_per_time':min(durations)/len(prepared),
                   'durations_seconds':durations, 'peak_allocated_bytes':peak,
                   'free_bytes_after':free, 'total_bytes':total, 'max_difference_K':maximum, 'rms_difference_K':rms}
        except torch.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
            row = {'batch_size':size,'status':'OOM'}
        tests.append(row); print(json.dumps({'model':name, **row}),flush=True)
    safe = [r for r in tests if r['status']=='PASS' and r.get('free_bytes_after',0)>1024**3]
    assert safe
    selected = min(safe, key=lambda r:r['seconds_per_time'])['batch_size']
    # Uneven final microbatch is also numerically checked.
    tail_size = 3 if any(r['batch_size']==4 for r in safe) else 1
    tail = engine.predict(prepared[:tail_size])
    tailgap = float(np.abs(np.stack(tail).astype(np.float64)-np.stack(baseline[:tail_size]).astype(np.float64)).max())
    assert tailgap<=0.001
    result={'model':name,'preparation_seconds_for_8':preparation_seconds,'times':times,
            'selected_batch_size':selected,'tests':tests,'uneven_batch_max_difference_K':tailgap}
    report['models'].append(result)
    (HERE/'batch_qualification.in_progress.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    del engine,prepared,baseline,predictions,tail
    gc.collect();torch.cuda.empty_cache()
report['status']='PASS'
output.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({'status':'PASS','selected':{r['model']:r['selected_batch_size'] for r in report['models']}}),flush=True)
