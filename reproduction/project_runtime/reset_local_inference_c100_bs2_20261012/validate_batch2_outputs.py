"""Verify the new batching loop against original saved fields and station records."""
import gc
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
HERE = Path(__file__).resolve().parent
PROJECT = Path('H:/TandemDA_ThreeBranch_4Fold')
sys.path.insert(0, str(PROJECT / 'reset_local_inference_c100_20261012'))
import frozen_runtime as rt
sys.path.insert(0, str(HERE))
from batched_inference import Engine, configure
configure(4)
root = rt.RUN_ROOT / 'local_inference/coverage_matrix_20261011_v1'
plan = rt.read_json(root / 'all21_c100_plan_20261012.json')
items = {m['name']:m for m in plan['models']}
qual = json.loads((HERE / 'batch_qualification.json').read_text(encoding='utf-8'))
assert qual['status'] == 'PASS'
sizes = {r['model']:2 for r in qual['models']}
report = {'status':'running','checks':[],'scope':'Exact original field and station-value replay; no skill-based selection'}
for name in ('A_eq_seed2026','A_std_seed2026','B_seed2026','S_scale15_seed2026'):
    engine = Engine(items[name])
    prepared = [engine.prepare(t) for t in engine.times[:4]]
    predictions = []
    for i in range(0,4,sizes[name]): predictions.extend(engine.predict(prepared[i:i+sizes[name]]))
    old = root / name / 'real_c100_r00'
    stations = pd.read_csv(old/'station_predictions.csv',dtype={'valid_time':str,'station_id':str},float_precision='round_trip')
    for entry,analysis in zip(prepared,predictions):
        t=entry['time']; saved=np.load(old/'fields'/f'analysis-{t}.npy')
        error=analysis.astype(np.float64)-saved.astype(np.float64)
        maximum=float(np.abs(error).max()); rms=float(np.sqrt(np.mean(error**2)))
        ev=entry['evaluation'];c=engine.context
        coords=engine.m['features'].coordinates(c.lat,c.lon,ev['lat'],ev['lon'])
        sampled=engine.m['features'].sample_numpy(analysis,coords)
        rows=stations.loc[stations.valid_time==t].set_index('station_id')
        assert set(rows.index)==set(ev['ids'].astype(str))
        rows=rows.loc[ev['ids'].astype(str)]
        assert np.array_equal(rows.observed_K.to_numpy(),ev['obs'].astype(np.float64))
        station_gap=float(np.abs(rows.analysis_K.to_numpy()-sampled.astype(np.float64)).max())
        assert maximum<=0.001 and rms<=0.0001 and station_gap<=0.001
        r={'model':name,'time':t,'batch_size':sizes[name],'max_field_gap_K':maximum,
           'rms_field_gap_K':rms,'max_station_gap_K':station_gap,'same_station_ids_and_observations':True}
        report['checks'].append(r); print(json.dumps(r),flush=True)
    del engine,prepared,predictions,stations
    gc.collect();torch.cuda.empty_cache()
report['status']='PASS'
(HERE/'batch2_saved_output_replay.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({'status':'PASS','checks':len(report['checks'])}),flush=True)

