"""Verify all output hashes and common evaluation support; produce a complete 21-model table."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np
import pandas as pd
PROJECT = Path('H:/TandemDA_ThreeBranch_4Fold')
sys.path.insert(0, str(PROJECT / 'reset_local_inference_v1'))
from queue_after import digest, identity
from focus_recover import read, write

def main():
    p = argparse.ArgumentParser(); p.add_argument('--plan', required=True); a = p.parse_args()
    path = Path(a.plan); root = path.parent
    plan = read(path); claimed = plan.pop('plan_identity_sha256')
    assert identity(plan) == claimed
    allowed = set(plan['accepted_completed_plan_identities']) | {claimed}
    baseline_index = baseline_obs = baseline_counts = None
    rows, sources = [], []
    for item in plan['models']:
        out = root / item['name'] / 'real_c100_r00'
        done, receipt, metrics = [read(out / n) for n in ('execution_complete.json', 'inference_receipt.json', 'metrics.json')]
        assert done['status'] == 'complete' and done['analysis_fields'] == 1460
        assert done['plan_identity_sha256'] in allowed
        assert done['checkpoint_sha256'] == receipt['checkpoint_sha256'] == item['checkpoint_sha256'] == digest(item['checkpoint'])
        assert done['role_sha256'] == receipt['role_sha256'] == plan['role_sha256']
        assert receipt['evaluation_roles'] == 'permanent_holdout' and receipt['training_normalization_reused']
        assert receipt['maximum_times'] is None and receipt['fields_saved'] and not receipt['synthetic_fixture']
        if item['name'] in {j['model'] for j in plan['jobs']}:
            assert receipt.get('inference_batch_size') == plan['expected_completed_batch_size_by_model'][item['name']]
            assert read(out / 'execution_environment.json')['inference_batch_size'] == plan['expected_completed_batch_size_by_model'][item['name']]
        assert (receipt['condition'], receipt['coverage'], receipt['replicate']) == ('real', 1, 0)
        for file, key in [('metrics.json', 'metrics_sha256'), ('station_predictions.csv', 'station_predictions_sha256'), ('field_manifest.csv', 'field_manifest_sha256')]:
            assert digest(out / file) == done[key], str(out / file)
        assert sorted(f.stem.removeprefix('analysis-') for f in (out / 'fields').glob('analysis-*.npy')) == plan['test_times']
        fields = list(csv.DictReader((out / 'field_manifest.csv').open(encoding='utf-8')))
        assert [r['valid_time'] for r in fields] == plan['test_times']
        for r in fields:
            f = (out / r['file']).resolve()
            assert f.is_relative_to((out / 'fields').resolve())
            assert f.stat().st_size == int(r['bytes']) and digest(f) == r['sha256']
        df = pd.read_csv(out / 'station_predictions.csv', dtype={'valid_time': str, 'station_id': str})
        assert not df.duplicated(['valid_time', 'station_id']).any()
        assert sorted(df.valid_time.unique()) == plan['test_times']
        assert set(df.condition) == {'real'} and set(df.coverage) == {1} and set(df.replicate) == {0}
        df = df.set_index(['valid_time', 'station_id']).sort_index()
        assert np.isfinite(df[['analysis_K', 'observed_K', 'background_K']].to_numpy()).all()
        if baseline_index is None:
            baseline_index, baseline_obs = df.index, df.observed_K.to_numpy()
        else:
            assert baseline_index.equals(df.index) and np.array_equal(baseline_obs, df.observed_K.to_numpy())
        err = df.analysis_K.to_numpy(np.float64) - df.observed_K.to_numpy(np.float64)
        station = {'RMSE_K': float(np.sqrt(np.mean(err**2))), 'MAE_K': float(np.mean(np.abs(err))), 'bias_K': float(err.mean())}
        assert len(df) == done['station_records'] == metrics['station_analysis']['records']
        for k, v in station.items():
            assert np.isclose(v, metrics['station_analysis'][k], rtol=1e-9, atol=1e-8)
        grid = pd.read_csv(out / 'grid_metrics_by_time.csv', dtype={'valid_time': str}).set_index('valid_time').sort_index()
        assert grid.index.tolist() == plan['test_times']
        counts = grid.records.to_numpy(np.int64)
        assert (counts > 0).all()
        if baseline_counts is None:
            baseline_counts = counts
        else:
            assert np.array_equal(counts, baseline_counts)
        n = int(counts.sum())
        gm = {'RMSE_K': float(np.sqrt(np.sum(counts * grid.RMSE_K.to_numpy()**2) / n)),
              'MAE_K': float(np.sum(counts * grid.MAE_K.to_numpy()) / n),
              'bias_K': float(np.sum(counts * grid.bias_K.to_numpy()) / n)}
        assert n == metrics['grid_metrics']['records']
        for k, v in gm.items():
            assert np.isclose(v, metrics['grid_metrics'][k], rtol=1e-9, atol=1e-8)
        rows.append({'model': item['name'], 'seed': item['seed'], 'experiment': item['experiment'],
                     **{'station_' + k: v for k, v in station.items()}, **{'grid_' + k: v for k, v in gm.items()},
                     'station_equal_RMSE_K': metrics['station_analysis']['station_equal_RMSE_K'],
                     'station_records': len(df), 'valid_stations': len(df.index.get_level_values('station_id').unique()),
                     'test_times': 1460, 'fields': len(fields),
                     'inference_batch_size': receipt.get('inference_batch_size', 1),
                     'runtime': 'reused_CPU' if item['name'] in {j['model'] for j in plan['reused_jobs']} else 'qualified_GPU_FP32'})
        sources.append({'model': item['name'], 'checkpoint_sha256': item['checkpoint_sha256'],
                        'execution_complete_sha256': digest(out / 'execution_complete.json'), 'all_field_hashes_verified': True})
        print(json.dumps({'verified': item['name'], 'fields': 1460}), flush=True)
    assert len(rows) == 21
    dest = root / 'all21_c100_summary'; dest.mkdir(exist_ok=True)
    summary = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
               'plan_identity_sha256': claimed, 'coverage': 1, 'condition': 'real', 'replicate': 0,
               'test_times': 1460, 'models': 21, 'total_analysis_fields': 21 * 1460,
               'permanent_holdout_registry': 112, 'common_station_time_support': True,
               'grid_reference': 'HRRR; not absolute truth', 'model_selection_performed': False,
               'runtime_bridge_sha256': plan['runtime_bridge_sha256'], 'rows': rows, 'sources': sources}
    write(dest / 'summary.json', summary)
    with (dest / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps({'status': 'complete', 'summary': str(dest / 'summary.json')}), flush=True)

if __name__ == '__main__':
    main()
