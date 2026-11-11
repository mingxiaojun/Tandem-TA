"""Check completed frozen results and summarize HRRR-grid and heldout-station errors."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from queue_after import check_plan, digest, read, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch-root', required=True)
    a = p.parse_args()
    root = Path(a.batch_root).resolve()
    plan = check_plan(root / 'focus_plan.json')
    names = ['A_std_seed2026', 'B_seed2026', 'S_scale15_seed2026']
    assert [m['name'] for m in plan['models']] == names and len(plan['jobs']) == 3
    assert len(plan['test_times']) == 1460
    assert all(j['name'] == 'real_c100_r00' and j['coverage'] == 1 and j['replicate'] == 0 for j in plan['jobs'])
    statuses = []
    for item in plan['models']:
        output = root / item['name'] / 'real_c100_r00'
        statuses.append({'model': item['name'], 'ready': all((output / f).is_file() for f in
                         ('inference_receipt.json', 'execution_complete.json', 'metrics.json')),
                         'saved_times': sum(1 for _ in (output / 'fields').glob('analysis-*.npy'))})
    if not all(s['ready'] for s in statuses):
        print(json.dumps({'status': 'WAITING', 'models': statuses}, ensure_ascii=False))
        return
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    import numpy as np
    import pandas as pd

    baseline_index = None
    baseline_observed = None
    baseline_grid_counts = None
    summary_rows = []
    source_records = []
    for item in plan['models']:
        output = root / item['name'] / 'real_c100_r00'
        receipt = read(output / 'inference_receipt.json')
        done = read(output / 'execution_complete.json')
        metrics = read(output / 'metrics.json')
        assert done['status'] == 'complete' and done['analysis_fields'] == 1460
        assert done['plan_identity_sha256'] == plan['plan_identity_sha256']
        assert done['role_sha256'] == plan['role_sha256'] == receipt['role_sha256']
        assert done['checkpoint_sha256'] == receipt['checkpoint_sha256'] == item['checkpoint_sha256']
        assert receipt['evaluation_roles'] == 'permanent_holdout' and receipt['training_normalization_reused']
        assert receipt['maximum_times'] is None and receipt['fields_saved'] and not receipt['synthetic_fixture']
        assert receipt['condition'] == 'real' and receipt['coverage'] == 1 and receipt['replicate'] == 0
        for filename, key in [('metrics.json', 'metrics_sha256'),
                              ('station_predictions.csv', 'station_predictions_sha256'),
                              ('field_manifest.csv', 'field_manifest_sha256')]:
            assert digest(output / filename) == done[key], 'Completed result file changed: ' + filename
        actual_times = sorted(f.stem.removeprefix('analysis-') for f in (output / 'fields').glob('analysis-*.npy'))
        assert actual_times == plan['test_times']
        df = pd.read_csv(output / 'station_predictions.csv', dtype={'valid_time': str, 'station_id': str})
        assert not df.duplicated(['valid_time', 'station_id']).any()
        assert sorted(df.valid_time.unique()) == plan['test_times']
        df = df.set_index(['valid_time', 'station_id']).sort_index()
        assert np.isfinite(df[['analysis_K', 'observed_K', 'background_K']].to_numpy()).all()
        if baseline_index is None:
            baseline_index, baseline_observed = df.index, df.observed_K.to_numpy()
        else:
            assert df.index.equals(baseline_index), 'Models have different heldout station-time samples'
            assert np.array_equal(df.observed_K.to_numpy(), baseline_observed), 'Observed temperatures differ'
        errors = df.analysis_K.to_numpy(np.float64) - df.observed_K.to_numpy(np.float64)
        station = {'RMSE_K': float(np.sqrt(np.mean(errors**2))),
                   'MAE_K': float(np.mean(np.abs(errors))), 'bias_K': float(np.mean(errors))}
        assert len(df) == done['station_records'] == metrics['station_analysis']['records']
        stations = len(df.index.get_level_values('station_id').unique())
        assert stations == metrics['station_analysis']['stations'] and stations <= 112
        for key, actual in station.items():
            assert np.isclose(actual, metrics['station_analysis'][key], rtol=1e-9, atol=1e-8), key

        per_time = pd.read_csv(output / 'grid_metrics_by_time.csv', dtype={'valid_time': str})
        assert len(per_time) == 1460 and sorted(per_time.valid_time.tolist()) == plan['test_times']
        per_time = per_time.set_index('valid_time').sort_index()
        counts = per_time.records.to_numpy(np.int64)
        assert np.all(counts > 0)
        assert np.isfinite(per_time[['RMSE_K', 'MAE_K', 'bias_K']].to_numpy()).all()
        if baseline_grid_counts is None:
            baseline_grid_counts = counts
        else:
            assert np.array_equal(counts, baseline_grid_counts), 'HRRR valid grid masks differ'
        n = int(counts.sum())
        grid = {'RMSE_K': float(np.sqrt(np.sum(counts * per_time.RMSE_K.to_numpy()**2) / n)),
                'MAE_K': float(np.sum(counts * per_time.MAE_K.to_numpy()) / n),
                'bias_K': float(np.sum(counts * per_time.bias_K.to_numpy()) / n)}
        assert n == metrics['grid_metrics']['records']
        for key, actual in grid.items():
            assert np.isclose(actual, metrics['grid_metrics'][key], rtol=1e-9, atol=1e-8), key
        summary_rows.append({'model': item['name'], 'grid_RMSE_K': grid['RMSE_K'],
                             'grid_MAE_K': grid['MAE_K'], 'grid_bias_K': grid['bias_K'],
                             'station_RMSE_K': station['RMSE_K'], 'station_MAE_K': station['MAE_K'],
                             'station_bias_K': station['bias_K'],
                             'station_equal_RMSE_K': metrics['station_analysis']['station_equal_RMSE_K'],
                             'station_records': len(df), 'valid_stations': stations, 'test_times': 1460})
        source_records.append({'model': item['name'], 'checkpoint_sha256': item['checkpoint_sha256'],
                               'completion_receipt_sha256': digest(output / 'execution_complete.json'),
                               'metrics_sha256': done['metrics_sha256']})

    destination = root / 'focused_error_summary'
    destination.mkdir(exist_ok=True)
    result = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'scope_plan_identity_sha256': plan['plan_identity_sha256'], 'seed': 2026,
              'coverage': 1, 'condition': 'real', 'test_times': 1460,
              'heldout_station_registry_count': 112,
              'station_evaluation': 'permanent holdout; identical valid station-time records across all three models',
              'grid_evaluation': 'HRRR common-grid reference; equal weight per valid grid-time record',
              'error_definition': 'analysis minus reference; positive bias means warmer analysis',
              'units': 'K; numerically equivalent to Celsius temperature differences',
              'scope_excludes': 'other seeds, coverages and models; no final-test selection or tuning',
              'single_seed_only': True, 'rows': summary_rows, 'sources': source_records}
    write(destination / 'summary.json', result)
    with (destination / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        w = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        w.writeheader()
        w.writerows(summary_rows)
    labels = {'A_std_seed2026': 'A_std', 'B_seed2026': 'B', 'S_scale15_seed2026': 'S（15 km）'}
    lines = ['2026种子、100%覆盖，全部1460测试时次。误差单位K（等同℃温差）。', '',
             '| 模型 | HRRR格点RMSE | MAE | Bias | 留出站RMSE | MAE | Bias |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in summary_rows:
        keys = ('grid_RMSE_K', 'grid_MAE_K', 'grid_bias_K', 'station_RMSE_K', 'station_MAE_K', 'station_bias_K')
        lines.append('| ' + labels[row['model']] + ' | ' + ' | '.join(f'{row[k]:.4f}' for k in keys) + ' |')
    lines += ['', 'Bias = 推理气温 − 参考值；正值偏暖、负值偏冷。',
              f'站点评价使用冻结的112站留出名单，共同有效站{summary_rows[0]["valid_stations"]}个，共同有效站时次{summary_rows[0]["station_records"]}条。',
              'HRRR用于格点参考比较，永久留出站用于独立站点验证。本表仅对应2026单种子。']
    (destination / 'chat_table.txt').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'status': 'READY', 'summary': str(destination / 'summary.json'),
                      'chat_table': str(destination / 'chat_table.txt'), 'rows': summary_rows}, ensure_ascii=False))


if __name__ == '__main__':
    main()
