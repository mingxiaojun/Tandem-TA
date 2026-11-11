"""Durable job-level orchestration around the exact, frozen local inference CLI."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from frozen_runtime import (PROJECT, RUN_ROOT, ROLE_SHA, RELEASES, import_release,
                            read_json, write_json, sha256, conditions, Context)

HERE = Path(__file__).resolve().parent
PAIRING_LOCK = threading.Lock()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def plan_identity(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def source_snapshot(cfg, common, prepare):
    sm, bm = prepare.source_tables(cfg, 'test')
    assert len(sm) == len(bm) == 1460
    records = []
    for t in sorted(sm):
        assert bm[t]['source_model'] == 'formal'
        paths = {'station_npz': common.resolve_source(sm[t]['sample_npz'], cfg),
                 **{key: common.resolve_source(bm[t][key], cfg)
                    for key in ('gfs_npy', 'corrected_t2m_npy', 'hrrr_t2m_npy')}}
        for key, path in paths.items():
            st = path.stat()
            records.append({'valid_time': t, 'kind': key, 'path': str(path),
                            'size': st.st_size, 'mtime_ns': st.st_mtime_ns})
    return sorted(sm), records


def make_plan(a):
    import torch
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    out = Path(a.output).resolve()
    if not out.is_relative_to(PROJECT.resolve()):
        raise ValueError('Output must remain within the explicitly requested project')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('New batch requires an empty output directory')
    inv = read_json(a.inventory)
    assert not inv['final_test_opened']
    models = inv['formal_models']
    assert models and all(m['formal_evaluation'] for m in models)
    for item in models:
        context = Context(item, device=a.device)
        print(json.dumps({'checkpoint_ready': item['name'], 'parameters': sum(p.numel() for p in context.model.parameters())}), flush=True)
        del context
    modules = import_release('reset_training_v1')
    cfg = modules['common'].load_config(PROJECT / 'reset_training_v1/configs/local.json')
    times, sources = source_snapshot(cfg, modules['common'], modules['prepare'])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'download_inventory.json', inv)
    write_json(out / 'source_file_snapshot.json', sources)
    for benchmark_name in ('benchmark.json', 'parallel_benchmark.json'):
        benchmark_path = Path(a.inventory).parent / benchmark_name
        if benchmark_path.is_file():
            write_json(out / benchmark_name, read_json(benchmark_path))
    conds = conditions()
    core = [m for m in models if m['name'] in ('A_std_seed2026', 'B_seed2026')]
    rest = [m for m in models if m not in core]
    first = [c for c in conds if c['replicate'] == 0]
    remaining = [c for c in conds if c['replicate'] != 0]
    jobs = []
    # Complete the core A/B curve first, then other models; add remaining subsets afterward.
    for chosen_models, chosen_conditions in ((core, first), (rest, first), (models, remaining)):
        for condition in chosen_conditions:
            for model in chosen_models:
                jobs.append({'model': model['name'], **condition,
                             'output': str(out / model['name'] / condition['name'])})
    assert len(jobs) == len(models) * 17
    assert len({(j['model'], j['name']) for j in jobs}) == len(jobs)
    expected_bytes = 1460 * len(jobs) * 534 * 701 * 4
    if shutil.disk_usage(out).free < expected_bytes + 20 * 1024 ** 3:
        raise OSError('Insufficient disk space for all requested analysis fields')
    data = {'batch_id': out.name, 'created_utc': utc_now(), 'models': models,
            'conditions': conds, 'jobs': jobs, 'test_times': times,
            'device': a.device, 'cpu_threads': a.threads, 'cpu_workers': a.workers, 'precision': 'FP32', 'compile': False,
            'fields_saved': True, 'role_sha256': ROLE_SHA, 'selected_scale_km': 15,
            'sources_snapshot_sha256': sha256(out / 'source_file_snapshot.json'),
            'valid_times': len(times), 'independent_conditions_per_model': 17,
            'coverage_is_fraction_of': 'the fixed approximately70percent development candidate input pool',
            'coverage_replicates': {'0': 1, '25': 5, '50': 5, '75': 5, '100': 1},
            'full_coverage_reuse': 'replicates1-4 use the same full candidate pool as replicate0; no duplicate forward needed',
            'planned_field_bytes': expected_bytes, 'source_config': str(PROJECT / 'reset_training_v1/configs/local.json'),
            'user_authorization': '2026-10-11: infer downloaded weights; complete coverage matrix; continue localCPU despite runtime estimate',
            'opening_policy': 'Evaluate the existing frozen v1 models/rules. Do not tune/select models or change station roles using these outputs.',
            'driver_sha256': {p.name: sha256(p) for p in (HERE / 'batch.py', HERE / 'infer_one.py', HERE / 'frozen_runtime.py')}}
    data['plan_identity_sha256'] = plan_identity(data)
    write_json(out / 'plan.json', data)
    write_json(out / 'progress.json', {'status': 'planned', 'jobs_total': len(jobs), 'jobs_completed': 0,
                                     'models': len(models), 'final_test_opened': False})
    print(json.dumps({'status': 'PLANNED', 'models': len(models), 'jobs': len(jobs),
                      'analysis_field_bytes': expected_bytes, 'plan': str(out / 'plan.json')}), flush=True)


def check_sources(records):
    for r in records:
        p = Path(r['path'])
        st = p.stat()
        if st.st_size != r['size'] or st.st_mtime_ns != r['mtime_ns']:
            raise ValueError('Frozen inference source changed: ' + str(p))


def check_receipt(job, item, full_times):
    path = Path(job['output'])
    receipt = read_json(path / 'inference_receipt.json')
    expected_batch = read_json(HERE / 'batch_sizes.json')['expected_completed_batch_size_by_model'][item['name']]
    assert receipt.get('inference_batch_size') == expected_batch, 'Batch size differs from continuation contract'
    assert receipt['checkpoint_sha256'] == item['checkpoint_sha256']
    assert receipt['role_sha256'] == ROLE_SHA and receipt['evaluation_roles'] == 'permanent_holdout'
    assert receipt['maximum_times'] is None and receipt['training_normalization_reused']
    assert receipt['fields_saved'] and not receipt['synthetic_fixture']
    for key in ('coverage', 'condition', 'replicate'):
        assert receipt[key] == job[key]
    fields = path / 'fields'
    actual_times = sorted(p.stem.removeprefix('analysis-') for p in fields.glob('analysis-*.npy'))
    assert actual_times == full_times, 'Missing/extra analysis fields'
    return receipt


def archive_incomplete(path, root):
    """Preserve partial output instead of overwriting it; both resolved targets stay in this batch."""
    path, root = Path(path).resolve(), Path(root).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError('Unsafe partial-output path')
    target_root = root / '_interrupted'
    target_root.mkdir(exist_ok=True)
    counter = 1
    while True:
        target = (target_root / f'{path.parent.name}__{path.name}__{counter:03d}').resolve()
        if not target.is_relative_to(root):
            raise ValueError('Unsafe archive target')
        if not target.exists():
            break
        counter += 1
    path.rename(target)
    return str(target)


def pid_alive(pid):
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_uint32()
        kernel.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
        kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok and code.value == 259)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def progress_status(root, job, total, completed, child, started):
    fields = Path(job['output']) / 'fields'
    count = sum(1 for _ in fields.glob('analysis-*.npy')) if fields.exists() else 0
    state = {'status': 'running', 'updated_utc': utc_now(), 'driver_pid': os.getpid(),
             'worker_pid': child.pid, 'jobs_total': total, 'jobs_completed': completed,
             'current_model': job['model'], 'current_condition': job['name'],
             'current_times_completed': count, 'current_times_total': 1460,
             'current_elapsed_seconds': round(time.monotonic() - started, 1),
             'final_test_opened': True}
    if count >= 10:
        state['current_job_remaining_seconds_estimate'] = round((1460 - count) * state['current_elapsed_seconds'] / count)
    write_json(root / 'progress.json', state)


def run_serial(a):
    plan_path = Path(a.plan).resolve()
    root = plan_path.parent
    plan = read_json(plan_path)
    claimed = plan.pop('plan_identity_sha256')
    assert plan_identity(plan) == claimed, 'Plan was modified'
    plan['plan_identity_sha256'] = claimed
    for name, expected in plan['driver_sha256'].items():
        assert sha256(HERE / name) == expected, 'Orchestrator changed after evaluation lock'
    lock = root / 'active.lock.json'
    if lock.exists():
        old = read_json(lock)
        if pid_alive(old['pid']) or (old.get('worker_pid') and pid_alive(old['worker_pid'])):
            raise RuntimeError('This batch is already active; duplicate launch refused')
        lock.unlink()
    with lock.open('x', encoding='utf-8') as f:
        json.dump({'pid': os.getpid(), 'plan_identity_sha256': claimed, 'started_utc': utc_now()}, f)
    child = None
    completed = 0
    try:
        sources = read_json(root / 'source_file_snapshot.json')
        assert sha256(root / 'source_file_snapshot.json') == plan['sources_snapshot_sha256']
        for release in {m['release'] for m in plan['models']}:
            import_release(release)
        check_sources(sources)
        items = {m['name']: m for m in plan['models']}
        for job in plan['jobs']:
            item = items[job['model']]
            output = Path(job['output'])
            if not output.resolve().is_relative_to(root):
                raise ValueError('Output outside locked batch')
            receipt_path = output / 'inference_receipt.json'
            done_path = output / 'execution_complete.json'
            if receipt_path.exists():
                check_receipt(job, item, plan['test_times'])
                if not done_path.exists():
                    finish_job(job, item, plan, root)
                else:
                    done = read_json(done_path)
                    assert done['plan_identity_sha256'] in set(plan.get('accepted_completed_plan_identities', [])) | {claimed}
                    assert done['checkpoint_sha256'] == item['checkpoint_sha256']
                    run_paired_analyses(item, plan, root)
                completed += 1
                continue
            if output.exists():
                preserved = archive_incomplete(output, root)
                print(json.dumps({'preserved_partial_output': preserved}), flush=True)
            check_sources(sources)
            if sha256(item['checkpoint']) != item['checkpoint_sha256']:
                raise ValueError('Downloaded checkpoint changed: ' + item['name'])
            opening = root / 'final_evaluation_opening.json'
            if not opening.exists():
                write_json(opening, {'opened_utc': utc_now(), 'plan_identity_sha256': claimed,
                                     'role_sha256': ROLE_SHA, 'code_versions': RELEASES,
                                     'rules_locked_before_test_read': True, 'user_authorization': plan['user_authorization']})
            logs = root / 'job_logs'
            logs.mkdir(exist_ok=True)
            logfile = logs / f'{job["model"]}__{job["name"]}.log'
            command = [sys.executable, '-B', '-X', 'utf8', str(HERE / 'infer_one.py'),
                       '--code-root', str(PROJECT / item['release']), '--threads', str(plan['cpu_threads']),
                       '--config', str(PROJECT / item['release'] / 'configs/local.json'),
                       '--checkpoint', item['checkpoint'], '--output', str(output),
                       '--device', plan['device'], '--coverage', str(job['coverage']),
                       '--condition', job['condition'], '--replicate', str(job['replicate']),
                       '--save-fields', '--final-evaluation']
            write_json(root / 'current_command.json', {'command': command, 'log': str(logfile)})
            print(json.dumps({'job_started': completed + 1, 'jobs_total': len(plan['jobs']),
                              'model': item['name'], 'condition': job['name'], 'log': str(logfile)}), flush=True)
            started = time.monotonic()
            env = dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS=str(plan['cpu_threads']),
                       MKL_NUM_THREADS=str(plan['cpu_threads']), OPENBLAS_NUM_THREADS='1')
            with logfile.open('a', encoding='utf-8') as log:
                child = subprocess.Popen(command, cwd=PROJECT / item['release'], env=env,
                                         stdout=log, stderr=subprocess.STDOUT)
                write_json(lock, {'pid': os.getpid(), 'worker_pid': child.pid,
                                  'plan_identity_sha256': claimed, 'started_utc': utc_now()})
                while child.poll() is None:
                    progress_status(root, job, len(plan['jobs']), completed, child, started)
                    time.sleep(10)
            exit_code = child.returncode
            child = None
            if exit_code != 0:
                raise RuntimeError(f'Frozen inference failed with code{exit_code}; see {logfile}')
            check_sources(sources)
            check_receipt(job, item, plan['test_times'])
            finish_job(job, item, plan, root)
            completed += 1
            print(json.dumps({'job_completed': completed, 'jobs_total': len(plan['jobs']),
                              'model': item['name'], 'condition': job['name']}), flush=True)
        write_json(root / 'progress.json', {'status': 'complete', 'jobs_total': len(plan['jobs']),
                                          'jobs_completed': completed, 'final_test_opened': True,
                                          'completed_utc': utc_now()})
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        write_json(root / 'progress.json', {'status': 'failed', 'jobs_total': len(plan['jobs']),
                                          'jobs_completed': completed, 'error': repr(error),
                                          'updated_utc': utc_now(), 'final_test_opened': (root / 'final_evaluation_opening.json').exists()})
        raise
    finally:
        if lock.exists() and read_json(lock).get('pid') == os.getpid():
            lock.unlink()


def finish_job(job, item, plan, root):
    """Validate all fixed heldout records and reference fields; no tuning or model selection."""
    import numpy as np
    import pandas as pd
    output = Path(job['output'])
    df = pd.read_csv(output / 'station_predictions.csv', dtype={'valid_time': str, 'station_id': str})
    assert not df.duplicated(['valid_time', 'station_id']).any()
    assert sorted(df.valid_time.unique().tolist()) == plan['test_times']
    m = import_release(item['release'])
    held = {sid for sid, r in m['common'].roles().items() if r['role'] == 'permanent_holdout'}
    assert set(df.station_id).issubset(held) and len(held) == 112
    assert np.isfinite(df[['observed_K', 'analysis_K', 'background_K']].to_numpy()).all()
    assert set(df.condition) == {job['condition']} and set(df.replicate) == {job['replicate']}
    assert np.all(df.coverage.to_numpy() == job['coverage'])

    def station_summary(prediction_column):
        e = df[prediction_column].to_numpy(np.float64) - df.observed_K.to_numpy(np.float64)
        by_station = df[['station_id']].copy()
        by_station['sq'] = e * e
        by_station['abs'] = np.abs(e)
        by_station['bias'] = e
        by_station = by_station.groupby('station_id').agg(records=('sq', 'size'), squared=('sq', 'sum'),
                                                         absolute=('abs', 'sum'), signed=('bias', 'sum'))
        return {'RMSE_K': float(np.sqrt(np.mean(e * e))), 'MAE_K': float(np.mean(np.abs(e))),
                'bias_K': float(e.mean()), 'records': len(e), 'stations': len(by_station),
                'station_equal_RMSE_K': float(np.sqrt(np.mean(by_station.squared / by_station.records)))}, by_station

    station_metrics, by_station = station_summary('analysis_K')
    background_metrics, _ = station_summary('background_K')
    station_rows = [{'station_id': sid, 'records': int(r.records),
                     'RMSE_K': float(np.sqrt(r.squared / r.records)), 'MAE_K': float(r.absolute / r.records),
                     'bias_K': float(r.signed / r.records)} for sid, r in by_station.iterrows()]
    with (output / 'station_metrics.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(station_rows[0]));w.writeheader();w.writerows(station_rows)

    cfg = m['common'].load_config(PROJECT / item['release'] / 'configs/local.json')
    _, backgrounds = m['prepare'].source_tables(cfg, 'test')
    totals = np.zeros(4, np.float64)
    grid_rows = []
    field_rows = []
    for t in plan['test_times']:
        path = output / 'fields' / f'analysis-{t}.npy'
        analysis = np.load(path, mmap_mode='r', allow_pickle=False)
        assert analysis.shape == (534, 701) and analysis.dtype == np.float32
        reference = np.asarray(np.load(m['common'].resolve_source(backgrounds[t]['hrrr_t2m_npy'], cfg)), np.float32).squeeze()
        assert reference.shape == analysis.shape
        valid = np.isfinite(reference)
        error = analysis[valid].astype(np.float64) - reference[valid].astype(np.float64)
        assert np.isfinite(error).all() and len(error)
        v = np.array([len(error), np.sum(error * error), np.abs(error).sum(), error.sum()], np.float64)
        totals += v
        grid_rows.append({'valid_time': t, 'records': int(v[0]), 'RMSE_K': float(np.sqrt(v[1] / v[0])),
                          'MAE_K': float(v[2] / v[0]), 'bias_K': float(v[3] / v[0])})
        field_rows.append({'valid_time': t, 'file': path.relative_to(output).as_posix(),
                           'bytes': path.stat().st_size, 'sha256': sha256(path)})
    for filename, values in (('grid_metrics_by_time.csv', grid_rows), ('field_manifest.csv', field_rows)):
        with (output / filename).open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    result = {'model': item['name'], 'condition': job['condition'], 'coverage': job['coverage'],
              'replicate': job['replicate'], 'station_analysis': station_metrics, 'station_background': background_metrics,
              'grid_reference': 'HRRR; not independent station truth',
              'grid_metrics': {'records': int(totals[0]), 'RMSE_K': float(np.sqrt(totals[1] / totals[0])),
                               'MAE_K': float(totals[2] / totals[0]), 'bias_K': float(totals[3] / totals[0])},
              'station_evaluation_role': 'permanent_holdout', 'precision': 'FP32', 'times': 1460,
              'training_seed_uncertainty_included': False, 'model_selection_performed': False}
    write_json(output / 'metrics.json', result)
    write_json(output / 'execution_complete.json', {'status': 'complete', 'completed_utc': utc_now(),
              'plan_identity_sha256': plan['plan_identity_sha256'], 'checkpoint_sha256': item['checkpoint_sha256'],
              'station_predictions_sha256': sha256(output / 'station_predictions.csv'),
              'field_manifest_sha256': sha256(output / 'field_manifest.csv'), 'metrics_sha256': sha256(output / 'metrics.json'),
              'analysis_fields': 1460, 'station_records': len(df), 'cpu_threads': plan['cpu_threads'],
              'role_sha256': ROLE_SHA})
    run_paired_analyses(item, plan, root)


def run_paired_analyses(item, plan, root):
    with PAIRING_LOCK:
        _run_paired_analyses(item, plan, root)


def _run_paired_analyses(item, plan, root):
    """Reuse frozen paired-bootstrap implementation for finished comparisons only."""
    def paired(base, candidate, output):
        if not ((base / 'execution_complete.json').exists() and (candidate / 'execution_complete.json').exists()):
            return
        if (output / 'paired_metrics.json').exists():
            return
        output.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-B', '-X', 'utf8', '-m', 'tandem_reset.analyze_local',
                   '--baseline', str(base / 'station_predictions.csv'),
                   '--candidate', str(candidate / 'station_predictions.csv'),
                   '--output', str(output), '--station-group-sensitivity']
        with (output / 'analysis.log').open('a', encoding='utf-8') as f:
            subprocess.run(command, cwd=PROJECT / item['release'], stdout=f, stderr=subprocess.STDOUT, check=True)
    empty = root / item['name'] / 'empty_c000_r00'
    if (empty / 'execution_complete.json').exists():
        for c in plan['conditions']:
            if c['condition'] == 'real':
                paired(empty, root / item['name'] / c['name'],
                       root / item['name'] / 'paired_vs_empty' / c['name'])
    names = {m['name'] for m in plan['models']}
    for comparison in ('A_std', 'A_eq'):
        for seed in (2026, 2027, 2028):
            baseline_name, candidate_name = f'{comparison}_seed{seed}', f'B_seed{seed}'
            if baseline_name in names and candidate_name in names:
                for c in plan['conditions']:
                    paired(root / baseline_name / c['name'], root / candidate_name / c['name'],
                           root / 'comparisons' / f'{comparison}_vs_B' / f'seed{seed}' / c['name'])


def run(a):
    """Two independent frozen inference subprocesses; a single controller owns the progress files."""
    from concurrent.futures import ThreadPoolExecutor, CancelledError
    plan_path = Path(a.plan).resolve()
    root = plan_path.parent
    plan = read_json(plan_path)
    if plan['cpu_workers'] == 1:
        return run_serial(a)
    assert plan['cpu_workers'] == 2 and plan['cpu_threads'] == 4
    claimed = plan.pop('plan_identity_sha256')
    assert plan_identity(plan) == claimed, 'Plan was modified'
    plan['plan_identity_sha256'] = claimed
    for name, expected in plan['driver_sha256'].items():
        assert sha256(HERE / name) == expected, 'Orchestrator changed after evaluation lock'
    lock = root / 'active.lock.json'
    if lock.exists():
        old = read_json(lock)
        previous_pids = [old['pid'], *old.get('worker_pids', [])]
        if old.get('worker_pid'):
            previous_pids.append(old['worker_pid'])
        if any(pid_alive(pid) for pid in previous_pids):
            raise RuntimeError('This batch is already active; duplicate launch refused')
        lock.unlink()
    with lock.open('x', encoding='utf-8') as f:
        json.dump({'pid': os.getpid(), 'worker_pids': [], 'plan_identity_sha256': claimed}, f)
    state_lock = threading.RLock()
    state = {'active': {}, 'completed': 0}
    stop = threading.Event()
    executor = None
    sources = read_json(root / 'source_file_snapshot.json')
    items = {m['name']: m for m in plan['models']}
    logs = root / 'job_logs'
    logs.mkdir(exist_ok=True)

    def update_lock():
        write_json(lock, {'pid': os.getpid(), 'worker_pids': [v['pid'] for v in state['active'].values()],
                          'plan_identity_sha256': claimed, 'updated_utc': utc_now()})

    def task(index, job):
        child = None
        try:
            if stop.is_set():
                raise CancelledError('Batch stopped after another task failed')
            item = items[job['model']]
            output = Path(job['output'])
            if not output.resolve().is_relative_to(root):
                raise ValueError('Output outside locked batch')
            if (output / 'inference_receipt.json').exists():
                check_receipt(job, item, plan['test_times'])
                done = output / 'execution_complete.json'
                if done.exists():
                    assert read_json(done)['plan_identity_sha256'] in set(plan.get('accepted_completed_plan_identities', [])) | {claimed}
                    run_paired_analyses(item, plan, root)
                else:
                    finish_job(job, item, plan, root)
            else:
                if output.exists():
                    preserved = archive_incomplete(output, root)
                    print(json.dumps({'preserved_partial_output': preserved}), flush=True)
                check_sources(sources)
                if sha256(item['checkpoint']) != item['checkpoint_sha256']:
                    raise ValueError('Downloaded checkpoint changed: ' + item['name'])
                logfile = logs / f'{job["model"]}__{job["name"]}.log'
                command = [sys.executable, '-B', '-X', 'utf8', str(HERE / 'infer_one.py'),
                           '--code-root', str(PROJECT / item['release']), '--threads', str(plan['cpu_threads']),
                           '--config', str(PROJECT / item['release'] / 'configs/local.json'),
                           '--checkpoint', item['checkpoint'], '--output', str(output),
                           '--device', plan['device'], '--coverage', str(job['coverage']),
                           '--condition', job['condition'], '--replicate', str(job['replicate']),
                           '--save-fields', '--final-evaluation']
                write_json(logs / f'{job["model"]}__{job["name"]}.command.json', {'command': command, 'log': str(logfile)})
                print(json.dumps({'job_started': index + 1, 'jobs_total': len(plan['jobs']),
                                  'model': item['name'], 'condition': job['name'], 'log': str(logfile)}), flush=True)
                env = dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS=str(plan['cpu_threads']),
                           MKL_NUM_THREADS=str(plan['cpu_threads']), OPENBLAS_NUM_THREADS='1')
                with logfile.open('a', encoding='utf-8') as log:
                    child = subprocess.Popen(command, cwd=PROJECT / item['release'], env=env,
                                             stdout=log, stderr=subprocess.STDOUT)
                    with state_lock:
                        state['active'][index] = {'pid': child.pid, 'job': job, 'started': time.monotonic()}
                        update_lock()
                    while child.poll() is None:
                        if stop.is_set():
                            child.terminate();child.wait(timeout=30)
                            raise CancelledError('Batch stopped after another task failed')
                        time.sleep(2)
                if child.returncode:
                    raise RuntimeError(f'Inference failed with code{child.returncode}: {logfile}')
                child = None
                check_sources(sources)
                check_receipt(job, item, plan['test_times'])
                finish_job(job, item, plan, root)
            with state_lock:
                state['completed'] += 1
                print(json.dumps({'job_completed': state['completed'], 'jobs_total': len(plan['jobs']),
                                  'model': job['model'], 'condition': job['name']}), flush=True)
        except BaseException:
            stop.set()
            if child is not None and child.poll() is None:
                child.terminate();child.wait(timeout=30)
            raise
        finally:
            with state_lock:
                state['active'].pop(index, None)
                update_lock()

    try:
        assert sha256(root / 'source_file_snapshot.json') == plan['sources_snapshot_sha256']
        for release in {m['release'] for m in plan['models']}:
            import_release(release)
        check_sources(sources)
        # One writer opens the fixed evaluation before the two workers start reading labels.
        opening = root / 'final_evaluation_opening.json'
        if not opening.exists():
            write_json(opening, {'opened_utc': utc_now(), 'plan_identity_sha256': claimed,
                                 'role_sha256': ROLE_SHA, 'code_versions': RELEASES,
                                 'rules_locked_before_test_read': True, 'user_authorization': plan['user_authorization']})
        executor = ThreadPoolExecutor(max_workers=2)
        futures = [executor.submit(task, i, job) for i, job in enumerate(plan['jobs'])]
        while not all(f.done() for f in futures):
            active_jobs = []
            with state_lock:
                completed = state['completed']
                for index, value in state['active'].items():
                    job = value['job']
                    fields = Path(job['output']) / 'fields'
                    count = sum(1 for _ in fields.glob('analysis-*.npy')) if fields.exists() else 0
                    active_jobs.append({'job_index': index + 1, 'model': job['model'], 'condition': job['name'],
                                        'worker_pid': value['pid'], 'times_completed': count, 'times_total': 1460,
                                        'elapsed_seconds': round(time.monotonic() - value['started'], 1)})
            write_json(root / 'progress.json', {'status': 'running', 'updated_utc': utc_now(),
                       'driver_pid': os.getpid(), 'parallel_workers': 2, 'threads_per_worker': 4,
                       'jobs_total': len(plan['jobs']), 'jobs_completed': completed,
                       'active_jobs': active_jobs, 'final_test_opened': True})
            time.sleep(10)
        errors = [f.exception() for f in futures if f.exception() is not None]
        if errors:
            raise next((e for e in errors if not isinstance(e, CancelledError)), errors[0])
        write_json(root / 'progress.json', {'status': 'complete', 'jobs_total': len(plan['jobs']),
                   'jobs_completed': state['completed'], 'final_test_opened': True, 'completed_utc': utc_now()})
    except BaseException as error:
        stop.set()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
            executor = None
        write_json(root / 'progress.json', {'status': 'failed', 'jobs_total': len(plan['jobs']),
                   'jobs_completed': state['completed'], 'error': repr(error), 'updated_utc': utc_now(),
                   'final_test_opened': (root / 'final_evaluation_opening.json').exists()})
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if lock.exists() and read_json(lock).get('pid') == os.getpid():
            lock.unlink()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='mode', required=True)
    q = sub.add_parser('plan')
    q.add_argument('--inventory', required=True)
    q.add_argument('--output', required=True)
    q.add_argument('--threads', type=int, default=8)
    q.add_argument('--workers', type=int, choices=[1, 2], default=1)
    q.add_argument('--device', default='cpu')
    q = sub.add_parser('run')
    q.add_argument('--plan', required=True)
    a = p.parse_args()
    if a.mode == 'plan':
        make_plan(a)
    else:
        run(a)
