"""Run the supplementary frozen batch after the original batch completes."""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = Path('H:/TandemDA_ThreeBranch_4Fold').resolve()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def write(path, value):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def alive(pid):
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


def check_plan(path):
    value = read(path)
    claimed = value.pop('plan_identity_sha256')
    assert identity(value) == claimed, 'Plan identity changed'
    value['plan_identity_sha256'] = claimed
    assert value['cpu_workers'] == 2 and value['cpu_threads'] == 4
    for name, expected in value['driver_sha256'].items():
        assert digest(HERE / name) == expected, 'Frozen driver changed'
    return value


def lock_alive(root):
    path = root / 'active.lock.json'
    if not path.exists():
        return False
    value = read(path)
    return any(alive(pid) for pid in [value['pid'], *value.get('worker_pids', [])])


def paired_across_batches(plans, roots, output):
    lookup = {m['name']: (m, root) for plan, root in zip(plans, roots) for m in plan['models']}
    for experiment in ('A_std', 'A_eq'):
        for seed in (2026, 2027, 2028):
            left, right = lookup[f'{experiment}_seed{seed}'], lookup[f'B_seed{seed}']
            if left[1] == right[1]:
                continue  # The frozen batch driver already handles comparisons within a batch.
            for condition in plans[0]['conditions']:
                base = left[1] / left[0]['name'] / condition['name']
                candidate = right[1] / right[0]['name'] / condition['name']
                target = output / 'cross_batch_comparisons' / f'{experiment}_vs_B' / f'seed{seed}' / condition['name']
                assert (base / 'execution_complete.json').is_file() and (candidate / 'execution_complete.json').is_file()
                for model, root in (left, right):
                    receipt = read(root / model['name'] / condition['name'] / 'execution_complete.json')
                    assert receipt['checkpoint_sha256'] == model['checkpoint_sha256']
                    assert receipt['analysis_fields'] == 1460
                if (target / 'paired_metrics.json').is_file():
                    continue
                target.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, '-B', '-X', 'utf8', '-m', 'tandem_reset.analyze_local',
                           '--baseline', str(base / 'station_predictions.csv'),
                           '--candidate', str(candidate / 'station_predictions.csv'),
                           '--output', str(target), '--station-group-sensitivity']
                print(json.dumps({'cross_batch_analysis': str(target)}), flush=True)
                with (target / 'analysis.log').open('a', encoding='utf-8') as log:
                    subprocess.run(command, cwd=PROJECT / right[0]['release'],
                                   stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--first-plan', required=True)
    parser.add_argument('--next-plan', required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    paths = [Path(args.first_plan).resolve(), Path(args.next_plan).resolve()]
    assert all(p.is_relative_to(PROJECT) for p in paths)
    plans = [check_plan(p) for p in paths]
    roots = [p.parent for p in paths]
    first_names, next_names = [set(m['name'] for m in p['models']) for p in plans]
    assert not first_names.intersection(next_names) and len(first_names | next_names) == 21
    assert plans[0]['conditions'] == plans[1]['conditions'] and plans[0]['test_times'] == plans[1]['test_times']
    assert plans[0]['sources_snapshot_sha256'] == plans[1]['sources_snapshot_sha256']
    assert plans[0]['role_sha256'] == plans[1]['role_sha256']
    assert all(p['driver_sha256'] == plans[0]['driver_sha256'] for p in plans)
    assert plans[0]['fields_saved'] and plans[1]['fields_saved']
    if args.check:
        print(json.dumps({'status': 'PASS', 'formal_models': 21, 'jobs': 357,
                          'supplementary_jobs': len(plans[1]['jobs']), 'duplicate_jobs': 0}))
        return
    combined = roots[0].parent / 'coverage_matrix_all_20261011_progress.json'
    lock = roots[1] / 'chain.lock.json'
    if lock.exists():
        assert not alive(read(lock)['pid']), 'Supplementary queue already running'
        lock.unlink()
    with lock.open('x', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'first_plan': str(paths[0]), 'next_plan': str(paths[1])}, stream)
    child = None

    def progress(status, error=None):
        stages = [read(root / 'progress.json') for root in roots]
        value = {'status': status, 'updated_utc': datetime.now(timezone.utc).isoformat(),
                 'queue_pid': os.getpid(), 'formal_models': 21, 'jobs_total': 357,
                 'jobs_completed': sum(s['jobs_completed'] for s in stages),
                 'parallel_inference_workers': 2, 'threads_per_worker': 4,
                 'active_jobs': [job for s in stages for job in s.get('active_jobs', []) if s['status'] == 'running'],
                 'batches': [{'plan': str(path), **stage} for path, stage in zip(paths, stages)]}
        if error:
            value['error'] = error
        write(combined, value)

    try:
        print(json.dumps({'queued_after': str(paths[0]), 'supplement': str(paths[1]),
                          'combined_progress': str(combined)}), flush=True)
        while True:
            prior = read(roots[0] / 'progress.json')
            if prior['status'] == 'failed':
                raise RuntimeError('Original batch failed; supplementary batch remains queued')
            if prior['status'] == 'complete' and not lock_alive(roots[0]):
                assert prior['jobs_completed'] == len(plans[0]['jobs'])
                break
            if prior['status'] == 'running' and not alive(prior['driver_pid']):
                raise RuntimeError('Original driver stopped; resume the original batch before restarting this queue')
            progress('running_first_batch_supplement_queued')
            time.sleep(30)
        check_plan(paths[1])
        if read(roots[1] / 'progress.json')['status'] != 'complete':
            assert not lock_alive(roots[1]), 'Supplementary batch is already active'
            logfile = roots[1] / 'session_logs' / 'supplement_driver.log'
            logfile.parent.mkdir(exist_ok=True)
            with logfile.open('a', encoding='utf-8') as log:
                child = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(HERE / 'batch.py'),
                                          'run', '--plan', str(paths[1])], cwd=HERE,
                                         stdout=log, stderr=subprocess.STDOUT)
                print(json.dumps({'supplement_started_pid': child.pid}), flush=True)
                while child.poll() is None:
                    progress('running_supplementary_batch')
                    time.sleep(30)
            if child.returncode:
                raise RuntimeError(f'Supplementary driver exited with {child.returncode}: {logfile}')
            child = None
        final = read(roots[1] / 'progress.json')
        assert final['status'] == 'complete' and final['jobs_completed'] == len(plans[1]['jobs'])
        progress('all_inference_complete_cross_batch_analysis_running')
        paired_across_batches(plans, roots, roots[1])
        progress('complete')
    except BaseException as error:
        # Preserve any active inference; never terminate the original batch.
        progress('queue_failed', repr(error))
        raise
    finally:
        if lock.exists() and read(lock)['pid'] == os.getpid():
            lock.unlink()


if __name__ == '__main__':
    main()
