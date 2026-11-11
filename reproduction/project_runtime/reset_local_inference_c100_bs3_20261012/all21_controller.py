"""Durable controller; do not read the frozen driver's progress file while it writes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = Path('H:/TandemDA_ThreeBranch_4Fold')
sys.path.insert(0, str(PROJECT / 'reset_local_inference_v1'))
from queue_after import alive, digest, identity
from focus_recover import read, write

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    args = parser.parse_args()
    path = Path(args.plan).resolve()
    root = path.parent
    plan = read(path)
    claimed = plan.pop('plan_identity_sha256')
    assert identity(plan) == claimed
    plan['plan_identity_sha256'] = claimed
    assert len(plan['models']) == 21 and len(plan['jobs']) == 18 and len(plan['reused_jobs']) == 3
    assert plan['device'] == 'cuda' and plan['cpu_workers'] == 1
    for filename, expected in {**plan['driver_sha256'], **plan['controller_sha256']}.items():
        assert digest(HERE / filename) == expected, filename
    assert digest(plan['runtime_bridge_path']) == plan['runtime_bridge_sha256']
    for record in plan['completed_before_batch3']:
        assert digest(root / record['model'] / 'real_c100_r00/execution_complete.json') == record['execution_complete_sha256']
    for j in plan['reused_jobs']:
        assert digest(Path(j['output']) / 'execution_complete.json') == j['execution_complete_sha256']
    lock = root / 'all21_controller.lock.json'
    for candidate in (lock, root / 'active.lock.json', root / 'focus_monitor.lock.json', root / 'focus_recovery.lock.json'):
        if candidate.exists():
            state = read(candidate)
            pids = [state.get('pid'), state.get('driver_pid'), state.get('worker_pid'), *state.get('worker_pids', [])]
            assert not any(alive(p) for p in pids if p), f'Active task prevents duplicate launch: {candidate}'
    if lock.exists():
        lock.unlink()
    with lock.open('x', encoding='utf-8') as f:
        json.dump({'pid': os.getpid(), 'plan_identity_sha256': claimed}, f)
    all_jobs = {j['model']: j for j in [*plan['reused_jobs'], *plan['jobs']]}
    started = time.monotonic()
    child = None

    def publish(status, **extra):
        states = []
        for m in plan['models']:
            j = all_jobs[m['name']]
            out = Path(j['output'])
            done = (out / 'execution_complete.json').exists()
            count = sum(1 for _ in (out / 'fields').glob('analysis-*.npy'))
            states.append({'model': m['name'], 'times_completed': count, 'times_total': 1460,
                           'complete': done, 'reused': j in plan['reused_jobs'],
                           'stage': 'complete' if done else ('postprocessing' if (out / 'inference_receipt.json').exists() else ('inference' if count else 'queued'))})
        value = {'scope': plan['batch_id'], 'status': status,
                 'updated_utc': datetime.now(timezone.utc).isoformat(),
                 'controller_pid': os.getpid(), 'driver_pid': child.pid if child else None,
                 'plan': str(path), 'plan_identity_sha256': claimed,
                 'jobs_total': 21, 'jobs_completed': sum(s['complete'] for s in states),
                 'reused_jobs': 3, 'new_jobs': 18, 'device': 'cuda', 'precision': 'FP32',
                 'condition': 'real', 'coverage': 1, 'replicate': 0,
                 'parallel_workers': 1, 'cpu_threads': 4, 'inference_batch_size': 3,
                 'elapsed_seconds': round(time.monotonic() - started, 1),
                 'models': states, **extra}
        write(root / 'all21_c100_progress.json', value)
        write(root.parent / 'coverage_matrix_all_20261011_progress.json', value)
        return value

    try:
        logroot = root / 'session_logs'
        logroot.mkdir(exist_ok=True)
        command = [sys.executable, '-B', '-X', 'utf8', str(HERE / 'batch.py'), 'run', '--plan', str(path)]
        env = dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
        publish('starting')
        with (logroot / 'all21_c100_driver.log').open('a', encoding='utf-8') as log:
            child = subprocess.Popen(command, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        write(lock, {'pid': os.getpid(), 'driver_pid': child.pid, 'plan_identity_sha256': claimed})
        print(json.dumps({'driver_pid': child.pid, 'controller_pid': os.getpid(), 'new_jobs': 18}), flush=True)
        while child.poll() is None:
            publish('running')
            time.sleep(10)
        if child.returncode:
            raise RuntimeError(f'Inference driver exited with {child.returncode}; inspect all21_c100_driver.log and job_logs')
        state = read(root / 'progress.json')
        assert state['status'] == 'complete' and state['jobs_completed'] == 18
        publish('verifying_all_results')
        with (logroot / 'all21_c100_verification.log').open('a', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-B', '-X', 'utf8', str(HERE / 'summarize_all21.py'), '--plan', str(path)],
                           cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        final = publish('complete', summary=str(root / 'all21_c100_summary/summary.json'))
        assert final['jobs_completed'] == 21
        print(json.dumps({'status': 'complete', 'models': 21}), flush=True)
    except BaseException as error:
        if child is not None and child.poll() is None:
            # Preserve the running driver's lock and PID so a restart cannot duplicate it.
            publish('controller_failed_driver_may_be_running', error=repr(error))
        else:
            publish('failed', error=repr(error))
        raise
    finally:
        if lock.exists() and read(lock).get('pid') == os.getpid():
            lock.unlink()

if __name__ == '__main__':
    main()
