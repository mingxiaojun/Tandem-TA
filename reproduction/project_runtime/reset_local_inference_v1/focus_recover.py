"""Resume the frozen jobs without opening their progress file while they write it."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from queue_after import alive, check_plan, digest

HERE = Path(__file__).resolve().parent
MODELS = ['A_std_seed2026', 'B_seed2026', 'S_scale15_seed2026']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding='utf-8')
    try:
        for attempt in range(40):
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                if attempt == 39:
                    raise
                time.sleep(0.1)
    finally:
        if temp.exists():
            temp.unlink()


def validate(path):
    plan = check_plan(path)
    assert plan['scope_monitor_sha256'] == digest(HERE / 'focus_wait.py')
    assert [model['name'] for model in plan['models']] == MODELS
    assert len(plan['test_times']) == 1460 and len(plan['jobs']) == 3
    assert [job['model'] for job in plan['jobs']] == MODELS
    for job in plan['jobs']:
        assert job['name'] == 'real_c100_r00'
        assert job['condition'] == 'real' and job['coverage'] == 1 and job['replicate'] == 0
        assert Path(job['output']).resolve() == path.parent / job['model'] / job['name']
    return plan


def snapshot(plan):
    result = []
    for job in plan['jobs']:
        output = Path(job['output'])
        result.append({'model': job['model'],
                       'saved_times': sum(1 for _ in (output / 'fields').glob('analysis-*.npy')),
                       'inference_receipt': (output / 'inference_receipt.json').exists(),
                       'execution_complete': (output / 'execution_complete.json').exists(),
                       'metrics': (output / 'metrics.json').exists()})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = Path(args.plan).resolve()
    root = path.parent
    plan = validate(path)
    if args.check:
        print(json.dumps({'plan_identity_sha256': plan['plan_identity_sha256'],
                          'progress': read(root / 'focus_progress.json'),
                          'models': snapshot(plan)}, ensure_ascii=False), flush=True)
        return
    lock = root / 'focus_recovery.lock.json'
    for other in (root / 'focus_monitor.lock.json', root / 'active.lock.json', lock):
        if other.exists():
            state = read(other)
            assert not any(alive(pid) for pid in [state['pid'], *state.get('worker_pids', [])]), \
                f'Already running; duplicate recovery refused: {other}'
    if lock.exists():
        lock.unlink()
    with lock.open('x', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'scope_plan_sha256': plan['plan_identity_sha256']}, stream)
    combined = root.parent / 'coverage_matrix_all_20261011_progress.json'

    def publish(state):
        state = dict(state)
        state.update({'updated_utc': datetime.now(timezone.utc).isoformat(),
                      'scope': 'focus_2026_c100', 'scope_plan': str(path),
                      'scope_monitor_pid': os.getpid(), 'models': 3, 'jobs_total': 3,
                      'deferred_jobs': 354, 'final_test_opened': True,
                      'recovery_monitor': str(Path(__file__).resolve()),
                      'progress_read_policy': 'Frozen driver progress is read only after its exit.'})
        write(root / 'focus_progress.json', state)
        write(combined, state)

    try:
        before = snapshot(plan)
        write(root / 'focus_recovery_receipt.json', {
            'started_utc': datetime.now(timezone.utc).isoformat(),
            'reason': 'Progress-file replace denied on Windows; monitor no longer opens driver progress while running.',
            'plan_identity_sha256': plan['plan_identity_sha256'],
            'frozen_driver_sha256': plan['driver_sha256'], 'before': before,
            'recovery_script_sha256': digest(__file__), 'existing_outputs_deleted': False})
        publish({'status': 'restarting_frozen_driver',
                 'jobs_completed': sum(item['execution_complete'] for item in before)})
        with (root / 'session_logs' / 'focused_driver.log').open('a', encoding='utf-8') as log:
            log.write('\nResuming the same frozen three-job plan after Windows progress-file lock failure.\n')
            log.flush()
            child = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(HERE / 'batch.py'),
                                      'run', '--plan', str(path)], cwd=HERE,
                                     stdout=log, stderr=subprocess.STDOUT)
        print(json.dumps({'focused_driver_pid': child.pid, 'jobs_total': 3,
                          'recovery_monitor_pid': os.getpid()}), flush=True)
        started = time.monotonic()
        while child.poll() is None:
            # Existence checks and directory entries do not keep progress-file handles open.
            # The frozen driver remains the sole writer and has no concurrent reader here.
            current = snapshot(plan)
            active = [{'model': item['model'], 'condition': 'real_c100_r00',
                       'times_completed': item['saved_times'], 'times_total': 1460,
                       'stage': 'postprocessing' if item['inference_receipt'] else 'inference_or_starting',
                       'elapsed_seconds': round(time.monotonic() - started, 1)}
                      for item in current if not item['execution_complete']]
            publish({'status': 'running', 'driver_pid': child.pid,
                     'backend_driver_pid': child.pid, 'parallel_workers': 2,
                     'threads_per_worker': 4,
                     'jobs_completed': sum(item['execution_complete'] for item in current),
                     'active_jobs': active})
            time.sleep(10)
        if child.returncode != 0:
            raise RuntimeError(f'Frozen focused driver exited with {child.returncode}; see focused_driver.log')
        state = read(root / 'progress.json')
        assert state['status'] == 'complete' and state['jobs_completed'] == 3
        publish(state)
    except BaseException as error:
        publish({'status': 'failed', 'error': repr(error),
                 'jobs_completed': sum(item['execution_complete'] for item in snapshot(plan))})
        raise
    finally:
        if lock.exists() and read(lock)['pid'] == os.getpid():
            lock.unlink()


if __name__ == '__main__':
    main()
