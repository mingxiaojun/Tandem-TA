"""Preserve the two live frozen predictors, then run only the three selected jobs."""
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from queue_after import check_plan, digest, read, write, alive

HERE = Path(__file__).resolve().parent


class ProcessWatch:
    def __init__(self, pid, expected_creation=None):
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.kernel.OpenProcess.restype = ctypes.c_void_p
        self.kernel.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
        self.kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        self.kernel.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
        self.kernel.GetProcessTimes.argtypes = (ctypes.c_void_p, *[ctypes.POINTER(wintypes.FILETIME)] * 4)
        self.handle = self.kernel.OpenProcess(0x1000, False, int(pid))
        self.pid = pid
        if not self.handle:
            return
        times = [wintypes.FILETIME() for _ in range(4)]
        if not self.kernel.GetProcessTimes(self.handle, *[ctypes.byref(t) for t in times]):
            self.close()
            raise OSError('Cannot verify adopted process creation time')
        creation = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        if expected_creation is not None and abs(creation - int(expected_creation)) > 10000:
            self.close()  # A reused PID is never treated as the former predictor.

    def code(self):
        if not self.handle:
            return None
        code = ctypes.c_uint32()
        if not self.kernel.GetExitCodeProcess(self.handle, ctypes.byref(code)):
            raise OSError('Cannot read adopted process exit code')
        return code.value

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', required=True)
    a = p.parse_args()
    path = Path(a.plan).resolve()
    root = path.parent
    plan = check_plan(path)
    assert plan['scope_monitor_sha256'] == digest(__file__)
    assert [m['name'] for m in plan['models']] == ['A_std_seed2026', 'B_seed2026', 'S_scale15_seed2026']
    assert len(plan['jobs']) == 3 and all(j['coverage'] == 1 and j['replicate'] == 0 for j in plan['jobs'])
    handoff = read(root / 'focus_handoff.json')
    lock = root / 'focus_monitor.lock.json'
    if lock.exists():
        assert not alive(read(lock)['pid']), 'Focused scope monitor already running'
        lock.unlink()
    with lock.open('x', encoding='utf-8') as f:
        json.dump({'pid': os.getpid(), 'scope_plan_sha256': plan['plan_identity_sha256']}, f)
    watches = [(item, ProcessWatch(item['pid'], item['creation_filetime'])) for item in handoff['retained_predictors']]
    started = time.monotonic()
    backend = None
    child = None
    combined = root.parent / 'coverage_matrix_all_20261011_progress.json'

    def publish(state, mirror_main=False):
        state.update({'updated_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'focus_2026_c100',
                      'scope_plan': str(path), 'scope_monitor_pid': os.getpid(),
                      'models': 3, 'jobs_total': 3, 'deferred_jobs': 354,
                      'final_test_opened': True})
        write(root / 'focus_progress.json', state)
        write(combined, state)
        if mirror_main:
            write(root / 'progress.json', state)

    try:
        while True:
            active = []
            for item, watch in watches:
                code = watch.code()
                if code == 259:
                    active.append({'model': item['model'], 'condition': 'real_c100_r00', 'worker_pid': item['pid'],
                                   'times_completed': sum(1 for _ in (Path(item['output']) / 'fields').glob('analysis-*.npy')),
                                   'times_total': 1460,
                                   'elapsed_seconds': round(item['elapsed_before_handoff'] + time.monotonic() - started, 1)})
                elif code not in (None, 0):
                    raise RuntimeError(f'Adopted predictor exited with {code}: {item["model"]}')
            if not active:
                break
            publish({'status': 'running_existing_A_std_B_S_queued', 'driver_pid': os.getpid(),
                     'jobs_completed': 0, 'active_jobs': active, 'parallel_workers': 2, 'threads_per_worker': 4}, True)
            time.sleep(10)
        for _, watch in watches:
            watch.close()
        # An existing completed inference receipt is reused by the frozen driver; no repeat forward pass.
        active_lock = root / 'active.lock.json'
        active_value = read(active_lock) if active_lock.exists() else None
        if active_value and alive(active_value['pid']):
            assert active_value['plan_identity_sha256'] == plan['plan_identity_sha256'], 'A different batch is active'
            backend = ProcessWatch(active_value['pid'])
        else:
            logfile = root / 'session_logs' / 'focused_driver.log'
            with logfile.open('a', encoding='utf-8') as log:
                child = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(HERE / 'batch.py'),
                                          'run', '--plan', str(path)], cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
            print(json.dumps({'focused_driver_pid': child.pid, 'jobs_total': 3}), flush=True)
        while (child is not None and child.poll() is None) or (backend is not None and backend.code() == 259):
            state = read(root / 'progress.json')
            state['backend_driver_pid'] = child.pid if child is not None else backend.pid
            publish(state)
            time.sleep(10)
        code = child.returncode if child is not None else backend.code()
        if code != 0:
            raise RuntimeError(f'Focused driver exited with {code}; see session_logs/focused_driver.log')
        state = read(root / 'progress.json')
        assert state['status'] == 'complete' and state['jobs_completed'] == 3
        publish(state)
    except BaseException as error:
        publish({'status': 'failed', 'jobs_completed': 0, 'error': repr(error)})
        raise
    finally:
        for _, watch in watches:
            watch.close()
        if backend:
            backend.close()
        if lock.exists() and read(lock)['pid'] == os.getpid():
            lock.unlink()


if __name__ == '__main__':
    main()
