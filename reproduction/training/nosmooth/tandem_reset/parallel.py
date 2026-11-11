"""Bounded, ordered CPU work; process scheduling never defines data order."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
import multiprocessing
import os


def worker_count(requested=0):
    """Auto uses the Slurm allocation, or one worker outside an allocation."""
    if requested < 0:
        raise ValueError('Workers must be >= 0 (0 = allocated CPUs, otherwise 1)')
    allocated = os.environ.get('SLURM_CPUS_PER_TASK')
    limit = int(allocated) if allocated else None
    if limit is not None and limit < 1:
        raise ValueError('Invalid SLURM_CPUS_PER_TASK')
    workers = requested or limit or 1
    if limit is not None and workers > limit:
        raise ValueError(f'{workers} workers exceed the {limit} allocated CPUs')
    return workers


@contextmanager
def single_thread_children():
    # Set before spawn so NumPy/SciPy import with one native thread per process.
    names = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
    previous = {name: os.environ.get(name) for name in names}
    try:
        os.environ.update({name: '1' for name in names})
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def ordered_map(function, items, workers, initializer=None, initargs=(), threads=False):
    """Keep at most 2*workers pending; yield in input order and propagate errors.

    Worker results contain only small metadata/statistics, never full-grid arrays.
    Spawn also works on Windows and avoids inheriting CUDA/NCCL state on Linux.
    """
    workers = worker_count(workers)
    if workers == 1:
        if initializer is not None:
            initializer(*initargs)
        for item in items:
            yield function(item)
        return
    with single_thread_children():
        executor_type = ThreadPoolExecutor if threads else ProcessPoolExecutor
        kwargs = {} if threads else {'mp_context': multiprocessing.get_context('spawn')}
        executor = executor_type(max_workers=workers, initializer=initializer,
                                 initargs=initargs, **kwargs)
        pending = deque()
        try:
            iterator = iter(items)
            for _ in range(2 * workers):
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                pending.append(executor.submit(function, item))
            while pending:
                result = pending.popleft().result()
                try:
                    item = next(iterator)
                except StopIteration:
                    pass
                else:
                    pending.append(executor.submit(function, item))
                yield result
        finally:
            for future in pending:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)
