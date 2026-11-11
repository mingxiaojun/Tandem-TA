"""Exact fixed-ID rules from reset_training_v1 v1.0.3.
Original: reset_training_v1/tandem_reset/features.py, lines 12-37.
Only dependencies/constants are reduced; function bodies are copied verbatim.
"""
import hashlib

DATA_SEED = 20260819
FRACTIONS = (0.25, 0.5, 0.75, 1.0)

def seeded_order(ids, key):
    # ID ranking is independent of source-file row order and network implementation.
    return sorted(map(str, ids), key=lambda sid: hashlib.sha256(f'{DATA_SEED}|{key}|{sid}'.encode()).digest())

def station_partition(ids, valid_time, realization):
    ordered = seeded_order(ids, f'pool|{valid_time}|{realization}')
    if len(ordered) < 2:
        raise ValueError('At least two eligible development observations required')
    n = min(len(ordered)-1, max(1, round(len(ordered)*0.70)))
    return sorted(ordered[:n]), sorted(ordered[n:])

def nested_inputs(pool, valid_time, realization, fraction, replicate=0):
    if fraction not in (0, *FRACTIONS):
        raise ValueError('Coverage must be 0, .25, .5, .75 or 1')
    ranked = seeded_order(pool, f'coverage|{valid_time}|{realization}|{replicate}')
    n = 0 if fraction == 0 else max(1, round(len(ranked)*fraction))
    return sorted(ranked[:n])

def training_coverages(times):
    keys = [(t,r) for t in sorted(times) for r in range(4)]
    keys.sort(key=lambda x: hashlib.sha256(f'{DATA_SEED}|train_coverage|{x}'.encode()).digest())
    zeros = round(len(keys)*.10)
    return {key: (0.0 if i < zeros else FRACTIONS[(i-zeros)%4]) for i,key in enumerate(keys)}
