"""Explicit post-normalization ablation; frozen cache remains read-only."""
import numpy as np
from .common import code_hash, sha256

ABLATION = 'zero_single15'
BASELINE_CODE_SHA256 = 'f064bc51dadf9bd2b2213a78bc2da3f7896b2b847bb34d1af08889592c8f77f2'
BASELINE_CACHE_SHA256 = '282c97f6aff4567a5b8cdfb075a45da05cb5f93fed4d9a02abfd59eb65561fae'


def apply_observation_ablation(observations, mode, experiment, obs_indices):
    if mode not in ('none', ABLATION):
        raise ValueError(f'Unknown observation ablation: {mode}')
    if mode == 'none':
        return observations
    if experiment != 'S' or list(obs_indices) != [0, 1, 2, 4] or observations.shape[0] != 4:
        raise ValueError('zero_single15 requires S, 15 km, and four observation channels')
    # Copy first: never modify the physical cache, its targets, or statistics.
    result = np.array(observations, copy=True)
    result[3] = 0.0
    return result


def check_cache_builder(root, contract):
    """Accept this release's fixtures or the one byte-pinned production cache.

    Cache construction did not change; the only scientific change happens after
    normalization on sample loading. Never rewrite the old contract/audit receipt.
    """
    builder = contract['builder_code_sha256']
    if builder == code_hash():
        return
    if (not contract.get('synthetic_fixture', True)
            and builder == BASELINE_CODE_SHA256
            and sha256(root/'dataset_contract.json') == BASELINE_CACHE_SHA256):
        return
    raise ValueError('Cache is neither this release nor the pinned original Single15 cache')
