"""Independent contracts for the normalized Single15-field ablation.

Run from the release root with ``python -m unittest tests.test_nosmooth -v``.
These tests use synthetic arrays only: no production cache, model checkpoint,
training job, or final-test observations are opened.
"""
from __future__ import annotations

import copy
import itertools
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tandem_reset.ablation import ABLATION, apply_observation_ablation
from tandem_reset import ablation as ablation_module
from tandem_reset.data import GlobalBatchSampler, tensor_sample
from tandem_reset.model import AnalysisModel, experiment_spec


SEEDS = (2026, 2027, 2028)
SINGLE15_INDICES = [0, 1, 2, 4]


def sample_fixture():
    """Nonzero 15 km normalization exposes pre/post-normalization mistakes."""
    height, width = 4, 5
    plane = np.arange(height * width, dtype=np.float32).reshape(height, width)
    fields = np.stack([plane * (i + 1) / 7 - i for i in range(8)])
    fields[1] = (plane % 3 == 0).astype(np.float32)
    fields[2] = plane / (height * width)
    # A physical zero is deliberately not a standardized zero.
    fields[4, 0, 0] = 0.0
    sample = {
        'obs_fields': fields,
        'background': (273.15 + plane / 9)[None].astype(np.float32),
        'target_delta': (plane / 13 - 0.8)[None].astype(np.float32),
        'low_coverage': (plane % 4 == 0)[None].astype(np.uint8),
        'query_target_delta': np.array([1.25, -2.5], dtype=np.float32),
        'query_y0': np.array([0, 1], dtype=np.int64),
        'query_y1': np.array([1, 2], dtype=np.int64),
        'query_x0': np.array([0, 2], dtype=np.int64),
        'query_x1': np.array([1, 3], dtype=np.int64),
        'query_wy': np.array([0.25, 0.75], dtype=np.float32),
        'query_wx': np.array([0.4, 0.6], dtype=np.float32),
        'query_ids': np.array(['query_A', 'query_B']),
        'input_ids': np.array(['input_A', 'input_B', 'input_C']),
    }
    static = {
        'terrain': np.stack([plane / (i + 1) for i in range(8)]),
        'latlon': np.stack([plane / 100, -plane / 100]),
        'longitude': np.linspace(-120, -110, width, dtype=np.float32)[None]
                     .repeat(height, axis=0),
    }
    stats = {
        'background': {'mean': [275.0], 'std': [4.5]},
        'obs': {'mean': [2.0, 0.0, 0.0, 11.0, 13.0, 17.0, 19.0, 23.0],
                'std': [1.5, 1.0, 1.0, 4.0, 5.0, 6.0, 7.0, 8.0]},
    }
    row = {'valid_time': '2025010100'}
    return sample, row, static, stats


def as_tensor_sample(fixture, mode='none', active=True,
                     experiment='S', indices=None):
    sample, row, static, stats = fixture
    return tensor_sample(sample, row, static, stats, {}, experiment,
                         SINGLE15_INDICES if indices is None else indices,
                         8, active=active, observation_ablation=mode)


def optimizer_windows(n, seed, epoch, world, microbatch):
    """Recover the ordered global examples seen by each optimizer update."""
    samplers = [GlobalBatchSampler(n, rank, world, microbatch=microbatch,
                                  effective=12, seed=seed)
                for rank in range(world)]
    for sampler in samplers:
        sampler.set_epoch(epoch)
    streams = [iter(sampler) for sampler in samplers]
    windows = []
    for _ in range(len(samplers[0]) // samplers[0].accum):
        window = []
        for sampler, stream in zip(samplers, streams):
            local_microbatches = itertools.islice(stream, sampler.accum)
            window.extend(itertools.chain.from_iterable(local_microbatches))
        windows.append(window)
    return windows


class NoSmoothInputTests(unittest.TestCase):
    def test_declared_mode(self):
        self.assertEqual(ABLATION, 'zero_single15')

    def test_only_normalized_last_channel_is_zero(self):
        fixture = sample_fixture()
        sample, _, _, stats = fixture
        baseline = as_tensor_sample(fixture)
        ablated = as_tensor_sample(fixture, ABLATION)
        self.assertEqual(tuple(ablated['observations'].shape), (4, 4, 5))

        expected = np.stack([
            (sample['obs_fields'][i] - np.float32(stats['obs']['mean'][i]))
            / np.float32(stats['obs']['std'][i])
            for i in SINGLE15_INDICES
        ])
        np.testing.assert_array_equal(baseline['observations'].numpy(), expected)
        self.assertNotEqual(float(baseline['observations'][3, 0, 0]), 0.0)
        torch.testing.assert_close(ablated['observations'][:3],
                                   baseline['observations'][:3], rtol=0, atol=0)
        self.assertEqual(int(torch.count_nonzero(ablated['observations'][3])), 0)
        # Zeroing the physical field before normalization would yield -13/5.
        self.assertNotEqual(-stats['obs']['mean'][4] / stats['obs']['std'][4],
                            float(ablated['observations'][3, 0, 0]))
        self.assertEqual(ablated['observations'].dtype, baseline['observations'].dtype)

    def test_all_other_inputs_targets_geometry_and_metadata_are_unchanged(self):
        fixture = sample_fixture()
        for active in (True, False):
            with self.subTest(active=active):
                baseline = as_tensor_sample(fixture, active=active)
                ablated = as_tensor_sample(fixture, ABLATION, active=active)
                self.assertEqual(set(ablated), set(baseline))
                for key in baseline:
                    if key == 'observations':
                        continue
                    if torch.is_tensor(baseline[key]):
                        torch.testing.assert_close(ablated[key], baseline[key],
                                                   rtol=0, atol=0, equal_nan=True)
                    else:
                        self.assertEqual(ablated[key], baseline[key])
                np.testing.assert_array_equal(ablated['input_target'].numpy(),
                                              fixture[0]['obs_fields'][0:1])
                np.testing.assert_array_equal(ablated['input_mask'].numpy(),
                                              fixture[0]['obs_fields'][1:2] > 0.5)
                np.testing.assert_array_equal(ablated['low'].numpy(),
                                              fixture[0]['low_coverage'].astype(bool))

    def test_payload_and_shared_cache_arrays_are_not_modified(self):
        fixture = sample_fixture()
        before = copy.deepcopy(fixture)
        output = as_tensor_sample(fixture, ABLATION)
        for original_group, saved_group in zip(fixture, before):
            for key in original_group:
                if isinstance(original_group[key], np.ndarray):
                    np.testing.assert_array_equal(original_group[key], saved_group[key])
                else:
                    self.assertEqual(original_group[key], saved_group[key])
        output['observations'][0].fill_(999)
        np.testing.assert_array_equal(fixture[0]['obs_fields'], before[0]['obs_fields'])

    def test_helper_copies_active_payload_and_none_preserves_values(self):
        observations = np.arange(80, dtype=np.float32).reshape(4, 4, 5) - 40
        saved = observations.copy()
        zeroed = apply_observation_ablation(observations, ABLATION,
                                            'S', SINGLE15_INDICES)
        np.testing.assert_array_equal(observations, saved)
        self.assertFalse(np.shares_memory(zeroed, observations))
        np.testing.assert_array_equal(zeroed[:3], saved[:3])
        self.assertEqual(np.count_nonzero(zeroed[3]), 0)
        plain = apply_observation_ablation(observations, 'none',
                                           'S', SINGLE15_INDICES)
        np.testing.assert_array_equal(plain, saved)

    def test_invalid_active_scale_experiment_or_shape_fails(self):
        observations = np.ones((4, 4, 5), dtype=np.float32)
        invalid = [
            ('B', SINGLE15_INDICES, observations),
            ('F', SINGLE15_INDICES, observations),
            ('A_eq', SINGLE15_INDICES, observations),
            ('S', [0, 1, 2, 3], observations),  # 5 km, not 15 km.
            ('S', [0, 1, 2, 5], observations),  # 30 km.
            ('S', [0, 2, 1, 4], observations),
            ('S', list(range(8)), np.ones((8, 4, 5), np.float32)),
            ('S', SINGLE15_INDICES, np.ones((3, 4, 5), np.float32)),
        ]
        for experiment, indices, array in invalid:
            with self.subTest(experiment=experiment, indices=indices, shape=array.shape):
                with self.assertRaises((ValueError, AssertionError)):
                    apply_observation_ablation(array, ABLATION, experiment, indices)
        with self.assertRaises((ValueError, AssertionError)):
            apply_observation_ablation(observations, 'unknown_mode',
                                       'S', SINGLE15_INDICES)

    def test_tensor_sample_does_not_silently_accept_a_different_scale(self):
        with self.assertRaises((ValueError, AssertionError)):
            as_tensor_sample(sample_fixture(), ABLATION, indices=[0, 1, 2, 3])

    def test_cache_exception_is_limited_to_the_pinned_production_contract(self):
        # Mock identity reads only; no real cache is opened or changed.
        root = Path('unused_synthetic_cache_path')
        pinned = {'builder_code_sha256': ablation_module.BASELINE_CODE_SHA256,
                  'synthetic_fixture': False}
        with patch.object(ablation_module, 'code_hash', return_value='new_release'), \
                patch.object(ablation_module, 'sha256',
                             return_value=ablation_module.BASELINE_CACHE_SHA256) as digest:
            ablation_module.check_cache_builder(root, pinned)
            digest.assert_called_once_with(root / 'dataset_contract.json')
            for contract in ({**pinned, 'synthetic_fixture': True},
                             {'builder_code_sha256': ablation_module.BASELINE_CODE_SHA256},
                             {**pinned, 'builder_code_sha256': 'different_old_release'}):
                with self.subTest(contract=contract):
                    with self.assertRaises(ValueError):
                        ablation_module.check_cache_builder(root, contract)
        with patch.object(ablation_module, 'code_hash', return_value='new_release'), \
                patch.object(ablation_module, 'sha256', return_value='altered_contract'):
            with self.assertRaises(ValueError):
                ablation_module.check_cache_builder(root, pinned)
        with patch.object(ablation_module, 'code_hash', return_value='new_release'), \
                patch.object(ablation_module, 'sha256') as digest:
            ablation_module.check_cache_builder(
                root, {'builder_code_sha256': 'new_release', 'synthetic_fixture': True})
            digest.assert_not_called()


class NoSmoothModelAndSamplerTests(unittest.TestCase):
    def test_same_seed_retains_spec_parameter_count_and_initial_state(self):
        # Production dimensions: this checks actual nominal capacity, not a toy net.
        spec, _ = experiment_spec('S', 15, smoke=False)
        self.assertEqual(spec['obs_channels'], 4)
        self.assertEqual(spec['meteor_channels'], 1)
        self.assertEqual(spec['terrain_channels'], 8)
        for seed in SEEDS:
            with self.subTest(seed=seed):
                torch.manual_seed(seed)
                baseline = AnalysisModel(**spec)
                baseline_state = baseline.state_dict()
                count = sum(p.numel() for p in baseline.parameters())
                self.assertEqual(count, 18_169_729)
                torch.manual_seed(seed)
                before_rng = torch.get_rng_state().clone()
                as_tensor_sample(sample_fixture(), ABLATION)
                torch.testing.assert_close(torch.get_rng_state(), before_rng, rtol=0, atol=0)
                ablated_spec, _ = experiment_spec('S', 15, smoke=False)
                self.assertEqual(ablated_spec, spec)
                ablated = AnalysisModel(**ablated_spec)
                self.assertEqual(sum(p.numel() for p in ablated.parameters()), count)
                self.assertEqual(set(ablated.state_dict()), set(baseline_state))
                for key, value in ablated.state_dict().items():
                    torch.testing.assert_close(value, baseline_state[key], rtol=0, atol=0)
                del baseline_state, baseline, ablated

    def test_one_and_two_gpu_samplers_share_each_twelve_example_update(self):
        for seed in SEEDS:
            for epoch in (1, 2):
                for microbatch in (1, 2):
                    with self.subTest(seed=seed, epoch=epoch, microbatch=microbatch):
                        one = optimizer_windows(37, seed, epoch, 1, microbatch)
                        two = optimizer_windows(37, seed, epoch, 2, microbatch)
                        self.assertEqual(one, two)
                        self.assertEqual(len(one), 3)
                        self.assertTrue(all(len(window) == 12 for window in one))
                        flattened = list(itertools.chain.from_iterable(one))
                        self.assertEqual(len(set(flattened)), 36)
                        self.assertTrue(all(0 <= index < 37 for index in flattened))


if __name__ == '__main__':
    unittest.main(verbosity=2)
