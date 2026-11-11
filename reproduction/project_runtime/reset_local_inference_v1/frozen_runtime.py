"""Local orchestration only: import the exact frozen training packages without editing them."""
import csv
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT = Path(r'H:\TandemDA_ThreeBranch_4Fold')
RUN_NAME = 'grs_reset_parallel_20261007_v103'
RUN_ROOT = PROJECT / 'reset_runs' / RUN_NAME
MODEL_ROOT = RUN_ROOT / 'models'
ROLE_SHA = 'e427d77fbd98071c86655aac67dd9ab7ad5d3a36b2770a17a25ff9a50cb611e4'
RELEASES = {'reset_training_v1': 'f064bc51dadf9bd2b2213a78bc2da3f7896b2b847bb34d1af08889592c8f77f2',
            'reset_training_A_std_v1': 'a489cbefb248dc8751ca4c5270d09d0feefb93d61f988f4683499be2119afeec',
            'reset_training_insample_v1': '33aff481819ceef04806956bf0f7f162398b138c8009708ccf0a2bf9c8014b9f'}
EXPECTED_MODELS = [f'{e}_seed{s}' for e in ('A_std', 'A_eq', 'B', 'D', 'F') for s in (2026, 2027, 2028)]
EXPECTED_MODELS += ['S_scale15_seed2026', 'S_seed2027', 'S_seed2028', 'A_eq_noBG_seed2026', 'B_noBG_seed2026', 'B_inSample_seed2026']
MODULES = {}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def import_release(release):
    if release in MODULES:
        return MODULES[release]
    root = PROJECT / release
    alias = '_local_frozen_' + release
    spec = importlib.util.spec_from_file_location(alias, root / 'tandem_reset/__init__.py',
                                                submodule_search_locations=[str(root / 'tandem_reset')])
    package = importlib.util.module_from_spec(spec)
    sys.modules[alias] = package
    spec.loader.exec_module(package)
    modules = {key: importlib.import_module(alias + '.' + key)
               for key in ('common', 'features', 'prepare', 'data', 'model', 'train', 'infer_local')}
    if modules['common'].code_hash() != RELEASES[release]:
        raise ValueError('Frozen code changed: ' + release)
    modules['common'].protocol()
    MODULES[release] = modules
    return modules


def release_for(name):
    if name.startswith('A_std_'):
        return 'reset_training_A_std_v1'
    if name.startswith('B_inSample_'):
        return 'reset_training_insample_v1'
    return 'reset_training_v1'


def inventory():
    selected_log = RUN_ROOT / 'logs/reset_select_scale-10897852.out'
    import ast
    selection = ast.literal_eval(selected_log.read_text(encoding='utf-8-sig').strip())
    assert selection['scale_km'] == 15 and selection['selection'] == 'development_query_RMSE_K_only'
    formal = []
    downloaded = []
    incomplete = []
    for folder in sorted(MODEL_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        required = [folder / n for n in ('best.pt', 'training_complete.json', 'run_config.json', 'epochs.csv')]
        if not all(p.is_file() for p in required):
            incomplete.append({'name': folder.name, 'reason': 'missing completion/configuration records or best.pt'})
            continue
        completion, cfg = read_json(required[1]), read_json(required[2])
        before_stat = required[0].stat()
        actual = sha256(required[0])
        after_stat = required[0].stat()
        if completion.get('status') != 'complete' or completion.get('test_opened') is not False:
            incomplete.append({'name': folder.name, 'reason': 'invalid training completion receipt'})
            continue
        if before_stat.st_size != after_stat.st_size or before_stat.st_mtime_ns != after_stat.st_mtime_ns or actual != completion.get('best_sha256'):
            incomplete.append({'name': folder.name, 'reason': 'download incomplete/changed or SHA256 mismatch'})
            continue
        release = release_for(folder.name)
        modules = import_release(release)
        assert cfg['code_sha256'] == RELEASES[release] and cfg['role_sha256'] == ROLE_SHA
        data = {'name': folder.name, 'checkpoint': str(required[0]), 'checkpoint_sha256': actual,
                'checkpoint_bytes': after_stat.st_size, 'release': release,
                'config_sha256': sha256(required[2]), 'completion_sha256': sha256(required[1]),
                'experiment': cfg['experiment'], 'seed': cfg['seed'], 'single_scale': cfg['single_scale'],
                'no_background': cfg['no_background'], 'code_sha256': cfg['code_sha256'],
                'formal_evaluation': folder.name in EXPECTED_MODELS}
        downloaded.append(data)
        if data['formal_evaluation']:
            if cfg['experiment'] in ('S', 'F'):
                assert cfg['single_scale'] == selection['scale_km']
            if folder.name == selection['selected_seed2026_run']:
                selected_hash = next(c['best_sha256'] for c in selection['candidates'] if c['scale_km'] == 15)
                assert actual == selected_hash
            formal.append(data)
    priority = ['A_std_seed2026', 'B_seed2026', 'A_eq_seed2026', 'B_seed2027', 'B_seed2028',
                'S_scale15_seed2026', 'S_seed2027', 'S_seed2028', 'D_seed2027', 'F_seed2026', 'F_seed2027', 'B_inSample_seed2026']
    formal.sort(key=lambda item: priority.index(item['name']) if item['name'] in priority else len(priority))
    return {'selection': selection, 'verified_downloads': downloaded, 'formal_models': formal,
            'incomplete_downloads': incomplete,
            'not_yet_downloaded_formal_models': [name for name in EXPECTED_MODELS if name not in {m['name'] for m in formal}],
            'final_test_opened': False}


class Context:
    def __init__(self, item, device='cpu'):
        self.item = item
        self.modules = import_release(item['release'])
        m = self.modules
        if sha256(item['checkpoint']) != item['checkpoint_sha256']:
            raise ValueError('Checkpoint download changed since matrix snapshot: ' + item['name'])
        ckpt = torch.load(item['checkpoint'], map_location='cpu', weights_only=True)
        assert ckpt['format'] == 'tandem_reset_v1'
        assert ckpt['run_identity']['role_sha256'] == ROLE_SHA
        assert ckpt['run_identity']['code_sha256'] == item['code_sha256']
        assert not ckpt['run_identity']['synthetic_fixture']
        self.cfg = m['common'].load_config(PROJECT / item['release'] / 'configs/local.json')
        stage1_hash = ckpt['stage1_provenance'].get('stage1_best_sha256')
        if stage1_hash and sha256(self.cfg['stage1_best']) != stage1_hash:
            raise ValueError('Stage1 checkpoint differs from training provenance')
        self.stats = ckpt['stats']
        self.static = {k: v.cpu().numpy() for k, v in ckpt['static_features'].items()}
        self.lat, self.lon, _, _ = m['prepare'].load_grid(self.cfg)
        assert np.array_equal(self.lat, self.static['latitude_axis'])
        assert np.array_equal(self.lon, self.static['longitude_axis'])
        self.experiment = ckpt['run_identity']['experiment']
        self.device = torch.device(device)
        self.model = m['model'].AnalysisModel(**ckpt['model_spec']).to(self.device)
        self.model.load_state_dict(ckpt['model'], strict=True)
        self.model.eval()
        single = ckpt['run_identity']['single_scale']
        self.obs_indices = [0, 1, 2, 3 + m['features'].SCALES.index(single)] if self.experiment in ('S', 'F') else list(range(8))
        self.terrain_n = 0 if self.experiment in ('D', 'F') else 8
        self.kind = 'raw' if self.experiment in ('A_std', 'A_eq') else 'hybrid'
        self.spec = ckpt['model_spec']
        self.provenance = ckpt['stage1_provenance']
        del ckpt

    def predict(self, sample, row):
        m = self.modules
        tensors = m['data'].tensor_sample(sample, row, self.static, self.stats, self.cfg, self.experiment,
                                         self.obs_indices, self.terrain_n)
        batch = m['train'].move(m['data'].collate([tensors]), self.device)
        with torch.no_grad():
            delta = m['train'].physical(m['train'].forward(self.model, batch), self.stats)[0, 0].cpu().numpy()
        analysis = sample['background'][0] + delta
        if not np.all(np.isfinite(analysis)):
            raise FloatingPointError('Non-finite local FP32 analysis')
        return np.asarray(analysis, np.float32)


def conditions():
    answer = [{'name': 'real_c100_r00', 'condition': 'real', 'coverage': 1., 'replicate': 0},
              {'name': 'empty_c000_r00', 'condition': 'empty', 'coverage': 0., 'replicate': 0}]
    for replicate in range(5):
        for coverage in (.25, .5, .75):
            answer.append({'name': f'real_c{round(100 * coverage):03d}_r{replicate:02d}',
                           'condition': 'real', 'coverage': coverage, 'replicate': replicate})
    return answer


def benchmark(out, threads=8):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    inv = inventory()
    write_json(Path(out) / 'download_inventory.json', inv)
    print(json.dumps({'verified_downloads': len(inv['verified_downloads']),
                      'formal_models': [m['name'] for m in inv['formal_models']],
                      'incomplete': inv['incomplete_downloads']}, ensure_ascii=False), flush=True)
    timings = []
    for name in ('A_std_seed2026', 'B_seed2026'):
        item = next(m for m in inv['formal_models'] if m['name'] == name)
        context = Context(item)
        m = context.modules
        allowed = {sid for sid, r in m['common'].roles().items() if r['role'] == 'development'}
        sm, bm = m['prepare'].source_tables(context.cfg, 'val')
        t = sorted(sm)[0]
        sr, br = sm[t], bm[t]
        obs = m['prepare'].read_observations(m['common'].resolve_source(sr['sample_npz'], context.cfg), allowed)
        inputs, queries = m['features'].station_partition(obs['ids'], t, 0)
        raw = np.asarray(np.load(m['common'].resolve_source(br['gfs_npy'], context.cfg), mmap_mode='r')[0], np.float32)
        bg = raw if context.kind == 'raw' else np.asarray(np.load(m['common'].resolve_source(br['corrected_t2m_npy'], context.cfg)), np.float32).squeeze()
        prep_start = time.monotonic()
        sample = m['prepare'].build_sample(obs, inputs, queries, bg, np.full_like(bg, np.nan), context.lat, context.lon)
        preparation_seconds = time.monotonic() - prep_start
        start = time.monotonic()
        prediction = context.predict(sample, {'valid_time': t, 'gfs_npy': br['gfs_npy']})
        seconds = time.monotonic() - start
        record = {'model': name, 'split': 'development_validation', 'valid_time': t,
                  'threads': threads, 'preparation_seconds': preparation_seconds, 'forward_seconds': seconds,
                  'shape': list(prediction.shape), 'finite': bool(np.isfinite(prediction).all())}
        timings.append(record)
        print(json.dumps(record), flush=True)
        del context, prediction, sample
    result = {'torch': str(torch.__version__), 'cuda_available': torch.cuda.is_available(),
              'threads': threads, 'timings': timings, 'final_test_opened': False,
              'matrix_conditions_per_model': len(conditions()), 'initial_formal_weights': len(inv['formal_models']),
              'approximate_seconds_at_pilot_rate': 1460 * len(conditions()) * len(inv['formal_models']) * sum(r['forward_seconds'] for r in timings) / len(timings),
              'estimated_uncompressed_field_bytes': 1460 * len(conditions()) * len(inv['formal_models']) * 534 * 701 * 4}
    write_json(Path(out) / 'benchmark.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--threads', type=int, default=8)
    a = p.parse_args()
    benchmark(a.output, a.threads)
