"""Frozen training-background sensitivity; never open the final holdout here."""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from .common import (CODE_ROOT, ROLE_HASH, code_hash, csv_rows, load_config, protocol,
                     read_json, resolve_source, sha256, write_csv, write_json)

BASE_CODE_SHA256 = 'f064bc51dadf9bd2b2213a78bc2da3f7896b2b847bb34d1af08889592c8f77f2'
STRATEGY = 'full_in_sample_train_shared_full_validation'
REFERENCE = CODE_ROOT / 'provenance/insample_source_reference.json'


def directory_code_hash(root):
    digest = hashlib.sha256()
    for path in sorted((Path(root) / 'tandem_reset').rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def policy(config=None):
    if config is not None:
        return {key: config.get(key, config['arguments'].get(key)) for key in
                ('world_size', 'workers', 'microbatch', 'precision', 'compile', 'compile_mode')}
    return {'world_size': int(os.environ.get('GPUS', '2')),
            'workers': int(os.environ.get('WORKERS', '6')),
            'microbatch': int(os.environ.get('MICROBATCH', '1')),
            'precision': os.environ.get('PRECISION', 'bf16'),
            'compile': os.environ.get('COMPILE', '1') == '1',
            'compile_mode': os.environ.get('COMPILE_MODE', 'default')}


def sensitivity_protocol(base):
    value = copy.deepcopy(base)
    value['protocol_id'] = base['protocol_id'] + '_B_inSample_20261008'
    value['models'] = ['B_inSample']
    value['training_seeds'] = [2026]
    value['background_sensitivity_addendum'] = {
        'date_local': '2026-10-08', 'comparison': ['B', 'B_inSample'],
        'training_background': STRATEGY,
        'validation_and_final_test_background': 'same retained full Stage-1 background as B',
        'main_training_and_station_roles_unchanged': True,
        'additional_stage2_fits': 1, 'total_fits_including_A_std': 25,
        'stage1_refits': 0, 'normalization': 'refit each pipeline on its own allowed training inputs',
        'development_pilot_previously_inspected': True, 'real_final_holdout_previously_inspected': False,
        'interpretation': 'combined background-construction policy effect; fold model training size also differs'}
    return value


def canonical_rows(rows, cfg):
    result = []
    project, dataset = Path(cfg['project_root']).resolve(), Path(cfg['dataset_root']).resolve()
    for row in rows:
        item = {}
        for key, value in row.items():
            if key.endswith('_npy') and value:
                path = resolve_source(value, cfg)
                if path.is_relative_to(dataset):
                    item[key] = 'dataset:/' + path.relative_to(dataset).as_posix()
                elif path.is_relative_to(project):
                    item[key] = 'project:/' + path.relative_to(project).as_posix()
                else:
                    raise ValueError(f'Unexpected source root: {path}')
            else:
                item[key] = value
        result.append(item)
    return result


def validate_full_sources(cfg):
    reference = read_json(REFERENCE)
    project = Path(cfg['project_root'])
    rows = csv_rows(project / reference['source_manifest'])
    if canonical_rows(rows, cfg) != reference['rows']:
        raise ValueError('Full Stage-1 training manifest differs from the frozen sensitivity reference')
    settings = read_json(project / reference['source_inference_config'])
    expected_paths = {'checkpoint': cfg['stage1_best'], 'dataset_root': cfg['dataset_root'],
                      'stats_json': cfg['stage1_stats'], 'terrain_index_npy': cfg['terrain_npy'],
                      'output_root': project / 'runs/threebranch4_run01/stage1_full/inference'}
    for key, expected in expected_paths.items():
        # Output root is a directory; compare declared relocation without basename fallback.
        text = str(settings.pop(key)).replace('\\', '/')
        source_prefix = '/online1/linxin_group/wangmingming/AI/TandemDA_ThreeBranch_4Fold'
        data_prefix = '/online1/linxin_group/wangmingming/data/gfs_hrrr_t2m_dataset_common_grid_f012'
        for old, new in ((data_prefix, cfg['dataset_root']), (source_prefix, cfg['project_root']),
                         ('H:/TandemDA_ThreeBranch_4Fold', cfg['project_root'])):
            if text == old or text.startswith(old + '/'):
                text = str(Path(new) / text[len(old):].lstrip('/')); break
        if Path(text).resolve() != Path(expected).resolve():
            raise ValueError(f'Full Stage-1 inference provenance path differs: {key}')
    if settings != reference['inference_settings']:
        raise ValueError('Full Stage-1 inference numerical settings differ from the frozen reference')
    _, original = __import__('tandem_reset.prepare', fromlist=['source_tables']).source_tables(cfg, 'train')
    indexed = {row['valid_time']: row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != set(original):
        raise ValueError('Full and OOF training times differ')
    for time, row in indexed.items():
        if row['split'] != 'train': raise ValueError('Final/validation rows in training background source')
        for key in ('gfs_npy', 'hrrr_t2m_npy', 'err_npy'):
            if resolve_source(row[key], cfg) != resolve_source(original[time][key], cfg):
                raise ValueError(f'Full/OOF meteorological sources differ: {time} {key}')
    return rows


def verify_source(config, main_root, workers=1):
    from .prepare import verify_upstream
    from .model import experiment_spec
    cfg = load_config(config); main_root = Path(main_root).resolve()
    base = Path(cfg['project_root']) / 'reset_training_v1'
    if directory_code_hash(base) != BASE_CODE_SHA256:
        raise ValueError('Original v1.0.3 runtime changed; keep it intact')
    frozen = protocol(); upstream = verify_upstream(cfg, workers=workers)
    subprocess.run([sys.executable, '-B', '-m', 'tandem_reset.workflow', 'verify-pilot',
                    '--run-root', str(main_root)], cwd=base, check=True)
    contract = read_json(main_root / 'cache/dataset_contract.json')
    if (contract['builder_code_sha256'] != BASE_CODE_SHA256 or contract['role_sha256'] != ROLE_HASH
            or contract['synthetic_fixture']):
        raise ValueError('Sensitivity requires the real audited v1.0.3 baseline cache')
    audit = read_json(main_root / 'cache/cache_audit.json')
    if audit.get('status') != 'PASS' or audit['cache_contract_sha256'] != sha256(main_root / 'cache/dataset_contract.json'):
        raise ValueError('Original cache audit differs')
    baseline = read_json(main_root / 'models/B_seed2026/run_config.json')
    if policy(baseline) != policy():
        raise ValueError(f'Execution policy must match B/2026: baseline={policy(baseline)}; requested={policy()}')
    spec, _ = experiment_spec('B_inSample')
    if spec != baseline['model_spec']: raise ValueError('B_inSample architecture differs from B')
    for name, digest in contract['manifests'].items():
        if sha256(main_root / f'cache/{name}.csv') != digest: raise ValueError('Baseline sample manifest changed')
    for name, digest in contract['stats'].items():
        if sha256(main_root / f'cache/{name}_stats.json') != digest: raise ValueError('Baseline statistics changed')
    for name, field in (('partitions.json', 'partitions_sha256'), ('static.npz', 'static_sha256'),
                        ('source_hashes.json', 'source_hashes_sha256')):
        if sha256(main_root / 'cache' / name) != contract[field]: raise ValueError('Baseline partition/static provenance changed')
    rows = validate_full_sources(cfg)
    if len(rows) != frozen['time_split']['counts']['train']: raise ValueError('Unexpected full training source count')
    return {'status':'PASS', 'base_code_sha256':BASE_CODE_SHA256, 'addition_code_sha256':code_hash(),
            'role_sha256':ROLE_HASH, 'main_run_root':str(main_root), 'policy':policy(),
            'source_reference_sha256':sha256(REFERENCE), 'upstream':upstream,
            'baseline_cache_contract_sha256':sha256(main_root / 'cache/dataset_contract.json'),
            'baseline_B_config_sha256':sha256(main_root / 'models/B_seed2026/run_config.json'),
            'full_training_background_count':len(rows), 'background_strategy':STRATEGY,
            'test_opened':False, 'station_temperature_values_opened':False}


def prepare_sensitivity(config, main_root, sensitivity_root, workers):
    from .prepare import prepare, source_tables
    from .audit import audit
    sensitivity_root = Path(sensitivity_root).resolve(); main_root = Path(main_root).resolve()
    if sensitivity_root != main_root / 'sensitivities/B_inSample':
        raise ValueError('Use the isolated main_run/sensitivities/B_inSample directory')
    if (sensitivity_root / 'config.json').exists() or (sensitivity_root / 'cache').exists():
        raise FileExistsError('Sensitivity preparation already exists; inspect/recover it, never overwrite caches')
    receipt = verify_source(config, main_root, workers)
    cfg = load_config(config); rows = validate_full_sources(cfg)
    background_root = sensitivity_root / 'backgrounds'
    train = [{**row, 'source_model':'formal'} for row in rows]
    _, val = source_tables(cfg, 'val')
    if any(row.get('source_model') != 'formal' for row in val.values()):
        raise ValueError('Original validation must use the retained formal full Stage-1 model')
    write_csv(background_root / 'manifest_train.csv', train)
    write_csv(background_root / 'manifest_val.csv', list(val.values()))
    receipt['train_manifest_sha256'] = sha256(background_root / 'manifest_train.csv')
    receipt['val_manifest_sha256'] = sha256(background_root / 'manifest_val.csv')
    write_json(sensitivity_root / 'source_verification.json', receipt)
    cfg.pop('_config_file', None)
    cfg.update({'background_root':str(background_root), 'background_strategy':STRATEGY,
                'main_run_root':str(main_root), 'source_receipt':str(sensitivity_root / 'source_verification.json')})
    write_json(sensitivity_root / 'config.json', cfg)
    prepare(cfg, sensitivity_root / 'cache', workers=workers)
    audit(sensitivity_root / 'cache', deep=True, workers=int(os.environ.get('AUDIT_WORKERS', workers)))
    verify_paired_cache(sensitivity_root / 'cache')


def verify_paired_cache(cache):
    cache = Path(cache); contract = read_json(cache / 'dataset_contract.json')
    if contract.get('background_strategy') != STRATEGY: raise ValueError('Not a sensitivity cache')
    receipt = contract['background_source_receipt']; main = Path(receipt['main_run_root'])
    if (receipt['addition_code_sha256'] != code_hash() or receipt['role_sha256'] != ROLE_HASH
        or receipt['baseline_cache_contract_sha256'] != sha256(main / 'cache/dataset_contract.json')
        or receipt['baseline_B_config_sha256'] != sha256(main / 'models/B_seed2026/run_config.json')):
        raise ValueError('Sensitivity/baseline source receipt changed')
    baseline = read_json(main / 'cache/dataset_contract.json')
    for field in ('partitions_sha256', 'static_sha256'):
        if contract[field] != baseline[field]: raise ValueError('Paired station realizations or geography differ')
    key = lambda row: (row['valid_time'], row['realization'], row['fraction_of_pool'], row['partition_sha256'])
    for split in ('train', 'val'):
        a = csv_rows(main / f'cache/hybrid_{split}.csv'); b = csv_rows(cache / f'hybrid_{split}.csv')
        if [key(row) for row in a] != [key(row) for row in b]: raise ValueError('Paired sample records differ')
        if split == 'val' and [row['sha256'] for row in a] != [row['sha256'] for row in b]:
            raise ValueError('Validation physical fields differ from B; only training backgrounds may change')
    old = {row['time']:row for row in read_json(main / 'cache/source_hashes.json') if row['split']=='val'}
    new = {row['time']:row for row in read_json(cache / 'source_hashes.json') if row['split']=='val'}
    if old != new: raise ValueError('Validation source arrays/observations changed')
    result = {'status':'PASS', 'cache_contract_sha256':sha256(cache / 'dataset_contract.json'),
              'baseline_cache_contract_sha256':receipt['baseline_cache_contract_sha256'],
              'role_sha256':ROLE_HASH, 'code_sha256':code_hash(), 'station_realizations_identical':True,
              'validation_physical_samples_identical':True, 'validation_source_hashes_identical':True,
              'training_statistics_refitted':True, 'test_opened':False}
    write_json(cache.parent / 'cache_comparison.json', result)
    print(result, flush=True)
    return result


def require_training_gate(args, world):
    cache = Path(args.cache); contract = read_json(cache / 'dataset_contract.json')
    if args.seed != 2026 or args.no_background or args.single_scale is not None or args.single_scale_candidate:
        raise ValueError('Frozen B_inSample only permits seed2026, full geography/scales and original loss')
    receipt = contract.get('background_source_receipt', {})
    requested = {'world_size':world, 'workers':args.workers, 'microbatch':args.microbatch,
                 'precision':args.precision, 'compile':args.compile, 'compile_mode':args.compile_mode}
    if receipt.get('policy') != requested or receipt.get('source_reference_sha256') != sha256(REFERENCE):
        raise ValueError('B_inSample execution/source policy differs from its paired B')
    comparison = read_json(cache.parent / 'cache_comparison.json')
    if comparison.get('status') != 'PASS' or comparison['cache_contract_sha256'] != sha256(cache / 'dataset_contract.json'):
        raise ValueError('Run the paired-cache comparison before B_inSample training')
    verify_paired_cache(cache)
    if not args.dry_run:
        preflight = cache.parent / 'preflight'
        done = read_json(preflight / 'dry_run.json'); run = read_json(preflight / 'run_config.json')
        if (done.get('status') != 'PASS' or run['experiment'] != 'B_inSample'
            or run['code_sha256'] != code_hash() or run['cache_contract_sha256'] != comparison['cache_contract_sha256']
            or policy(run) != requested):
            raise ValueError('B_inSample matching CUDA/DDP/compile preflight must pass first')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['verify-source', 'prepare', 'verify-cache'])
    parser.add_argument('--config'); parser.add_argument('--run-root'); parser.add_argument('--sensitivity-root')
    parser.add_argument('--cache'); parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.operation == 'verify-source': print(verify_source(args.config, args.run_root, args.workers))
    elif args.operation == 'prepare': prepare_sensitivity(args.config, args.run_root, args.sensitivity_root, args.workers)
    else: verify_paired_cache(args.cache)


if __name__ == '__main__': main()
