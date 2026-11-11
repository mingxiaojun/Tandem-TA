"""Extend existing evaluation only to all 21 locked best checkpoints at full coverage."""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

PROJECT = Path('H:/TandemDA_ThreeBranch_4Fold')
OLD = PROJECT / 'reset_local_inference_v1'
NEW = PROJECT / 'reset_local_inference_c100_20261012'
RUN = PROJECT / 'reset_runs/grs_reset_parallel_20261007_v103'
ROOT = RUN / 'local_inference/coverage_matrix_20261011_v1'
SECOND = ROOT.with_name(ROOT.name + '_remaining')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(OLD))
from queue_after import check_plan, digest, identity
from focus_recover import write, read

def create(path, value):
    assert not path.exists(), f'Refusing overwrite: {path}'
    write(path, value)

def main():
    report = read(NEW / 'runtime_bridge.json')
    assert report['status'] == 'PASS' and len(report['loaded_models']) == 21
    assert not (ROOT / 'all21_c100_plan_20261012.json').exists()
    parent = check_plan(ROOT / 'plan.json')
    extra = check_plan(SECOND / 'plan.json')
    focus = check_plan(ROOT / 'focus_plan.json')
    inv = read(NEW / 'qualified_inventory.json')
    models = {m['name']: m for m in inv['formal_models']}
    locked = {m['name']: m for p in (parent, extra) for m in p['models']}
    assert len(models) == 21 and models == locked
    assert parent['test_times'] == extra['test_times'] == focus['test_times']
    assert parent['sources_snapshot_sha256'] == extra['sources_snapshot_sha256']
    assert digest(ROOT / 'source_file_snapshot.json') == parent['sources_snapshot_sha256']
    order = [f'{e}_seed{s}' for s in (2026, 2027, 2028) for e in ('A_std', 'B', 'A_eq')]
    order += [f'D_seed{s}' for s in (2026, 2027, 2028)]
    order += ['S_scale15_seed2026', 'S_seed2027', 'S_seed2028']
    order += [f'F_seed{s}' for s in (2026, 2027, 2028)]
    order += ['A_eq_noBG_seed2026', 'B_noBG_seed2026', 'B_inSample_seed2026']
    assert len(order) == len(set(order)) == 21 and set(order) == set(models)
    condition = copy.deepcopy(focus['conditions'][0])
    assert condition == {'name': 'real_c100_r00', 'condition': 'real', 'coverage': 1.0, 'replicate': 0}
    import batch
    reused, jobs = [], []
    for name in order:
        item = models[name]
        assert digest(item['checkpoint']) == item['checkpoint_sha256']
        assert digest(Path(item['checkpoint']).with_name('run_config.json')) == item['config_sha256']
        job = {'model': name, **condition, 'output': str(ROOT / name / condition['name'])}
        out = Path(job['output'])
        if (out / 'execution_complete.json').exists():
            assert name in {m['name'] for m in focus['models']}
            batch.check_receipt(job, item, focus['test_times'])
            done = read(out / 'execution_complete.json')
            assert done['plan_identity_sha256'] == focus['plan_identity_sha256']
            for filename, key in [('metrics.json', 'metrics_sha256'), ('station_predictions.csv', 'station_predictions_sha256'), ('field_manifest.csv', 'field_manifest_sha256')]:
                assert digest(out / filename) == done[key]
            reused.append({**job, 'original_plan_identity_sha256': done['plan_identity_sha256'],
                           'execution_complete_sha256': digest(out / 'execution_complete.json')})
        else:
            assert not out.exists() or not any(out.iterdir()), f'Unexpected partial output: {out}'
            jobs.append(job)
    assert len(reused) == 3 and len(jobs) == 18
    needed = len(jobs) * 1460 * 534 * 701 * 4
    assert shutil.disk_usage(ROOT).free > needed + 20 * 1024**3
    # Preserve the numerical training packages and old orchestrator. Only the device wrapper changes.
    for filename in ('batch.py', 'frozen_runtime.py'):
        assert not (NEW / filename).exists()
        shutil.copy2(OLD / filename, NEW / filename)
    for filename in ('infer_one.py', 'all21_controller.py', 'summarize_all21.py', 'runtime_bridge.py', 'prepare_all21.py', 'reliable_json.py'):
        assert not (NEW / filename).exists()
        shutil.copy2(HERE / filename, NEW / filename)
    runtime = NEW / 'frozen_runtime.py'
    text = runtime.read_text(encoding='utf-8')
    start = text.index('def write_json(path, obj):')
    end = text.index('\n\ndef sha256(path):', start)
    text = text[:start] + 'from reliable_json import write_json\n' + text[end:]
    runtime.write_bytes(text.encode('utf-8'))
    plan = copy.deepcopy(parent)
    plan.pop('plan_identity_sha256')
    plan.update({'batch_id': 'all21_c100_20261012', 'created_utc': datetime.now(timezone.utc).isoformat(),
                 'models': [models[n] for n in order], 'conditions': [condition], 'jobs': jobs,
                 'reused_jobs': reused, 'total_formal_models': 21, 'new_inference_jobs': 18,
                 'device': 'cuda', 'cpu_workers': 1, 'cpu_threads': 4,
                 'precision': 'FP32', 'tf32': False, 'compile': False,
                 'independent_conditions_per_model': 1, 'coverage_replicates': {'100': 1},
                 'planned_field_bytes': needed, 'driver_root': str(NEW),
                 'driver_sha256': {n: digest(NEW / n) for n in ('batch.py', 'infer_one.py', 'frozen_runtime.py', 'reliable_json.py')},
                 'controller_sha256': {n: digest(NEW / n) for n in ('all21_controller.py', 'summarize_all21.py')},
                 'runtime_bridge_path': str(NEW / 'runtime_bridge.json'),
                 'runtime_bridge_sha256': digest(NEW / 'runtime_bridge.json'),
                 'parent_plan_identity_sha256': [p['plan_identity_sha256'] for p in (parent, extra, focus)],
                 'user_authorization': '2026-10-12 user requested inference for only the 21 formal best weights with the same result layout as existing A_std/B: real innovations, full candidate-pool coverage, 1460 times. Reuse completed results.',
                 'opening_policy': 'Historical test results already examined. Scope extension only; no model/scale selection or tuning. Four unselected scale candidates excluded.',
                 'execution_environment_policy': 'Reuse three verified CPU results; new jobs use GPU eager FP32 only after saved-field and CPU/GPU replay gates. Record per-model runtime.',
                 'accepted_completed_plan_identities': [focus['plan_identity_sha256']]})
    plan['plan_identity_sha256'] = identity(plan)
    create(ROOT / 'all21_c100_plan_20261012.json', plan)
    create(ROOT / 'all21_c100_initial_verification.json', {'status': 'PASS', 'weights_verified': 21,
           'reused_models': [j['model'] for j in reused], 'new_jobs': [j['model'] for j in jobs],
           'planned_new_field_bytes': needed, 'runtime_bridge_sha256': plan['runtime_bridge_sha256']})
    active = ROOT.parent / 'active_scope.json'
    create(ROOT / 'active_scope_before_all21_20261012.json', read(active))
    create(ROOT / 'progress_before_all21_20261012.json', read(ROOT / 'progress.json'))
    create(ROOT / 'combined_progress_before_all21_20261012.json', read(ROOT.parent / 'coverage_matrix_all_20261011_progress.json'))
    write(active, {'scope': 'all21_c100_20261012', 'plan': str(ROOT / 'all21_c100_plan_20261012.json'),
                  'models': order, 'jobs_total': 21, 'reused_jobs': 3, 'new_jobs': 18,
                  'authorization': plan['user_authorization']})
    print(json.dumps({'status': 'PLANNED', 'total': 21, 'reused': 3, 'new': 18, 'device': 'cuda', 'root': str(ROOT)}), flush=True)

if __name__ == '__main__':
    main()
