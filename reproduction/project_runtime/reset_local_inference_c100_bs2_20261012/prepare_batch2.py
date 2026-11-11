"""Freeze a uniform batch-size-two continuation, preserving all previous plans/results."""
import ast
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
PROJECT = Path('H:/TandemDA_ThreeBranch_4Fold')
OLD = PROJECT / 'reset_local_inference_c100_20261012'
NEW = PROJECT / 'reset_local_inference_c100_bs2_20261012'
ROOT = PROJECT / 'reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1'
sys.path.insert(0, str(PROJECT / 'reset_local_inference_v1'))
from queue_after import alive, digest, identity
from focus_recover import read, write

def main():
    prior = read(ROOT / 'all21_c100_plan_20261012.json')
    old_identity = prior.pop('plan_identity_sha256')
    assert identity(prior) == old_identity
    prior['plan_identity_sha256'] = old_identity
    assert len(prior['models']) == 21 and len(prior['jobs']) == 18 and len(prior['reused_jobs']) == 3
    assert not NEW.exists()
    plan_path = ROOT / 'all21_c100_batch2_plan_20261012.json'
    assert not plan_path.exists()
    for filename in ('active.lock.json', 'all21_controller.lock.json'):
        p = ROOT / filename
        if p.exists():
            state = read(p)
            ids = [state.get('pid'), state.get('driver_pid'), state.get('worker_pid'), *state.get('worker_pids', [])]
            assert not any(alive(pid) for pid in ids if pid), f'Run still active: {p}'
    for filename, expected in {**prior['driver_sha256'], **prior['controller_sha256']}.items():
        assert digest(OLD / filename) == expected
    assert digest(prior['runtime_bridge_path']) == prior['runtime_bridge_sha256']
    for m in prior['models']:
        cp = Path(m['checkpoint'])
        assert digest(cp) == m['checkpoint_sha256']
        assert digest(cp.with_name('run_config.json')) == m['config_sha256']
        assert digest(cp.with_name('training_complete.json')) == m['completion_sha256']
    for j in prior['reused_jobs']:
        assert digest(Path(j['output']) / 'execution_complete.json') == j['execution_complete_sha256']
    partial = []
    for j in prior['jobs']:
        out = Path(j['output'])
        assert not (out / 'inference_receipt.json').exists()
        assert not (out / 'execution_complete.json').exists()
        if out.exists():
            partial.append({'model': j['model'], 'output': str(out),
                            'fields': len(list((out / 'fields').glob('analysis-*.npy'))),
                            'disposition': 'preserve under _interrupted before restarting at uniform batch_size=2'})
    qual = read(HERE / 'batch_qualification.json')
    replay = read(HERE / 'batch2_saved_output_replay.json')
    assert qual['status'] == replay['status'] == 'PASS'
    assert len(qual['models']) == 7 and len(replay['checks']) == 16
    for m in qual['models']:
        t = next(t for t in m['tests'] if t['batch_size'] == 2)
        assert t['status'] == 'PASS' and t['free_bytes_after'] > 1024**3
    assert all(c['batch_size'] == 2 for c in replay['checks'])
    assert shutil.disk_usage(ROOT).free > prior['planned_field_bytes'] + 20 * 1024**3
    NEW.mkdir()
    for n in ('batch.py', 'frozen_runtime.py', 'reliable_json.py', 'all21_controller.py', 'summarize_all21.py'):
        shutil.copy2(OLD / n, NEW / n)
    for n in ('batched_inference.py', 'batch_qualification.json', 'batch2_saved_output_replay.json',
              'benchmark_batches.py', 'validate_batch2_outputs.py', 'prepare_batch2.py'):
        shutil.copy2(HERE / n, NEW / n)
    shutil.copy2(HERE / 'infer_one_batched.py', NEW / 'infer_one.py')
    sizes = {'batch_size': 2, 'models': {m['name']: 2 for m in prior['models']},
             'reason': 'User explicitly requested uniform batch_size=2 for all remaining inference.',
             'applies_to': '18 remaining jobs; 3 completed original results are reused unchanged',
             'qualification_sha256': digest(NEW / 'batch_qualification.json'),
             'saved_output_replay_sha256': digest(NEW / 'batch2_saved_output_replay.json')}
    write(NEW / 'batch_sizes.json', sizes)
    bp = NEW / 'batch.py'
    s = bp.read_text(encoding='utf-8')
    marker = "    receipt = read_json(path / 'inference_receipt.json')"
    assert s.count(marker) == 1
    s = s.replace(marker, marker + "\n    assert receipt.get('inference_batch_size') == 2, 'Expected uniform batch_size=2'")
    bp.write_bytes(s.encode('utf-8'))
    cp = NEW / 'all21_controller.py'
    s = cp.read_text(encoding='utf-8').replace("'parallel_workers': 1, 'cpu_threads': 4,", "'parallel_workers': 1, 'cpu_threads': 4, 'inference_batch_size': 2,")
    cp.write_bytes(s.encode('utf-8'))
    sp = NEW / 'summarize_all21.py'
    s = sp.read_text(encoding='utf-8')
    marker = "        assert receipt['maximum_times'] is None and receipt['fields_saved'] and not receipt['synthetic_fixture']"
    assert s.count(marker) == 1
    s = s.replace(marker, marker + "\n        if item['name'] in {j['model'] for j in plan['jobs']}:\n            assert receipt.get('inference_batch_size') == 2\n            assert read(out / 'execution_environment.json')['inference_batch_size'] == 2")
    sp.write_bytes(s.encode('utf-8'))
    launch = (HERE / 'start_all21.ps1').read_text(encoding='utf-8')
    launch = launch.replace('reset_local_inference_c100_20261012', NEW.name).replace('all21_c100_plan_20261012.json', plan_path.name)
    (NEW / 'start_all21.ps1').write_bytes(launch.encode('utf-8'))
    for p in NEW.glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8-sig'), filename=str(p))
    plan = copy.deepcopy(prior)
    plan.pop('plan_identity_sha256')
    plan.update({'batch_id': 'all21_c100_batch2_20261012', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'driver_root': str(NEW), 'inference_batch_size': 2, 'batch_size_by_model': sizes['models'],
        'driver_sha256': {n: digest(NEW / n) for n in ('batch.py', 'infer_one.py', 'frozen_runtime.py',
            'reliable_json.py', 'batched_inference.py', 'batch_sizes.json', 'batch_qualification.json', 'batch2_saved_output_replay.json')},
        'controller_sha256': {n: digest(NEW / n) for n in ('all21_controller.py', 'summarize_all21.py')},
        'parent_plan_identity_sha256': [*prior['parent_plan_identity_sha256'], old_identity],
        'batch_qualification_path': str(NEW / 'batch_qualification.json'),
        'batch_qualification_sha256': digest(NEW / 'batch_qualification.json'),
        'saved_output_replay_path': str(NEW / 'batch2_saved_output_replay.json'),
        'saved_output_replay_sha256': digest(NEW / 'batch2_saved_output_replay.json'),
        'user_authorization': prior['user_authorization'] + ' User additionally requested uniform batch_size=2 for all remaining jobs.',
        'batching_policy': 'Batch dimension only; unchanged frozen model/normalization/input/evaluation contracts. Uniform 2 explicitly chosen by user after runtime-only tests.'})
    assert plan['models'] == prior['models'] and plan['jobs'] == prior['jobs']
    assert plan['test_times'] == prior['test_times']
    plan['plan_identity_sha256'] = identity(plan)
    for source, backup in [(ROOT.parent / 'active_scope.json', 'active_scope_before_batch2_20261012.json'),
                           (ROOT / 'all21_c100_progress.json', 'all21_progress_before_batch2_20261012.json')]:
        target = ROOT / backup
        assert not target.exists()
        shutil.copy2(source, target)
        assert digest(source) == digest(target)
    write(plan_path, plan)
    write(ROOT / 'batch2_transition_receipt_20261012.json', {'status': 'READY', 'batch_size': 2,
          'created_utc': datetime.now(timezone.utc).isoformat(), 'old_plan_identity': old_identity,
          'new_plan_identity': plan['plan_identity_sha256'], 'partial_outputs_to_preserve': partial,
          'reused_models': [j['model'] for j in prior['reused_jobs']], 'remaining_jobs': 18,
          'qualification_sha256': sizes['qualification_sha256'], 'replay_sha256': sizes['saved_output_replay_sha256']})
    active = read(ROOT.parent / 'active_scope.json')
    active.update(scope=plan['batch_id'], plan=str(plan_path), inference_batch_size=2, authorization=plan['user_authorization'])
    write(ROOT.parent / 'active_scope.json', active)
    print(json.dumps({'status': 'READY', 'plan': str(plan_path), 'driver': str(NEW), 'batch_size': 2, 'remaining_jobs': 18, 'partial_preserved_on_resume': partial}), flush=True)

if __name__ == '__main__':
    main()
