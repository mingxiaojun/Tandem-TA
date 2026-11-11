"""Continue unfinished jobs at batch three, retaining completed batch-two receipts and all old plans."""
import ast
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
PROJECT = Path('H:/TandemDA_ThreeBranch_4Fold')
OLD = PROJECT / 'reset_local_inference_c100_bs2_20261012'
NEW = PROJECT / 'reset_local_inference_c100_bs3_20261012'
ROOT = PROJECT / 'reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1'
sys.path.insert(0, str(PROJECT / 'reset_local_inference_v1'))
from queue_after import alive, digest, identity
from focus_recover import read, write

def main():
    prior_path = ROOT / 'all21_c100_batch2_plan_20261012.json'
    plan_path = ROOT / 'all21_c100_batch3_plan_20261012.json'
    prior = read(prior_path)
    old_identity = prior.pop('plan_identity_sha256')
    assert identity(prior) == old_identity
    prior['plan_identity_sha256'] = old_identity
    assert len(prior['models']) == 21 and len(prior['jobs']) == 18 and len(prior['reused_jobs']) == 3
    assert not NEW.exists() and not plan_path.exists()
    for name in ('active.lock.json', 'all21_controller.lock.json'):
        p = ROOT / name
        if p.exists():
            state = read(p)
            ids = [state.get('pid'), state.get('driver_pid'), state.get('worker_pid'), *state.get('worker_pids', [])]
            assert not any(alive(pid) for pid in ids if pid), f'Existing process prevents continuation: {p}'
    for name, expected in {**prior['driver_sha256'], **prior['controller_sha256']}.items():
        assert digest(OLD / name) == expected, name
    assert digest(prior['runtime_bridge_path']) == prior['runtime_bridge_sha256']
    handoff = read(HERE / 'batch3_handoff.json')
    feasibility = read(HERE / 'batch3_feasibility.json')
    speed = read(HERE / 'batch23_isolated_benchmark.json')
    assert handoff['Status'] == 'STOPPED_AT_COMPLETED_JOB'
    assert feasibility['status'] == speed['status'] == 'PASS'
    assert len(feasibility['models']) == 7 and len(speed['models']) == 3
    for m in speed['models']:
        row = next(t for t in m['tests'] if t['batch_size'] == 3)
        assert row['free_bytes'] > 1024**3 and row['max_difference_K'] <= 0.001
    completed, expected_batch, partial = [], {}, []
    items = {m['name']: m for m in prior['models']}
    for job in prior['jobs']:
        out = Path(job['output'])
        assert out.resolve().is_relative_to(ROOT.resolve())
        done_path = out / 'execution_complete.json'
        if done_path.exists():
            done = read(done_path)
            receipt = read(out / 'inference_receipt.json')
            assert done['status'] == 'complete' and done['analysis_fields'] == 1460
            assert done['plan_identity_sha256'] == old_identity
            assert done['checkpoint_sha256'] == items[job['model']]['checkpoint_sha256'] == receipt['checkpoint_sha256']
            assert receipt['inference_batch_size'] == read(out / 'execution_environment.json')['inference_batch_size'] == 2
            assert sorted(p.stem.removeprefix('analysis-') for p in (out / 'fields').glob('analysis-*.npy')) == prior['test_times']
            for filename, key in [('metrics.json', 'metrics_sha256'), ('station_predictions.csv', 'station_predictions_sha256'), ('field_manifest.csv', 'field_manifest_sha256')]:
                assert digest(out / filename) == done[key]
            completed.append({'model': job['model'], 'execution_complete_sha256': digest(done_path),
                              'plan_identity_sha256': old_identity, 'inference_batch_size': 2})
            expected_batch[job['model']] = 2
        else:
            assert not (out / 'inference_receipt.json').exists(), f'Unfinished postprocessing: {out}'
            expected_batch[job['model']] = 3
            if out.exists():
                partial.append({'model': job['model'], 'output': str(out),
                                'fields': len(list((out / 'fields').glob('analysis-*.npy'))),
                                'disposition': 'preserve interrupted directory before starting with batch_size=3'})
    assert {c['model'] for c in completed} == {'A_eq_seed2026', 'A_std_seed2027', 'B_seed2027'}
    for job in prior['reused_jobs']:
        assert digest(Path(job['output']) / 'execution_complete.json') == job['execution_complete_sha256']
    assert shutil.disk_usage(ROOT).free > 15 * 1460 * 534 * 701 * 4 + 20 * 1024**3
    NEW.mkdir()
    for n in ('batch.py', 'frozen_runtime.py', 'reliable_json.py', 'all21_controller.py', 'summarize_all21.py', 'infer_one.py', 'batched_inference.py'):
        shutil.copy2(OLD / n, NEW / n)
    for n in ('batch3_feasibility.json', 'batch23_isolated_benchmark.json', 'batch3_handoff.json',
              'check_batch3.py', 'benchmark_batch23.py', 'prepare_batch3.py'):
        shutil.copy2(HERE / n, NEW / n)
    sizes = {'batch_size': 3, 'models': {m['name']: 3 for m in prior['models']},
             'expected_completed_batch_size_by_model': expected_batch,
             'reason': 'User requested batch_size=3; preserve previously completed batch-two results and continue remaining jobs.',
             'remaining_new_jobs': 15, 'final_microbatch': 2,
             'feasibility_sha256': digest(NEW / 'batch3_feasibility.json'),
             'isolated_benchmark_sha256': digest(NEW / 'batch23_isolated_benchmark.json')}
    write(NEW / 'batch_sizes.json', sizes)
    p = NEW / 'infer_one.py'
    s = p.read_text(encoding='utf-8').replace("== {2} and sizes['models'][name] == 2", "== {3} and sizes['models'][name] == 3").replace('batch_size=2;', 'batch_size=3;')
    p.write_bytes(s.encode('utf-8'))
    p = NEW / 'batch.py'
    s = p.read_text(encoding='utf-8')
    marker = "    assert receipt.get('inference_batch_size') == 2, 'Expected uniform batch_size=2'"
    assert s.count(marker) == 1
    s = s.replace(marker, "    expected_batch = read_json(HERE / 'batch_sizes.json')['expected_completed_batch_size_by_model'][item['name']]\n    assert receipt.get('inference_batch_size') == expected_batch, 'Batch size differs from continuation contract'")
    s = s.replace("assert done['plan_identity_sha256'] == claimed", "assert done['plan_identity_sha256'] in set(plan.get('accepted_completed_plan_identities', [])) | {claimed}")
    s = s.replace("assert read_json(done)['plan_identity_sha256'] == claimed", "assert read_json(done)['plan_identity_sha256'] in set(plan.get('accepted_completed_plan_identities', [])) | {claimed}")
    s = s.replace('if output.exists() and any(output.iterdir()):', 'if output.exists():')
    p.write_bytes(s.encode('utf-8'))
    p = NEW / 'all21_controller.py'
    s = p.read_text(encoding='utf-8').replace("'inference_batch_size': 2,", "'inference_batch_size': 3,")
    marker = "    assert digest(plan['runtime_bridge_path']) == plan['runtime_bridge_sha256']"
    assert s.count(marker) == 1
    s = s.replace(marker, marker + "\n    for record in plan['completed_before_batch3']:\n        assert digest(root / record['model'] / 'real_c100_r00/execution_complete.json') == record['execution_complete_sha256']")
    s = s.replace("'scope': 'all21_c100_20261012'", "'scope': plan['batch_id']")
    p.write_bytes(s.encode('utf-8'))
    p = NEW / 'summarize_all21.py'
    s = p.read_text(encoding='utf-8')
    s = s.replace("assert receipt.get('inference_batch_size') == 2", "assert receipt.get('inference_batch_size') == plan['expected_completed_batch_size_by_model'][item['name']]")
    s = s.replace("assert read(out / 'execution_environment.json')['inference_batch_size'] == 2", "assert read(out / 'execution_environment.json')['inference_batch_size'] == plan['expected_completed_batch_size_by_model'][item['name']]")
    marker = "'test_times': 1460, 'fields': len(fields),"
    assert s.count(marker) == 1
    s = s.replace(marker, marker + "\n                     'inference_batch_size': receipt.get('inference_batch_size', 1),")
    p.write_bytes(s.encode('utf-8'))
    launch = (OLD / 'start_all21.ps1').read_text(encoding='utf-8').replace(OLD.name, NEW.name).replace(prior_path.name, plan_path.name)
    (NEW / 'start_all21.ps1').write_bytes(launch.encode('utf-8'))
    for p in NEW.glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8-sig'), filename=str(p))
    plan = copy.deepcopy(prior)
    plan.pop('plan_identity_sha256')
    plan.update({'batch_id': 'all21_c100_batch3_20261012', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'driver_root': str(NEW), 'inference_batch_size': 3, 'batch_size_by_model': sizes['models'],
        'expected_completed_batch_size_by_model': expected_batch, 'completed_before_batch3': completed,
        'remaining_inference_jobs_after_transition': 15,
        'driver_sha256': {n: digest(NEW / n) for n in ('batch.py', 'infer_one.py', 'frozen_runtime.py',
            'reliable_json.py', 'batched_inference.py', 'batch_sizes.json', 'batch3_feasibility.json', 'batch23_isolated_benchmark.json')},
        'controller_sha256': {n: digest(NEW / n) for n in ('all21_controller.py', 'summarize_all21.py')},
        'parent_plan_identity_sha256': [*prior['parent_plan_identity_sha256'], old_identity],
        'accepted_completed_plan_identities': [*prior['accepted_completed_plan_identities'], old_identity],
        'batch3_feasibility_path': str(NEW / 'batch3_feasibility.json'),
        'batch3_feasibility_sha256': digest(NEW / 'batch3_feasibility.json'),
        'batch23_isolated_benchmark_path': str(NEW / 'batch23_isolated_benchmark.json'),
        'batch23_isolated_benchmark_sha256': digest(NEW / 'batch23_isolated_benchmark.json'),
        'user_authorization': prior['user_authorization'] + ' User subsequently requested batch_size=3; apply to unfinished jobs after preserving the current completed group.',
        'batching_policy': 'Batch dimension only; retain all completed receipts and their batch sizes. Unfinished jobs use three, with final batch two for 1460 times. Frozen scientific packages are unchanged.'})
    assert plan['models'] == prior['models'] and plan['jobs'] == prior['jobs'] and plan['test_times'] == prior['test_times']
    plan['plan_identity_sha256'] = identity(plan)
    for source, backup in [(ROOT.parent / 'active_scope.json', 'active_scope_before_batch3_20261012.json'),
                           (ROOT / 'all21_c100_progress.json', 'all21_progress_before_batch3_20261012.json')]:
        target = ROOT / backup
        assert not target.exists()
        shutil.copy2(source, target)
        assert digest(source) == digest(target)
    write(plan_path, plan)
    write(ROOT / 'batch3_transition_receipt_20261012.json', {'status': 'READY', 'batch_size': 3,
          'created_utc': datetime.now(timezone.utc).isoformat(), 'old_plan_identity': old_identity,
          'new_plan_identity': plan['plan_identity_sha256'], 'completed_before_transition': completed,
          'partial_outputs_to_preserve': partial, 'original_reused_models': [j['model'] for j in prior['reused_jobs']],
          'remaining_inference_jobs': 15, 'feasibility_sha256': sizes['feasibility_sha256'],
          'isolated_benchmark_sha256': sizes['isolated_benchmark_sha256']})
    active = read(ROOT.parent / 'active_scope.json')
    active.update(scope=plan['batch_id'], plan=str(plan_path), inference_batch_size=3, authorization=plan['user_authorization'])
    write(ROOT.parent / 'active_scope.json', active)
    print(json.dumps({'status': 'READY', 'plan': str(plan_path), 'driver': str(NEW), 'batch_size': 3,
          'remaining_inference_jobs': 15, 'completed_preserved': len(completed) + 3, 'partial_preserved_on_resume': partial}), flush=True)

if __name__ == '__main__':
    main()
