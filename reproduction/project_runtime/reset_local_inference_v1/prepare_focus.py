"""Derive the user-requested three-condition scope without modifying the original plans."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument('--driver-root', required=True)
p.add_argument('--first-plan', required=True)
a = p.parse_args()
sys.path.insert(0, a.driver_root)
from queue_after import check_plan, digest, identity, write

path = Path(a.first_plan).resolve()
root = path.parent
prior = check_plan(path)
names = ['A_std_seed2026', 'B_seed2026', 'S_scale15_seed2026']
models = {m['name']: m for m in prior['models']}
for name in names:
    assert digest(models[name]['checkpoint']) == models[name]['checkpoint_sha256'], name
condition = next(c for c in prior['conditions'] if c['name'] == 'real_c100_r00')
assert condition['coverage'] == 1 and condition['replicate'] == 0 and condition['condition'] == 'real'
assert models[names[2]]['single_scale'] == 15
jobs = [next(j for j in prior['jobs'] if j['model'] == name and j['name'] == condition['name']) for name in names]
assert not any((Path(j['output']) / 'execution_complete.json').exists() for j in jobs), 'Review already completed receipts before changing the execution scope'
focus = copy.deepcopy(prior)
focus.pop('plan_identity_sha256')
focus.update({'batch_id': 'focus_2026_c100',
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'models': [models[name] for name in names], 'conditions': [condition], 'jobs': jobs,
              'independent_conditions_per_model': 1, 'coverage_replicates': {'100': 1},
              'planned_field_bytes': 3 * 1460 * 534 * 701 * 4,
              'parent_plan_identity_sha256': prior['plan_identity_sha256'],
              'scope_authorization': '2026-10-11 user: run only seed2026 A_std, B, S15km at100percent coverage; defer all other inference',
              'scope_monitor_sha256': digest(Path(a.driver_root) / 'focus_wait.py'),
              'reuse_existing_inference': True})
focus['plan_identity_sha256'] = identity(focus)
focus_path = root / 'focus_plan.json'
assert not focus_path.exists(), 'Focused scope already exists; use its restart entry'
write(root / 'progress_before_scope_change.json', json.loads((root / 'progress.json').read_text(encoding='utf-8')))
write(focus_path, focus)
write(root.parent / 'active_scope.json', {'scope': 'focus_2026_c100', 'plan': str(focus_path),
                                        'models': names, 'jobs_total': 3, 'deferred_jobs': 354,
                                        'authorization': focus['scope_authorization']})
print(json.dumps({'status': 'FOCUS_PLANNED', 'models': names, 'jobs': 3,
                  'fields_bytes': focus['planned_field_bytes'], 'plan': str(focus_path)}))
