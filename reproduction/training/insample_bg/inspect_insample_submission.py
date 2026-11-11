"""Refuse duplicate or partial submissions of the frozen B_inSample pipeline."""
import argparse
import csv
from pathlib import Path
from tandem_reset.common import ROLE_HASH, code_hash, read_json, sha256

LABELS = ('B_inSample_prepare', 'B_inSample_preflight', 'B_inSample_seed2026')


def describe(root):
    root = Path(root).resolve(); records = {}
    with (root / 'submissions.tsv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.reader(stream, delimiter='\t'):
            if not row or row[0]=='step': continue
            if len(row)<2 or not row[1].isdigit(): raise ValueError('Invalid submission record')
            records.setdefault(row[0], []).append(row[1])
    present = [name for name in LABELS if name in records]
    if present and (len(present)!=len(LABELS) or any(len(records[name])!=1 for name in LABELS)):
        raise ValueError('B_inSample was partially/duplicately submitted; inspect submissions.tsv before continuing')
    model = root / 'models/B_inSample_seed2026'
    if (model / 'run_config.json').is_file():
        run = read_json(model / 'run_config.json')
        if (run['experiment']!='B_inSample' or run['seed']!=2026 or run['code_sha256']!=code_hash()
            or run['role_sha256']!=ROLE_HASH or run.get('synthetic_fixture') or run.get('no_background')):
            raise ValueError('Existing B_inSample result belongs to a different runtime/protocol')
    if (model / 'training_complete.json').is_file():
        done = read_json(model / 'training_complete.json')
        if (not (model / 'run_config.json').is_file() or done.get('status')!='complete'
            or sha256(model / 'best.pt')!=done['best_sha256']): raise ValueError('B_inSample completion/hash differs')
        return 'complete'
    marker = root / 'B_inSample.submitted'
    started = root / 'B_inSample_submission.started'
    if present:
        if marker.is_file():
            if marker.read_text(encoding='utf-8').strip()!=records[LABELS[-1]][0]:
                raise ValueError('B_inSample marker and submission record disagree')
        return 'submitted'
    if model.exists() or started.exists() or marker.exists() or (root/'sensitivities/B_inSample').exists():
        raise ValueError('B_inSample has unrecorded output/preparation; inspect or resume before submitting')
    return 'new'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-root',required=True)
    args=parser.parse_args();print(describe(args.run_root))
