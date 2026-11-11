"""Read existing submissions before the all-remaining Slurm entry point."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tandem_reset.common import ROLE_HASH, code_hash


def legacy_labels():
    return ([f'S_scale{scale}_seed2026' for scale in (5,15,30,50,100)]
            +['select_scale','D_seed2026','F_seed2026','A_eq_noBG_seed2026','B_noBG_seed2026']
            +[f'{name}_seed{seed}' for seed in (2027,2028) for name in ('A_eq','B','D','S','F')])


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def describe(root):
    root=Path(root).resolve()
    if not (root/'cache').is_dir() or not (root/'models').is_dir():
        raise ValueError('Reuse the existing v1.0.3 run containing cache and models')
    records={}
    if (root/'submissions.tsv').is_file():
        with (root/'submissions.tsv').open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.reader(stream,delimiter='\t'):
                if not row or row[0]=='step':continue
                if len(row)<2 or not row[1].isdigit():raise ValueError('Invalid submission record')
                records.setdefault(row[0],[]).append(row[1])
    expected=legacy_labels();existing=[name for name in expected if name in records]
    started=(root/'remaining_submission.started').exists()
    if existing:
        missing=[name for name in expected if name not in records]
        duplicated=[name for name in expected if len(records.get(name,[]))>1]
        if missing or duplicated:
            raise ValueError(f'Original matrix was partially/duplicately submitted; inspect submissions.tsv before continuing. Missing={missing}; duplicated={duplicated}')
        legacy='submitted'
    elif started:
        raise ValueError('Original remaining_submission.started exists without its matrix records; inspect the earlier submission failure')
    elif any((root/'models'/name).exists() for name in expected if name!='select_scale'):
        raise ValueError('Original matrix has unrecorded model output; inspect it before resubmitting')
    else:legacy='new'
    pending=[];first_dependency='-';first_completed=False
    for seed in (2026,2027,2028):
        name=f'A_std_seed{seed}';model=root/'models'/name;marker=root/f'{name}.submitted'
        job=None
        if marker.is_file():
            job=marker.read_text(encoding='utf-8').strip()
            if not job.isdigit():raise ValueError(f'Invalid A_std submission marker: {name}')
        if name in records:
            if len(records[name])!=1:raise ValueError(f'Duplicate A_std jobs recorded: {name}')
            if job is not None and job!=records[name][0]:raise ValueError(f'A_std marker and submission record differ: {name}')
            job=records[name][0]
        completed=False
        if (model/'run_config.json').is_file():
            config=read_json(model/'run_config.json')
            if (config['experiment']!='A_std' or config['seed']!=seed or config['code_sha256']!=code_hash()
                or config['role_sha256']!=ROLE_HASH or config.get('synthetic_fixture') or config.get('no_background')):
                raise ValueError(f'Existing A_std model belongs to another code/protocol: {name}')
        if (model/'training_complete.json').is_file():
            if not (model/'run_config.json').is_file():raise ValueError(f'Completed model has no run_config: {name}')
            done=read_json(model/'training_complete.json')
            if done['status']!='complete' or file_sha(model/'best.pt')!=done['best_sha256']:
                raise ValueError(f'A_std completion/hash check failed: {name}')
            completed=True
        if not completed and job is None:
            if model.exists():raise ValueError(f'Unrecorded/incomplete A_std output needs inspection or resume: {name}')
            pending.append(seed)
        if seed==2026:
            first_completed=completed
            if job is not None and not completed:first_dependency=job
    return {'legacy_matrix':legacy,'pending_A_std_seeds':pending,
            'A_std_first_dependency':first_dependency,'A_std_first_completed':first_completed,
            'legacy_training_fits':19,'legacy_auxiliary_jobs':1}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',required=True);parser.add_argument('--shell',action='store_true')
    args=parser.parse_args();result=describe(args.run_root)
    if args.shell:
        print(result['legacy_matrix']);print(' '.join(map(str,result['pending_A_std_seeds'])))
        print(result['A_std_first_dependency']);print(int(result['A_std_first_completed']))
    else:print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
