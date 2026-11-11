import argparse
import os
from pathlib import Path
from .common import ROLE_HASH, code_hash, read_json, sha256


def verify_pilot(root):
    root=Path(root);cache_sha=sha256(root/'cache/dataset_contract.json');codes=set();precisions=set()
    for name in ('A_eq','B'):
        run=root/'models'/f'{name}_seed2026'
        cfg=read_json(run/'run_config.json');done=read_json(run/'training_complete.json')
        if (done['status']!='complete' or cfg['synthetic_fixture'] or cfg['seed']!=2026
            or cfg['experiment']!=name or cfg['role_sha256']!=ROLE_HASH or cfg['no_background']
            or cfg['cache_contract_sha256']!=cache_sha or sha256(run/'best.pt')!=done['best_sha256']):
            raise ValueError(f'Invalid pilot: {name}')
        if read_json(root/'preflight'/name/'dry_run.json')['status']!='PASS':raise ValueError('GPU preflight incomplete')
        codes.add(cfg['code_sha256']);precisions.add(cfg['precision'])
    if codes!={code_hash()} or len(precisions)!=1:raise ValueError('Pilot/current code or A/B precision differs')
    if os.environ.get('PRECISION',next(iter(precisions))) not in precisions:
        raise ValueError('Remaining fits must use the pilot precision policy')
    print('Both paired pilot fits completed; test data remained sealed.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['verify-pilot']);p.add_argument('--run-root',required=True)
    a=p.parse_args();verify_pilot(a.run_root)
