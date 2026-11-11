"""Role, shared-partition, normalization and cache-integrity checks before training."""
import argparse
from pathlib import Path
import os
import time
import numpy as np
from .common import ROLE_HASH, code_hash, csv_rows, protocol, read_json, roles, sha256, write_json
from .parallel import ordered_map, worker_count


_AUDIT_CONTEXT=None


def _init_audit_worker(root,allowed,deep):
    global _AUDIT_CONTEXT
    _AUDIT_CONTEXT=(Path(root),allowed,deep)


def _audit_sample(task):
    root,allowed,deep=_AUDIT_CONTEXT
    split,row,part=task
    p=root/row['sample']
    with np.load(p,allow_pickle=False) as z:
        inputs=z['input_ids'].astype(str).tolist();queries=z['query_ids'].astype(str).tolist()
        if not set(inputs+queries)<=allowed or set(inputs)&set(queries):raise ValueError(f'Leakage at {p}')
        if inputs!=part['input_ids'] or queries!=part['query_ids']:raise ValueError('Cached station selection differs')
        if not inputs:
            obs=z['obs_fields']
            if not (np.all(obs[[0,1,3,4,5,6,7]]==0) and np.all(obs[2]==1) and np.all(z['low_coverage']==1)):
                raise ValueError('Invalid physical empty-observation fields')
    if split=='val' and (row['realization']!='0' or float(row['fraction_of_pool'])!=1):
        raise ValueError('Validation must use r00 with the full candidate input pool')
    if deep and sha256(p)!=row['sha256']:raise ValueError(f'Cache bytes changed: {p}')
    return os.getpid()


def audit(root,deep=False,workers=1):
    workers=worker_count(workers);started=time.monotonic()
    print(f'Cache audit workers={workers}; deep_hashes={bool(deep)}',flush=True)
    protocol();root=Path(root);contract=read_json(root/'dataset_contract.json')
    # A failed re-audit must not leave a previous success receipt usable by training.
    (root/'cache_audit.json').unlink(missing_ok=True)
    if contract['builder_code_sha256']!=code_hash():raise ValueError('Cache builder code differs from this release')
    if contract['role_sha256']!=ROLE_HASH or contract['splits']!=['train','val']:
        raise ValueError('Unexpected role contract or final-test data in training cache')
    if contract.get('background_strategy'):
        from .insample import STRATEGY
        if contract['background_strategy']!=STRATEGY or set(contract['stats'])!={'hybrid'}:
            raise ValueError('Unexpected sensitivity strategy/cache kinds')
    for name,expected in contract['manifests'].items():
        if sha256(root/f'{name}.csv')!=expected:raise ValueError(f'Manifest changed: {name}')
    for name,expected in contract['stats'].items():
        if sha256(root/f'{name}_stats.json')!=expected:raise ValueError(f'Statistics changed: {name}')
        if read_json(root/f'{name}_stats.json')['fit_split']!='train':raise ValueError('Non-training statistics')
    if sha256(root/'partitions.json')!=contract['partitions_sha256']:raise ValueError('Partition manifest changed')
    if sha256(root/'static.npz')!=contract['static_sha256']:raise ValueError('Static geography changed')
    if sha256(root/'source_hashes.json')!=contract['source_hashes_sha256']:raise ValueError('Source provenance changed')
    allowed={sid for sid,r in roles().items() if r['role']=='development'}
    partitions={r['sha256']:r for r in read_json(root/'partitions.json')}
    checked=0;worker_pids=set()
    for split in ('train','val'):
        hybrid=csv_rows(root/f'hybrid_{split}.csv')
        raw=[] if contract.get('background_strategy') else csv_rows(root/f'raw_{split}.csv')
        key=lambda r:(r['valid_time'],r['realization'],r['partition_sha256'])
        if raw and [key(r) for r in raw]!=[key(r) for r in hybrid]:raise ValueError('A/B inputs, queries or times differ')
        tasks=((split,row,partitions[row['partition_sha256']]) for row in raw+hybrid)
        for pid in ordered_map(_audit_sample,tasks,workers,initializer=_init_audit_worker,
                               initargs=(str(root),allowed,deep)):
            worker_pids.add(pid)
            checked+=1
            if checked%2000==0:print(f'Audited {checked} caches',flush=True)
    result={'status':'PASS','cache_contract_sha256':sha256(root/'dataset_contract.json'),
            'samples_checked':checked,'roles_sha256':ROLE_HASH,'deep_hashes':bool(deep),
            'test_opened':False,'synthetic_fixture':contract['synthetic_fixture']}
    write_json(root/'cache_audit_runtime.json',{'workers':workers,'worker_pids':sorted(worker_pids),
        'elapsed_seconds':time.monotonic()-started})
    if contract.get('background_strategy') and not contract['synthetic_fixture']:
        from .insample import verify_paired_cache
        verify_paired_cache(root)
    write_json(root/'cache_audit.json',result);print(result,flush=True);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',required=True);p.add_argument('--deep',action='store_true')
    p.add_argument('--workers',type=int,default=0,help='CPU processes; 0 uses allocated Slurm CPUs, otherwise 1')
    a=p.parse_args();audit(a.cache,a.deep,a.workers)
