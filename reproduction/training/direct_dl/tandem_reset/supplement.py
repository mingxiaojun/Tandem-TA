"""Explicit A_std addition; only the reviewed v1.0.3 cache is reusable."""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from .common import ROLE_HASH, code_hash, load_config, protocol, read_json, sha256, write_json

BASE_CODE_SHA256='f064bc51dadf9bd2b2213a78bc2da3f7896b2b847bb34d1af08889592c8f77f2'


def a_std_protocol(base):
    result=copy.deepcopy(base)
    result['protocol_id']=base['protocol_id']+'_A_std_20261008'
    result['models']=[*base['models'],'A_std']
    result['comparison_addendum']={
        'date_local':'2026-10-08','added_model':'A_std','primary_comparison':['A_std','B'],
        'supplementary_capacity_comparison':['A_eq','B'],
        'capacity_rule':'same backbone/branch widths as B Stage 2; input-channel parameter differences allowed',
        'system_inputs':'same GFS 25 predictors, input observations, terrain, coordinates and time',
        'system_output':'same final 2m temperature field in K on the common grid',
        'A_std_background':'raw GFS t2m; no Stage-1 output or weights in A_std forward',
        'A_std_weights_transferred':False,'base_code_sha256':BASE_CODE_SHA256,
        'additional_fits':3,'total_fits_including_original_matrix':24,
        'development_pilot_results_previously_inspected':True,
        'real_final_holdout_inspected_before_addition':False,
        'stage1_compute_and_training_cost_reported_separately':True,
        'interpretation':'whole single-stage versus two-stage pipeline effect; not task-separation-only attribution'}
    result['training_fit_budget']={**base['training_fit_budget'],'A_std_addition':3,'total_with_A_std':24}
    return result


def directory_code_hash(root):
    root=Path(root);digest=hashlib.sha256()
    for path in sorted((root/'tandem_reset').rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode());digest.update(path.read_bytes())
    return digest.hexdigest()


def requested_policy():
    return {'world_size':int(os.environ.get('GPUS','2')),
            'workers':int(os.environ.get('WORKERS','6')),
            'microbatch':int(os.environ.get('MICROBATCH','1')),
            'precision':os.environ.get('PRECISION','bf16'),
            'compile':os.environ.get('COMPILE','1')=='1',
            'compile_mode':os.environ.get('COMPILE_MODE','default')}


def policy_from_config(config):
    args=config['arguments']
    return {k:(config[k] if k in config else args[k]) for k in requested_policy()}


def verify_source(config,root):
    from .data import AnalysisDataset
    from .model import experiment_spec
    cfg=load_config(config);root=Path(root).resolve();base=Path(cfg['project_root'])/'reset_training_v1'
    frozen=protocol()
    if directory_code_hash(base)!=BASE_CODE_SHA256:
        raise ValueError('Keep the original reset_training_v1 v1.0.3 code intact; its code hash differs')
    contract=read_json(root/'cache/dataset_contract.json')
    if contract['builder_code_sha256']!=BASE_CODE_SHA256 or contract['role_sha256']!=ROLE_HASH or contract['synthetic_fixture']:
        raise ValueError('A_std supplement requires the audited real v1.0.3 cache and frozen station roles')
    audit=read_json(root/'cache/cache_audit.json');cache_sha=sha256(root/'cache/dataset_contract.json')
    if audit.get('status')!='PASS' or audit['cache_contract_sha256']!=cache_sha:
        raise ValueError('Existing cache audit is absent or belongs to a different contract')
    subprocess.run([sys.executable,'-B','-m','tandem_reset.workflow','verify-pilot','--run-root',str(root)],cwd=base,check=True)
    paired={name:read_json(root/'models'/f'{name}_seed2026'/'run_config.json') for name in ('A_eq','B')}
    requested=requested_policy()
    if any(policy_from_config(run)!=requested for run in paired.values()):
        raise ValueError(f'A_std execution policy must match the paired pilots: requested={requested}; B={policy_from_config(paired["B"])}')
    counts={split:len(AnalysisDataset(root/'cache',split,cfg,'A_std')) for split in ('train','val')}
    expected={'train':frozen['time_split']['counts']['train']*4,'val':frozen['time_split']['counts']['validation']}
    if counts!=expected:raise ValueError(f'Unexpected paired sample counts: {counts}')
    spec,capacity=experiment_spec('A_std')
    receipt={'status':'PASS','base_code_sha256':BASE_CODE_SHA256,'addition_code_sha256':code_hash(),
        'cache_contract_sha256':cache_sha,'role_sha256':ROLE_HASH,'policy':requested,
        'sample_counts':counts,'model_spec':spec,'parameters':capacity['A_std_parameters'],
        'baseline_B_config_sha256':sha256(root/'models/B_seed2026/run_config.json'),
        'original_pilot_gate_passed':True,'cache_rebuilt':False,'test_opened':False}
    write_json(root/'A_std_source_verification.json',receipt)
    print(receipt)
    return receipt


def require_source_receipt(args,world):
    root=Path(args.cache).resolve().parent;receipt=read_json(root/'A_std_source_verification.json')
    requested={'world_size':world,'workers':args.workers,'microbatch':args.microbatch,
               'precision':args.precision,'compile':args.compile,'compile_mode':args.compile_mode}
    if (receipt.get('status')!='PASS' or receipt['base_code_sha256']!=BASE_CODE_SHA256
        or receipt['addition_code_sha256']!=code_hash() or receipt['role_sha256']!=ROLE_HASH
        or receipt['cache_contract_sha256']!=sha256(Path(args.cache)/'dataset_contract.json')
        or receipt['baseline_B_config_sha256']!=sha256(root/'models/B_seed2026/run_config.json')
        or receipt['policy']!=requested):
        raise ValueError('Run the A_std source verification for this code/cache and preserve the pilot execution policy')
    if not args.dry_run:
        tag=os.environ.get('A_STD_PREFLIGHT_NAME')
        checks=[root/'preflight'/tag] if tag else list((root/'preflight').glob('A_std_*'))
        for checked in checks:
            if not (checked/'dry_run.json').is_file() or not (checked/'run_config.json').is_file():continue
            run=read_json(checked/'run_config.json');done=read_json(checked/'dry_run.json')
            if (done.get('status')=='PASS' and run['experiment']=='A_std' and run['code_sha256']==code_hash()
                and run['cache_contract_sha256']==receipt['cache_contract_sha256'] and policy_from_config(run)==requested):
                break
        else:raise ValueError('A_std CUDA/DDP/compile preflight must pass for the same code/data/execution policy')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--run-root',required=True)
    args=parser.parse_args();verify_source(args.config,args.run_root)


if __name__=='__main__':main()
