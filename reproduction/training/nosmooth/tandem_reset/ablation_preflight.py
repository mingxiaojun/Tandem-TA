"""Read-only validation of the frozen Single15 sources before GPU smoke testing."""
import argparse
from pathlib import Path
import numpy as np
import torch
from .ablation import ABLATION, BASELINE_CODE_SHA256, BASELINE_CACHE_SHA256
from .common import CODE_ROOT, ROLE_HASH, code_hash, load_config, protocol, read_json, sha256, write_json
from .data import AnalysisDataset
from .model import experiment_spec, parameter_count


def preflight(a):
    out=Path(a.output)
    if out.exists(): raise FileExistsError('Preflight receipt already exists; use a new run')
    release=read_json(CODE_ROOT/'RELEASE.json')
    if release['code_sha256']!=code_hash(): raise ValueError('Ablation release code changed')
    for name,expected in release['files'].items():
        if sha256(CODE_ROOT/name)!=expected: raise ValueError(f'Release file changed: {name}')
    protocol();cfg=load_config(a.config);cache=Path(a.cache);reference=Path(a.reference_run)
    contract=read_json(cache/'dataset_contract.json')
    if sha256(cache/'dataset_contract.json')!=BASELINE_CACHE_SHA256:
        raise ValueError('Use the original byte-pinned Single15 cache')
    if contract['builder_code_sha256']!=BASELINE_CODE_SHA256 or contract['synthetic_fixture']:
        raise ValueError('Wrong production cache builder')
    if contract['splits']!=['train','val'] or contract['role_sha256']!=ROLE_HASH:
        raise ValueError('Wrong role/time split contract')
    audit=read_json(cache/'cache_audit.json')
    if audit.get('status')!='PASS' or audit['cache_contract_sha256']!=BASELINE_CACHE_SHA256:
        raise ValueError('Original cache has no valid audit receipt')
    checks={}
    for key,expected in contract['manifests'].items():
        name=key+'.csv'; checks[name]=sha256(cache/name)
        if checks[name]!=expected: raise ValueError('Manifest changed: '+name)
    for key,expected in contract['stats'].items():
        name=key+'_stats.json'; checks[name]=sha256(cache/name)
        if checks[name]!=expected: raise ValueError('Statistics changed: '+name)
    for name,key in [('static.npz','static_sha256'),('partitions.json','partitions_sha256'),
                     ('source_hashes.json','source_hashes_sha256')]:
        checks[name]=sha256(cache/name)
        if checks[name]!=contract[key]: raise ValueError('Cache provenance changed: '+name)
    stage1=contract['upstream'].get('stage1_best_sha256')
    if stage1 and sha256(cfg['stage1_best'])!=stage1: raise ValueError('Stage-1 weights changed')
    selection=read_json(reference/'selected_scale.json')
    if (selection['scale_km']!=15 or selection['role_sha256']!=ROLE_HASH
            or selection['cache_contract_sha256']!=BASELINE_CACHE_SHA256
            or selection.get('selection')!='development_query_RMSE_K_only'):
        raise ValueError('Wrong validation-only scale-selection receipt')
    spec,_=experiment_spec('S',15)
    baselines=[]
    for seed,name in [(2026,'S_scale15_seed2026'),(2027,'S_seed2027'),(2028,'S_seed2028')]:
        path=reference/'models'/name/'run_config.json';r=read_json(path)
        expected={'experiment':'S','seed':seed,'single_scale':15,'model_spec':spec,
                  'cache_contract_sha256':BASELINE_CACHE_SHA256,'code_sha256':BASELINE_CODE_SHA256,
                  'role_sha256':ROLE_HASH,'effective_batch_size':12,'no_background':False,
                  'precision':'bf16','compile':True,'compile_mode':'default',
                  'loader_start_method':'spawn','loader_rng':'isolated','world_size':2}
        for key,value in expected.items():
            if r.get(key)!=value: raise ValueError(f'Baseline {name}: {key} differs')
        if r['arguments']['microbatch']!=1 or r['arguments']['workers']!=6:
            raise ValueError('Unexpected baseline microbatch or loader workers')
        runtime={'torch_version':str(torch.__version__),'cuda_version':torch.version.cuda,
                 'gpu_name':torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}
        for key,value in runtime.items():
            if r.get(key)!=value:
                raise ValueError(f'Environment differs from baseline {name}: {key}='
                                 f'{value!r}, expected {r.get(key)!r}; do not silently change the comparison')
        complete=read_json(reference/'models'/name/'training_complete.json')
        if complete['status']!='complete': raise ValueError('Baseline training is incomplete')
        baselines.append({'name':name,'seed':seed,'run_config_sha256':sha256(path),
                          'original_world_size':r['world_size'],'new_world_size':1,
                          'environment_matches_baseline':runtime})
    samples=[]
    for split in ['train','val']:
        original=AnalysisDataset(cache,split,cfg,'S',15)
        ablated=AnalysisDataset(cache,split,cfg,'S',15,observation_ablation=ABLATION)
        for index in sorted({0,len(original)//2,len(original)-1}):
            row=original.rows[index]
            if sha256(cache/row['sample'])!=row['sha256']: raise ValueError('Cached sample changed')
            before=original[index];after=ablated[index]
            for key in before:
                if key=='observations':
                    torch.testing.assert_close(before[key][:3],after[key][:3],rtol=0,atol=0,equal_nan=True)
                    if torch.count_nonzero(after[key][3]).item()!=0: raise ValueError('15 km channel not zero')
                elif torch.is_tensor(before[key]):
                    torch.testing.assert_close(before[key],after[key],rtol=0,atol=0,equal_nan=True)
                elif before[key]!=after[key]: raise ValueError(f'Sample metadata changed: {key}')
            samples.append({'split':split,'index':index,'valid_time':row['valid_time'],
                            'baseline_channel_nonzero':int(torch.count_nonzero(before['observations'][3])),
                            'ablated_channel_nonzero':0,'all_other_fields_identical':True})
    result={'status':'PASS','observation_ablation':ABLATION,'normalization_stage':'after',
            'code_sha256':code_hash(),'cache_contract_sha256':BASELINE_CACHE_SHA256,
            'cache_builder_code_sha256':BASELINE_CODE_SHA256,'cache_hashes':checks,
            'stage2_parameter_count':parameter_count(spec),'model_spec':spec,'baselines':baselines,
            'samples':samples,'effective_batch_size':12,'microbatch':1,'gradient_accumulation':12,
            'test_opened':False,'original_cache_modified':False,'gpu_training_verified':False}
    write_json(out,result)
    print({'status':'PASS','samples_checked':len(samples),'parameters':result['stage2_parameter_count'],
           'test_opened':False},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['config','cache','reference-run','output']:p.add_argument('--'+name,required=True)
    preflight(p.parse_args())


if __name__=='__main__':main()
