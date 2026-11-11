"""Optional normalized-D extension on the frozen 24-source sensitivity design.

Defaults to plan inspection. --probe executes exactly ONE full-domain CPU forward.
--run requires an explicit protocol approval receipt produced by the parent task.
All output is new; original cached features, weights and responses remain read-only.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
PROJECT=Path('H:/TandemDA_ThreeBranch_4Fold')
SOURCE=PROJECT/'reset_runs/full_domain_propagation_validation_20261013_v1'
SEEDS=(2026,2027,2028)
MODELS=('B','D','S','F')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, obj):
    path=Path(path)
    assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def plan():
    jobs=pd.read_csv(OUT/'optional_normalized_D_candidate_jobs.csv',dtype={'source_id':str,'valid_time':str})
    pairs=pd.read_csv(SOURCE/'matched_pairs.csv',dtype={'source_id':str})
    subset=pairs[(pairs.factor=='ridge')&pairs.job_low.isin(jobs.job_id)&pairs.job_high.isin(jobs.job_id)]
    contract=dict(status='prepared_not_run',source_design=str(SOURCE/'DESIGN_LOCKED.json'),
                  source_design_sha256=hashlib.sha256((SOURCE/'DESIGN_LOCKED.json').read_bytes()).hexdigest(),
                  sources=int(jobs.source_id.nunique()),source_times=len(jobs),models=list(MODELS),seeds=list(SEEDS),
                  full_domain_forwards=len(jobs)*24,matched_ridge_pairs=len(subset),matched_sources=int(subset.source_id.nunique()),
                  source_selection='Reuse original 24 sources and original before-response month/UTC-rotating amplitude-check jobs. No effect-based source/path choice.',
                  input='Original c100/P input lists, observations, corrected background and frozen normalization; selected source observation +/-1 K only.',
                  geometry='Native full-domain 534x701. Never crop or translate sources. Save original source-assignment node response and all original receiver responses.',
                  response='g=(analysis_plus1-analysis_minus1)/2 K, K/K',
                  D='For each matched source-time/seed: mean(g_low-g_high)/g_source_native; common abs(g_source)>=0.05 across all 12 models, seed mean after ratio; source-equal pooling.',
                  uncertainty='Paired circular 7-day calendar blocks and separate source-identity cluster sensitivity; report both, never conflate them.',
                  outcomes='Retain raw g, per-seed D, common eligibility, failed source-times, per-source estimates, source/date support and all original negative results.')
    save(OUT/'NORMALIZED_D_PREPARED_PROTOCOL.json',contract)
    return jobs,contract


class Engine:
    def __init__(self, models=None, device='cpu',threads=8):
        import torch
        self.torch=torch
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        sys.dont_write_bytecode=True
        sys.path.insert(0,str(PROJECT/'reset_local_inference_c100_20261012'))
        import frozen_runtime as rt
        self.rt=rt
        old=read(SOURCE/'RUN_CONTRACT.json')
        self.items=old['models'] if models is None else [m for m in old['models'] if m['name'] in models]
        self.contexts=[rt.Context(m,device=device) for m in self.items]
        self.c=self.contexts[0];self.m=self.c.modules
        for c in self.contexts:
            assert c.stats==self.c.stats and c.kind=='hybrid'
            for k,v in self.c.static.items():np.testing.assert_array_equal(v,c.static[k])

    def prepare(self,job,sign):
        with np.load(SOURCE/'base_cache'/f'{job.valid_time}.npz',allow_pickle=False) as z:
            ids=z['input_ids'].astype(str)
            assert job.source_id in ids
            obs=dict(ids=ids,lat=z['input_lat'],lon=z['input_lon'],obs=z['input_obs'].copy())
            obs['obs'][ids.tolist().index(job.source_id)]+=np.float32(sign)
            bg=z['background'].copy()
            sample=self.m['prepare'].build_sample(obs,ids.tolist(),[],bg,np.full_like(bg,np.nan),self.c.lat,self.c.lon)
            np.testing.assert_array_equal(sample['obs_fields'][1:3],z['obs_fields'][1:3])
            row=dict(valid_time=job.valid_time,gfs_npy=str(z['source_gfs']))
        return sample,row

    def predict(self,k,sample,row):
        c=self.contexts[k]
        with self.torch.inference_mode():
            return c.predict(sample,row)


def probe(jobs,threads):
    # Fixed earliest candidate, fixed B seed 2026; never chosen on response size.
    row=jobs.sort_values(['valid_time','source_id']).iloc[0]
    tick=time.monotonic();engine=Engine(models=['B_seed2026'],threads=threads)
    model_seconds=time.monotonic()-tick
    tick=time.monotonic();sample,meta=engine.prepare(row,-1);prepare_seconds=time.monotonic()-tick
    tick=time.monotonic();field=engine.predict(0,sample,meta);forward_seconds=time.monotonic()-tick
    torch=engine.torch
    result=dict(status='one_forward_complete',new_training=False,probe_forwards=1,source_id=row.source_id,
                valid_time=row.valid_time,model='B_seed2026',device='cpu',torch=str(torch.__version__),cuda_available=torch.cuda.is_available(),
                threads=threads,model_load_seconds=model_seconds,prepare_seconds=prepare_seconds,forward_seconds=forward_seconds,
                shape=list(field.shape),finite=bool(np.isfinite(field).all()),
                rough_576_job_singleton_hours=forward_seconds*24*576/3600,
                caution='One unoptimized B-seed singleton; estimates omit repeated input rebuilding, model differences, disk IO, parallel loads and warmup. Not a full-run commitment.')
    save(OUT/'CPU_ONE_FORWARD_PROBE.json',result)
    print(json.dumps(result,ensure_ascii=False))


def run(jobs,device,threads):
    approval=OUT/'NORMALIZED_D_PROTOCOL_APPROVED.json'
    assert approval.is_file(), 'Parent must lock the protocol before any full run.'
    decision=read(approval)
    assert decision['approved'] is True
    assert decision['protocol_sha256']==hashlib.sha256((OUT/'NORMALIZED_D_PREPARED_PROTOCOL.json').read_bytes()).hexdigest()
    engine=Engine(device=device,threads=threads)
    result_dir=OUT/'normalized_responses';result_dir.mkdir(exist_ok=True)
    for job in jobs.itertuples(index=False):
        dest=result_dir/f'job_{int(job.job_id):04d}.npz'
        if dest.exists():
            assert dest.with_suffix('.json').exists()
            assert hashlib.sha256(dest.read_bytes()).hexdigest()==read(dest.with_suffix('.json'))['sha256']
            continue
        with np.load(SOURCE/'geometry'/f'{job.source_id}.npz') as z:
            yy=z['y'];xx=z['x']
        row_source=pd.read_csv(SOURCE/'selected_sources.csv',dtype={'station_id':str}).set_index('station_id').loc[job.source_id]
        sy=int(np.abs(engine.c.lat-row_source.lat).argmin());sx=int(np.abs(engine.c.lon-row_source.lon).argmin())
        minus,rm=engine.prepare(job,-1);plus,rp=engine.prepare(job,1)
        np.testing.assert_array_equal(minus['obs_fields'][1:3],plus['obs_fields'][1:3])
        g_receiver=[];g_source=[]
        for k in range(12):
            negative=engine.predict(k,minus,rm);positive=engine.predict(k,plus,rp)
            g=(positive.astype(np.float64)-negative.astype(np.float64))/2
            g_receiver.append(g[yy,xx].astype(np.float32));g_source.append(float(g[sy,sx]))
        with dest.open('xb') as f:
            np.savez_compressed(f,G_receiver=np.stack(g_receiver),G_source=np.array(g_source),
                               models=np.repeat(MODELS,3),seeds=np.tile(SEEDS,4),source_id=np.array(job.source_id),
                               valid_time=np.array(job.valid_time),source_node_yx=np.array([sy,sx]),job_id=np.array(job.job_id))
        save(dest.with_suffix('.json'),dict(status='complete',sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
             protocol_sha256=decision['protocol_sha256'],forwards=24,original_results_modified=False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    args=parser.parse_args()
    assert not(args.probe and args.run)
    jobs,contract=plan()
    if args.probe:probe(jobs,args.threads)
    elif args.run:run(jobs,args.device,args.threads)
    else:print(json.dumps(contract,ensure_ascii=False))


if __name__=='__main__':
    main()
