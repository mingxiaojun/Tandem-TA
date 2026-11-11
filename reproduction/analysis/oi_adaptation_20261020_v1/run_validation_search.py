"""Validation-only OI adaptation; contains no test loader.

The fixed 100-member grid was selected by the user before this run. Each spatial
pair is checkpointed; resume cannot change config or compact validation inputs.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='2'
import argparse,csv,hashlib,itertools,json,math,time
from pathlib import Path
import numpy as np
from exact_query_operator import (projected_corner_bank_scaled, reference_embedding, calibrated_background_variance,
                                  global_coefficients,query_scores)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path)
    p.add_argument('--pilot',action='store_true');a=p.parse_args();root=a.root
    receipt=json.loads((root/'training_calibration_receipt.json').read_text(encoding='utf-8'))
    assert receipt['status'] in ('PASS_ORIGINAL_AMPLITUDE_REPRODUCED','PASS_ORIGINAL_AMPLITUDE_NUMERICALLY_EQUIVALENT')
    assert json.loads((root/'validation_compact_receipt.json').read_text(encoding='utf-8'))['status']=='PASS'
    cfg=json.loads((root/'search_config.json').read_text(encoding='utf-8'))
    assert cfg['status']=='FROZEN_USER_SELECTED_100_COMBINATIONS'
    config_hash=sha(root/'search_config.json')
    sources=json.loads((root/'validation_sources.json').read_text(encoding='utf-8'))
    source_hash=sha(root/'validation_sources.json')
    if a.pilot:
        selected={f'2025{m:02d}15{h:02d}' for m in range(1,7) for h in (0,12)}
        sources=[r for r in sources if r['time'] in selected]
        assert len(sources)==12
    else:assert len(sources)==724
    cases=[]
    for r in sources:
        q=root/'compact_val'/f"{r['time']}.npz"
        assert sha(q)==r['compact_file_sha256']
        with np.load(q,allow_pickle=False) as z:cases.append({k:z[k] for k in z.files})
    with np.load(root/'geometry_compact.npz',allow_pickle=False) as z:
        unit=z['grid_unit_embedding'];idx=z['stencil_indices'];w=z['stencil_weights']
    with np.load(root/'original_grid.npz',allow_pickle=False) as z:
        yy,xx=np.meshgrid(z['latitude'],z['longitude'],indexing='ij');height=z['elevation_m']
    with np.load(root/'training_moments.npz',allow_pickle=False) as z:n=z['n'];m2=z['centered_m2_K2']
    pairs=list(itertools.product(cfg['horizontal_scale_km'],cfg['vertical_scale_m']))
    if a.pilot:pairs=[(43,500),(100,2000)]
    sd=cfg['sigma_observation_K'];out=root/('validation_pilot' if a.pilot else 'validation_search');out.mkdir(exist_ok=True)
    all_rows=[];start=time.monotonic()
    for number,(lh,lz) in enumerate(pairs):
        fn=out/f'Lh{lh:03d}_Lz{lz:04d}.npz';jr=fn.with_suffix('.json')
        if fn.exists() and jr.exists():
            saved=json.loads(jr.read_text(encoding='utf-8'))
            assert saved['config_sha256']==config_hash and saved['validation_source_sha256']==source_hash
            assert saved['result_sha256']==sha(fn)
            all_rows.extend(saved['scores']);continue
        tic=time.monotonic();grid=reference_embedding(yy.ravel(),xx.ravel(),height.ravel(),lh,lz)
        bank,corr,_,corner_rows=projected_corner_bank_scaled(grid,idx,w)
        variances=[calibrated_background_variance(n,m2,np.diag(corr),s) for s in sd]
        build_seconds=time.monotonic()-tic;coef=np.zeros((len(idx),len(cases)*len(sd)));residual=0.
        tick=time.monotonic()
        for ti,c in enumerate(cases):
            for si,s in enumerate(sd):
                v,r=global_coefficients(corr,c['active'],c['input_innovation_K'],variances[si],s)
                coef[:,ti*len(sd)+si]=v;residual=max(residual,r)
        solve_seconds=time.monotonic()-tick;tick=time.monotonic()
        # Batch global multiplication retains exact all-station columns.
        increments=bank@coef;gemm_seconds=time.monotonic()-tick
        sse=np.zeros((len(sd),len(cases)));sae=sse.copy();bias=sse.copy();psse=sse.copy();maxround=0.
        counts=np.array([len(c['query']) for c in cases],np.int64)
        tick=time.monotonic()
        for ti,c in enumerate(cases):
            qrows=corner_rows[c['query']];wx=c['query_wx'];wy=c['query_wy'];bg=c['query_bg_corners_K'];obs=c['query_observations_K']
            from exact_query_operator import reset_sample_four
            target=(obs-reset_sample_four(bg,wx,wy)).astype(np.float32)
            for si in range(len(sd)):
                inc64=increments[qrows,ti*len(sd)+si]
                pred=reset_sample_four(inc64.astype(np.float32),wx,wy)
                err=(pred-target).astype(np.float64)
                prod=reset_sample_four((bg.astype(np.float64)+inc64).astype(np.float32),wx,wy).astype(np.float64)-obs.astype(np.float64)
                sse[si,ti]=err@err;sae[si,ti]=np.abs(err).sum();bias[si,ti]=err.sum();psse[si,ti]=prod@prod
                maxround=max(maxround,float(np.max(np.abs(err-prod))))
        score_seconds=time.monotonic()-tick
        np.savez_compressed(fn,valid_time=np.array([r['time'] for r in sources]),sigma_observation=np.array(sd),
                            sigma_background=np.sqrt(variances),sse=sse,sae=sae,bias_sum=bias,
                            production_sse=psse,count=counts)
        scores=[]
        for si,s in enumerate(sd):
            scores.append({'horizontal_scale_km':lh,'vertical_scale_m':lz,'sigma_observation_K':s,
                           'sigma_background_K':math.sqrt(variances[si]),'query_records':int(counts.sum()),
                           'validation_query_RMSE_K':math.sqrt(sse[si].sum()/counts.sum()),
                           'validation_query_MAE_K':float(sae[si].sum()/counts.sum()),
                           'validation_query_bias_K':float(bias[si].sum()/counts.sum()),
                           'production_rounding_RMSE_K':math.sqrt(psse[si].sum()/counts.sum())})
        result={'status':'PAIR_COMPLETE','config_sha256':config_hash,'validation_source_sha256':source_hash,'result_sha256':sha(fn),
                'scores':scores,'validation_times':len(cases),'max_solver_residual_K':residual,
                'max_float32_score_convention_difference_K':maxround,
                'seconds':{'build':build_seconds,'solve':solve_seconds,'batched_multiply':gemm_seconds,'score':score_seconds,'total':time.monotonic()-tic}}
        dump(jr,result);all_rows.extend(scores)
        print(json.dumps({'phase':'validation_pilot' if a.pilot else 'validation_search','pair':number+1,'pairs':len(pairs),
              'Lh':lh,'Lz':lz,'best_pair_RMSE':min(r['validation_query_RMSE_K'] for r in scores),'seconds':result['seconds']},ensure_ascii=False),flush=True)
    if a.pilot:
        dump(root/'validation_pilot_cost.json',{'status':'PASS','test_read':False,'validation_times':12,'spatial_pairs':2,'candidates':10,
              'elapsed_seconds':time.monotonic()-start,'estimated_search_seconds_linear':(time.monotonic()-start)*724/12*20/2,
              'estimate_excludes_fullgrid_baseline_replay':True,'note':'Pilot times fixed at month15 00/12 UTC; no candidate selection from pilot'})
        return
    assert len(all_rows)==100
    with (root/'all_validation_scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(all_rows[0]));wr.writeheader();wr.writerows(all_rows)
    minimum=min(r['validation_query_RMSE_K'] for r in all_rows)
    ties=[r for r in all_rows if r['validation_query_RMSE_K']<=minimum+1e-6]
    def tie(r):return (abs(math.log(r['horizontal_scale_km']/43))+abs(math.log(r['vertical_scale_m']/500))+abs(math.log(r['sigma_observation_K'])),r['horizontal_scale_km'],r['vertical_scale_m'],r['sigma_observation_K'])
    best=sorted(ties,key=tie)[0]
    baseline=next(r for r in all_rows if r['horizontal_scale_km']==43 and r['vertical_scale_m']==500 and r['sigma_observation_K']==1.)
    boundary={k:best[k] in (min(cfg[k]),max(cfg[k])) for k in ('horizontal_scale_km','vertical_scale_m','sigma_observation_K')}
    selected={'status':'SELECTED_AND_FROZEN_BEFORE_TEST','search_scope':'best within fixed declared 100-combination grid, not a global optimum',
              'selection_metric':'pooled validation development-query RMSE','best':best,'fixed_baseline':baseline,
              'at_search_boundary':boundary,'config_sha256':config_hash,'validation_source_sha256':source_hash,
              'all_validation_scores_sha256':sha(root/'all_validation_scores.csv'),'training_calibration_sha256':sha(root/'training_calibration_receipt.json'),
              'test_read_for_selection':False,'permanent_holdout_read_for_selection':False,'elapsed_seconds':time.monotonic()-start}
    dump(root/'selected_parameters.json',selected)
    dump(root/'selection_seal.json',{'selected_parameters_sha256':sha(root/'selected_parameters.json'),'sealed_before_selected_parameter_test':True})
    print(json.dumps(selected,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
