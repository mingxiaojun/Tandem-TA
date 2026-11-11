"""Paired holdout analysis. No model fitting, calibration or scale selection."""
import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd
from .common import ROLE_HASH, read_json, roles, write_csv, write_json


def summarize(error):
    x=np.asarray(error,np.float64)
    return {'RMSE_K':float(np.sqrt(np.mean(x*x))),'MAE_K':float(np.mean(np.abs(x))),
            'bias_K':float(np.mean(x)),'records':len(x)}


def bootstrap_improvement(base_sq,cand_sq,count,block=7,replicates=5000,seed=20261007):
    n=len(count);rng=np.random.default_rng(seed);answers=[]
    for _ in range(replicates):
        starts=rng.integers(0,n,size=math.ceil(n/block))
        idx=((starts[:,None]+np.arange(block))%n).ravel()[:n]
        total=count[idx].sum()
        if total>0:answers.append(np.sqrt(base_sq[idx].sum()/total)-np.sqrt(cand_sq[idx].sum()/total))
    if not answers:raise ValueError('No usable bootstrap resamples')
    return {'lower_95_K':float(np.quantile(answers,.025)),'upper_95_K':float(np.quantile(answers,.975)),
            'replicates':replicates,'block_calendar_days':block,'method':'paired circular moving calendar-day blocks; fixed weights'}


def analyze(a):
    base_path=Path(a.baseline);candidate_path=Path(a.candidate)
    receipts=[read_json(p.parent/'inference_receipt.json') for p in (base_path,candidate_path)]
    if any(r['role_sha256']!=ROLE_HASH or r['evaluation_roles']!='permanent_holdout' for r in receipts):
        raise ValueError('Both inputs must be frozen permanent-holdout evaluations')
    def read(path):
        f=pd.read_csv(path,dtype={'valid_time':str,'station_id':str})
        if f.duplicated(['valid_time','station_id']).any():raise ValueError('Duplicate evaluation records')
        return f.set_index(['valid_time','station_id']).sort_index()
    base,candidate=read(base_path),read(candidate_path)
    if not base.index.equals(candidate.index):raise ValueError('Evaluation record sets differ; do not silently intersect')
    if not np.allclose(base.observed_K,candidate.observed_K,atol=1e-5,rtol=0):raise ValueError('Observation targets differ')
    if not np.isfinite(base[['observed_K','analysis_K']].to_numpy()).all() or not np.isfinite(candidate.analysis_K).all():
        raise ValueError('Non-finite prediction/target in paired analysis')
    eb=(base.analysis_K-base.observed_K).to_numpy();ec=(candidate.analysis_K-candidate.observed_K).to_numpy()
    comparison=candidate.reset_index()[['valid_time','station_id']].copy()
    comparison['base_sq']=eb*eb;comparison['candidate_sq']=ec*ec;comparison['count']=1
    comparison['date']=pd.to_datetime(comparison.valid_time,format='%Y%m%d%H').dt.normalize()
    daily=comparison.groupby('date')[['base_sq','candidate_sq','count']].sum()
    daily=daily.reindex(pd.date_range(daily.index.min(),daily.index.max(),freq='D'),fill_value=0)
    by_station=comparison.groupby('station_id')[['base_sq','candidate_sq','count']].sum()
    rows=[]
    for sid,r in by_station.iterrows():
        rows.append({'station_id':sid,'records':int(r['count']),'baseline_RMSE_K':float(np.sqrt(r.base_sq/r['count'])),
                     'candidate_RMSE_K':float(np.sqrt(r.candidate_sq/r['count']))})
    result={'baseline':summarize(eb),'candidate':summarize(ec),
        'RMSE_improvement_K':float(np.sqrt(np.mean(eb*eb))-np.sqrt(np.mean(ec*ec))),
        'improved_station_fraction':float(np.mean(by_station.candidate_sq<by_station.base_sq)),
        'station_equal_baseline_RMSE_K':float(np.sqrt(np.mean(by_station.base_sq/by_station['count']))),
        'station_equal_candidate_RMSE_K':float(np.sqrt(np.mean(by_station.candidate_sq/by_station['count']))),
        'time_sampling_interval':bootstrap_improvement(daily.base_sq.to_numpy(),daily.candidate_sq.to_numpy(),daily['count'].to_numpy()),
        'receipts':receipts,'training_seed_uncertainty_included':False,'role_sha256':ROLE_HASH}
    if a.station_group_sensitivity:
        mapping={sid:r['identity_guard_group'] for sid,r in roles().items()}
        comparison['group']=comparison.station_id.map(mapping)
        g=comparison.groupby('group')[['base_sq','candidate_sq','count']].sum()
        ci=bootstrap_improvement(g.base_sq.to_numpy(),g.candidate_sq.to_numpy(),g['count'].to_numpy(),block=1)
        ci['method']='paired station identity-guard-group resampling; fixed weights';ci.pop('block_calendar_days')
        result['station_group_sensitivity']=ci
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    write_json(out/'paired_metrics.json',result);write_csv(out/'station_metrics.csv',rows)
    print({'RMSE_improvement_K':result['RMSE_improvement_K'],'time_sampling_interval':result['time_sampling_interval']})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','candidate','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--station-group-sensitivity',action='store_true');analyze(p.parse_args())
