from pathlib import Path
import sys,os,json,csv,hashlib,io,time
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
sys.path.insert(0,str(ROOT.parent/'rtma_grid_comparison_20261022_v1'))
import common as c
from recompute import CONFIGS,HIGH,FIG
feat=c.module('station_features',c.OIPREV/'source_code/reset_features.py')
reader=c.RTMAReader()
geo=c.geometry();lat=geo['latitude'];lon=geo['longitude']
first=pd.read_csv(HIGH/'B_seed2026/real_c100_r00/station_predictions.csv',dtype={'valid_time':str},float_precision='round_trip')
times=sorted(first.valid_time.unique());ids=sorted(first.station_id.unique())
months=np.array([t[:6] for t in times]);month_ids=sorted(set(months))
by=[];monthly=[];station=[];annual=[]
for cfg in CONFIGS[:17]:
    df=pd.read_csv(Path(cfg['root'])/'station_predictions.csv',dtype={'valid_time':str},float_precision='round_trip')
    assert df[['valid_time','station_id']].equals(first[['valid_time','station_id']])
    e=df.analysis_K-df.observed_K
    ann=dict(method=cfg['method'],seed=cfg['seed'],RMSE=float(np.sqrt((e*e).mean())),MAE=float(e.abs().mean()),Bias=float(e.mean()))
    annual.append(ann)
    monthly.append([np.sqrt(np.mean(e[df.valid_time.str.startswith(m)].to_numpy()**2)) for m in month_ids])
    sq=pd.DataFrame(dict(id=df.station_id,e2=e*e)).groupby('id').mean().loc[ids].e2.to_numpy()
    station.append(np.sqrt(sq))
    pt=pd.DataFrame(dict(time=df.valid_time,e2=e*e,ae=e.abs(),se=e)).groupby('time').agg(n=('e2','count'),sse=('e2','sum'),ae=('ae','sum'),se=('se','sum')).loc[times]
    by.append(pt.to_numpy())
np.savez_compressed(ROOT/'station_stats.npz',times=times,ids=ids,monthly=np.array(monthly),station_rmse=np.array(station),per_time=np.array(by),monthly_labels=month_ids)
c.dump(ROOT/'station_annual.json',annual)
# Aggregate all archived zero-innovation holdout sufficient statistics.
old=np.load(FIG/'fig06_network_distance/daily_sufficient_statistics.npz')
c.dump(ROOT/'fig6_daily_shapes.json',{k:list(old[k].shape) for k in old.files})
old.close()
# Separate per-time Single15 input scores; existing fields only.
roles=pd.read_csv(c.PROJECT/'reset_training_v1/protocol/stations/station_roles.csv')
dev=set(roles.loc[roles.role.eq('development'),'station_id'])
stats=np.zeros((3,len(times),2));refstats=np.zeros((len(times),2))
started=time.monotonic()
checks=0
for ti,t in enumerate(times):
    op=c.PROJECT/f'runs/threebranch4_run01/stage2_rational_product_9ch/station_contract/samples/test/stage2-test-valid-{t}-r00.npz'
    with np.load(op) as z:
        sid=z['all_station_id'].astype(str);la=z['all_lat'];lo=z['all_lon'];obs=z['all_obs_t2m_k']
    eligible=np.array([s in dev for s in sid])&np.isfinite(obs)&np.isfinite(la)&np.isfinite(lo)
    pool,query=feat.station_partition(sid[eligible],t,0);use=feat.nested_inputs(pool,t,0,1.,0)
    ix=np.array([np.where(sid==s)[0][0] for s in use]);coords=feat.coordinates(lat,lon,la[ix],lo[ix])
    for j,d in enumerate(['S_scale15_seed2026','S_seed2027','S_seed2028']):
        f=HIGH/d/'real_c100_r00/fields'/f'analysis-{t}.npy';a=np.load(f,allow_pickle=False)
        e=feat.sample_numpy(a,coords).astype(float)-obs[ix].astype(float)
        stats[j,ti]=[len(e),(e*e).sum()];checks+=1
    if ti%240==0:print(json.dumps(dict(completed=ti+1,total=len(times),elapsed=time.monotonic()-started)),flush=True)
np.savez_compressed(ROOT/'single15_input_stats.npz',times=times,stats=stats)
c.dump(ROOT/'SINGLE15_INPUT_QA.json',dict(status='PASS',times=len(times),fields=checks,records=int(stats[0,:,0].sum()),per_seed_RMSE=np.sqrt(stats[:,:,1].sum(axis=1)/stats[:,:,0].sum(axis=1)).tolist(),no_neural_inference=True))
print('COMPLETE',flush=True)
