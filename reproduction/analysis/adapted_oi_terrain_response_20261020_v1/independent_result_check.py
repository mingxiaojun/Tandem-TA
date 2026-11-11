"""Separate array/statistics audit, without importing the computing implementation."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import json,hashlib,sys,platform
import numpy as np
import pandas as pd
import scipy
HERE=Path(__file__).resolve().parent
WS=HERE.parents[1]
FIG=Path('H:/TandemDA_ThreeBranch_4Fold/workbench/paper_figures_20261015_v16/fig07_single_source')
MULTI=Path('H:/TandemDA_ThreeBranch_4Fold/reset_runs/full_domain_propagation_validation_20261013_v1')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def check(a,b,tol=1e-12):
 d=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
 assert d<=tol,(d,tol)
 return d
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
g7=read(HERE/'FIGURE7_RESULTS.json');ms=read(HERE/'MULTISOURCE_RESULTS.json')
with np.load(HERE/'figure7_oi_responses.npz') as z:
 a={k:z[k] for k in z.files}
with np.load(FIG/'inference_request.npz') as z:
 np.testing.assert_array_equal(a['valid_times'],np.array(read(FIG/'REQUEST_FROZEN.json')['valid_times']));source_node=z['source_node_yx']
 shapes={k:list(a[k].shape) for k in ('G_display','G_receiver','G_source','G_crop')}
 assert shapes=={'G_display':[72,2,61],'G_receiver':[72,2,4],'G_source':[72],'G_crop':[72,45,64]}
 sy,sx=z['source_node_yx']-[z['map_y'][0],z['map_x'][0]]
 np.testing.assert_array_equal(a['G_source'],a['G_crop'][:,sy,sx])
 yy=z['receiver_y']-z['map_y'][0];xx=z['receiver_x']-z['map_x'][0]
 np.testing.assert_array_equal(a['G_receiver'],a['G_crop'][:,yy,xx])
 assert (a['G_source']>.05).all()
D=(np.mean(a['G_receiver'][:,0],axis=1)-np.mean(a['G_receiver'][:,1],axis=1))/a['G_source']
check(D,a['D'],0)
with np.load(FIG/'figure07_plot_data.npz') as z:nn=z['contrast_per_time'].copy()
days=(pd.to_datetime(a['valid_times'],format='%Y%m%d%H')-pd.Timestamp('2025-07-01')).days.to_numpy()
rng=np.random.default_rng(20261014)
starts=rng.integers(0,365,size=(5000,53))
dates=((starts[:,:,None]+np.arange(7))%365).reshape(5000,-1)[:,:365]
weights=np.array([np.bincount(row,minlength=365) for row in dates])
sw=rng.multinomial(24,np.full(24,1/24),size=5000)
fw=weights[:,days].astype(float);fw/=fw.sum(1,keepdims=True)
ci_error=check(np.quantile(fw@D,[.025,.975]),g7['D_time95'])
modelnames=('TandemDA','NoTerrain','Single15','Single15-NoTerrain')
for i,m in enumerate(modelnames):
 p=g7['pairwise_D'][m+'_minus_AdaptedOI']
 check(np.mean(nn[i]-D),p['mean'])
 ci_error=max(ci_error,check(np.quantile(fw@(nn[i]-D),[.025,.975]),p['paired_time95']))
pairs=pd.read_csv(HERE/'ridge_paired_responses_with_oi.csv',dtype={'source_id':str,'pair_anchor_date':str},float_precision='round_trip')
original=pd.read_csv(MULTI/'paired_responses_all_seeds.csv',dtype={'source_id':str,'pair_anchor_date':str},float_precision='round_trip')
original=original[original.factor=='ridge'].reset_index(drop=True)
pd.testing.assert_frame_equal(original,pairs[original.columns],check_exact=True)
nodes={}
for p in sorted((HERE/'multisource_job_responses').glob('job_*.npz')):
 with np.load(p) as z:
  jid=int(z['job_id']);g=(z['Ta_plus'].astype(np.float64)-z['Ta_minus'].astype(np.float64))/2
  np.testing.assert_array_equal(g,z['G'])
  nodes[jid]=g
assert len(nodes)==990
for r in pairs.itertuples(index=False):
 assert r.G_low_OI==nodes[int(r.job_low)][int(r.receiver_low)]
 assert r.G_high_OI==nodes[int(r.job_high)][int(r.receiver_high)]
 assert r.delta_G_OI==r.G_high_OI-r.G_low_OI
roster=pd.read_csv(MULTI/'selected_sources.csv',dtype={'station_id':str});ids=roster.station_id.tolist()
models=['AdaptedOI','OI_analytic',*modelnames]
values=np.column_stack([pairs.delta_G_OI,pairs.delta_G_OI_analytic]+[pairs[[f'delta_G_{m}_{s}' for s in (2026,2027,2028)]].mean(1) for m in ('B','D','S','F')])
count=np.zeros((24,365));sums=np.zeros((24,365,6))
for i,(r,v) in enumerate(zip(pairs.itertuples(index=False),values)):
 j=ids.index(r.source_id);d=int(r.calendar_index);count[j,d]+=1;sums[j,d]+=v
totals=count.sum(1);present=totals>0
sv=np.sum(sums,axis=1)[present]/totals[present,None]
assert int(present.sum())==23
means=sv.mean(0)
den=weights@count.T
temporal_sum=np.stack([weights@sums[:,:,im].T for im in range(6)],axis=2)
temp=np.nanmean(np.divide(temporal_sum,den[:,:,None],out=np.full_like(temporal_sum,np.nan),where=den[:,:,None]>0),axis=1)
spatial=(sw[:,present]@sv)/sw[:,present].sum(1)[:,None]
stat_error=0
for i,m in enumerate(models):
 reported=next(r for r in ms['rows'] if r['comparison']==m)
 stat_error=max(stat_error,check(means[i],reported['mean_high_minus_low']))
 stat_error=max(stat_error,check(np.quantile(temp[:,i],[.025,.975]),[reported['time95_lower'],reported['time95_upper']]))
 stat_error=max(stat_error,check(np.quantile(spatial[:,i],[.025,.975]),[reported['source95_lower'],reported['source95_upper']]))
for i,m in enumerate(modelnames,2):
 reported=next(r for r in ms['rows'] if r['comparison']==m+'_minus_AdaptedOI')
 stat_error=max(stat_error,check(means[i]-means[0],reported['mean_high_minus_low']))
 stat_error=max(stat_error,check(np.quantile(temp[:,i]-temp[:,0],[.025,.975]),[reported['time95_lower'],reported['time95_upper']]))
 stat_error=max(stat_error,check(np.quantile(spatial[:,i]-spatial[:,0],[.025,.975]),[reported['source95_lower'],reported['source95_upper']]))
old=pd.read_csv(WS/'analysis_outputs/terrain_multisource_20261020_v1/model_effects_time_and_source_intervals.csv')
for i,m in enumerate(('B','D','S','F'),2):
 r=old[(old.scope=='direction_balanced')&(old.factor=='ridge')&(old.model==m)].iloc[0]
 stat_error=max(stat_error,check(means[i],r.theta),check(np.quantile(temp[:,i],[.025,.975]),[r.time95_lower,r.time95_upper]),check(np.quantile(spatial[:,i],[.025,.975]),[r.source95_lower,r.source95_upper]))
pilots=g7['production_pm1_pilot_checks']+ms['production_pm1_pilot_checks'];assert len(pilots)==6
assert all(p['pass'] and p['gain_fast_vs_complete_production_finite_difference_max_abs']==0 and p['query_finite_difference_vs_complete_production_max_abs']==0 for p in pilots)
qa={'status':'PASS','figure7_shapes':shapes,'source_node_yx':source_node.tolist(),'same72_time_support':True,
 'source_response_positive_all72':True,'source_response_above005_all72':True,'figure7_D_and_intervals_max_abs_difference':ci_error,
 'ridge_pairs_unchanged':len(pairs),'all_original_neural_records_byte_value_exact':True,'ridge_job_response_arrays_checked':len(nodes),
 'ridge_statistics_and_original_neural_reproduction_max_abs_difference':stat_error,
 'independent_complete_global_pm1_pilot_cases':6,'all_pilot_finite_differences_bit_exact':True,
 'no_parameter_search_no_training_no_neural_inference':True,'python':sys.version,'executable':sys.executable,
 'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'platform':platform.platform(),
 'file_hashes':{p.name:sha(p) for p in [HERE/'figure7_oi_responses.npz',HERE/'ridge_paired_responses_with_oi.csv',HERE/'ridge_model_and_oi_contrasts.csv',HERE/'compute_adapted_oi_terrain.py',Path(__file__)]}}
dump(HERE/'INDEPENDENT_RESULT_CHECK.json',qa)
print(json.dumps(qa,ensure_ascii=False,indent=2))
