"""Frozen exact global OI terrain response. All source material is read-only."""
import os,sys
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
 os.environ[k]='2'
from pathlib import Path
import csv,json,hashlib,importlib.util,time,argparse
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve

HERE=Path(__file__).resolve().parent
WS=HERE.parents[1]
P=Path('H:/TandemDA_ThreeBranch_4Fold')
F=P/'workbench/paper_figures_20261015_v16/fig07_single_source'
M=P/'reset_runs/full_domain_propagation_validation_20261013_v1'
REPLAY=WS/'analysis_outputs/oi_full_test_replay_20261020_v1'
PARAM=WS/'analysis_outputs/oi_adaptation_20261020_v1/selected_parameters.json'
BANK=REPLAY/'bank_Lh100_Lz500'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def csvread(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def qstats(v):
 v=np.asarray(v,float)
 return {'n':int(v.size),'mean':float(v.mean()),'median':float(np.median(v)),
         'q25':float(np.quantile(v,.25)),'q75':float(np.quantile(v,.75)),
         'minimum':float(v.min()),'maximum':float(v.max()),'n_positive':int((v>0).sum())}
def date_weights():
 rng=np.random.default_rng(20261014)
 starts=rng.integers(0,365,size=(5000,53))
 draws=((starts[:,:,None]+np.arange(7))%365).reshape(5000,-1)[:,:365]
 weights=np.zeros((5000,365))
 np.add.at(weights,(np.repeat(np.arange(5000),365),draws.ravel()),1)
 source_weights=rng.multinomial(24,np.full(24,1/24),size=5000)
 return weights,source_weights

class Operator:
 def __init__(self):
  self.params=read(PARAM)
  assert self.params['horizontal_scale_km']==100 and self.params['vertical_scale_m']==500
  assert self.params['sigma_observation_K']==1.5 and self.params['sigma_background_K']==1.3118487202247353
  self.vb=self.params['background_variance_K2'];self.ro=1.5
  self.common=module('terrain_oi_common',REPLAY/'source_code/oi_common.py')
  self.feat=module('terrain_reset_features',REPLAY/'source_code/reset_features.py')
  roles=csvread(P/'reset_training_v1/protocol/stations/station_roles.csv')
  dev=sorted([r for r in roles if r['role']=='development'],key=lambda r:r['station_id'])
  self.ids=np.array([r['station_id'] for r in dev]);self.lookup={s:i for i,s in enumerate(self.ids)}
  self.held={r['station_id'] for r in roles if r['role']=='permanent_holdout'}
  self.la=np.array([float(r['lat']) for r in dev],np.float32)
  self.lo=np.array([float(r['lon']) for r in dev],np.float32)
  self.allowed=set(self.ids);assert len(self.ids)==447 and not self.allowed&self.held
  self.receipt=read(BANK/'BANK_RECEIPT.json')
  assert sha(BANK/'grid_station_correlation.npy')==self.receipt['bank_sha256']
  assert sha(BANK/'station_correlation.npy')==self.receipt['corr_sha256']
  assert sha(BANK/'station_geometry.npz')==self.receipt['geometry_arrays_sha256']
  self.bank=np.load(BANK/'grid_station_correlation.npy',mmap_mode='r')
  self.corr=np.load(BANK/'station_correlation.npy')
  with np.load(BANK/'station_geometry.npz') as z:
   np.testing.assert_array_equal(z['ids'],self.ids)
   self.idx=z['stencil_indices'];self.w=z['stencil_weights']
  gp=P/'runs/threebranch4_run01/paper_analysis_v1/local_rtma_bridge_v1/paper_v12_recompute/server_package/inputs/geometry.npz'
  assert sha(gp)==self.receipt['contract']['geometry_sha256']
  with np.load(gp) as z:self.lat=z['latitude'];self.lon=z['longitude'];self.elevation=z['elevation_m']
  i,w=self.common.bilinear_stencil(self.lat,self.lon,self.la,self.lo)
  np.testing.assert_array_equal(i,self.idx);np.testing.assert_array_equal(w,self.w)
  self.shape=(534,701)
  self.table={r['valid_time']:r for r in csvread(P/'runs/threebranch4_run01/backgrounds/hybrid/manifest_test.csv')}
  self.source_records=[]
  self.file_inputs={str(p):sha(p) for p in [PARAM,BANK/'BANK_RECEIPT.json',REPLAY/'source_code/oi_common.py',REPLAY/'source_code/reset_features.py',gp,
     P/'reset_training_v1/protocol/stations/station_roles.csv',F/'REQUEST_FROZEN.json',F/'inference_request.npz',F/'figure07_plot_data.npz',M/'paired_responses_all_seeds.csv',M/'source_time_design.csv',M/'STATISTICS_CONTRACT.json',HERE/'APPROVED_PROTOCOL.md',Path(__file__)]}
 def mapped(self,p):
  prefix='/online1/linxin_group/wangmingming/AI/TandemDA_ThreeBranch_4Fold/'
  assert p.startswith(prefix)
  return P/p[len(prefix):]
 def load(self,t,check_cache=False):
  p=P/f'runs/threebranch4_run01/stage2_rational_product_9ch/station_contract/samples/test/stage2-test-valid-{t}-r00.npz'
  with np.load(p) as z:
   ids=z['all_station_id'].astype(str);lat=z['all_lat'].astype(np.float32);lon=z['all_lon'].astype(np.float32);obs=z['all_obs_t2m_k'].astype(np.float32)
  keep=np.array([s in self.allowed for s in ids]) & np.isfinite(obs)&np.isfinite(lat)&np.isfinite(lon)
  did=ids[keep];dl=lat[keep];do=lon[keep];dv=obs[keep]
  pool,query=self.feat.station_partition(did,t,0);inputs=self.feat.nested_inputs(pool,t,0,1.,0)
  assert not set(inputs)&self.held
  li={s:i for i,s in enumerate(did)};ii=np.array([li[s] for s in inputs]);active=np.array([self.lookup[s] for s in inputs])
  np.testing.assert_array_equal(dl[ii],self.la[active]);np.testing.assert_array_equal(do[ii],self.lo[active])
  bgpath=self.mapped(self.table[t]['corrected_t2m_npy']);bg=np.load(bgpath).astype(np.float32).reshape(self.shape)
  input_sha=hashlib.sha256('\n'.join(inputs).encode()).hexdigest()
  if check_cache:
   cache=M/'base_cache'/f'{t}.npz'
   with np.load(cache) as z:
    np.testing.assert_array_equal(z['input_ids'].astype(str),np.array(inputs))
    np.testing.assert_array_equal(z['input_lat'],dl[ii]);np.testing.assert_array_equal(z['input_lon'],do[ii]);np.testing.assert_array_equal(z['input_obs'],dv[ii])
    np.testing.assert_array_equal(z['background'],bg)
  d=dv[ii].astype(np.float64)-self.common.sample_stencil(bg,self.idx[active],self.w[active])
  A=self.vb*self.corr[np.ix_(active,active)]+self.ro**2*np.eye(len(active))
  factor=cho_factor(A,lower=True,check_finite=True)
  alpha=cho_solve(factor,d)
  residual=float(abs(A@alpha-d).max());assert residual<1e-8
  rec={'valid_time':t,'active_input_count':len(active),'input_sha256':input_sha,'background_array_sha256':ah(bg),'observation_contract_sha256':sha(p),'background_file_sha256':sha(bgpath),'cache_verified':check_cache}
  self.source_records.append(rec)
  return {'time':t,'bg':bg,'active':active,'inputs':inputs,'d':d,'factor':factor,'alpha':alpha,'matrix':A,'record':rec}
 def column(self,case,sid):
  assert sid in case['inputs']
  source=case['inputs'].index(sid);e=np.zeros(len(case['active']));e[source]=1
  z=cho_solve(case['factor'],e)
  coef=np.zeros(447);gaincoef=np.zeros(447)
  coef[case['active']]=self.vb*case['alpha'];gaincoef[case['active']]=self.vb*z
  assert float(abs(case['matrix']@z-e).max())<1e-10
  return coef,gaincoef,source
 def predict_nodes(self,case,sid,nodes):
  nodes=np.asarray(nodes,np.int64)
  coef,gaincoef,source=self.column(case,sid)
  bank=np.asarray(self.bank[nodes]);base=case['bg'].reshape(-1)[nodes].astype(np.float64)+bank@coef;gain=bank@gaincoef
  plus=(base+gain).astype(np.float32);minus=(base-gain).astype(np.float32)
  finite=(plus.astype(np.float64)-minus.astype(np.float64))/2
  return {'G':finite,'G_analytic':gain,'base_unrounded':base,'Ta_plus':plus,'Ta_minus':minus}
 def pilot(self,case,sid,nodes,label):
  coef,gaincoef,source=self.column(case,sid)
  e=np.zeros(len(case['active']));e[source]=1
  independent=[];residual=[]
  for sign in (-1,1):
   d=case['d']+sign*e;alpha=cho_solve(case['factor'],d)
   cc=np.zeros(447);cc[case['active']]=self.vb*alpha
   increment=self.bank@cc
   prediction=(case['bg'].astype(np.float64).reshape(-1)+increment).astype(np.float32)
   independent.append(prediction)
   residual.append(float(abs(case['matrix']@alpha-d).max()))
  direct=(independent[1].astype(np.float64)-independent[0].astype(np.float64))/2
  gain=self.bank@gaincoef;base=case['bg'].astype(np.float64).reshape(-1)+self.bank@coef
  fast=((base+gain).astype(np.float32).astype(np.float64)-(base-gain).astype(np.float32).astype(np.float64))/2
  node=self.predict_nodes(case,sid,nodes)
  full_diff=float(abs(fast-direct).max());node_diff=float(abs(node['G']-direct[nodes]).max())
  assert full_diff<=3.1e-5 and node_diff<=3.1e-5,(label,full_diff,node_diff)
  result={'label':label,'valid_time':case['time'],'source_id':sid,'full_grid_cells':len(direct),'all_active_observations':len(case['active']),
   'independent_pm1_solver_max_residual':max(residual),'gain_fast_vs_complete_production_finite_difference_max_abs':full_diff,
   'query_finite_difference_vs_complete_production_max_abs':node_diff,
   'analytic_vs_production_finite_difference_max_abs':float(abs(gain-direct).max()),
   'analytic_vs_production_finite_difference_RMS':float(np.sqrt(np.mean((gain-direct)**2))),
   'complete_minus_analysis_sha256':ah(independent[0]),'complete_plus_analysis_sha256':ah(independent[1]),'pass':True}
  return result

def figure7(op):
 started=time.monotonic();request=read(F/'REQUEST_FROZEN.json');times=request['valid_times'];sid=request['source_id']
 with np.load(F/'inference_request.npz') as z:
  g={k:z[k] for k in z.files if k!='valid_times'}
 sy,sx=g['source_node_yx'];assert [int(sy),int(sx)]==[430,263]
 requests={'crop':g['map_y'][:,None]*701+g['map_x'][None,:],
  'source':np.array(sy*701+sx),'receiver':g['receiver_y']*701+g['receiver_x'],
  'native':g['profile_native_y']*701+g['profile_native_x']}
 for corner in ('00','10','01','11'):
  yy=g['display_y'+corner[0]];xx=g['display_x'+corner[1]]
  requests['display'+corner]=yy*701+xx
 nodes=np.unique(np.concatenate([v.ravel() for v in requests.values()]))
 maps={k:np.searchsorted(nodes,v) for k,v in requests.items()}
 data={k:[] for k in ('G_crop','G_source','G_receiver','G_native','G_display','G_crop_analytic','G_source_analytic','G_receiver_analytic','G_native_analytic','G_display_analytic')}
 pilots=[];rounding=[]
 for it,t in enumerate(times):
  case=op.load(t)
  receipt=read(F/'responses'/f'{t}.json')
  assert receipt['input_sha256']==case['record']['input_sha256']
  assert receipt['background_sha256']==case['record']['background_array_sha256']
  assert receipt['station_source_sha256']==case['record']['observation_contract_sha256']
  if it in (0,len(times)//2,len(times)-1):pilots.append(op.pilot(case,sid,nodes,f'figure7_index{it}'))
  out=op.predict_nodes(case,sid,nodes)
  for analytic,key in [(False,'G'),(True,'G_analytic')]:
   ar=out[key];suffix='_analytic' if analytic else ''
   for k in ('crop','source','receiver','native'):data['G_'+k+suffix].append(ar[maps[k]])
   # Match original figure7 display: finite difference field is float32,
   # bilinear weights float64, then display is stored in float32.
   if not analytic:ar=ar.astype(np.float32)
   wy=g['display_wy'];wx=g['display_wx']
   disp=ar[maps['display00']]*(1-wy)*(1-wx)+ar[maps['display10']]*wy*(1-wx)+ar[maps['display01']]*(1-wy)*wx+ar[maps['display11']]*wy*wx
   data['G_display'+suffix].append(disp if analytic else disp.astype(np.float32))
  rounding.append(float(abs(out['G']-out['G_analytic']).max()))
  if it%12==0:print(json.dumps({'phase':'figure7','done':it+1,'total':72,'seconds':time.monotonic()-started}),flush=True)
 data={k:np.stack(v) for k,v in data.items()}
 assert abs(data['G_source']).min()>=.05
 D=(data['G_receiver'][:,0].mean(1)-data['G_receiver'][:,1].mean(1))/data['G_source']
 D_analytic=(data['G_receiver_analytic'][:,0].mean(1)-data['G_receiver_analytic'][:,1].mean(1))/data['G_source_analytic']
 data.update(valid_times=np.array(times),D=D,D_analytic=D_analytic)
 np.savez_compressed(HERE/'figure7_oi_responses.npz',**data)
 with np.load(F/'figure07_plot_data.npz') as z:
  neural=z['contrast_per_time'].copy();np.testing.assert_array_equal(z['valid_times'],np.array(times));assert z['common_time_mask'].all()
 weights,_=date_weights();days=(pd.to_datetime(times,format='%Y%m%d%H')-pd.Timestamp('2025-07-01')).days.to_numpy();w=weights[:,days];w/=w.sum(1)[:,None]
 db=w@D;differences={}
 for i,m in enumerate(('TandemDA','NoTerrain','Single15','Single15-NoTerrain')):
  value=neural[i]-D;bt=w@value
  differences[m+'_minus_AdaptedOI']={'mean':float(value.mean()),'paired_time95':np.quantile(bt,[.025,.975]).tolist()}
 pd.DataFrame({'valid_time':times,'D_AdaptedOI':D,'D_AdaptedOI_analytic':D_analytic,**{f'D_{m}':neural[i] for i,m in enumerate(('TandemDA','NoTerrain','Single15','Single15-NoTerrain'))}}).to_csv(HERE/'figure7_D_per_time.csv',index=False)
 result={'status':'PASS_COMPLETE','operator':'adapted OI, deterministic, scored once','times':72,'source':'USW00094182','source_node_yx':[430,263],
  'D':qstats(D),'D_time95':np.quantile(db,[.025,.975]).tolist(),'pairwise_D':differences,
  'source_response_minimum':float(data['G_source'].min()),'source_response_maximum':float(data['G_source'].max()),
  'analytic_vs_finite_difference_max_abs_at_requested_nodes':max(rounding),
  'D_analytic_max_abs_difference':float(abs(D-D_analytic).max()),
  'seconds':time.monotonic()-started,'common_time_support_unchanged':True,'production_pm1_pilot_checks':pilots,
  'data_path':str(HERE/'figure7_oi_responses.npz'),'data_sha256':sha(HERE/'figure7_oi_responses.npz'),
  'interval':'5000 paired circular 7-calendar-day bootstrap; original 365-day support, seed20261014, pointwise descriptive'}
 dump(HERE/'FIGURE7_RESULTS.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
 return result

def multisource(op):
 started=time.monotonic()
 pairs=pd.read_csv(M/'paired_responses_all_seeds.csv',dtype={'source_id':str,'pair_anchor_date':str},float_precision='round_trip')
 pairs=pairs[pairs.factor=='ridge'].copy();assert len(pairs)==3137 and pairs.source_id.nunique()==23
 design=pd.read_csv(M/'source_time_design.csv',dtype={'source_id':str,'valid_time':str});design['job_id']=np.arange(len(design))
 byjob={int(r.job_id):r for r in design.itertuples(index=False)}
 jobs=sorted(set(pairs.job_low)|set(pairs.job_high));assert len(jobs)==990
 geos={sid:{k:z[k] for k in ('y','x')} for sid in pairs.source_id.unique() for z in [np.load(M/'geometry'/f'{sid}.npz')]}
 results={};pilots=[];rounding=[];records=[]
 (HERE/'multisource_job_responses').mkdir(exist_ok=True)
 jobframe=design[design.job_id.isin(jobs)]
 pilots_ids={jobs[0],jobs[len(jobs)//2],jobs[-1]}
 for it,(t,group) in enumerate(jobframe.groupby('valid_time',sort=True)):
  case=op.load(t,check_cache=True)
  for row in group.itertuples(index=False):
   jid=int(row.job_id);sid=row.source_id;g=geos[sid];nodes=g['y']*701+g['x']
   if jid in pilots_ids:pilots.append(op.pilot(case,sid,nodes,f'ridge_job{jid}'))
   out=op.predict_nodes(case,sid,nodes);results[jid]=out
   np.savez_compressed(HERE/'multisource_job_responses'/f'job_{jid:04d}.npz',job_id=np.array(jid),source_id=np.array(sid),valid_time=np.array(t),native_y=g['y'],native_x=g['x'],**out)
   rounding.append(float(abs(out['G']-out['G_analytic']).max()))
   records.append({'job_id':jid,'source_id':sid,'valid_time':t,'receiver_count':len(nodes),'source_input_set_sha256':case['record']['input_sha256']})
  if it%12==0:print(json.dumps({'phase':'multisource','times':it+1,'jobs':len(results),'total_jobs':990,'seconds':time.monotonic()-started}),flush=True)
 for name,key in [('OI','G'),('OI_analytic','G_analytic')]:
  low=np.array([results[int(r.job_low)][key][int(r.receiver_low)] for r in pairs.itertuples(index=False)])
  high=np.array([results[int(r.job_high)][key][int(r.receiver_high)] for r in pairs.itertuples(index=False)])
  pairs['G_low_'+name]=low;pairs['G_high_'+name]=high;pairs['delta_G_'+name]=high-low
 pairs.to_csv(HERE/'ridge_paired_responses_with_oi.csv',index=False)
 pd.DataFrame(records).to_csv(HERE/'multisource_job_manifest.csv',index=False)
 # Preserve original 24-source identities and the original bootstrap RNG order.
 roster=pd.read_csv(M/'selected_sources.csv',dtype={'station_id':str});source_ids=roster.station_id.tolist();assert len(source_ids)==24
 sindex={s:i for i,s in enumerate(source_ids)};si=np.array([sindex[s] for s in pairs.source_id]);di=pairs.calendar_index.to_numpy(int)
 nn_models=('B','D','S','F');models=['AdaptedOI','OI_analytic','TandemDA','NoTerrain','Single15','Single15-NoTerrain']
 values=np.column_stack([pairs.delta_G_OI,pairs.delta_G_OI_analytic]+[pairs[[f'delta_G_{m}_{s}' for s in (2026,2027,2028)]].mean(1) for m in nn_models])
 count=np.zeros((24,365));sums=np.zeros((24,365,len(models)))
 np.add.at(count,(si,di),1);np.add.at(sums,(si,di),values)
 totals=count.sum(1);present=totals>0;sv=sums.sum(1)[present]/totals[present,None]
 weights,sw=date_weights();den=weights@count.T
 num=(weights@sums.transpose(1,0,2).reshape(365,-1)).reshape(5000,24,len(models))
 mean_source=np.divide(num,den[:,:,None],out=np.full_like(num,np.nan),where=den[:,:,None]>0)
 temporal=np.nanmean(mean_source,axis=1)
 source_num=sw[:,present]@sv;source_den=sw[:,present].sum(1)[:,None];assert (source_den>0).all()
 spatial=source_num/source_den
 pd.DataFrame({'source_id':np.array(source_ids)[present],'pairs':totals[present].astype(int),**{m:sv[:,i] for i,m in enumerate(models)}}).to_csv(HERE/'ridge_source_effects_with_oi.csv',index=False)
 rows=[]
 for i,m in enumerate(models):
  rows.append({'comparison':m,'mean_high_minus_low':float(sv[:,i].mean()),'time95_lower':float(np.quantile(temporal[:,i],.025)),
   'time95_upper':float(np.quantile(temporal[:,i],.975)),'source95_lower':float(np.quantile(spatial[:,i],.025)),
   'source95_upper':float(np.quantile(spatial[:,i],.975)),'sources_negative':int((sv[:,i]<0).sum()),'supported_sources':23})
 for i,m in enumerate(models[2:],2):
  tv=temporal[:,i]-temporal[:,0];sp=spatial[:,i]-spatial[:,0];source_diff=sv[:,i]-sv[:,0]
  rows.append({'comparison':m+'_minus_AdaptedOI','mean_high_minus_low':float(source_diff.mean()),'time95_lower':float(np.quantile(tv,.025)),
   'time95_upper':float(np.quantile(tv,.975)),'source95_lower':float(np.quantile(sp,.025)),
   'source95_upper':float(np.quantile(sp,.975)),'sources_negative':int((source_diff<0).sum()),'supported_sources':23})
 pd.DataFrame(rows).to_csv(HERE/'ridge_model_and_oi_contrasts.csv',index=False)
 np.savez_compressed(HERE/'ridge_bootstrap_distributions.npz',models=np.array(models),temporal=temporal,source=spatial,source_effects=sv,source_ids=np.array(source_ids)[present])
 result={'status':'PASS_COMPLETE','ridge_pairs':3137,'source_times':len(jobs),'sources':23,'original_design_sources':24,
  'dates':int(pairs.pair_anchor_date.nunique()),'unique_native_receiver_pairs':len(pairs.drop_duplicates(['source_id','receiver_low','receiver_high'])),
  'all_active_r00_c100_observations_in_every_solve':True,'cache_exact_production_comparison':True,
  'aggregation':'pair records averaged within source; equal average of 23 supported source means; neural model three seeds averaged within each matched record',
  'intervals':'5000 paired 7-calendar-day time bootstrap; separate original24-source identity bootstrap renormalized over23supported sources; descriptive pointwise',
  'rows':rows,'analytic_vs_finite_difference_max_abs_at_requested_nodes':max(rounding),'production_pm1_pilot_checks':pilots,
  'seconds':time.monotonic()-started,'pair_file_sha256':sha(HERE/'ridge_paired_responses_with_oi.csv')}
 dump(HERE/'MULTISOURCE_RESULTS.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--part',choices=['figure7','multisource','all'],default='all');args=p.parse_args()
 op=Operator();result={}
 if args.part in ('figure7','all'):result['figure7']=figure7(op)
 if args.part in ('multisource','all'):result['multisource']=multisource(op)
 dump(HERE/'SOURCE_MANIFEST.json',{'files':op.file_inputs,'cases':op.source_records,'parameter_search':False,'neural_inference':False,'original_files_modified':False})
 dump(HERE/'RESULTS.json',result)

if __name__=='__main__':main()
