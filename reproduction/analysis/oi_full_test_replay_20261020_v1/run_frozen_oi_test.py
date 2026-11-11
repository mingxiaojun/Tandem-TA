"""Frozen global OI replay, original baseline or independently validation-sealed setting.

Read-only source inputs. Preserve all prior results. Keep per-time n/sum(e)/sum|e|/SSE.
"""
import os,sys
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import csv,hashlib,json,io,time,math,importlib.util,argparse,ctypes
import numpy as np
from scipy.linalg import cho_factor,cho_solve
HERE=Path(__file__).resolve().parent
WS=HERE.parents[1]
PROJECT=Path(r'H:\TandemDA_ThreeBranch_4Fold')
BASE={'configuration':'original','horizontal_scale_km':43.,'vertical_scale_m':500.,'sigma_background_K':1.7266971575975143,'background_variance_K2':2.981483074055335,'sigma_observation_K':1.,'original_parameter_lock_sha256':'b17efd5b118ae0c5176810c303a546478e3d83caf111ce67c5925cb2bf4461c1'}
PILOT_DATES=('20250701','20251231','20260630')

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def readcsv(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def csvwrite(p,rows):
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def memory_bytes():
 class PMC(ctypes.Structure):
  _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(k,ctypes.c_size_t) for k in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage')]
 c=PMC();c.cb=ctypes.sizeof(c);ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
 ok=ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentProcess()),ctypes.byref(c),c.cb)
 return {'working_set_bytes':int(c.WorkingSetSize),'private_bytes':int(c.PrivateUsage),'peak_working_set_bytes':int(c.PeakWorkingSetSize),'api_success':bool(ok)}

def moments(e):
 e=np.asarray(e,np.float64);assert np.isfinite(e).all()
 return {'records':int(e.size),'signed_error_sum_K':float(e.sum()),'absolute_error_sum_K':float(np.abs(e).sum()),'sse_K2':float(np.square(e).sum())}
def metrics(rows):
 n=sum(r['records'] for r in rows);se=math.fsum(r['signed_error_sum_K'] for r in rows);ae=math.fsum(r['absolute_error_sum_K'] for r in rows);q=math.fsum(r['sse_K2'] for r in rows)
 return {'records':n,'signed_error_sum_K':se,'absolute_error_sum_K':ae,'sse_K2':q,'bias_K':se/n,'MAE_K':ae/n,'RMSE_K':math.sqrt(q/n)}

class Replay:
 def __init__(self,params):
  self.params=params;self.started=time.monotonic();self.timings={'load_seconds':0.,'solve_seconds':0.,'apply_seconds':0.,'score_seconds':0.}
  code=HERE/'source_code';code.mkdir(exist_ok=True)
  for name,source in [('oi_common.py',PROJECT/'oi/scripts/oi_common.py'),('reset_features.py',PROJECT/'reset_training_v1/tandem_reset/features.py')]:
   dst=code/name
   if dst.exists():assert dst.read_bytes()==source.read_bytes()
   else:dst.write_bytes(source.read_bytes())
  self.common=module('replay_original_oi_common',code/'oi_common.py');self.feat=module('replay_original_reset_features',code/'reset_features.py')
  assert sha(code/'oi_common.py')=='989ffd78b559fad60fafe814ca5e70b4e8fbac86635782221e3b188abe16f8b5'
  assert sha(code/'reset_features.py')=='0f00888e46596f54e8b44d1aa17b79e3f9e3d8966adca9dc1c8d24973a1ba3bd'
  rp=PROJECT/'reset_training_v1/protocol/stations/station_roles.csv';assert sha(rp)=='e427d77fbd98071c86655aac67dd9ab7ad5d3a36b2770a17a25ff9a50cb611e4'
  roles=readcsv(rp);dev=sorted([r for r in roles if r['role']=='development'],key=lambda r:r['station_id'])
  self.allowed={r['station_id'] for r in dev};self.held={r['station_id'] for r in roles if r['role']=='permanent_holdout'}
  assert len(self.allowed)==447 and len(self.held)==112 and not self.allowed&self.held
  self.ids=np.array([r['station_id'] for r in dev]);self.lookup={s:i for i,s in enumerate(self.ids)}
  self.la=np.array([float(r['lat']) for r in dev],np.float32);self.lo=np.array([float(r['lon']) for r in dev],np.float32)
  gp=PROJECT/'runs/threebranch4_run01/paper_analysis_v1/local_rtma_bridge_v1/paper_v12_recompute/server_package/inputs/geometry.npz';assert sha(gp)=='7a8d4ddebab53e2ba16a98e0cb6ced63efddc4dd4b88a4260e528fc8cc0e016b'
  with np.load(gp) as z:self.geo={k:z[k] for k in ('latitude','longitude','elevation_m','land')}
  self.lat=self.geo['latitude'];self.lon=self.geo['longitude'];self.shape=(534,701);self.land=self.geo['land'].astype(bool);assert int(self.land.sum())==346174
  self.idx,self.w=self.common.bilinear_stencil(self.lat,self.lon,self.la,self.lo)
  bd=HERE/f"bank_Lh{params['horizontal_scale_km']:g}_Lz{params['vertical_scale_m']:g}"
  self.bank_receipt=json.loads((bd/'BANK_RECEIPT.json').read_text(encoding='utf-8'))
  assert self.bank_receipt['contract']['Lh_km']==params['horizontal_scale_km'] and self.bank_receipt['contract']['Lz_m']==params['vertical_scale_m']
  bankpath=bd/'grid_station_correlation.npy';assert sha(bankpath)==self.bank_receipt['bank_sha256']
  if params['configuration']=='original':assert self.bank_receipt['original_bank_hash_matches']
  self.bank=np.load(bankpath,mmap_mode='r',allow_pickle=False);self.corr=np.load(bd/'station_correlation.npy',allow_pickle=False)
  with np.load(bd/'station_geometry.npz') as z:np.testing.assert_array_equal(self.ids,z['ids']);np.testing.assert_array_equal(self.idx,z['stencil_indices']);np.testing.assert_array_equal(self.w,z['stencil_weights'])
  mp=PROJECT/'runs/threebranch4_run01/backgrounds/hybrid/manifest_test.csv';rr=readcsv(mp);self.table={r['valid_time']:r for r in rr};self.times=sorted(self.table)
  assert len(self.times)==1460 and self.times[0]=='2025070100' and self.times[-1]=='2026063018'
  formal=PROJECT/'reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1/B_seed2026/real_c100_r00/station_predictions.csv'
  self.frames={}
  for r in readcsv(formal):self.frames.setdefault(r['valid_time'],[]).append(r)
  assert sum(len(g) for g in self.frames.values())==136290 and len({r['station_id'] for g in self.frames.values() for r in g})==111
  for t in self.frames:self.frames[t].sort(key=lambda r:r['station_id'])
  self.fixed_sources=[{'path':str(p),'sha256':sha(p)} for p in [rp,gp,mp,formal,code/'oi_common.py',code/'reset_features.py',Path(__file__)]]
 def mapped(self,s):
  pro='/online1/linxin_group/wangmingming/AI/TandemDA_ThreeBranch_4Fold/'
  dat='/online1/linxin_group/wangmingming/data/gfs_hrrr_t2m_dataset_common_grid_f012/'
  if s.startswith(pro):p=PROJECT/s[len(pro):]
  elif s.startswith(dat):p=PROJECT/'data/gfs_hrrr_t2m_dataset_common_grid_f012'/s[len(dat):]
  else:raise ValueError(s)
  assert p.is_file();return p
 def load(self,t):
  start=time.monotonic();r=self.table[t];op=PROJECT/f'runs/threebranch4_run01/stage2_rational_product_9ch/station_contract/samples/test/stage2-test-valid-{t}-r00.npz';payload=op.read_bytes()
  with np.load(io.BytesIO(payload),allow_pickle=False) as z:
   ids=z['all_station_id'].astype(str);assert len(ids)==len(set(ids));lat=z['all_lat'].astype(np.float32);lon=z['all_lon'].astype(np.float32);obs=z['all_obs_t2m_k'].astype(np.float32)
  keep=np.array([s in self.allowed for s in ids]) & np.isfinite(obs)&np.isfinite(lat)&np.isfinite(lon)
  did=ids[keep];dl=lat[keep];do=lon[keep];dv=obs[keep]
  pool,query=self.feat.station_partition(did,t,0);use=self.feat.nested_inputs(pool,t,0,1.,0)
  assert not set(use)&self.held;di={s:i for i,s in enumerate(did)};ii=np.array([di[s] for s in use]);active=np.array([self.lookup[s] for s in use])
  np.testing.assert_array_equal(dl[ii],self.la[active]);np.testing.assert_array_equal(do[ii],self.lo[active])
  fields=[];src=[]
  for key in ('corrected_t2m_npy','hrrr_t2m_npy'):
   p=self.mapped(r[key]);st=p.stat();b=p.read_bytes();assert (st.st_size,st.st_mtime_ns)==(p.stat().st_size,p.stat().st_mtime_ns)
   a=np.load(io.BytesIO(b),allow_pickle=False).astype(np.float32).reshape(self.shape);assert np.isfinite(a).all();fields.append(a)
   src.append({'kind':key,'path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'mtime_ns':st.st_mtime_ns})
  bg,ref=fields;fr=self.frames[t];ev={s:i for i,s in enumerate(ids) if s in self.held and np.isfinite(obs[i]) and np.isfinite(lat[i]) and np.isfinite(lon[i])}
  sid=[r['station_id'] for r in fr];qi=np.array([ev[s] for s in sid]);assert set(sid)<=self.held
  observed=obs[qi];np.testing.assert_array_equal(observed.astype(np.float64),np.array([float(r['observed_K']) for r in fr]))
  coords=self.feat.coordinates(self.lat,self.lon,lat[qi],lon[qi]);bgs=self.feat.sample_numpy(bg,coords)
  np.testing.assert_array_equal(bgs.astype(np.float64),np.array([float(r['background_K']) for r in fr]))
  d=dv[ii].astype(np.float64)-self.common.sample_stencil(bg,self.idx[active],self.w[active])
  self.timings['load_seconds']+=time.monotonic()-start
  return {'time':t,'bg':bg,'ref':ref,'active':active,'innovation':d,'coords':coords,'observed':observed,'station_ids':sid,'source':{'time':t,'observation_path':str(op),'observation_sha256':hashlib.sha256(payload).hexdigest(),'input_ids':use,'input_set_sha256':hashlib.sha256('\n'.join(use).encode()).hexdigest(),'input_records':len(use),'holdout_records':len(sid),'fields':src}}
 def solve(self,p):
  start=time.monotonic();a=p['active'];v=self.params['background_variance_K2'];ro=self.params['sigma_observation_K'];matrix=np.array(v*self.corr[np.ix_(a,a)],order='F',copy=True);matrix.flat[::len(a)+1]+=ro*ro
  factor=cho_factor(matrix,lower=True,overwrite_a=True,check_finite=False);alpha=cho_solve(factor,p['innovation'],check_finite=False)
  residual=float(abs((v*self.corr[np.ix_(a,a)]+ro*ro*np.eye(len(a)))@alpha-p['innovation']).max());assert residual<1e-8
  coef=np.zeros(447,np.float64);coef[a]=v*alpha;self.timings['solve_seconds']+=time.monotonic()-start
  return coef,residual
 def run(self,times,out,batch=12):
  out.mkdir(parents=True,exist_ok=False);rows=[];sources=[];field_hash=[];memory=[];elapsed0=time.monotonic();max_residual=0.
  for offset in range(0,len(times),batch):
   cases=[self.load(t) for t in times[offset:offset+batch]];cc=[]
   for case in cases:c,res=self.solve(case);cc.append(c);max_residual=max(max_residual,res)
   start=time.monotonic();increments=self.bank@np.stack(cc,axis=1);self.timings['apply_seconds']+=time.monotonic()-start
   start=time.monotonic()
   for j,p in enumerate(cases):
    analysis=(p['bg'].astype(np.float64)+increments[:,j].reshape(self.shape)).astype(np.float32)
    predicted=self.feat.sample_numpy(analysis,p['coords']);se=predicted.astype(np.float64)-p['observed'].astype(np.float64)
    error=analysis.astype(np.float64)-p['ref'].astype(np.float64)
    for population,e in [('GHCNh_holdout',se),('HRRR_full_grid',error),('HRRR_land',error[self.land])]:
     rows.append({'time':p['time'],'configuration':self.params['configuration'],'population':population,**moments(e)})
    sources.append(p['source']);field_hash.append({'time':p['time'],'analysis_float32_array_sha256':hashlib.sha256(analysis.tobytes()).hexdigest(),'increment_float64_array_sha256':hashlib.sha256(increments[:,j].reshape(self.shape).tobytes()).hexdigest()})
   self.timings['score_seconds']+=time.monotonic()-start
   mem=memory_bytes();memory.append(mem);assert mem['working_set_bytes']<6*1024**3,'Working set exceeds 6GiB guard'
   progress={'status':'running','completed_times':len(sources),'total_times':len(times),'elapsed_seconds':time.monotonic()-elapsed0,'timings_seconds':self.timings,'memory':mem,'parameters':self.params}
   dump(out/'PROGRESS.json',progress)
   print(json.dumps(progress,ensure_ascii=False),flush=True)
   del cases,increments
  csvwrite(out/'per_time_sufficient_statistics.csv',rows);dump(out/'source_manifest.json',sources);dump(out/'analysis_field_hashes.json',field_hash)
  days=[]
  for population in ('GHCNh_holdout','HRRR_full_grid','HRRR_land'):
   for date in sorted({r['time'][:8] for r in rows}):
    group=[r for r in rows if r['population']==population and r['time'][:8]==date]
    days.append({'date':date,'configuration':self.params['configuration'],'population':population,**metrics(group)})
  csvwrite(out/'per_day_sufficient_statistics.csv',days)
  summary={pop:metrics([r for r in rows if r['population']==pop]) for pop in ('GHCNh_holdout','HRRR_full_grid','HRRR_land')}
  result={'status':'complete','configuration':self.params['configuration'],'times':len(times),'parameters':self.params,'bias_sign':'analysis_minus_observation_or_HRRR_reference','summary':summary,'timings_seconds':self.timings,'elapsed_seconds':time.monotonic()-elapsed0,'max_solve_residual_K':max_residual,'memory_peak_observed_bytes':max(m['working_set_bytes'] for m in memory),'source_files':self.fixed_sources,'bank_receipt':self.bank_receipt,'per_time_file':str(out/'per_time_sufficient_statistics.csv'),'per_day_file':str(out/'per_day_sufficient_statistics.csv'),'source_manifest_sha256':sha(out/'source_manifest.json'),'full_fields_saved':False,'new_neural_model_inference':False,'original_results_modified':False}
  dump(out/'RESULTS.json',result);return result

def check_original(result,out):
 data=np.load(WS/'analysis_outputs/oi_provenance_20261020_v1/sources/fig04_accuracy/daily_bootstrap_statistics.npz',allow_pickle=False)
 f9=WS/'.review_tmp/chapter44_20261017/fig9_audit/verified_inputs'
 configs=json.loads((f9/'04_ACTUAL_CONFIGURATION_ORDER.json').read_text(encoding='utf-8'));stats=np.load(f9/'05_full_test_sufficient_statistics.npz',allow_pickle=False)
 ci=next(i for i,c in enumerate(configs) if c['model']=='Stage-1+OI' and c['coverage']==1.)
 oldtimes=stats['times'].astype(str).tolist();daily=readcsv(out/'per_day_sufficient_statistics.csv');per=readcsv(out/'per_time_sufficient_statistics.csv');checks=[]
 for r in daily:
  if r['population'] not in ('GHCNh_holdout','HRRR_full_grid'):continue
  di=0 if r['population']=='GHCNh_holdout' else 1;date=r['date'];ix=list(data['dates']).index(date[:4]+'-'+date[4:6]+'-'+date[6:8]);q=float(data['daily_oi_sse_k2'][di,:,ix].sum());n=int(data['daily_oi_count'][di,:,ix].sum());rm=math.sqrt(q/n)
  diff=abs(float(r['RMSE_K'])-rm);checks.append({'check':'original archived daily RMSE','population':r['population'],'date':date,'reference_RMSE_K':rm,'replayed_RMSE_K':float(r['RMSE_K']),'absolute_difference_K':diff,'records_match':int(r['records'])==n,'pass':diff<1e-7 and int(r['records'])==n})
 for r in per:
  if r['population']!='HRRR_land':continue
  ti=oldtimes.index(r['time']);q=float(stats['grid_sse'][ci,ti]);n=int(stats['grid_count'][ti]);rm=math.sqrt(q/n);diff=abs(math.sqrt(float(r['sse_K2'])/int(r['records']))-rm)
  checks.append({'check':'original archived per-time land RMSE','population':r['population'],'time':r['time'],'absolute_difference_K':diff,'records_match':int(r['records'])==n,'pass':diff<1e-7 and int(r['records'])==n})
 passed=all(c['pass'] for c in checks);receipt={'status':'PASS' if passed else 'FAIL','checks':checks,'max_archived_RMSE_difference_K':max(c['absolute_difference_K'] for c in checks),'bank_bitwise_original_match':result['bank_receipt']['original_bank_hash_matches'],'tolerance_RMSE_K':1e-7,'parameter_adjustment_on_test':False}
 dump(out/'ORIGINAL_ARCHIVE_CHECK.json',receipt);assert passed,receipt;return receipt

def main():
 a=argparse.ArgumentParser();a.add_argument('--phase',choices=('pilot','full'),required=True);a.add_argument('--parameter-lock',type=Path);a.add_argument('--selection-seal',type=Path);args=a.parse_args()
 params=BASE.copy()
 if args.parameter_lock:
  if not args.selection_seal:raise ValueError('Adapted test needs independent selection seal')
  lock=json.loads(args.parameter_lock.read_text(encoding='utf-8'));seal=json.loads(args.selection_seal.read_text(encoding='utf-8'))
  assert seal['selected_parameters_sha256']==sha(args.parameter_lock) and seal['selection_split']=='val' and seal['test_used_for_selection'] is False
  params={'configuration':'adapted',**{k:lock[k] for k in ('horizontal_scale_km','vertical_scale_m','sigma_background_K','background_variance_K2','sigma_observation_K')},'selected_parameter_lock_sha256':sha(args.parameter_lock),'selection_seal_sha256':sha(args.selection_seal)}
 if args.phase=='full' and params['configuration']=='original':
  assert json.loads((HERE/'original_pilot/ORIGINAL_ARCHIVE_CHECK.json').read_text(encoding='utf-8'))['status']=='PASS'
 replay=Replay(params)
 times=[t for t in replay.times if t[:8] in PILOT_DATES] if args.phase=='pilot' else replay.times
 if args.phase=='pilot':assert len(times)==12
 out=HERE/f"{params['configuration']}_{args.phase}"
 protocol={'phase':args.phase,'parameters':params,'pilot_dates':list(PILOT_DATES),'pilot_date_selection':'first test date, December31, last test date, declared before replay','full_domain':True,'land_scored_separately':True,'input':'exact reset development r00 70percent candidate pool at100percentcoverage','evaluation':'same permanent-holdout records as frozen Bseed2026;112fixed111effective','test_parameter_selection':False,'field_rounding':'float32(BG_float64+increment_float64), then reset float32 bilinear sampling','covariance':'original spherical-chord/grid-elevation Gaussian; exact grid CHt and HCHt; all active inputs; no truncation/jitter/lapse correction','baseline_sigma_strictly_locked':True,'max_working_set_bytes':6*1024**3,'blas_thread_environment':2,'no_full_test_field_save':True}
 protocolpath=HERE/f"{params['configuration']}_{args.phase}_PROTOCOL.json"
 if protocolpath.exists():assert json.loads(protocolpath.read_text(encoding='utf-8'))==protocol
 else:dump(protocolpath,protocol)
 result=replay.run(times,out)
 if params['configuration']=='original':
  receipt=check_original(result,out);result['original_archive_check']=receipt['status'];dump(out/'RESULTS.json',result)
 if args.phase=='pilot':
  estimate=result['elapsed_seconds']/12*1460;dump(out/'RUNTIME_ESTIMATE.json',{'full_1460_estimated_seconds':estimate,'requires_parent_review_if_above_one_hour':estimate>3600,'pilot_times':12,'pilot_seconds':result['elapsed_seconds']})
  print(json.dumps({'status':'pilot_complete','seconds':result['elapsed_seconds'],'full_estimated_seconds':estimate,'summary':result['summary']},ensure_ascii=False),flush=True)
 else:print(json.dumps({'status':'full_complete','seconds':result['elapsed_seconds'],'summary':result['summary']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
