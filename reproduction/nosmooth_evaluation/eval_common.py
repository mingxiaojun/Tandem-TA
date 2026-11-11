"""Frozen scientific comparison; writes only inside this new evaluation folder."""
import os,sys,json,csv,hashlib,uuid,time,importlib.util,importlib,math,types
from pathlib import Path
sys.dont_write_bytecode=True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ.setdefault(key,'2')
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
PROJECT=Path('H:/TandemDA_ThreeBranch_4Fold')
HIGH=PROJECT/'reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1'
LOW=PROJECT/'reset_runs/input_coverage_validation_20261014_v1'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def ash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def jhash(a):return hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest()
def destination(p):
 p=Path(p).resolve();assert p.is_relative_to(ROOT.resolve()),p;p.parent.mkdir(parents=True,exist_ok=True);return p
def dump(p,obj):
 p=destination(p);tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.part');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
 for n in range(40):
  try:os.replace(tmp,p);break
  except PermissionError:
   if n==39:raise
   time.sleep(.25)
def arrays(p,**kw):
 p=destination(p);assert not p.exists(),p;tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.part')
 with tmp.open('xb') as f:np.savez_compressed(f,**kw)
 os.replace(tmp,p)
def release(name):
 folder=ROOT/'support'/name;alias='_no_smooth_eval_'+name
 if alias in sys.modules:return {k:importlib.import_module(alias+'.'+k) for k in ['common','prepare','features','data','train','model']}
 spec=importlib.util.spec_from_file_location(alias,folder/'tandem_reset/__init__.py',submodule_search_locations=[str(folder/'tandem_reset')]);pkg=importlib.util.module_from_spec(spec);sys.modules[alias]=pkg;spec.loader.exec_module(pkg)
 m={k:importlib.import_module(alias+'.'+k) for k in ['common','prepare','features','data','train','model']};m['common'].protocol();return m
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def configure(device,threads):
 torch.set_num_threads(threads);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
 torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
 if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: this command does not fall back to CPU.')
 import platform
 return dict(device=device,torch=torch.__version__,python=platform.python_version(),GPU=torch.cuda.get_device_name(0) if device.startswith('cuda') else None,FP32=True,TF32=False,AMP=False,compile=False,threads=threads,batch_size=1,deterministic=True,attention='math')

def moments(pred,obs):
 e=np.asarray(pred,np.float64)-np.asarray(obs,np.float64);assert np.isfinite(e).all();return np.array([e.size,e.sum(),np.abs(e).sum(),np.square(e).sum()],np.float64)

def fast_fields(feat,bg,lat_axis,lon_axis,lat,lon,obs_k,zero_innovation=False):
 """Exact original retained channels; discarded smooth fields are placeholders.
 The normalized selected smooth channel is subsequently set to zero by the
 archived ablation function. Pilot checks all actual network inputs bitwise.
 """
 h,w=bg.shape
 if not len(lat):
  f=np.zeros((8,h,w),np.float32);f[2]=1;return f,np.ones((1,h,w),np.uint8)
 c=feat.coordinates(lat_axis,lon_axis,lat,lon);innov=np.asarray(obs_k,np.float32)-feat.sample_numpy(bg,c)
 if zero_innovation:innov=np.zeros_like(innov)
 assert np.isfinite(innov).all()
 y=np.abs(np.asarray(lat_axis)[:,None]-np.asarray(lat)[None,:]).argmin(0);x=np.abs(np.asarray(lon_axis)[:,None]-np.asarray(lon)[None,:]).argmin(0)
 count=np.zeros_like(bg,np.float32);sums=np.zeros_like(bg,np.float32);np.add.at(count,(y,x),1);np.add.at(sums,(y,x),innov)
 sparse=np.divide(sums,count,out=np.zeros_like(sums),where=count>0);mask=(count>0).astype(np.float32)
 dy=abs(float(np.median(np.diff(lat_axis))))*111.32;dx=abs(float(np.median(np.diff(lon_axis))))*111.32*math.cos(math.radians(float(np.mean(lat_axis))))
 distance=feat.distance_transform_edt(mask<.5,sampling=(dy,dx)).astype(np.float32);low=(np.exp(-.5*(distance/100)**2)<.05).astype(np.uint8)[None]
 fields=np.zeros((8,h,w),np.float32);fields[0]=sparse;fields[1]=mask;fields[2]=np.minimum(distance/300,1)
 return fields,low

class Assets:
 def __init__(self):
  self.proto=read(ROOT/'PROTOCOL.json');self.proto_sha=sha(ROOT/'PROTOCOL.json');self.times=self.proto['times'];self.conditions=self.proto['conditions'];self.index={t:i for i,t in enumerate(self.times)}
  assert len(self.times)==1460
  self.old=release('reset_training_v1');self.new=release('reset_training_nosmooth_v2')
  assert self.old['common'].code_hash()=='f064bc51dadf9bd2b2213a78bc2da3f7896b2b847bb34d1af08889592c8f77f2'
  assert self.new['common'].code_hash()=='2eb6edcac7d51044a406a797c825ae6b435c530f522f4e7575a6d1eb896a9671'
  self.cfg=self.old['common'].load_config(ROOT/'support/reset_training_v1/configs/local.json')
  self.lat,self.lon,_,_=self.old['prepare'].load_grid(self.cfg);self.sm,self.bm=self.old['prepare'].source_tables(self.cfg,'test');assert sorted(self.sm)==sorted(self.bm)==self.times
  roles=self.old['common'].roles();self.dev={s for s,r in roles.items() if r['role']=='development'};self.held={s for s,r in roles.items() if r['role']=='permanent_holdout'};assert len(self.dev)==447 and len(self.held)==112
  assert sha(ROOT/'support/baseline_sufficient_statistics.npz')==self.proto['baseline_stats_sha256']
  with np.load(ROOT/'support/baseline_sufficient_statistics.npz',allow_pickle=False) as z:self.base={k:z[k] for k in z.files}
  assert sha(ROOT/'support/source_receipts.json')==self.proto['source_receipts_sha256'];self.receipts={r['time']:r for r in read(ROOT/'support/source_receipts.json')}
  self.query={t:np.where(self.base['station_times']==t)[0] for t in self.times}
  with np.load(ROOT/'support/geometry.npz') as z:self.land=z['land'].astype(bool)
  self.shape=self.land.shape;assert self.shape==(534,701) and self.land.sum()==346174
  self.rc=module('_nosmooth_rtma_reader',ROOT/'support/rtma/common.py');self.reader=self.rc.RTMAReader();np.testing.assert_array_equal(self.reader.land,self.land)
  original=self.new['prepare'].build_sample
  scope=dict(original.__globals__);scope['observation_fields']=lambda *x,**kw:fast_fields(self.new['features'],*x,**kw)
  self.fast_builder=types.FunctionType(original.__code__,scope,original.__name__,original.__defaults__,original.__closure__)
  self.immutable={str(ROOT/'PROTOCOL.json'):self.proto_sha,str(ROOT/'support/baseline_sufficient_statistics.npz'):self.proto['baseline_stats_sha256'],str(ROOT/'support/source_receipts.json'):self.proto['source_receipts_sha256']}
 def prepare(self,t):
  i=self.index[t];m=self.old;receipt=self.receipts[t]
  src=m['common'].resolve_source(self.sm[t]['sample_npz'],self.cfg);assert sha(src)==receipt['GHCNh_source_sha256']
  dev=m['prepare'].read_observations(src,self.dev);gh=m['prepare'].read_observations(src,self.held)
  ids=self.base['station_ids'][self.query[t]].astype(str);expected=self.base['observed_k'][self.query[t]]
  lookup={s:j for j,s in enumerate(gh['ids'])};order=np.array([lookup[s] for s in ids]);gh={k:v[order] for k,v in gh.items()};np.testing.assert_array_equal(gh['obs'],expected)
  pool,_=m['features'].station_partition(dev['ids'],t,0);assert pool==receipt['input_ids'];assert not set(pool)&self.held
  inputs=[]
  for ci,co in enumerate(self.conditions):
   use=m['features'].nested_inputs(pool,t,0,co['coverage'],co['replicate']);assert len(use)==int(self.base['actual_input_counts'][ci,i])
   assert hashlib.sha256('\n'.join(use).encode()).hexdigest()==self.base['input_hashes'][ci,i];assert not set(use)&self.held;inputs.append(use)
  bg=np.asarray(np.load(m['common'].resolve_source(self.bm[t]['corrected_t2m_npy'],self.cfg)),np.float32).squeeze();assert ash(bg)==receipt['background_array_sha256']
  ref,rtmeta=self.reader.load(t);assert rtmeta['sha256']==self.base['rtma_hashes'][i]
  obs={k:np.concatenate((dev[k],gh[k])) for k in dev};coords=m['features'].coordinates(self.lat,self.lon,gh['lat'],gh['lon'])
  return dict(t=t,i=i,obs=obs,gh=gh,query_ids=ids.tolist(),coords=coords,bg=bg,ref=ref,rtma=rtmeta,inputs=inputs,row=dict(valid_time=t,gfs_npy=self.bm[t]['gfs_npy']),source_sha256=receipt['GHCNh_source_sha256'])
 def sample(self,p,ci,fast=True):
  fn=self.fast_builder if fast else self.new['prepare'].build_sample
  return fn(p['obs'],p['inputs'][ci],p['query_ids'],p['bg'],np.full(self.shape,np.nan,np.float32),self.lat,self.lon)
 def score(self,field,p):
  sp=self.old['features'].sample_numpy(field,p['coords']);stats=np.stack([moments(sp,p['gh']['obs']),moments(field[self.land],p['ref'][self.land])])
  np.testing.assert_array_equal(stats[:,0],[self.base['station_count'][p['i']],self.base['grid_count'][p['i']]])
  return stats,sp
 def baseline_field(self,k,ci,t):
  name=['S_scale15_seed2026','S_seed2027','S_seed2028'][k];co=self.conditions[ci];p=(HIGH if co['coverage']==1 else LOW)/name/co['name']/'fields'/f'analysis-{t}.npy'
  local=ROOT/'support/baseline_pilot_fields'/name/co['name']/f'analysis-{t}.npy'
  if local.exists():p=local
  assert sha(p)==self.base['field_hashes'][k,ci,self.index[t]],p
  field=np.load(p,allow_pickle=False);assert field.shape==self.shape and field.dtype==np.float32 and np.isfinite(field).all();return field
 def verify_immutable(self):
  for p,h in self.immutable.items():assert sha(p)==h,p
  for m in self.proto['models']:assert sha(ROOT/m['path'])==m['sha256']

class Context:
 def __init__(self,a,item,device):
  self.a=a;self.item=item;self.m=a.new if item['method']=='NoSmooth' else a.old;path=ROOT/item['path'];assert sha(path)==item['sha256']
  c=torch.load(path,map_location='cpu',weights_only=True);ri=c['run_identity'];assert ri['code_sha256']==self.m['common'].code_hash();assert ri['seed']==item['seed']
  self.mode=ri.get('observation_ablation','none');assert self.mode==('zero_single15' if item['method']=='NoSmooth' else 'none')
  self.stats=c['stats'];assert jhash(self.stats)==a.proto['normalization_sha256'];self.static={k:v.cpu().numpy() for k,v in c['static_features'].items()}
  assert sha(a.cfg['stage1_best'])==c['stage1_provenance']['stage1_best_sha256']
  self.device=torch.device(device);self.model=self.m['model'].AnalysisModel(**c['model_spec']).to(self.device).eval();self.model.load_state_dict(c['model'],strict=True)
  self.geo=None;self.met=None;self.met_t=None
 def tensor_sample(self,sample,row):
  args=[sample,row,self.static,self.stats,self.a.cfg,'S',[0,1,2,4],8]
  return self.m['data'].tensor_sample(*args,observation_ablation=self.mode) if self.item['method']=='NoSmooth' else self.m['data'].tensor_sample(*args)
 def batch(self,sample,row):return self.m['train'].move(self.m['data'].collate([self.tensor_sample(sample,row)]),self.device)
 def predict(self,sample,row,cached=True):
  batch=self.batch(sample,row);model=self.model
  with torch.inference_mode():
   if not cached:y=self.m['train'].forward(model,batch)
   else:
    if self.met_t!=row['valid_time']:self.met=model.meteor(batch['meteor']);self.met_t=row['valid_time']
    if self.geo is None:self.geo=model.geography(torch.cat((batch['terrain'],batch['latlon']),1))
    obs=model.observation(batch['observations']);f=[fusion(x,o,g) for fusion,x,o,g in zip(model.fusions,self.met,obs,self.geo)];y=model.head(model.backbone(f,batch['time']))
   delta=self.m['train'].physical(y,self.stats)[0,0].cpu().numpy()
  field=np.asarray(sample['background'][0]+delta,np.float32);assert field.shape==self.a.shape and np.isfinite(field).all();return field
