"""Exact global OI bank rebuilt from frozen original scalar operations."""
import os,sys
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import importlib.util,json,csv,hashlib,time
import numpy as np
from scipy.linalg import eigvalsh
try:
 from threadpoolctl import threadpool_limits,threadpool_info
 threadpool_limits(limits=2)
except ModuleNotFoundError:
 def threadpool_info():return [{"control":"environment before numerical imports","threads":2}]
HERE=Path(__file__).resolve().parent
PROJECT=Path(r'H:\TandemDA_ThreeBranch_4Fold')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
 return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def build(Lh=43.,Lz=500.):
 begin=time.monotonic();folder=HERE/f'bank_Lh{Lh:g}_Lz{Lz:g}';folder.mkdir(exist_ok=True)
 source=PROJECT/'oi/scripts/oi_common.py';snapshot=HERE/'source_code/oi_common.py';snapshot.parent.mkdir(exist_ok=True)
 if snapshot.exists():assert snapshot.read_bytes()==source.read_bytes()
 else:snapshot.write_bytes(source.read_bytes())
 common=module('original_oi_bank_common',snapshot)
 roles=PROJECT/'reset_training_v1/protocol/stations/station_roles.csv';assert sha(roles)=='e427d77fbd98071c86655aac67dd9ab7ad5d3a36b2770a17a25ff9a50cb611e4'
 rr=list(csv.DictReader(roles.open(encoding='utf-8-sig')))
 dev=sorted([r for r in rr if r['role']=='development'],key=lambda r:r['station_id']);assert len(dev)==447
 ids=np.array([r['station_id'] for r in dev]);la=np.array([float(r['lat']) for r in dev],np.float32);lo=np.array([float(r['lon']) for r in dev],np.float32)
 geopath=PROJECT/'runs/threebranch4_run01/paper_analysis_v1/local_rtma_bridge_v1/paper_v12_recompute/server_package/inputs/geometry.npz'
 assert sha(geopath)=='7a8d4ddebab53e2ba16a98e0cb6ced63efddc4dd4b88a4260e528fc8cc0e016b'
 with np.load(geopath,allow_pickle=False) as z:geo={k:z[k] for k in ('latitude','longitude','elevation_m','land')}
 assert geo['elevation_m'].shape==(534,701) and geo['elevation_m'].dtype==np.float32
 idx,w=common.bilinear_stencil(geo['latitude'],geo['longitude'],la,lo)
 yy,xx=np.meshgrid(geo['latitude'],geo['longitude'],indexing='ij')
 cfg={'covariance':{'earth_radius_km':6371.0088,'horizontal_scale_km':float(Lh),'vertical_scale_m':float(Lz)}}
 embedding=common.embedding(yy.ravel(),xx.ravel(),geo['elevation_m'].ravel(),cfg)
 p=folder/'grid_station_correlation.npy';receipt=folder/'BANK_RECEIPT.json'
 contract={'Lh_km':Lh,'Lz_m':Lz,'shape':[374334,447],'dtype':'float64','geometry_sha256':sha(geopath),'station_roles_sha256':sha(roles),'original_oi_common_sha256':sha(snapshot),'stencil':'original float64 four corners','elevation_dtype_before_division':geo['elevation_m'].dtype.str,'threads':2}
 if receipt.exists():
  r=json.loads(receipt.read_text(encoding='utf-8'));assert r['contract']==contract and sha(p)==r['bank_sha256'];return r
 if p.exists():raise FileExistsError('Incomplete existing bank; do not overwrite: '+str(p))
 partial=folder/'grid_station_correlation.part.npy'
 if partial.exists():raise FileExistsError(partial)
 bank=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float64,shape=(374334,447))
 for start in range(0,374334,4096):
  stop=min(start+4096,374334);values=np.zeros((stop-start,447),np.float64)
  for c in range(4):values+=common.kernel(embedding[start:stop],embedding[idx[:,c]])*w[:,c]
  assert np.isfinite(values).all();bank[start:stop]=values
  if start//4096%20==0 or stop==374334:print(json.dumps({'phase':'bank','rows':stop,'total':374334,'seconds':time.monotonic()-begin}),flush=True)
 bank.flush();corr=np.zeros((447,447),np.float64)
 for c in range(4):corr+=w[:,c,None]*bank[idx[:,c]]
 asym=float(abs(corr-corr.T).max());assert asym<5e-10;corr=.5*(corr+corr.T)
 q_ref=common.station_q({'grid_xyz_scaled':embedding},idx,w)
 qerr=float(abs(np.diag(corr)-q_ref).max());assert qerr<1e-12
 eigen=eigvalsh(corr,check_finite=False);assert eigen[0]>-1e-10*max(1.,eigen[-1])
 del bank;partial.rename(p)
 np.save(folder/'station_correlation.npy',corr,allow_pickle=False)
 np.savez(folder/'station_geometry.npz',ids=ids,latitude=la,longitude=lo,stencil_indices=idx,stencil_weights=w,q=q_ref)
 h=sha(p);r={'status':'PASS_REBUILT_EXACT_OPERATOR','contract':contract,'bank_path':str(p),'bank_sha256':h,'expected_original_bank_sha256':'68c13ce47fd2b3dfef8620e62ebc2ce43d08d435b966c129cfbc7a7d7305c47f','original_bank_hash_matches':h=='68c13ce47fd2b3dfef8620e62ebc2ce43d08d435b966c129cfbc7a7d7305c47f','corr_sha256':sha(folder/'station_correlation.npy'),'geometry_arrays_sha256':sha(folder/'station_geometry.npz'),'HCH_symmetry_error':asym,'q_vs_original_station_q_max_difference':qerr,'min_eigenvalue':float(eigen[0]),'seconds':time.monotonic()-begin,'threadpools':threadpool_info()}
 dump(receipt,r);print(json.dumps(r,ensure_ascii=False),flush=True);return r
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('--Lh',type=float,default=43.);a.add_argument('--Lz',type=float,default=500.);v=a.parse_args();build(v.Lh,v.Lz)
