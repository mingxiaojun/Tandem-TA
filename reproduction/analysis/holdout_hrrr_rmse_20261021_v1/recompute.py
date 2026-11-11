"""Recompute HRRR 2 m temperature RMSE on the current formal GHCNh holdouts.

Read archived observations and HRRR reference fields, without model inference.
Use precisely the formal station/time record support and interpolation operator.
"""
import os,sys,json,csv,hashlib,importlib.util,io,time,math
from pathlib import Path
from collections import defaultdict
sys.dont_write_bytecode=True
import numpy as np

OUT=Path(__file__).resolve().parent
WS=OUT.parents[1]
P=Path('H:/TandemDA_ThreeBranch_4Fold')
J=P/'reset_runs/joint_ghcnh_snotel_validation_20261019_v1'
AR=P/'reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1'
FEAT=WS/'analysis_outputs/oi_full_test_replay_20261020_v1/source_code/reset_features.py'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def ash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def csvsave(name,records):
 with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def metrics(e):
 e=np.asarray(e,np.float64)
 return dict(Records=len(e),SSE_K2=float(np.dot(e,e)),RMSE_K=float(np.sqrt(np.mean(e*e))),
             MAE_K=float(np.abs(e).mean()),Bias_HRRR_minus_observed_K=float(e.mean()))

def main():
 assert not (OUT/'RESULTS.json').exists(),'Do not overwrite verified results'
 assert sha(FEAT)==sha(P/'reset_training_v1/tandem_reset/features.py')
 spec=importlib.util.spec_from_file_location('original_features',FEAT);feat=importlib.util.module_from_spec(spec);spec.loader.exec_module(feat)
 rolespath=P/'reset_training_v1/protocol/stations/station_roles.csv'
 roles=rows(rolespath);hold={r['station_id'] for r in roles if r['role']=='permanent_holdout'};assert len(hold)==112
 predpath=AR/'B_seed2026/real_c100_r00/station_predictions.csv';frames=defaultdict(list)
 for r in rows(predpath):frames[r['valid_time']].append(r)
 for t in frames:frames[t].sort(key=lambda r:r['station_id'])
 times=sorted(frames);assert len(times)==1460 and times[0]=='2025070100' and times[-1]=='2026063018'
 assert sum(map(len,frames.values()))==136290
 manifestpath=P/'runs/threebranch4_run01/backgrounds/hybrid/manifest_test.csv';manifest={r['valid_time']:r for r in rows(manifestpath)}
 assert sorted(manifest)==times
 contract=read(J/'RUN_CONTRACT.json');verified=read(J/'VERIFIED.json')
 assert verified['status']=='pass' and verified['contract_sha256']==sha(J/'RUN_CONTRACT.json')
 assert contract['times']==times
 gp=P/'runs/threebranch4_run01/paper_analysis_v1/local_rtma_bridge_v1/paper_v12_recompute/server_package/inputs/geometry.npz'
 with np.load(gp) as z:lat=z['latitude'];lon=z['longitude']
 records=[];per_time=[];per_station=defaultdict(list);sources=[];started=time.monotonic()
 for i,t in enumerate(times):
  receipt=read(J/'chunks'/f'{t}.json');assert receipt['time']==t and receipt['contract_sha256']==sha(J/'RUN_CONTRACT.json')
  src=receipt['source_inputs']
  sp=P/f'runs/threebranch4_run01/stage2_rational_product_9ch/station_contract/samples/test/stage2-test-valid-{t}-r00.npz'
  payload=sp.read_bytes();assert hashlib.sha256(payload).hexdigest()==src['GHCNh_source_sha256']
  with np.load(io.BytesIO(payload),allow_pickle=False) as z:
   ids=z['all_station_id'].astype(str);la=z['all_lat'].astype(np.float32);lo=z['all_lon'].astype(np.float32);obs=z['all_obs_t2m_k'].astype(np.float32)
  assert len(set(ids))==len(ids)
  eligible={s:j for j,s in enumerate(ids) if s in hold and np.isfinite(obs[j]) and np.isfinite(la[j]) and np.isfinite(lo[j])}
  selected=[r['station_id'] for r in frames[t]];assert set(eligible)==set(selected)
  ix=np.array([eligible[s] for s in selected]);observed=obs[ix]
  np.testing.assert_array_equal(observed.astype(np.float64),np.array([float(r['observed_K']) for r in frames[t]]))
  reference=P/'data/gfs_hrrr_t2m_dataset_common_grid_f012/hrrr_t2m'/f'hrrr-{t}.npy'
  assert manifest[t]['hrrr_t2m_npy'].endswith(f'/hrrr_t2m/hrrr-{t}.npy')
  b=reference.read_bytes();hrrr=np.asarray(np.load(io.BytesIO(b),allow_pickle=False),np.float32).squeeze()
  assert hrrr.shape==(534,701) and np.isfinite(hrrr).all() and ash(hrrr)==src['reference_array_sha256']
  coords=feat.coordinates(lat,lon,la[ix],lo[ix]);pred=feat.sample_numpy(hrrr,coords)
  error=pred.astype(np.float64)-observed.astype(np.float64)
  per_time.append(dict(TimeUTC=t,**metrics(error)))
  for j,s in enumerate(selected):
   records.append(dict(TimeUTC=t,StationID=s,Observed_K=float(observed[j]),HRRR_2m_K=float(pred[j]),Error_HRRR_minus_observed_K=float(error[j])))
   per_station[s].append(error[j])
  sources.append(dict(TimeUTC=t,HRRR_file=str(reference),HRRR_file_sha256=hashlib.sha256(b).hexdigest(),HRRR_array_sha256=ash(hrrr),
                      observations_file=str(sp),observations_sha256=src['GHCNh_source_sha256']))
  if (i+1)%200==0 or i==1459:print(json.dumps(dict(completed=i+1,total=1460,elapsed_seconds=time.monotonic()-started)),flush=True)
 error=np.array([r['Error_HRRR_minus_observed_K'] for r in records],np.float64);result=metrics(error)
 assert len(records)==136290 and len(per_station)==111
 old=rows(WS/'analysis_outputs/joint_network_diagnosis_20261020_v1/source_reference_metrics.csv')
 old=next(r for r in old if r['Population']=='GHCNh-holdout' and r['Grouping']=='all')
 np.testing.assert_allclose(result['RMSE_K'],float(old['ObsMinusHRRR_RMSE_K']),rtol=0,atol=1e-12)
 fig5=WS/'.review_tmp/naming_shortnames_20261016/figures/fig05_observation/figure05_data.npz'
 with np.load(fig5,allow_pickle=False) as z:
  products=z['products'].astype(str).tolist();rnames=[v.lower() for v in z['roles'].astype(str).tolist()]
  pi=products.index('HRRR');ri=rnames.index('holdout') if 'holdout' in rnames else rnames.index('heldout')
  archived_rmse=float(z['right_rmse_k'][pi,ri]);np.testing.assert_allclose(result['RMSE_K'],archived_rmse,rtol=0,atol=1e-12)
  assert int(z['count'][ri])==len(records)
 csvsave('station_time_records.csv',records);csvsave('per_time_metrics.csv',per_time)
 csvsave('per_station_metrics.csv',[dict(StationID=s,**metrics(e)) for s,e in sorted(per_station.items())])
 month=[]
 for ym in sorted({r['TimeUTC'][:6] for r in records}):month.append(dict(MonthUTC=ym,**metrics([r['Error_HRRR_minus_observed_K'] for r in records if r['TimeUTC'].startswith(ym)])))
 csvsave('monthly_metrics.csv',month)
 with (OUT/'source_manifest.json').open('x',encoding='utf-8') as f:json.dump(sources,f,ensure_ascii=False,indent=2)
 result.update(status='PASS_RECOMPUTED_FROM_FIELDS_AND_OBSERVATIONS',network='GHCNh permanent holdouts',fixed_holdout_identities=112,effective_stations=111,
               excluded_identity_without_valid_test_records=sorted(hold-set(per_station)),time_count=1460,test_start_UTC=times[0],test_end_UTC=times[-1],
               interpolation='HRRR f00 2 m temperature on the manuscript target grid, bilinearly sampled at actual station coordinates with the frozen production operator',
               estimator='Square errors pooled over all 136290 station-time records, then square root; not a mean of station RMSEs',
               formula='sqrt(sum((HRRR_2m_at_station - observed_temperature)^2) / N)',
               previous_diagnosis_matches=True,figure5_matches=True,models_run=False,training=False,source_files_modified=False,
               total_seconds=time.monotonic()-started,
               sources=[dict(path=str(p),sha256=sha(p)) for p in [rolespath,predpath,manifestpath,gp,FEAT,fig5,Path(__file__)]] )
 with (OUT/'RESULTS.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
 print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
