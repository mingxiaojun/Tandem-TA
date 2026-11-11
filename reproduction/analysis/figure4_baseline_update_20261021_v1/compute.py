"""Reuse Direct-DL fields; replay frozen adapted OI solely for its RMSE map."""
import os,sys
sys.dont_write_bytecode=True
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import json,hashlib,io,time,argparse,importlib.util
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
TERR=HERE.parent/'terrain_accuracy_strata_20261021_v1'
OI=HERE.parent/'oi_full_test_replay_20261020_v1'
ARCH=Path('H:/TandemDA_ThreeBranch_4Fold/reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1')
FIG=WORK/'.review_tmp/naming_shortnames_20261016/figures/fig04_accuracy'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dump=lambda p,v:Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['pilot','full'],required=True);args=ap.parse_args()
 out=HERE/args.phase;out.mkdir(exist_ok=False)
 if args.phase=='full':assert json.loads((HERE/'pilot/QA.json').read_text())['status']=='PASS'
 spec=importlib.util.spec_from_file_location('frozen_oi',OI/'run_frozen_oi_test.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 selected=json.loads((OI/'selected_parameters.json').read_text());seal=json.loads((OI/'selection_seal.json').read_text())
 assert seal['selected_parameters_sha256']==sha(OI/'selected_parameters.json')
 params=dict(configuration='adapted',**{k:selected[k] for k in ['horizontal_scale_km','vertical_scale_m','sigma_background_K','background_variance_K2','sigma_observation_K']})
 replay=m.Replay(params)
 times=[t for t in replay.times if args.phase=='full' or t[:8] in ['20250701','20251231','20260630']]
 with np.load(TERR/'terrain_group_maps.npz') as z:
  land=z['land'].astype(bool);gl=z['Relief3_land_tertiles'][land].astype(int)
 masks=[gl==i for i in range(3)]+[np.ones(land.sum(),bool)]
 meta=pd.read_csv(TERR/'holdout_terrain_metadata.csv').set_index('station_id')
 oldOI=pd.read_csv(OI/'adapted_full/per_time_sufficient_statistics.csv',dtype={'time':str}).set_index(['time','population'])
 ohashes={r['time']:r['analysis_float32_array_sha256'] for r in json.loads((OI/'adapted_full/analysis_field_hashes.json').read_text())}
 fdir=WORK/'.review_tmp/chapter44_20261017/fig9_audit/verified_inputs'
 configs=json.loads((fdir/'04_ACTUAL_CONFIGURATION_ORDER.json').read_text())
 inds=[next(i for i,c in enumerate(configs) if c['model']=='A' and c['seed']==s and c['coverage']==1.) for s in [2026,2027,2028]]
 with np.load(fdir/'05_full_test_sufficient_statistics.npz') as z:
  st=z['station_sse'][inds];gt=z['grid_sse'][inds];sn=z['station_count'];gn=z['grid_count'];timelist=z['times'].astype(str).tolist()
 ti={t:i for i,t in enumerate(timelist)}
 frames=[];manifests=[];sources=[]
 for seed in [2026,2027,2028]:
  base=ARCH/f'A_std_seed{seed}'/'real_c100_r00'
  df=pd.read_csv(base/'station_predictions.csv',dtype={'valid_time':str}).sort_values(['valid_time','station_id'])
  assert len(df)==136290 and df.station_id.nunique()==111
  assert (df.condition=='real').all() and (df.coverage==1).all() and (df.replicate==0).all()
  frames.append({t:g for t,g in df.groupby('valid_time',sort=False)})
  manifest=pd.read_csv(base/'field_manifest.csv',dtype={'valid_time':str}).set_index('valid_time')
  assert manifest.index.tolist()==replay.times;manifests.append((base,manifest))
  sources.extend([{'path':str(base/f),'sha256':sha(base/f)} for f in ['station_predictions.csv','field_manifest.csv']])
 stats=np.zeros((2,3,len(times),4,4),np.float64)
 cell_sse=np.zeros((4,*replay.shape),np.float64)
 qa={'neural_field_hashes':0,'OI_field_hashes':0,'max_grid_sse_error':0.,'max_station_sse_error':0.,'max_OI_sse_error':0.}
 start=time.monotonic()
 for offset in range(0,len(times),12):
  cases=[replay.load(t) for t in times[offset:offset+12]]
  coefs=[replay.solve(c)[0] for c in cases];inc=replay.bank@np.stack(coefs,axis=1)
  for j,p in enumerate(cases):
   t=p['time'];k=offset+j;kk=ti[t]
   oi=(p['bg'].astype(np.float64)+inc[:,j].reshape(replay.shape)).astype(np.float32)
   assert hashlib.sha256(oi.tobytes()).hexdigest()==ohashes[t];qa['OI_field_hashes']+=1
   er=oi.astype(np.float64)-p['ref'].astype(np.float64);cell_sse[3]+=er*er
   for pop,e in [('HRRR_full_grid',er),('HRRR_land',er[land])]:
    err=abs(float(np.square(e).sum())-oldOI.loc[(t,pop),'sse_K2']);assert err<1e-6
    qa['max_OI_sse_error']=max(qa['max_OI_sse_error'],err)
   groups=meta.loc[p['station_ids'],'Relief3_land_tertiles'].to_numpy(int)
   smasks=[groups==i for i in range(3)]+[np.ones(len(groups),bool)]
   for s in range(3):
    base,manifest=manifests[s];row=manifest.loc[t];raw=(base/row['file']).read_bytes()
    assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'];qa['neural_field_hashes']+=1
    arr=np.load(io.BytesIO(raw),allow_pickle=False).reshape(replay.shape);assert arr.dtype==np.float32 and np.isfinite(arr).all()
    eg=arr.astype(np.float64)-p['ref'].astype(np.float64);cell_sse[s]+=eg*eg
    fr=frames[s][t];assert fr.station_id.tolist()==p['station_ids']
    np.testing.assert_array_equal(fr.observed_K.to_numpy(np.float32),p['observed'])
    pred=fr.analysis_K.to_numpy(np.float64);np.testing.assert_allclose(replay.feat.sample_numpy(arr,p['coords']),pred,rtol=0,atol=1e-9)
    es=pred-p['observed'].astype(np.float64)
    for pp,(e,ms) in enumerate([(es,smasks),(eg[land],masks)]):
     for g,mask in enumerate(ms):
      v=e[mask];stats[pp,s,k,g]=[len(v),np.dot(v,v),v.sum(),np.abs(v).sum()]
     np.testing.assert_allclose(stats[pp,s,k,:3].sum(0),stats[pp,s,k,3],rtol=2e-14,atol=1e-7)
    dq=abs(stats[1,s,k,3,1]-gt[s,kk]);ds=abs(stats[0,s,k,3,1]-st[s,kk]);assert dq<1e-6 and ds<1e-7
    assert stats[0,s,k,3,0]==sn[kk] and stats[1,s,k,3,0]==gn[kk]
    qa['max_grid_sse_error']=max(qa['max_grid_sse_error'],dq);qa['max_station_sse_error']=max(qa['max_station_sse_error'],ds)
  progress={'completed_times':min(offset+12,len(times)),'total_times':len(times),'elapsed_seconds':time.monotonic()-start,'checks':qa}
  dump(out/'PROGRESS.json',progress)
  if offset%120==0:print(json.dumps(progress),flush=True)
 np.savez_compressed(out/'directDL_sufficient_statistics.npz',stats=stats,times=np.array(times),seeds=np.array([2026,2027,2028]),groups=np.array(['Low relief','Medium relief','High relief','All']))
 np.savez_compressed(out/'annual_cell_sse.npz',sse=cell_sse,times=np.array(times))
 if args.phase=='full':
  with np.load(HERE/'pilot/directDL_sufficient_statistics.npz') as z:
   ix=[times.index(t) for t in z['times'].astype(str)];np.testing.assert_array_equal(stats[:,:,ix],z['stats'])
  with np.load(FIG/'figure04_data.npz') as z:
   oldmap=z['map_delta_rmse_k'][0];oldmonths=z['months'].astype(str);data={k:z[k] for k in z.files}
  rmse=np.sqrt(cell_sse/len(times));meanA=rmse[:3].mean(0);meanB=meanA+oldmap
  assert np.isfinite(meanB[land]).all()
  data['map_delta_rmse_k']=data['map_delta_rmse_k'].copy();data['map_delta_rmse_k'][1]=meanB-rmse[3]
  per=oldOI.reset_index();per['month']=per.time.str[:4]+'-'+per.time.str[4:6]
  monthly=np.array([[np.sqrt(g.sse_K2.sum()/g.records.sum()) for mo in oldmonths for g in [per[(per.population==p)&(per.month==mo)]]] for p in ['GHCNh_holdout','HRRR_full_grid']])
  data['monthly_oi_rmse_k']=monthly;data['models']=np.array(['A','B','Stage1+OI'])
  # Keep only values actually used by Figure 4; never relabel unused fixed-OI strata.
  use=['latitude','longitude','months','models','seeds','monthly_ai_rmse_k','monthly_oi_rmse_k','map_delta_rmse_k','land','monthly_records']
  np.savez_compressed(HERE/'figure04_data.npz',**{k:data[k] for k in use})
  np.savez_compressed(HERE/'annual_rmse_maps.npz',directDL_seed_rmse=rmse[:3],TandemDA_mean_rmse=meanB,Stage1_OI_rmse=rmse[3])
  dump(HERE/'figure04_numeric_summary.json',{'monthly_stage1_OI':monthly.tolist(),'months':oldmonths.tolist(),'TandemDA_minus_OI_monthly':(data['monthly_ai_rmse_k'][:,1].mean(1)-monthly).tolist(),'land_fraction_TandemDA_better_OI':float((data['map_delta_rmse_k'][1][land]<0).mean()),'TandemDA_map_reuse':'mean same-seed B-A annual RMSE difference plus replayed Direct-DL mean annual RMSE; original map definition verified','new_OI_values_source':str(OI/'adapted_full/per_time_sufficient_statistics.csv')})
 result={'status':'PASS','phase':args.phase,'times':len(times),'checks':qa,'elapsed_seconds':time.monotonic()-start,'sources':sources,'new_training':False,'new_neural_inference':False,'OI_same_locked_configuration':params,'script_sha256':sha(__file__),'group_protocol_sha256':sha(TERR/'PROTOCOL_LOCKED.json')}
 dump(out/'QA.json',result);print(json.dumps({'status':'PASS','phase':args.phase,'seconds':result['elapsed_seconds']}),flush=True)
if __name__=='__main__':main()
