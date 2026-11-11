"""Frozen c100 terrain-stratified evaluation. Reuse all six neural field archives.

Reconstruct deterministic adapted OI using its sealed production replay; validate
against archived OI field hashes and aggregate moments. Never change source files.
"""
import os, sys
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='2'
from pathlib import Path
import json,hashlib,importlib.util,time,argparse,io,csv
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
WS=HERE.parents[1]
PREV=HERE.parent/'oi_full_test_replay_20261020_v1'
ROOT=Path('H:/TandemDA_ThreeBranch_4Fold')
ARCHIVE=ROOT/'reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1'
NAMES=['TandemDA_2026','TandemDA_2027','TandemDA_2028','Single15_2026','Single15_2027','Single15_2028','AdaptedOI']
DIRS=['B_seed2026','B_seed2027','B_seed2028','S_scale15_seed2026','S_seed2027','S_seed2028']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def moments(e,labels):
    n=np.bincount(labels,minlength=7)
    q=np.bincount(labels,weights=e*e,minlength=7)
    se=np.bincount(labels,weights=e,minlength=7)
    ae=np.bincount(labels,weights=np.abs(e),minlength=7)
    return np.array([n,q,se,ae],np.float64)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['pilot','full'],required=True);a=ap.parse_args()
    protocol=json.loads((HERE/'PROTOCOL_LOCKED.json').read_text(encoding='utf-8'))
    assert protocol['user_approved_grouping'] and protocol['performance_not_used_for_grouping']
    out=HERE/a.phase
    out.mkdir(exist_ok=False)
    if a.phase=='full':assert json.loads((HERE/'pilot/QA.json').read_text(encoding='utf-8'))['status']=='PASS'
    selected=json.loads((PREV/'selected_parameters.json').read_text(encoding='utf-8'))
    seal=json.loads((PREV/'selection_seal.json').read_text(encoding='utf-8'))
    assert seal['selected_parameters_sha256']==sha(PREV/'selected_parameters.json')
    params=dict(configuration='adapted',**{k:selected[k] for k in ('horizontal_scale_km','vertical_scale_m','sigma_background_K','background_variance_K2','sigma_observation_K')},
                selected_parameter_lock_sha256=sha(PREV/'selected_parameters.json'),selection_seal_sha256=sha(PREV/'selection_seal.json'))
    old=module('original_frozen_oi_replay',PREV/'run_frozen_oi_test.py')
    replay=old.Replay(params)
    dates=['20250701','20251231','20260630']
    times=[t for t in replay.times if a.phase=='full' or t[:8] in dates]
    with np.load(HERE/'terrain_group_maps.npz') as z:
        land=z['land'].astype(bool)
        relief=z['Relief3_land_tertiles'][land].astype(int)
        pos=z['TPI3_halfSD'][land].astype(int)+3
        land_masks=[relief==i for i in range(3)]+[pos==i for i in range(3,6)]+[np.ones(land.sum(),bool)]
    held=pd.read_csv(HERE/'holdout_terrain_metadata.csv')
    hmeta=held.set_index('station_id')
    source_snapshots=[];pred_frames=[];manifests=[]
    base_df=None
    for name,d in zip(NAMES[:6],DIRS):
        base=ARCHIVE/d/'real_c100_r00'
        p=base/'station_predictions.csv'
        df=pd.read_csv(p,dtype={'valid_time':str}).sort_values(['valid_time','station_id']).reset_index(drop=True)
        assert len(df)==136290 and len(df.station_id.unique())==111 and (df.coverage==1).all() and (df.replicate==0).all() and (df.condition=='real').all()
        if base_df is None:base_df=df
        else:
            assert df[['valid_time','station_id']].equals(base_df[['valid_time','station_id']])
            np.testing.assert_array_equal(df.observed_K,base_df.observed_K)
            np.testing.assert_array_equal(df.background_K,base_df.background_K)
        pred_frames.append({t:g for t,g in df.groupby('valid_time',sort=False)})
        manifest=pd.read_csv(base/'field_manifest.csv',dtype={'valid_time':str}).set_index('valid_time')
        assert manifest.index.tolist()==replay.times
        manifests.append((base,manifest))
        source_snapshots.extend([dict(path=str(p),sha256=sha(p)),dict(path=str(base/'field_manifest.csv'),sha256=sha(base/'field_manifest.csv'))])
    old_oi=pd.read_csv(PREV/'adapted_full/per_time_sufficient_statistics.csv',dtype={'time':str}).set_index(['time','population'])
    old_hash={r['time']:r['analysis_float32_array_sha256'] for r in json.loads((PREV/'adapted_full/analysis_field_hashes.json').read_text(encoding='utf-8'))}
    old_inputs={r['time']:r['input_set_sha256'] for r in json.loads((PREV/'adapted_full/source_manifest.json').read_text(encoding='utf-8'))}
    with np.load(WS/'.review_tmp/chapter44_20261017/fig9_audit/verified_inputs/05_full_test_sufficient_statistics.npz') as z:
        old_times=z['times'].astype(str).tolist();old_station=z['station_sse'];old_grid=z['grid_sse'];old_n=z['station_count'];old_gn=z['grid_count']
    configs=json.loads((WS/'.review_tmp/chapter44_20261017/fig9_audit/verified_inputs/04_ACTUAL_CONFIGURATION_ORDER.json').read_text(encoding='utf-8'))
    ci=[next(i for i,c in enumerate(configs) if c['model']==model and c['seed']==seed and c['coverage']==1.) for model in ('B','S') for seed in (2026,2027,2028)]
    ti={t:i for i,t in enumerate(old_times)}
    # population, configuration, time, group, moments[n,SSE,SE,AE]
    stats=np.zeros((2,7,len(times),7,4),np.float64)
    station_sq=np.zeros((7,len(times),len(held)),np.float64)
    station_n=np.zeros((len(times),len(held)),np.uint8)
    hid={s:i for i,s in enumerate(held.station_id)}
    checks=dict(neural_fields_hashed=0,oi_fields_hash_matched=0,max_neural_grid_SSE_error=0.,max_neural_station_SSE_error=0.,
                max_oi_grid_SSE_error=0.,max_oi_station_SSE_error=0.,max_station_sampling_error_K=0.,max_CSV_observation_rounding_K=0.,group_partition_checks=0)
    started=time.monotonic();oi_station_rows=[]
    for offset in range(0,len(times),12):
        cases=[replay.load(t) for t in times[offset:offset+12]]
        coefs=[replay.solve(p)[0] for p in cases]
        increments=replay.bank@np.stack(coefs,axis=1)
        for j,p in enumerate(cases):
            t=p['time'];k=offset+j;kk=ti[t]
            assert p['source']['input_set_sha256']==old_inputs[t]
            ids=p['station_ids'];hi=np.array([hid[s] for s in ids])
            sr=hmeta.loc[ids,'Relief3_land_tertiles'].to_numpy(int)
            sp=hmeta.loc[ids,'TPI3_halfSD'].to_numpy(int)+3
            smasks=[sr==g for g in range(3)]+[sp==g for g in range(3,6)]+[np.ones(len(ids),bool)]
            station_n[k,hi]=1
            oi=(p['bg'].astype(np.float64)+increments[:,j].reshape(replay.shape)).astype(np.float32)
            assert hashlib.sha256(oi.tobytes()).hexdigest()==old_hash[t],f'OI field differs {t}'
            checks['oi_fields_hash_matched']+=1
            for m in range(7):
                if m<6:
                    base,manifest=manifests[m];row=manifest.loc[t]
                    fp=base/row['file'];raw=fp.read_bytes()
                    assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'],str(fp)
                    field=np.load(io.BytesIO(raw),allow_pickle=False).reshape(replay.shape)
                    assert field.dtype==np.float32 and np.isfinite(field).all()
                    checks['neural_fields_hashed']+=1
                    fr=pred_frames[m][t]
                    assert fr.station_id.tolist()==ids
                    # Archived observations originate as float32. Pandas' default
                    # decimal parser may shift the float64 CSV representation by
                    # one ULP; require identical source precision as well as a
                    # strict bound on that parsing-only discrepancy. Calculated
                    # errors always use the original replay observation below.
                    np.testing.assert_array_equal(fr.observed_K.to_numpy(np.float32),p['observed'].astype(np.float32))
                    obs_delta=float(np.max(np.abs(fr.observed_K.to_numpy()-p['observed'].astype(np.float64))))
                    assert obs_delta<1e-10,(t,m,obs_delta)
                    checks['max_CSV_observation_rounding_K']=max(checks['max_CSV_observation_rounding_K'],obs_delta)
                    prediction=fr.analysis_K.to_numpy(np.float64)
                    sample=replay.feat.sample_numpy(field,p['coords'])
                    delta=float(np.max(np.abs(sample-prediction)))
                    assert delta<=6.2e-5,(t,m,delta)
                    checks['max_station_sampling_error_K']=max(checks['max_station_sampling_error_K'],delta)
                else:
                    field=oi;prediction=replay.feat.sample_numpy(field,p['coords']).astype(np.float64)
                    oi_station_rows.extend(dict(valid_time=t,station_id=s,observed_K=float(o),analysis_K=float(v)) for s,o,v in zip(ids,p['observed'],prediction))
                se=prediction-p['observed'].astype(np.float64)
                ge=field[land].astype(np.float64)-p['ref'][land].astype(np.float64)
                station_sq[m,k,hi]=se*se
                for pop,(error,masks) in enumerate([(se,smasks),(ge,land_masks)]):
                    for g,mask in enumerate(masks):
                        e=error[mask]
                        stats[pop,m,k,g]=[len(e),np.dot(e,e),e.sum(),np.abs(e).sum()]
                    for ix in ([0,1,2],[3,4,5]):
                        np.testing.assert_allclose(stats[pop,m,k,ix].sum(axis=0),stats[pop,m,k,6],rtol=2e-14,atol=1e-7)
                        checks['group_partition_checks']+=1
                if m<6:
                    dq=abs(stats[1,m,k,6,1]-old_grid[ci[m],kk]);ds=abs(stats[0,m,k,6,1]-old_station[ci[m],kk])
                    assert np.isclose(dq,0,atol=1e-6) and np.isclose(ds,0,atol=1e-7),(t,m,dq,ds)
                    assert stats[0,m,k,6,0]==old_n[kk] and stats[1,m,k,6,0]==old_gn[kk]
                    checks['max_neural_grid_SSE_error']=max(checks['max_neural_grid_SSE_error'],dq)
                    checks['max_neural_station_SSE_error']=max(checks['max_neural_station_SSE_error'],ds)
                else:
                    dq=abs(stats[1,m,k,6,1]-old_oi.loc[(t,'HRRR_land'),'sse_K2']);ds=abs(stats[0,m,k,6,1]-old_oi.loc[(t,'GHCNh_holdout'),'sse_K2'])
                    assert dq<1e-6 and ds<1e-7,(t,dq,ds)
                    checks['max_oi_grid_SSE_error']=max(checks['max_oi_grid_SSE_error'],dq)
                    checks['max_oi_station_SSE_error']=max(checks['max_oi_station_SSE_error'],ds)
        progress=dict(status='running',phase=a.phase,completed_times=min(offset+12,len(times)),total_times=len(times),elapsed_seconds=time.monotonic()-started,checks=checks)
        dump(out/'PROGRESS.json',progress)
        if offset%120==0:print(json.dumps(progress),flush=True)
    np.savez_compressed(out/'sufficient_statistics.npz',times=np.array(times),configurations=np.array(NAMES),stats=stats,
                        populations=np.array(['GHCNh permanent holdouts','HRRR land']),
                        group_labels=np.array(['Low relief','Medium relief','High relief','Low TPI','Middle TPI','High TPI','All']),
                        moment_labels=np.array(['n','SSE_K2','SE_K','AE_K']))
    np.savez_compressed(out/'station_sufficient_statistics.npz',times=np.array(times),station_ids=held.station_id.to_numpy(str),sse_K2=station_sq,n=station_n)
    pd.DataFrame(oi_station_rows).to_csv(out/'adapted_OI_station_predictions.csv',index=False,encoding='utf-8-sig')
    dump(out/'SOURCE_MANIFEST.json',dict(neural_archives=source_snapshots,protocol_sha256=sha(HERE/'PROTOCOL_LOCKED.json'),
        terrain_groups_sha256=sha(HERE/'terrain_group_maps.npz'),old_OI_result_sha256=sha(PREV/'adapted_full/RESULTS.json'),
        frozen_OI_parameter_sha256=sha(PREV/'selected_parameters.json'),script_sha256=sha(__file__)))
    qa=dict(status='PASS',phase=a.phase,times=len(times),elapsed_seconds=time.monotonic()-started,checks=checks,
            source_results_modified=False,new_training=False,new_neural_inference=False,OI_reconstructed_for_stratification=True,
            identical_station_records=True,identical_times=True,OI_same_field_hash_all_times=True,
            archived_aggregate_moments_reproduced=True)
    dump(out/'QA.json',qa)
    if a.phase=='full':
        with np.load(HERE/'pilot/sufficient_statistics.npz') as pilot:
            ii=[times.index(t) for t in pilot['times'].astype(str)]
            np.testing.assert_array_equal(stats[:,:,ii],pilot['stats'])
        qa['pilot_full_stats_bitwise_match']=True;dump(out/'QA.json',qa)
    print(json.dumps(qa),flush=True)

if __name__=='__main__':main()
