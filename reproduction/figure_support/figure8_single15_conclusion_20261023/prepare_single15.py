"""Frozen two-case Single15 Figure 8 substitution. Never edits existing outputs."""
import os,sys
sys.dont_write_bytecode=True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
from pathlib import Path
import json,hashlib,csv,shutil,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
WS=ROOT.parents[1]
OLD=WS/'.review_tmp/rtma_manuscript_revision_20261022/figures/fig08'
OUT=ROOT/'figure08'
OUT.mkdir(exist_ok=True)
(OUT/'inputs').mkdir(exist_ok=True)
(OUT/'zero_fields').mkdir(exist_ok=True)
P=Path('H:/TandemDA_ThreeBranch_4Fold')
AR=P/'reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1'
sys.path.insert(0,str(P/'reset_local_inference_c100_20261012'))
import frozen_runtime as rt
torch.set_num_threads(4);torch.set_num_interop_threads(1)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dump=lambda p,v:Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
inventory=json.loads((WS/'.review_tmp/reset_inference_20261011/all_weights_preflight/all_download_inventory.json').read_text(encoding='utf-8-sig'))
names=['S_scale15_seed2026','S_seed2027','S_seed2028']
times={'cold':'2026021818','warm':'2025070100'}
data={};sources=[];checks=[];metric_rows=[];source_rows=[];start=time.monotonic()
for kind,t in times.items():
    src=OLD/'inputs'/f'{kind}_plot_data.npz'
    with np.load(src) as z: d={k:z[k] for k in z.files}
    assert str(d['valid_time'])==t
    sources.append(dict(path=str(src),sha256=sha(src),usage='accepted Figure08 reference geometry, Direct-DL, Stage1 and RTMA'))
    for k in ['B_real_full_K','B_zero_full_K','B_response_K','profile_B_C','innovation_B_K','input_innovation_B_K']:
        if k.startswith('innovation_'): d['innovation_S_K']=d[k].copy()
        if k.startswith('input_innovation_'): d['input_innovation_S_K']=d[k].copy()
        del d[k]
    arrays=[]
    for name in names:
        folder=AR/name/'real_c100_r00'
        manifest={r['valid_time']:r for r in csv.DictReader((folder/'field_manifest.csv').open(encoding='utf-8-sig'))}
        row=manifest[t];p=folder/row['file'];h=sha(p);a=np.load(p)
        assert h==row['sha256'] and a.shape==(534,701) and np.isfinite(a).all()
        arrays.append(a);sources.append(dict(path=str(p),sha256=h,usage='archived Single15 real analysis',model=name,time=t))
    d['S_real_full_K']=np.stack(arrays);d['S_zero_list']=[];data[kind]=d

for si,name in enumerate(names):
    item=next(x for x in inventory['formal_models'] if x['name']==name)
    ctx=rt.Context(item,device='cpu');m=ctx.modules
    assert ctx.experiment=='S' and ctx.obs_indices==[0,1,2,4] and ctx.terrain_n==8
    sm,bm=m['prepare'].source_tables(ctx.cfg,'test');roles=m['common'].roles()
    allowed={s for s,r in roles.items() if r['role']=='development'}
    held={s for s,r in roles.items() if r['role']=='permanent_holdout'}
    sources.append(dict(path=item['checkpoint'],sha256=item['checkpoint_sha256'],usage='frozen Single15 weights and normalization',model=name))
    for kind,t in times.items():
        d=data[kind];src=m['common'].resolve_source(sm[t]['sample_npz'],ctx.cfg)
        obs=m['prepare'].read_observations(src,allowed);ev=m['prepare'].read_observations(src,held)
        pool,_=m['features'].station_partition(obs['ids'],t,0)
        inputs=m['features'].nested_inputs(pool,t,0,1.,0)
        assert inputs==d['input_ids'].tolist() and not set(inputs)&held
        bg=d['Stage1_full_K'];bgsrc=m['common'].resolve_source(bm[t]['corrected_t2m_npy'],ctx.cfg)
        np.testing.assert_array_equal(bg,np.load(bgsrc).squeeze())
        np.testing.assert_array_equal(ctx.lat,d['latitude']);np.testing.assert_array_equal(ctx.lon,d['longitude'])
        both={k:np.concatenate((obs[k],ev[k])) for k in obs}
        sample=m['prepare'].build_sample(both,inputs,ev['ids'].tolist(),bg,np.full_like(bg,np.nan),ctx.lat,ctx.lon,False)
        zero=m['prepare'].build_sample(both,inputs,ev['ids'].tolist(),bg,np.full_like(bg,np.nan),ctx.lat,ctx.lon,True)
        np.testing.assert_array_equal(sample['obs_fields'][1:3],zero['obs_fields'][1:3])
        np.testing.assert_array_equal(sample['low_coverage'],zero['low_coverage'])
        np.testing.assert_array_equal(sample['input_ids'],zero['input_ids'])
        assert np.count_nonzero(zero['obs_fields'][[0,3,4,5,6,7]])==0
        row={'valid_time':t,'gfs_npy':bm[t]['gfs_npy']}
        pred=ctx.predict(sample,row);expected=d['S_real_full_K'][si]
        gap=float(np.abs(pred-expected).max());assert gap<=0.00025,(name,t,gap)
        zero_analysis=ctx.predict(zero,row)
        zp=OUT/'zero_fields'/f'{name}_zero_{t}.npy';np.save(zp,zero_analysis)
        d['S_zero_list'].append(zero_analysis)
        check=dict(model=name,time=t,real_replay_max_difference_K=gap,zero_shape=list(zero_analysis.shape),zero_finite=bool(np.isfinite(zero_analysis).all()),same_geometry=True,physical_innovations_zero=True,checkpoint_sha256=item['checkpoint_sha256'],zero_file_sha256=sha(zp))
        checks.append(check);dump(OUT/'progress.json',dict(completed=len(checks),total=6,checks=checks));print(json.dumps(check),flush=True)
        if si==0:
            for pp,usage in [(src,'actual GHCNh observations'),(bgsrc,'formal Stage1 corrected background')]:sources.append(dict(path=str(pp),sha256=sha(pp),usage=usage,time=t))
        pcc=m['features'].coordinates(ctx.lat,ctx.lon,d['path_latitude'].ravel(),d['path_longitude'].ravel())
        profiles=m['features'].sample_numpy(expected,pcc).reshape(d['path_distance_km'].shape).astype(np.float64)-273.15
        d.setdefault('S_profile_list',[]).append(profiles)
        cc=m['features'].coordinates(ctx.lat,ctx.lon,np.array([float(d['reference_lat'])]),np.array([float(d['reference_lon'])]))
        for method,rarr,zarr in [('Single15',expected,zero_analysis),('Direct-DL',d['A_real_full_K'][si],d['A_zero_full_K'][si])]:
            response=(rarr.astype(np.float64)-zarr.astype(np.float64))
            val=float(m['features'].sample_numpy(response,cc)[0]);iy=int(np.argmin(abs(ctx.lat-float(d['reference_lat']))));ix=int(np.argmin(abs(ctx.lon-float(d['reference_lon']))))
            source_rows.append(dict(case=kind,time=t,method=method,seed=2026+si,reference_id=str(d['reference_id']),source_bilinear_joint_response_K=val,nearest_node_joint_response_K=float(response[iy,ix]),source_innovation_K=float(d['innovation_S_K' if method=='Single15' else 'innovation_A_K'])))
            pr=m['features'].sample_numpy(rarr,pcc).reshape(d['path_distance_km'].shape).astype(np.float64)-273.15
            for j in range(2):metric_rows.append(dict(case=kind,time=t,path=j+1,method=method,seed=str(2026+si),RMSE_vs_RTMA_K=float(np.sqrt(np.mean((pr[j]-d['profile_RTMA_C'][j])**2))),MAE_vs_RTMA_K=float(np.mean(np.abs(pr[j]-d['profile_RTMA_C'][j])))))
    del ctx

preserved=[]
for kind,d in data.items():
    d['S_zero_full_K']=np.stack(d.pop('S_zero_list'))
    mean_response=(d['S_real_full_K'].astype(np.float64)-d['S_zero_full_K'].astype(np.float64)).mean(axis=0)
    (y0,y1),(x0,x1)=d['crop_yx'];d['S_response_K']=mean_response[y0:y1,x0:x1]
    d['profile_S_C']=np.stack(d.pop('S_profile_list')).mean(axis=0)
    for method,key in [('Single15','profile_S_C'),('Direct-DL','profile_A_C')]:
        for j in range(2):metric_rows.append(dict(case=kind,time=times[kind],path=j+1,method=method,seed='mean_field',RMSE_vs_RTMA_K=float(np.sqrt(np.mean((d[key][j]-d['profile_RTMA_C'][j])**2))),MAE_vs_RTMA_K=float(np.mean(np.abs(d[key][j]-d['profile_RTMA_C'][j])))))
    old=np.load(OLD/'inputs'/f'{kind}_plot_data.npz')
    for k in d:
        if k in old.files:np.testing.assert_array_equal(d[k],old[k])
    preserved.append(dict(case=kind,all_shared_fields_unchanged=True,S_map_minmax_K=[float(d['S_response_K'].min()),float(d['S_response_K'].max())]))
    np.savez_compressed(OUT/'inputs'/f'{kind}_plot_data.npz',**d)

for filename,rows in [('path_RTMA_scores.csv',metric_rows),('source_joint_responses.csv',source_rows)]:
    with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
shutil.copytree(OLD/'style',OUT/'style',dirs_exist_ok=True)
for n in ['PLOT_LIMITS.json','row_spacing_reference.json']:shutil.copy2(OLD/n,OUT/n)
audit=json.loads((OLD/'CASE_AUDIT.json').read_text(encoding='utf-8'))
audit['displayed_methods']=['Direct-DL','Single15'];audit['new_frozen_Single15_zero_inferences']=6
for case in audit['cases']:
    case['innovation_S_K']=case.pop('innovation_B_K')
    for station in case.get('current_local_input_candidates',[]):station['innovation_S_K']=station.pop('innovation_B_K')
dump(OUT/'CASE_AUDIT.json',audit)
plot=(OLD/'plot.py').read_text(encoding='utf-8').replace("['A','B']","['A','S']").replace("['Stage1','A','B','RTMA']","['Stage1','A','S','RTMA']")
plot=plot.replace('Original Figure08 2x4 case display using frozen current-model arrays only.','Figure08 2x4 case display: frozen Single15 replaces FiveScale only.')
plot=plot.replace("    colors['RTMA']=style['reference_product_colors']['HRRR']", "    colors['RTMA']=style['reference_product_colors']['HRRR']\n    # User approved retaining the original model blue in this figure only.\n    colors['S']=style['model_colors']['B']\n    style['model_linestyles']={**style['model_linestyles'],'S':'-'}")
plot=plot.replace("common_response_boundaries_K=bounds.tolist(),", "common_response_boundaries_K=bounds.tolist(),\n       Single15_style_override='User approved Figure08-only original model blue #2166AC solid; RTMA retains orange solid',")
(OUT/'plot.py').write_text(plot,encoding='utf-8')
dump(OUT/'source_manifest.json',sources)
dump(OUT/'QA_data.json',dict(status='PASS',new_training=False,new_zero_inferences=6,new_real_replays=6,models=names,seeds=[2026,2027,2028],times=times,precision='CPU FP32, same frozen_runtime.Context as previous accepted zero case calculations',checks=checks,preserved=preserved,archived_real_predictions_used=True,weights_and_normalization_frozen=True,metadata='B keys removed from new NPZ; S keys denote Single15; legacy original files unchanged',metric_scope='Path scores use 201 display interpolation points, are descriptive and not independent records. mean_field means RMSE of displayed three-seed-mean profile; individual seeds separately reported.',style='User approved Figure08-only Single15 blue #2166AC solid; RTMA retains orange solid. Same fonts, physical layout and +/-8K map scale.',elapsed_seconds=time.monotonic()-start))
print('COMPLETE',time.monotonic()-start,flush=True)
