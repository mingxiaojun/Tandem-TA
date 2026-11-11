"""Read-only diagnosis of the completed frozen joint-network experiment.

Full-test source/reference comparisons and existing prediction diagnostics.
Feature diagnostics use a predeclared 48-time sample: day 15 of each month,
at 00, 06, 12 and 18 UTC. No inference, fitting, or model selection.
"""
from pathlib import Path
import os, sys, json, csv, hashlib, io, math, time
from collections import defaultdict
sys.dont_write_bytecode = True
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ROOT = Path('H:/TandemDA_ThreeBranch_4Fold')
RUN = ROOT / 'reset_runs/joint_ghcnh_snotel_validation_20261019_v1'
OUT = Path('C:/Users/mingx/Documents/ChatGPT/AI资料同化/analysis_outputs/joint_network_diagnosis_20261020_v1')
SRC = ROOT / 'workbench/paper_figures_20261015_v16/fig10_snotel_new_network/current_result_audit/sources'
sys.path.insert(0, str(ROOT / 'reset_local_inference_c100_20261012'))
import frozen_runtime as rt


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, data):
    p = OUT / name
    assert not p.exists(), p
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def csvsave(name, rows):
    assert rows
    with (OUT / name).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def mom(error):
    e = np.asarray(error, np.float64)
    return np.array([e.size, e.sum(), np.abs(e).sum(), np.square(e).sum()])


def metrics(m):
    n, e, ae, se = np.moveaxis(m, -1, 0)
    return np.stack([np.sqrt(se/n), ae/n, e/n], axis=-1)


def xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], axis=-1)


def distmatrix(a_lat, a_lon, b_lat, b_lon):
    a, b = xyz(a_lat, a_lon), xyz(b_lat, b_lon)
    return 6371.0088 * 2 * np.arcsin(np.minimum(1, np.linalg.norm(a[:,None]-b[None], axis=-1)/2))


def finish_source(acc):
    rows = []
    for (population, grouping, group), value in sorted(acc.items()):
        if value[0] == 0: continue
        n, e, ae, se, ie, ise = value
        rows.append(dict(Population=population, Grouping=grouping, Group=group, Records=int(n),
                         ObsMinusHRRR_bias_K=e/n, ObsMinusHRRR_RMSE_K=np.sqrt(se/n),
                         ObsMinusHRRR_MAE_K=ae/n, ObsMinusHRRR_centered_RMS_K=np.sqrt(max(0,se/n-(e/n)**2)),
                         ObsMinusBackground_mean_K=ie/n, ObsMinusBackground_RMS_K=np.sqrt(ise/n)))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    contract = read(RUN/'RUN_CONTRACT.json'); verified = read(RUN/'VERIFIED.json')
    assert verified['status'] == 'pass' and verified['contract_sha256'] == sha(RUN/'RUN_CONTRACT.json')
    context = rt.Context(contract['models'][0], device='cpu')
    m, cfg, lat, lon = context.modules, context.cfg, context.lat, context.lon
    roles = m['common'].roles()
    dev = sorted(k for k,v in roles.items() if v['role']=='development')
    held = sorted(k for k,v in roles.items() if v['role']=='permanent_holdout')
    sm, bm = m['prepare'].source_tables(cfg,'test')
    with np.load(SRC/'snotel_uv_test.npz') as z: ext={k:z[k] for k in z.files}
    sid=ext['station_id'].astype(str); slat=ext['lat'].astype(np.float32); slon=ext['lon'].astype(np.float32)
    selev=ext['elevation_m'].astype(np.float64); sobs=ext['obs_t2m_k'].astype(np.float32)
    u=ext['role'].astype(str)=='U'; v=~u
    assert u.sum()==528 and v.sum()==226
    sc=m['features'].coordinates(lat,lon,slat,slon)
    with np.load(ROOT/'workbench/paper_figures_20261015_v16/land_display_mask.npz') as z: land=z['land'].astype(bool)
    times=contract['times']; assert times==sorted(sm) and len(times)==1460
    selected=[t for t in times if t[6:8]=='15']; assert len(selected)==48
    save('PROTOCOL.json',dict(source_run=str(RUN), source_contract_sha256=sha(RUN/'RUN_CONTRACT.json'),
         verified_sha256=sha(RUN/'VERIFIED.json'), code_sha256=contract['frozen_release_sha256'],
         times=len(times), feature_times=selected, feature_selection='Each month day 15, all four UTC slots',
         new_inference=False, fitting=False, source_error_sign='Observation minus bilinearly sampled reference',
         comparison_scope='Source-reference differences do not identify observation measurement error',
         diagnostic_script_sha256=sha(__file__)))
    source_acc=defaultdict(lambda:np.zeros(6,np.float64)); all_mom=[]; stations={}; decomp=defaultdict(lambda:np.zeros((3,3),np.float64))
    distance_mom=defaultdict(lambda:np.zeros((3,3,4),np.float64))
    feature_rows=[]; channel_rows=[]; sample_grid=[]; elevation_rows=[]
    source_record=[]; match_record=[]
    names=['GHCNh-input','SNOTEL-input','GHCNh-holdout','SNOTEL-holdout']
    allg=sorted(roles); gi_map={s:i for i,s in enumerate(allg)}
    glat=np.array([float(roles[s]['lat']) for s in allg]); glon=np.array([float(roles[s]['lon']) for s in allg])
    gelev=np.array([float(roles[s]['elev_m']) for s in allg])
    gdists=distmatrix(glat,glon,slat[u],slon[u]); suidx=np.flatnonzero(u)
    elev_edges=np.array([500,1500,2500]); elev_labels=['below_500m','500_to_1500m','1500_to_2500m','at_least_2500m']
    dist_edges=np.array([25,50,100,200]); dist_labels=['below_25km','25_to_50km','50_to_100km','100_to_200km','at_least_200km']
    for pop, heights in [('GHCNh-candidates',gelev[[gi_map[s] for s in dev]]),('GHCNh-holdouts',gelev[[gi_map[s] for s in held]]),('SNOTEL-inputs',selev[u]),('SNOTEL-holdouts',selev[v])]:
        elevation_rows.append(dict(Population=pop, Stations=len(heights), ElevationMean_m=float(heights.mean()),
            ElevationMedian_m=float(np.median(heights)), ElevationP10_m=float(np.percentile(heights,10)),
            ElevationP90_m=float(np.percentile(heights,90))))
    begun=time.monotonic()
    for i,t in enumerate(times):
        receipt=read(RUN/'chunks'/f'{t}.json'); cp=RUN/'chunks'/f'{t}.npz'
        payload=cp.read_bytes(); assert hashlib.sha256(payload).hexdigest()==receipt['chunk_sha256']
        with np.load(io.BytesIO(payload),allow_pickle=False) as z: chunk={k:z[k] for k in z.files}
        all_mom.append(chunk['moments'])
        for q,prefix in enumerate(['ghcnh','snotel']):
            ids=chunk[prefix+'_ids'].astype(str); obs=chunk[prefix+'_observed_k'].astype(np.float64)
            valid=np.isfinite(obs); ids=ids[valid]; obs=obs[valid]
            errors=chunk[prefix+'_prediction_k'][:,:,valid].astype(np.float64)-obs[None,None]
            expected=np.stack([np.full(errors.shape[:2],len(ids)),errors.sum(-1),np.abs(errors).sum(-1),(errors**2).sum(-1)],axis=-1)
            np.testing.assert_allclose(expected,chunk['moments'][:,:,q],rtol=1e-12,atol=1e-8)
            delta=errors[:,2]-errors[:,0]
            decomp[prefix]+=np.stack([np.sum(2*errors[:,0]*delta,axis=-1),np.sum(delta**2,axis=-1),np.full(3,len(ids))],axis=-1)
            for j,station in enumerate(ids):
                if station not in stations: stations[station]=np.zeros((3,3,4))
                e=errors[:,:,j]
                stations[station]+=np.stack([np.ones_like(e),e,np.abs(e),e**2],axis=-1)
            if q==0:
                active=np.isfinite(sobs[i,u]); d=gdists[[gi_map[s] for s in ids]][:,active].min(axis=1)
                for b,label in enumerate(dist_labels):
                    e=errors[:,:,np.searchsorted(dist_edges,d,side='right')==b]
                    if e.shape[-1]: distance_mom[label]+=np.stack([np.full(e.shape[:2],e.shape[-1]),e.sum(-1),np.abs(e).sum(-1),(e**2).sum(-1)],axis=-1)
        bgpath=m['common'].resolve_source(bm[t]['corrected_t2m_npy'],cfg)
        refpath=m['common'].resolve_source(bm[t]['hrrr_t2m_npy'],cfg)
        bg=np.asarray(np.load(bgpath),np.float32).squeeze(); ref=np.asarray(np.load(refpath),np.float32).squeeze()
        assert hashlib.sha256(np.ascontiguousarray(bg).tobytes()).hexdigest()==receipt['source_inputs']['background_array_sha256']
        assert hashlib.sha256(np.ascontiguousarray(ref).tobytes()).hexdigest()==receipt['source_inputs']['reference_array_sha256']
        source=m['common'].resolve_source(sm[t]['sample_npz'],cfg)
        g=m['prepare'].read_observations(source,set(roles))
        gp=m['features'].coordinates(lat,lon,g['lat'],g['lon']); gr=m['features'].sample_numpy(ref,gp); gb=m['features'].sample_numpy(bg,gp)
        sr=m['features'].sample_numpy(ref,sc); sb=m['features'].sample_numpy(bg,sc)
        active_g=set(receipt['source_inputs']['GHCNh_input_ids']); active_s=set(receipt['source_inputs']['SNOTEL_input_ids'])
        ginput=np.array([s in active_g for s in g['ids']]); ghold=np.array([s in held for s in g['ids']])
        sinput=u&np.isfinite(sobs[i]); shold=v&np.isfinite(sobs[i])
        assert set(sid[sinput])==active_s and int(ginput.sum())==len(active_g)
        ge=np.array([float(roles[s]['elev_m']) for s in g['ids']])
        populations=[(g['obs'][ginput],gr[ginput],gb[ginput],ge[ginput],g['ids'][ginput]),
                     (sobs[i,sinput],sr[sinput],sb[sinput],selev[sinput],sid[sinput]),
                     (g['obs'][ghold],gr[ghold],gb[ghold],ge[ghold],g['ids'][ghold]),
                     (sobs[i,shold],sr[shold],sb[shold],selev[shold],sid[shold])]
        for p,(observed,r,b,h,ids) in enumerate(populations):
            error=observed.astype(np.float64)-r.astype(np.float64); inn=observed.astype(np.float64)-b.astype(np.float64)
            eb=np.searchsorted(elev_edges,h,side='right')
            for grouping,groups in [('all',[('all',np.ones(len(error),bool))]),('month',[(t[:6],np.ones(len(error),bool))]),('UTC',[(t[8:],np.ones(len(error),bool))]),('elevation',[(label,eb==j) for j,label in enumerate(elev_labels)])]:
                for group,keep in groups:
                    e,iv=error[keep],inn[keep]
                    source_acc[(names[p],grouping,group)]+=np.array([len(e),e.sum(),np.abs(e).sum(),(e*e).sum(),iv.sum(),(iv*iv).sum()])
            if p<2:
                source_record.append((np.full(len(error),i,np.int16),np.full(len(error),p,np.int8),ids,error.astype(np.float32),inn.astype(np.float32)))
        # Pair each active SNOTEL input with the nearest active GHCNh input
        # within 25 km and 250 m reported elevation difference, same time.
        gids=g['ids'][ginput]; sids=sid[sinput]; gidx=[gi_map[s] for s in gids]
        dd=gdists[gidx][:,np.isfinite(sobs[i,u])]
        hdiff=np.abs(ge[ginput,None]-selev[sinput][None,:])
        allowed=(dd<=25)&(hdiff<=250)
        best=np.where(allowed,dd,np.inf).argmin(axis=0); ok=allowed[best,np.arange(len(sids))]
        if ok.any():
            e_g=populations[0][0].astype(np.float64)-populations[0][1].astype(np.float64)
            e_s=populations[1][0].astype(np.float64)-populations[1][1].astype(np.float64)
            match_record.append((np.full(ok.sum(),i,np.int16),gids[best[ok]],sids[ok],e_g[best[ok]],e_s[ok]))
        if t in selected:
            feature_diagnostics(context,t,bg,ref,g,ginput,sid[sinput],slat[sinput],slon[sinput],sobs[i,sinput],
                                land,chunk,receipt,feature_rows,channel_rows,sample_grid)
        if (i+1)%50==0 or i==0 or i==1459:
            print(json.dumps(dict(stage='diagnostic',completed=i+1,total=1460,feature_times=len(feature_rows)//10,elapsed_seconds=round(time.monotonic()-begun,1))),flush=True)
    all_mom=np.stack(all_mom); total=all_mom.sum(0)
    temporal=[]; variance=[]; station_rows=[]; distance_rows=[]
    for q,target in enumerate(contract['targets']):
        for k,seed in enumerate(contract['seeds']):
            n=total[k,0,q,0]; b0=total[k,0,q,1]/n; b1=total[k,2,q,1]/n
            dm=(total[k,2,q,3]-total[k,0,q,3])/n; db=b1*b1-b0*b0
            variance.append(dict(Target=target,Seed=seed,DeltaMSE_K2=dm,BiasSquaredChange_K2=db,
                CenteredMSEChange_K2=dm-db,BiasSquaredShare=db/dm))
        for grouping,labels in [('month',sorted(set(t[:6] for t in times))),('UTC',['00','06','12','18'])]:
            for label in labels:
                keep=np.array([(t[:6] if grouping=='month' else t[8:])==label for t in times])
                mm=all_mom[keep].sum(0)[:,:,q]; mmv=metrics(mm)
                temporal.append(dict(Target=target,Grouping=grouping,Group=label,RecordsPerSeed=int(mm[0,0,0]),
                    GHCNhOnly_RMSE_K=float(mmv[:,0,0].mean()),SNOTELOnly_RMSE_K=float(mmv[:,1,0].mean()),
                    Joint_RMSE_K=float(mmv[:,2,0].mean()),JointMinusGHCNh_RMSE_K=float((mmv[:,2,0]-mmv[:,0,0]).mean())))
    for station,a in stations.items():
        mm=metrics(a).mean(0)
        station_rows.append(dict(Station=station,Network='SNOTEL' if station.startswith('SNTL:') else 'GHCNh',
            Records=int(a[0,0,0]),GHCNhOnly_RMSE_K=mm[0,0],SNOTELOnly_RMSE_K=mm[1,0],Joint_RMSE_K=mm[2,0],
            JointMinusGHCNh_RMSE_K=mm[2,0]-mm[0,0],DeltaSSE_K2=float((a[:,2,3]-a[:,0,3]).mean()),
            GHCNhOnly_Bias_K=mm[0,2],Joint_Bias_K=mm[2,2]))
    for label,a in distance_mom.items():
        mm=metrics(a).mean(0)
        distance_rows.append(dict(DistanceToActiveSNOTEL=label,Records=int(a[0,0,0]),
            GHCNhOnly_RMSE_K=mm[0,0],Joint_RMSE_K=mm[2,0],JointMinusGHCNh_RMSE_K=mm[2,0]-mm[0,0],
            DeltaSSE_K2=float((a[:,2,3]-a[:,0,3]).mean())))
    source_rows=finish_source(source_acc)
    csvsave('source_reference_metrics.csv',source_rows); csvsave('source_elevations.csv',elevation_rows)
    csvsave('error_bias_variance_decomposition.csv',variance); csvsave('temporal_results.csv',temporal)
    csvsave('station_results.csv',station_rows); csvsave('ghcnh_distance_results.csv',distance_rows)
    csvsave('feature_changes_48times.csv',feature_rows); csvsave('normalized_channels_48times.csv',channel_rows)
    csvsave('grid_response_sample_48times.csv',sample_grid)
    np.savez_compressed(OUT/'source_input_records.npz',time_index=np.concatenate([r[0] for r in source_record]),
        network=np.concatenate([r[1] for r in source_record]),station_id=np.concatenate([r[2] for r in source_record]),
        obs_minus_hrrr_K=np.concatenate([r[3] for r in source_record]),innovation_K=np.concatenate([r[4] for r in source_record]),valid_time=np.array(times))
    matched=[]
    if match_record:
        eg=np.concatenate([r[3] for r in match_record]); es=np.concatenate([r[4] for r in match_record])
        for name,e in [('GHCNh',eg),('SNOTEL',es)]:
            matched.append(dict(Network=name,MatchedRecords=len(e),UniqueGHCNh=len(set(np.concatenate([r[1] for r in match_record]))),
                UniqueSNOTEL=len(set(np.concatenate([r[2] for r in match_record]))),RMSE_K=float(np.sqrt(np.mean(e*e))),
                Bias_K=float(e.mean()),CenteredRMS_K=float(e.std()),Matching='Same time; nearest active GHCNh within 25 km and 250 m; GHCNh may be reused'))
        csvsave('matched_source_reference_metrics.csv',matched)
    result=dict(status='complete',protocol_sha256=sha(OUT/'PROTOCOL.json'),
        source_overall=[r for r in source_rows if r['Grouping']=='all'],source_elevations=elevation_rows,
        matched=matched,variance_decomposition=variance,distance=distance_rows,
        station_counts={n:dict(total=sum(r['Network']==n for r in station_rows),worsened=sum(r['Network']==n and r['JointMinusGHCNh_RMSE_K']>0 for r in station_rows)) for n in ['GHCNh','SNOTEL']},
        error_increment_decomposition={key:value.tolist() for key,value in decomp.items()},
        files=[dict(path=str(p),sha256=sha(p)) for p in OUT.iterdir() if p.is_file()])
    save('RESULTS.json',result)
    print(json.dumps(dict(status='complete',output=str(OUT),summary=result['source_overall'],matched=matched),ensure_ascii=False),flush=True)


def feature_diagnostics(c,t,bg,ref,g,ginput,si,slat,slon,sobs,land,chunk,receipt,rows,channels,grid):
    f=c.modules['features']; lat,lon=c.lat,c.lon
    order=np.argsort(g['ids'][ginput]); ga=g['lat'][ginput][order]; go=g['lon'][ginput][order]; gv=g['obs'][ginput][order]
    so=np.argsort(si); slat,slon,sobs,si=slat[so],slon[so],sobs[so],si[so]
    gids=g['ids'][ginput][order]; both_ids=np.concatenate([gids,si]); order=np.argsort(both_ids)
    la=np.concatenate([ga,slat])[order]; lo=np.concatenate([go,slon])[order]; vv=np.concatenate([gv,sobs])[order]
    fg,_=f.observation_fields(bg,lat,lon,ga,go,gv); fs,_=f.observation_fields(bg,lat,lon,slat,slon,sobs)
    fj,_=f.observation_fields(bg,lat,lon,la,lo,vv)
    assert hashlib.sha256(np.ascontiguousarray(fj).tobytes()).hexdigest()==receipt['joint_features_sha256']
    counts=[]
    for a,b in [(ga,go),(slat,slon)]:
        y=np.abs(lat[:,None]-a[None,:]).argmin(0); x=np.abs(lon[:,None]-b[None,:]).argmin(0)
        count=np.zeros_like(bg); np.add.at(count,(y,x),1); counts.append(count)
    qids=chunk['ghcnh_ids'].astype(str); byid={s:i for i,s in enumerate(g['ids'])}; ii=[byid[s] for s in qids]
    qc=f.coordinates(lat,lon,g['lat'][ii],g['lon'][ii])
    dy=abs(np.median(np.diff(lat)))*111.32; dx=abs(np.median(np.diff(lon)))*111.32*math.cos(math.radians(float(lat.mean())))
    for k,r in enumerate(f.SCALES):
        sigma=(r/dy,r/dx); norm=f.kernel_sum(sigma[0])*f.kernel_sum(sigma[1])
        wg,ws=[gaussian_filter(count,sigma,mode='constant',cval=0,truncate=4)*norm for count in counts]
        frac=np.divide(ws,wg+ws,out=np.zeros_like(ws),where=(wg+ws)>1e-6)
        retain=(1+wg)/(1+wg+ws)
        for name,select in [('GHCNh holdouts',lambda a:f.sample_numpy(a,qc)),('HRRR land grid',lambda a:a[land])]:
            fracq=select(frac); wq=select(wg+ws); valid=wq>1e-3
            rows.append(dict(Time=t,Scale_km=r,Target=name,MeanSNOTELKernelFraction=float(fracq[valid].mean()),
                FractionSNOTELWeightAboveHalf=float((fracq[valid]>.5).mean()),MeanGHCNhCoefficientRetention=float(select(retain).mean()),
                GHCNhOnlyFeatureRMS_K=float(np.sqrt(np.mean(select(fg[k+3]).astype(float)**2))),
                JointFeatureRMS_K=float(np.sqrt(np.mean(select(fj[k+3]).astype(float)**2))),
                FeatureChangeRMS_K=float(np.sqrt(np.mean(select(fj[k+3]-fg[k+3]).astype(float)**2))),
                MeanOriginalSupport=float(select(wg).mean()),MeanJointSupport=float(select(wg+ws).mean())))
    for scheme,fields in [('GHCNh-only',fg),('SNOTEL-only',fs),('Joint',fj)]:
        normalized=c.modules['data'].normalize(fields,c.stats['obs'])
        for k in [0,3,4,5,6,7]:
            x=normalized[k,land].astype(float)
            channels.append(dict(Time=t,Scheme=scheme,Channel=k,NormalizedRMS=float(np.sqrt(np.mean(x*x))),
                AbsAbove5Fraction=float((np.abs(x)>5).mean()),AbsP99=float(np.percentile(np.abs(x),99))))
    # Read only the already-saved fields for these predeclared times.
    for seed in [2026,2027,2028]:
        pg=next(a for a in receipt['reused_fields'] if a['seed']==seed and a['scheme']=='GHCNh-only')
        pj=next(a for a in receipt['new_fields'] if a['seed']==seed)
        arrays=[]
        for entry in [pg,pj]:
            payload=Path(entry['path']).read_bytes(); assert hashlib.sha256(payload).hexdigest()==entry['sha256']
            arrays.append(np.load(io.BytesIO(payload),allow_pickle=False))
        e=arrays[0][land].astype(float)-ref[land].astype(float); d=arrays[1][land].astype(float)-arrays[0][land].astype(float)
        grid.append(dict(Time=t,Seed=seed,DeltaMSE_K2=float(np.mean(2*e*d+d*d)),
            CrossTerm_K2=float(np.mean(2*e*d)),ChangeSquared_K2=float(np.mean(d*d)),MeanChange_K=float(d.mean()),
            FractionSquaredErrorIncreased=float((2*e*d+d*d>0).mean())))


if __name__=='__main__':
    main()
