"""Recover reset training OOF moments and validation-only compact query data."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='2'
import argparse,csv,hashlib,importlib.util,json,time
from pathlib import Path
import numpy as np
from exact_query_operator import unit_embedding,projected_corner_bank,calibrated_background_variance


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def dump(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


class Data:
    def __init__(self,project):
        self.p=Path(project);p=self.p
        self.rolepath=p/'reset_training_v1/protocol/stations/station_roles.csv'
        assert sha(self.rolepath)=='e427d77fbd98071c86655aac67dd9ab7ad5d3a36b2770a17a25ff9a50cb611e4'
        self.roles=rows(self.rolepath);self.allowed={r['station_id'] for r in self.roles if r['role']=='development'}
        self.held={r['station_id'] for r in self.roles if r['role']=='permanent_holdout'}
        self.dev=sorted([r for r in self.roles if r['role']=='development'],key=lambda r:r['station_id'])
        self.ids=np.array([r['station_id'] for r in self.dev]);self.lookup={s:i for i,s in enumerate(self.ids)}
        self.la=np.array([float(r['lat']) for r in self.dev],np.float32)
        self.lo=np.array([float(r['lon']) for r in self.dev],np.float32)
        self.features=module('reset_features_oi_prepare',p/'reset_training_v1/tandem_reset/features.py')
        self.original=module('oi_common_prepare',p/'oi/scripts/oi_common.py')
        self.geo_path=p/'runs/threebranch4_run01/paper_analysis_v1/local_rtma_bridge_v1/paper_v12_recompute/server_package/inputs/geometry.npz'
        with np.load(self.geo_path) as z:self.geo={k:z[k] for k in ('latitude','longitude','elevation_m','land')}
        self.lat=self.geo['latitude'];self.lon=self.geo['longitude'];self.shape=self.geo['elevation_m'].shape
        assert self.shape==(534,701) and int(self.geo['land'].sum())==346174
        yy,xx=np.meshgrid(self.lat,self.lon,indexing='ij')
        self.unit=unit_embedding(yy.ravel(),xx.ravel(),self.geo['elevation_m'].ravel())
        self.idx,self.w=self.original.bilinear_stencil(self.lat,self.lon,self.la,self.lo)
        self.resetcoords=self.features.coordinates(self.lat,self.lon,self.la,self.lo)
    def mapped(self,s):
        prefix='/online1/linxin_group/wangmingming/AI/TandemDA_ThreeBranch_4Fold/'
        if not s.startswith(prefix):raise ValueError(s)
        q=self.p/s[len(prefix):]
        if not q.is_file():raise FileNotFoundError(q)
        return q
    def source(self,split,t):
        q=self.p/f'runs/threebranch4_run01/stage2_rational_product_9ch/station_contract/samples/{split}/stage2-{split}-valid-{t}-r00.npz'
        with np.load(q,allow_pickle=False) as z:
            ids=z['all_station_id'].astype(str);keep=np.array([s in self.allowed for s in ids])
            sid=ids[keep];la=z['all_lat'][keep].astype(np.float32);lo=z['all_lon'][keep].astype(np.float32)
            obs=z['all_obs_t2m_k'][keep].astype(np.float32)
        good=np.isfinite(obs)&np.isfinite(la)&np.isfinite(lo)
        sid,la,lo,obs=sid[good],la[good],lo[good],obs[good]
        jj=np.array([self.lookup[s] for s in sid]);np.testing.assert_array_equal(la,self.la[jj]);np.testing.assert_array_equal(lo,self.lo[jj])
        return {'ids':sid,'lat':la,'lon':lo,'obs':obs,'path':q,'index':{s:i for i,s in enumerate(sid)}}
    def membership(self,d,t):
        pool,query=self.features.station_partition(d['ids'],t,0)
        use=self.features.nested_inputs(pool,t,0,1.)
        assert set(use)|set(query)==set(d['ids']) and not set(use)&set(query)
        assert not (set(use)|set(query))&self.held
        return use,query


def calibration(data,out):
    begin=time.monotonic();p=data.p
    manifest=p/'runs/threebranch4_run01/backgrounds/hybrid/manifest_train.csv';records=rows(manifest)
    assert len(records)==2922 and len({r['valid_time'] for r in records})==2922
    records.sort(key=lambda r:r['valid_time'])
    foldsets={}
    for f in ('F1','F2','F3','F4'):
        foldsets[f]={s:{r['valid_time'] for r in rows(p/f'runs/threebranch4_run01/fold_plan/{f}/manifest_{s}.csv')} for s in ('train','val','heldout')}
    n=np.zeros(len(data.ids),np.int64);mean=np.zeros(len(data.ids));m2=np.zeros(len(data.ids));sources=[]
    stream=hashlib.sha256()
    for j,r in enumerate(records):
        t=r['valid_time'];f=r['source_model']
        assert r['split']=='train' and '2023010100'<=t<='2024123118'
        assert f in foldsets and t in foldsets[f]['heldout'] and t not in foldsets[f]['train']|foldsets[f]['val']
        d=data.source('train',t);use,_=data.membership(d,t)
        active=np.array([data.lookup[s] for s in use]);ii=np.array([d['index'][s] for s in use])
        field=data.mapped(r['corrected_t2m_npy']);payload=field.read_bytes()
        import io
        bg=np.load(io.BytesIO(payload),allow_pickle=False).astype(np.float32).reshape(data.shape)
        assert np.isfinite(bg).all()
        obs=d['obs'][ii].astype(np.float64)
        innovation=obs-data.original.sample_stencil(bg,data.idx[active],data.w[active])
        n[active]+=1;delta=innovation-mean[active];mean[active]+=delta/n[active];m2[active]+=delta*(innovation-mean[active])
        stream.update(t.encode());stream.update('\n'.join(use).encode());stream.update(np.asarray(innovation,dtype='<f8').tobytes())
        sources.append({'time':t,'fold':f,'background_path':str(field),'background_sha256':hashlib.sha256(payload).hexdigest(),
                        'station_sha256':sha(d['path']),'inputs':len(use)})
        if (j+1)%250==0:print(json.dumps({'phase':'training_OOF_moments','times':j+1,'records':int(n.sum()),'seconds':time.monotonic()-begin}),flush=True)
    yy,xx=np.meshgrid(data.lat,data.lon,indexing='ij')
    cfg={'covariance':{'earth_radius_km':6371.0088,'horizontal_scale_km':43.,'vertical_scale_m':500.}}
    grid=data.original.embedding(yy.ravel(),xx.ravel(),data.geo['elevation_m'].ravel(),cfg)
    q=data.original.station_q({'grid_xyz_scaled':grid},data.idx,data.w)
    vb=calibrated_background_variance(n,m2,q,1.)
    result={'status':'REGENERATED_PENDING_ORIGINAL_MATCH','train_times':len(records),'effective_stations':int((n>=2).sum()),
            'input_station_time_records':int(n.sum()),'sigma_background_K':float(np.sqrt(vb)),'variance_background_K2':vb,
            'original_sigma_background_K':1.7266971575975143,'sigma_absolute_difference_K':abs(np.sqrt(vb)-1.7266971575975143),
            'training_only':True,'OOF_verified':True,'permanent_holdout_used':False,'HRRR_used':False,'test_used':False,
            'original_calibration_counts_match':int((n>=2).sum())==446 and int(n.sum())==840095,
            'stream_digest_regeneration_convention_sha256':stream.hexdigest(),'geometry_sha256':sha(data.geo_path),
            'training_manifest_sha256':sha(manifest),'seconds':time.monotonic()-begin}
    match=result['original_calibration_counts_match'] and result['sigma_absolute_difference_K']<1e-10
    result['status']='PASS_ORIGINAL_AMPLITUDE_REPRODUCED' if match else 'FAIL_ORIGINAL_AMPLITUDE_NOT_REPRODUCED'
    np.savez(out/'training_moments.npz',station_ids=data.ids,n=n,mean_innovation_K=mean,centered_m2_K2=m2,q_original=q,
             latitude=data.la,longitude=data.lo,stencil_indices=data.idx,stencil_weights=data.w)
    with (out/'training_calibration_statistics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['station_id','n','mean_innovation_K','centered_m2_K2','q_original_43km_500m'])
        w.writerows(zip(data.ids,n,mean,m2,q))
    dump(out/'training_calibration_receipt.json',result);dump(out/'training_sources.json',sources)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    if not match:raise ValueError('Original reset OI amplitude did not reproduce; stop before search')


def validation(data,out):
    begin=time.monotonic();folder=out/'compact_val';folder.mkdir(exist_ok=True)
    records=rows(data.p/'runs/threebranch4_run01/backgrounds/hybrid/manifest_val.csv');assert len(records)==724
    sources=[]
    for j,r in enumerate(sorted(records,key=lambda r:r['valid_time'])):
        t=r['valid_time'];assert r['split']=='val' and '2025010100'<=t<='2025063018'
        d=data.source('val',t);inputs,queries=data.membership(d,t)
        active=np.array([data.lookup[s] for s in inputs]);qi=np.array([data.lookup[s] for s in queries])
        ii=np.array([d['index'][s] for s in inputs]);qq=np.array([d['index'][s] for s in queries])
        field=data.mapped(r['corrected_t2m_npy']);payload=field.read_bytes()
        import io
        bg=np.load(io.BytesIO(payload),allow_pickle=False).astype(np.float32).reshape(data.shape)
        assert np.isfinite(bg).all()
        innovation=d['obs'][ii].astype(np.float64)-data.original.sample_stencil(bg,data.idx[active],data.w[active])
        np.savez(folder/f'{t}.npz',active=active,query=qi,input_innovation_K=innovation,
                 query_observations_K=d['obs'][qq],query_bg_corners_K=bg.ravel()[data.idx[qi]],
                 query_wx=data.resetcoords['wx'][qi],query_wy=data.resetcoords['wy'][qi])
        sources.append({'time':t,'station_path':str(d['path']),'station_sha256':sha(d['path']),
                        'background_path':str(field),'background_sha256':hashlib.sha256(payload).hexdigest(),
                        'compact_file_sha256':sha(folder/f'{t}.npz'),'input_records':len(active),'query_records':len(qi)})
        if (j+1)%200==0:print(json.dumps({'phase':'compact_validation','times':j+1,'seconds':time.monotonic()-begin}),flush=True)
    np.savez(out/'geometry_compact.npz',station_ids=data.ids,grid_unit_embedding=data.unit,stencil_indices=data.idx,
             stencil_weights=data.w,latitude=data.lat,longitude=data.lon,shape=np.array(data.shape))
    dump(out/'validation_sources.json',sources)
    dump(out/'validation_compact_receipt.json',{'status':'PASS','validation_times':724,'query_records':sum(r['query_records'] for r in sources),
        'input_records':sum(r['input_records'] for r in sources),'seconds':time.monotonic()-begin,'test_used':False,
        'permanent_holdout_used':False,'geometry_sha256':sha(data.geo_path)})


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--project',required=True,type=Path);a.add_argument('--out',required=True,type=Path)
    a.add_argument('--phase',choices=('calibration','validation'),required=True);args=a.parse_args()
    args.out.mkdir(parents=True,exist_ok=True);data=Data(args.project)
    (calibration if args.phase=='calibration' else validation)(data,args.out)
