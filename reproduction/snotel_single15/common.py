"""Common frozen data contract. Prior experiments are read-only."""
import os, sys, json, hashlib, csv, io, uuid, time, importlib.util
from pathlib import Path
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(key, '2')
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = Path('H:/TandemDA_ThreeBranch_4Fold')
ARCHIVE = PROJECT/'reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1'
JOINT = PROJECT/'reset_runs/joint_ghcnh_snotel_validation_20261019_v1'
SNFILE = PROJECT/'workbench/paper_figures_20261015_v16/fig10_snotel_new_network/current_result_audit/sources/snotel_uv_test.npz'
SCHEMES = ['GHCNh-only','SNOTEL-only','Joint','SNOTEL-zero']
TARGETS = ['GHCNh holdouts','SNOTEL holdouts','RTMA land grid']
SEEDS = [2026,2027,2028]
MODEL_NAMES = ['S_scale15_seed2026','S_seed2027','S_seed2028']
PILOT_TIMES = ['2025070100','2025123118','2026063018']

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''): h.update(b)
    return h.hexdigest()
def ash(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def jhash(v): return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def destination(p):
    p=Path(p); assert p.resolve().is_relative_to(ROOT.resolve()),p
    p.parent.mkdir(parents=True,exist_ok=True);return p
def dump(p,v):
    p=destination(p);tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.part')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for attempt in range(40):
        try: os.replace(tmp,p);break
        except PermissionError:
            if attempt==39:raise
            time.sleep(.25)
def arrays(p,**kw):
    p=destination(p);assert not p.exists(),p
    tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.part')
    with tmp.open('xb') as f:
        if p.suffix=='.npy':np.save(f,kw['array'],allow_pickle=False)
        else:np.savez_compressed(f,**kw)
    os.replace(tmp,p)
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def moments(pred,obs):
    e=np.asarray(pred,np.float64)-np.asarray(obs,np.float64);assert np.isfinite(e).all()
    return np.array([e.size,e.sum(),np.abs(e).sum(),np.square(e).sum()],np.float64)
def gap(a,b):
    d=np.asarray(a,np.float64)-np.asarray(b,np.float64)
    v=dict(max_abs_K=float(abs(d).max()),rms_K=float(np.sqrt(np.mean(d*d))))
    assert v['max_abs_K']<=1e-4 and v['rms_K']<=1e-5,v
    return v

class Assets:
    def __init__(self):
        sys.path.insert(0,str(PROJECT/'reset_local_inference_c100_20261012'))
        import frozen_runtime as rt
        self.rt=rt;self.m=rt.import_release('reset_training_v1')
        self.cfg=self.m['common'].load_config(PROJECT/'reset_training_v1/configs/local.json')
        self.lat,self.lon,_,_=self.m['prepare'].load_grid(self.cfg)
        self.sm,self.bm=self.m['prepare'].source_tables(self.cfg,'test')
        self.contract=read(JOINT/'RUN_CONTRACT.json');self.old_contract_sha=sha(JOINT/'RUN_CONTRACT.json')
        verified=read(JOINT/'VERIFIED.json')
        assert verified['status']=='pass' and verified['contract_sha256']==self.old_contract_sha
        self.times=self.contract['times'];assert self.times==sorted(self.sm)==sorted(self.bm)
        assert len(self.times)==1460 and self.times[0]=='2025070100' and self.times[-1]=='2026063018'
        self.timeindex={t:i for i,t in enumerate(self.times)}
        assert sha(SNFILE)==self.contract['immutable_sources'][str(SNFILE)]
        with np.load(SNFILE,allow_pickle=False) as z:self.ext={k:z[k] for k in z.files}
        self.sids=self.ext['station_id'].astype(str);self.U=self.ext['role'].astype(str)=='U';self.V=self.ext['role'].astype(str)=='V'
        self.slat=self.ext['lat'].astype(np.float32);self.slon=self.ext['lon'].astype(np.float32);self.sobs=self.ext['obs_t2m_k'].astype(np.float32)
        assert self.U.sum()==528 and self.V.sum()==226 and self.sobs.shape==(1460,754)
        assert self.ext['valid_time'].astype(str).tolist()==self.times and np.isfinite(self.sobs[:,self.V]).sum()==327884
        self.scoords=self.m['features'].coordinates(self.lat,self.lon,self.slat[self.V],self.slon[self.V])
        self.roles=self.m['common'].roles();self.dev={s for s,r in self.roles.items() if r['role']=='development'}
        self.held={s for s,r in self.roles.items() if r['role']=='permanent_holdout'}
        assert len(self.dev)==447 and len(self.held)==112 and not set(self.sids)&set(self.roles)
        self.forbidden=self.held|set(self.sids[self.V])
        self.geofile=PROJECT/'runs/threebranch4_run01/paper_analysis_v1/local_rtma_bridge_v1/paper_v12_recompute/server_package/inputs/geometry.npz'
        with np.load(self.geofile) as z:self.geo={k:z[k] for k in ['latitude','longitude','elevation_m','land']}
        np.testing.assert_array_equal(self.lat,self.geo['latitude']);np.testing.assert_array_equal(self.lon,self.geo['longitude'])
        self.land=self.geo['land'].astype(bool);self.shape=self.land.shape;assert self.shape==(534,701) and self.land.sum()==346174
        inventory=read(ARCHIVE/'download_inventory.json')['formal_models']
        self.items=[next(x for x in inventory if x['name']==name) for name in MODEL_NAMES]
        self.manifests=[]
        for item in self.items:
            assert item['experiment']=='S' and item['single_scale']==15
            assert sha(item['checkpoint'])==item['checkpoint_sha256']
            base=ARCHIVE/item['name']/'real_c100_r00'
            rows=list(csv.DictReader((base/'field_manifest.csv').open(encoding='utf-8-sig')))
            assert [r['valid_time'] for r in rows]==self.times
            self.manifests.append((base,{r['valid_time']:r for r in rows}))
        self.rtma_code=ROOT/'support/rtma/common.py'
        self.rc=module('single15_snotel_rtma_reference',self.rtma_code)
        qa=read(self.rc.ROOT/'INTERPOLATION_QA.json')
        assert qa['status']=='PASS' and sha(self.rc.ROOT/'rtma_bilinear_stencil.npz')==qa['stencil_sha256']
        self.reader=self.rc.RTMAReader()
        np.testing.assert_array_equal(self.land,self.reader.land)
        self.rtma_old_config=self.rc.configurations()
        with np.load(self.rc.ROOT/'full/sufficient_statistics.npz') as z:
            self.rtma_old_stats=z['stats']
            assert z['times'].astype(str).tolist()==self.times
        self.rtma_old_indices=[next(j for j,c in enumerate(self.rtma_old_config) if c['model']=='Single15' and c['seed']==seed and c['coverage']==1.) for seed in SEEDS]
        source_paths=[SNFILE,self.geofile,JOINT/'RUN_CONTRACT.json',JOINT/'VERIFIED.json',Path(rt.__file__),Path(self.cfg['stage1_best']),self.rtma_code,self.rc.ROOT/'rtma_bilinear_stencil.npz',self.rc.ROOT/'INTERPOLATION_QA.json',self.rc.ROOT/'full/sufficient_statistics.npz',*[Path(x['checkpoint']) for x in self.items]]
        self.immutable={str(p):sha(p) for p in source_paths}

    def prepare(self,t):
        i=self.timeindex[t];receipt=read(JOINT/'chunks'/f'{t}.json')
        assert receipt['time']==t and receipt['contract_sha256']==self.old_contract_sha
        src=receipt['source_inputs'];chunkpath=JOINT/'chunks'/f'{t}.npz'
        assert sha(chunkpath)==receipt['chunk_sha256']
        with np.load(chunkpath,allow_pickle=False) as z:old={k:z[k] for k in z.files}
        fields=[]
        for key,digestkey in [('corrected_t2m_npy','background_array_sha256'),('hrrr_t2m_npy','reference_array_sha256')]:
            p=self.m['common'].resolve_source(self.bm[t][key],self.cfg)
            a=np.asarray(np.load(p),np.float32).squeeze();assert a.shape==self.shape and ash(a)==src[digestkey];fields.append(a)
        bg,ref=fields
        source=self.m['common'].resolve_source(self.sm[t]['sample_npz'],self.cfg);assert sha(source)==src['GHCNh_source_sha256']
        dev=self.m['prepare'].read_observations(source,self.dev);gh=self.m['prepare'].read_observations(source,self.held)
        gi,_=self.m['features'].station_partition(dev['ids'],t,0)
        finite=np.isfinite(self.sobs[i]);si=sorted(self.sids[self.U&finite].tolist());joint=sorted(gi+si)
        inputs=[gi,si,joint]
        for names,key in zip(inputs,['GHCNh_input_ids','SNOTEL_input_ids','Joint_input_ids']):
            assert names==src[key] and not set(names)&self.forbidden and len(set(names))==len(names)
        so=dict(ids=self.sids[finite],lat=self.slat[finite],lon=self.slon[finite],obs=self.sobs[i,finite])
        obs={k:np.concatenate([dev[k],gh[k],so[k]]) for k in dev}
        queries=sorted(gh['ids'].tolist()+self.sids[self.V&finite].tolist())
        assert len(set(obs['ids']))==len(obs['ids'])
        np.testing.assert_array_equal(gh['ids'],old['ghcnh_ids']);np.testing.assert_array_equal(gh['obs'],old['ghcnh_observed_k'])
        np.testing.assert_array_equal(self.sobs[i,self.V],old['snotel_observed_k'])
        gcoords=self.m['features'].coordinates(self.lat,self.lon,gh['lat'],gh['lon'])
        rtma,rtma_meta=self.reader.load(t)
        return dict(rtma=rtma,rtma_meta=rtma_meta,t=t,i=i,bg=bg,ref=ref,obs=obs,inputs=inputs,queries=queries,gh=gh,gcoords=gcoords,sobs=self.sobs[i,self.V],svalid=finite[self.V],
                    old=old,source=src,old_chunk_sha256=receipt['chunk_sha256'],row=dict(valid_time=t,gfs_npy=self.bm[t]['gfs_npy']))

    def sample(self,p,scheme,obs=None):
        return self.m['prepare'].build_sample(p['obs'] if obs is None else obs,p['inputs'][1 if scheme==3 else scheme],p['queries'],p['bg'],np.full_like(p['bg'],np.nan),self.lat,self.lon,zero=(scheme==3))

    def evaluate(self,field,p):
        gp=self.m['features'].sample_numpy(field,p['gcoords']);sp=self.m['features'].sample_numpy(field,self.scoords)
        stats=np.stack([moments(gp,p['gh']['obs']),moments(sp[p['svalid']],p['sobs'][p['svalid']]),moments(field[self.land],p['rtma'][self.land])])
        np.testing.assert_array_equal(stats[:,0],p['old']['background_moments'][:,0])
        return stats,gp,sp

    def old_single(self,k,t):
        base,rows=self.manifests[k];r=rows[t];p=base/r['file'];payload=p.read_bytes()
        assert len(payload)==int(r['bytes']) and hashlib.sha256(payload).hexdigest()==r['sha256']
        a=np.load(io.BytesIO(payload),allow_pickle=False);assert a.shape==self.shape and a.dtype==np.float32 and np.isfinite(a).all()
        return a,dict(path=str(p),sha256=r['sha256'])

    def verify_immutable(self):
        for p,h in self.immutable.items():assert sha(p)==h,p

    def protocol(self):
        return dict(execution='Independent RTX 5070 Ti FP32 run; GPU results do not resume or mix partially completed CPU SNOTEL outputs',status='APPROVED_FROZEN_PROTOCOL',methods=['Single15'],seeds=SEEDS,schemes=SCHEMES,targets=TARGETS,
            first_UTC=self.times[0],last_UTC=self.times[-1],time_count=1460,models=self.items,
            GHCNh_candidate_stations=447,GHCNh_holdout_identities=112,GHCNh_effective_holdouts=111,GHCNh_records=136290,
            SNOTEL_input_identities=528,SNOTEL_holdouts=226,SNOTEL_records=327884,RTMA_land_cells=int(self.land.sum()),
            input_selection='Exact existing c100/r00 GHCNh input pool and finite fixed SNOTEL U; Joint is the union without resampling',
            zero_control='Original build_sample(zero=True): physical innovations set to zero before original frozen normalization; station identities, availability, locations, mask and distance unchanged. This is not a standardized-feature ablation.',
            evaluation='Same records and dates across scenarios and seeds; RTMA native-projection bilinear, fixed existing land mask, no extrapolation or elevation adjustment; RTMA is an operational reference, not truth',
            no_SNOTEL_tuning=True,weights_and_normalization_frozen=True,new_training=False,original_results_read_only=True,
            reuse='All Single15 GHCNh-only fields and frozen corrected backgrounds; pilot predictions reused in full evaluation',
            new_computations='Single15 SNOTEL-only, Joint, SNOTEL same-geometry zero for three seeds; no OI computation',
            point_estimator='Pool errors per seed then equal mean of three metrics, not ensemble-field RMSE',
            uncertainty=dict(block_days=7,replicates=2000,seed=2026101409,shared_dates=True,pointwise_percentile=95,
                             scope='Temporal sampling conditional on fixed stations, models and input sets; no multiple-comparison adjustment'),
            pilot_times=PILOT_TIMES,pilot_selection='First time, December 31 at 18 UTC, final time; independent of errors',immutable_sources=self.immutable)
