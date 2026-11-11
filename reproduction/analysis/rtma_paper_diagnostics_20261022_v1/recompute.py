"""Re-score archived predictions against RTMA for the revised manuscript.
No fitting, training, or neural inference. Original outputs remain read-only.
"""
from pathlib import Path
import sys, os, json, time, csv, hashlib, io, argparse
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
sys.path.insert(0,str(ROOT.parent/'rtma_grid_comparison_20261022_v1'))
import common as c
import numpy as np
from scipy.ndimage import distance_transform_edt
from concurrent.futures import ThreadPoolExecutor

HIGH=c.HIGH;P=c.PROJECT
SDIR=P/'reset_runs/unseen_snotel_validation_20261015_v1'
JDIR=P/'reset_runs/joint_ghcnh_snotel_validation_20261019_v1/Joint'
FIG=P/'workbench/paper_figures_20261015_v16'
METHODS=[('Direct-DL',['A_std_seed2026','A_std_seed2027','A_std_seed2028']),
 ('FiveScale',['B_seed2026','B_seed2027','B_seed2028']),
 ('FiveScale-NoTerrain',['D_seed2026','D_seed2027','D_seed2028']),
 ('Single15',['S_scale15_seed2026','S_seed2027','S_seed2028']),
 ('Single15-NoTerrain',['F_seed2026','F_seed2027','F_seed2028']),
 ('NoBGReg',['B_noBG_seed2026']),('InSampleBG',['B_inSample_seed2026'])]
CONFIGS=[dict(method=m,seed=int(d[-4:]),root=str(HIGH/d/'real_c100_r00'),scenario='GHCNh-only') for m,ds in METHODS for d in ds]
CONFIGS += [dict(method='FiveScale',seed=s,root=str(SDIR/f'B_seed{s}'/state),scenario='SNOTEL-only'+(' (zero)' if state=='zero' else '')) for state in ['real','zero'] for s in [2026,2027,2028]]
CONFIGS += [dict(method='FiveScale',seed=s,root=str(JDIR/f'seed{s}'),scenario='Joint') for s in [2026,2027,2028]]
CONFIGS += [dict(method=m,seed=None,root=None,scenario='GHCNh-only') for m in ['Stage1+OI','Stage1','GFS','HRRR']]
N=len(CONFIGS);assert N==30

def path(cfg,t):return Path(cfg['root'])/'fields'/f'analysis-{t}.npy'
def load_field(cfg,t):
    p=path(cfg,t);st=p.stat();raw=p.read_bytes();assert p.stat().st_mtime_ns==st.st_mtime_ns
    a=np.load(io.BytesIO(raw),allow_pickle=False);assert a.shape==(534,701) and a.dtype==np.float32 and np.isfinite(a).all()
    return a,hashlib.sha256(raw).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['pilot','full'],required=True);args=ap.parse_args()
    if args.phase=='full':assert c.read(ROOT/'pilot/QA.json')['status']=='PASS'
    out=ROOT/args.phase;out.mkdir(exist_ok=True);(out/'chunks').mkdir(exist_ok=True)
    replay=c.oi_replay();reader=c.RTMAReader();land=reader.land;nl=int(land.sum())
    alltimes=replay.times;times=[t for t in alltimes if args.phase=='full' or t[:8] in ['20250701','20251231','20260630']]
    with np.load(ROOT.parent/'terrain_accuracy_strata_20261021_v1/terrain_group_maps.npz') as z:
        np.testing.assert_array_equal(z['land'],land);relief=z['Relief3_land_tertiles'][land].astype(int)
    with np.load(c.ROOT/'full/sufficient_statistics.npz') as z:old=z['stats'];oldrefs=z['reference_stats'];oldtimes=z['times'].astype(str).tolist()
    assert oldtimes==alltimes
    oldcfg=c.configurations();coremap={i:next(j for j,v in enumerate(oldcfg) if v['model']==q['method'] and v['seed']==q['seed'] and v['coverage']==1) for i,q in enumerate(CONFIGS) if q['method'] in ['Single15','FiveScale','Direct-DL','Stage1+OI'] and q['scenario']=='GHCNh-only'}
    expected={}
    for i,q in enumerate(CONFIGS[:17]):
        manifest=Path(q['root'])/'field_manifest.csv'
        expected[i]={r['valid_time']:r['sha256'] for r in csv.DictReader(manifest.open(encoding='utf-8-sig'))}
        assert set(expected[i])==set(alltimes)
    oihash={r['time']:r['analysis_float32_array_sha256'] for r in c.read(c.OIPREV/'adapted_full/analysis_field_hashes.json')}
    contract={'configs':CONFIGS,'times':times,'reference':'RTMA native-projection bilinear','land_cells':nl,'frozen_originals':True,'script_sha256':c.sha(__file__),'previous_RTMA_result':c.sha(c.ROOT/'full/sufficient_statistics.npz')}
    c.dump(out/'CONTRACT.json',contract)
    # Pilot explicitly checks the two endpoints and all six additional model states.
    for q in CONFIGS[:26]:
        for t in [times[0],times[-1]]:assert path(q,t).is_file(),str(path(q,t))
    starts=time.monotonic();counts=np.bincount(relief,minlength=3)
    checks={'archived_field_hash_checks':0,'previous_RTMA_score_checks':0,'max_previous_RTMA_stat_difference':0.,'OI_field_hash_checks':0}
    with ThreadPoolExecutor(max_workers=4) as pool:
      for start in range(0,len(times),12):
        ts=times[start:start+12];fp=out/'chunks'/f'{start:04d}_{start+len(ts):04d}.npz'
        jp=fp.with_suffix('.json')
        if jp.exists():
            j=c.read(jp);assert j['script_sha256']==contract['script_sha256'] and c.sha(fp)==j['sha256'];checks=j['checks'];continue
        cases=[replay.load(t) for t in ts]
        coefs=[replay.solve(p)[0] for p in cases];incs=replay.bank@np.stack(coefs,axis=1)
        # moments n,SSE,SE,AE; group0=all,1..3=relief groups
        stats=np.zeros((N,len(ts),4,4));dist=np.zeros((18,len(ts),7,3))
        # distance moments n,AE,SE for real analysis networks and background (index17)
        spatial=np.zeros((N,2,nl));hashes=np.empty((26,len(ts)),dtype='U64')
        hrstats=np.zeros((N,len(ts),3));rtmahash=[]
        for j,p in enumerate(cases):
            t=p['time'];ti=alltimes.index(t);rtma,meta=reader.load(t);rtmahash.append(meta['sha256']);ref=rtma[land]
            oi=(p['bg'].astype(float)+incs[:,j].reshape(replay.shape)).astype(np.float32)
            assert hashlib.sha256(oi.tobytes()).hexdigest()==oihash[t];checks['OI_field_hash_checks']+=1
            rawg=np.load(replay.mapped(replay.table[t]['gfs_npy']),mmap_mode='r',allow_pickle=False)
            assert rawg.shape==(25,534,701),rawg.shape
            gfs=np.array(rawg[0],dtype=np.float32);del rawg
            active=p['active'];la=replay.la[active];lo=replay.lo[active]
            yy=np.abs(replay.lat[:,None]-la[None,:]).argmin(0);xx=np.abs(replay.lon[:,None]-lo[None,:]).argmin(0)
            mask=np.zeros(replay.shape,bool);mask[yy,xx]=True
            dy=abs(float(np.median(np.diff(replay.lat))))*111.32
            dx=abs(float(np.median(np.diff(replay.lon))))*111.32*np.cos(np.deg2rad(float(np.mean(replay.lat))))
            dst=distance_transform_edt(~mask,sampling=(dy,dx)).astype(np.float32)
            dst=np.minimum(dst/300,1)*np.float32(300)
            groups=np.searchsorted([5,15,30,50,100,200],dst[land],side='right')
            futures=[pool.submit(load_field,q,t) for q in CONFIGS[:26]]
            fields=[]
            for i,fut in enumerate(futures):
                a,h=fut.result();hashes[i,j]=h
                if i in expected:assert h==expected[i][t];checks['archived_field_hash_checks']+=1
                fields.append(a)
            fields += [oi,p['bg'],gfs,p['ref']]
            for i,a in enumerate(fields):
                e=a[land].astype(float)-ref;ae=np.abs(e);ee=e*e
                stats[i,j,0]=[nl,ee.sum(),e.sum(),ae.sum()]
                for group in range(3):
                    ix=relief==group;stats[i,j,group+1]=[int(ix.sum()),ee[ix].sum(),e[ix].sum(),ae[ix].sum()]
                np.testing.assert_allclose(stats[i,j,1:].sum(axis=0),stats[i,j,0],rtol=2e-14,atol=1e-7)
                spatial[i,0]+=ee;spatial[i,1]+=e
                ge=a[land].astype(float)-p['ref'][land].astype(float)
                hrstats[i,j]=[(ge*ge).sum(),ge.sum(),np.abs(ge).sum()]
                if i in coremap:
                    difference=float(np.max(np.abs(stats[i,j,0,[1,3,2]]-old[coremap[i],ti])))
                    assert difference<1e-6,(i,t,difference)
                    checks['previous_RTMA_score_checks']+=1
                    checks['max_previous_RTMA_stat_difference']=max(checks['max_previous_RTMA_stat_difference'],difference)
                if i<17 or i==27:
                    di=i if i<17 else 17
                    for g in range(7):
                        ix=groups==g;dist[di,j,g]=[ix.sum(),ae[ix].sum(),e[ix].sum()]
            if t in ['2026021818','2025070100']:
                np.savez_compressed(out/f'case_{t}.npz',rtma=rtma,distance=dst,land=land)
        np.savez_compressed(fp,times=np.array(ts),stats=stats,distance=dist,spatial=spatial,hrrr_stats=hrstats,field_hashes=hashes,rtma_hashes=np.array(rtmahash))
        c.dump(jp,dict(status='complete',script_sha256=contract['script_sha256'],sha256=c.sha(fp),checks=checks))
        prog=dict(status='running',phase=args.phase,completed=min(start+12,len(times)),total=len(times),elapsed_seconds=time.monotonic()-starts)
        c.dump(out/'PROGRESS.json',prog)
        if start%120==0:print(json.dumps(prog),flush=True)
        del fields,incs,spatial,cases,futures
    chunks=[np.load(f) for f in sorted((out/'chunks').glob('*.npz'))]
    merged={k:np.concatenate([z[k] for z in chunks],axis=1 if k in ['stats','distance','hrrr_stats','field_hashes'] else 0) for k in ['times','stats','distance','hrrr_stats','field_hashes','rtma_hashes']}
    merged['spatial']=sum(z['spatial'] for z in chunks);merged['land']=land;merged['relief']=relief
    assert merged['times'].astype(str).tolist()==times
    np.savez_compressed(out/'statistics.npz',**merged)
    for z in chunks:z.close()
    if args.phase=='full':
        with np.load(ROOT/'pilot/statistics.npz') as z:
            ids=[times.index(t) for t in z['times'].astype(str)]
            for k in ['stats','distance','hrrr_stats','field_hashes']:np.testing.assert_array_equal(merged[k][:,ids],z[k])
    qa=dict(status='PASS',phase=args.phase,times=len(times),land_cells=nl,configs=N,checks=checks,seconds=time.monotonic()-starts,no_training=True,no_neural_inference=True,originals_modified=False)
    c.dump(out/'QA.json',qa);c.dump(out/'PROGRESS.json',qa);print(json.dumps(qa),flush=True)

if __name__=='__main__':main()
