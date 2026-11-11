"""Reuse 210240 frozen neural fields; replay deterministic OI only.
All old HRRR scores are recomputed as integrity checks before new RTMA scores.
"""
from common import *
import time,argparse
from concurrent.futures import ThreadPoolExecutor

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['pilot','full'],required=True);args=ap.parse_args()
    protocol=read(ROOT/'PROTOCOL_LOCKED.json');configs=configurations()
    assert configs==protocol['configurations']
    if args.phase=='full':assert read(ROOT/'pilot/QA.json')['status']=='PASS'
    out=ROOT/args.phase;out.mkdir(exist_ok=True);(out/'chunks').mkdir(exist_ok=True)
    contract=dict(protocol_sha256=sha(ROOT/'PROTOCOL_LOCKED.json'),common_script_sha256=sha(ROOT/'common.py'),
                  run_script_sha256=sha(__file__),phase=args.phase)
    if (out/'CONTRACT.json').exists():assert read(out/'CONTRACT.json')==contract,'Changed implementation; refuse resume'
    else:dump(out/'CONTRACT.json',contract)
    contract_sha=sha(out/'CONTRACT.json')
    replay=oi_replay();reader=RTMAReader();land=reader.land
    assert np.array_equal(land,replay.land)
    times=protocol['pilot_times'] if args.phase=='pilot' else protocol['times']
    oldcfg=read(OLD/'04_ACTUAL_CONFIGURATION_ORDER.json')
    old=np.load(OLD/'05_full_test_sufficient_statistics.npz')
    ot=old['times'].astype(str).tolist();time_index={t:i for i,t in enumerate(ot)}
    assert replay.times==ot==protocol['times']
    old_indices=[next(i for i,c in enumerate(oldcfg) if c['model']==cfg['old_model'] and c['seed']==cfg['seed'] and
                     c['coverage']==cfg['coverage'] and c['realization']==cfg['replicate']) for cfg in configs[:144]]
    oldoi=np.load(OICOV/'adapted_full/sufficient_statistics.npz')
    np.testing.assert_array_equal(oldoi['times'].astype(str),ot)
    inputs=np.load(OLD/'14_statistics.npz')
    assert inputs['conditions'].astype(str).tolist()==[c['name'] for c in CONDITIONS]
    oi100={r['time']:float(r['sse_K2']) for r in csv.DictReader((OIPREV/'adapted_full/per_time_sufficient_statistics.csv').open(encoding='utf-8-sig')) if r['population']=='HRRR_land'}
    oi100hash={r['time']:r['analysis_float32_array_sha256'] for r in read(OIPREV/'adapted_full/analysis_field_hashes.json')}
    archived_hashes={}
    for _,_,directories in MODELS:
        for directory in directories:
            p=HIGH/directory/'real_c100_r00/field_manifest.csv'
            for r in csv.DictReader(p.open(encoding='utf-8-sig')):
                archived_hashes[str((p.parent/r['file']).resolve())]=r['sha256']
    for r in read(OLD/'11_NN_CPU_VERIFIED.json')['sampled_fields']:
        archived_hashes[str(Path(r['path']).resolve())]=r['file_sha256']
    started=time.monotonic();checks=dict(neural_fields_read=0,neural_field_hash_checks=0,neural_old_SSE_checks=0,
        OI_solutions=0,OI_c100_field_hash_checks=0,max_neural_old_SSE_difference_K2=0.,max_OI_old_SSE_difference_K2=0.,max_OI_solve_residual_K=0.)
    def score_nn(ci,t,ref,hrrr):
        c=configs[ci];p=path_for(c,t);before=p.stat();a,digest,nb=load_array(p);after=p.stat()
        assert before.st_size==after.st_size==nb==1497464 and before.st_mtime_ns==after.st_mtime_ns
        assert a.shape==(534,701) and a.dtype==np.float32 and np.isfinite(a).all()
        expected=archived_hashes.get(str(p.resolve()))
        if expected:assert digest==expected,(p,'field hash mismatch')
        al=a[land].astype(np.float64);e=al-ref;g=al-hrrr
        q=float(np.square(g).sum());d=abs(q-float(old['grid_sse'][old_indices[ci],time_index[t]]))
        assert d<1e-6,(str(p),d)
        return ci,np.array([np.square(e).sum(),np.abs(e).sum(),e.sum()]),digest,d,int(expected is not None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(times),12):
            ts=times[start:start+12];chunk=out/'chunks'/f'{start:04d}_{start+len(ts):04d}.npz';receipt=chunk.with_suffix('.json')
            if receipt.exists():
                rc=read(receipt);assert rc['contract_sha256']==contract_sha and rc['sha256']==sha(chunk)
                checks=rc['cumulative_checks'];continue
            assert not chunk.exists(),'Uncommitted chunk requires inspection'
            cases=[replay.load(t) for t in ts];allcoef=[];fullcoef=[];input_hashes=[];max_residual=0.
            for p in cases:
                pool_ids=p['source']['input_ids'];local={s:i for i,s in enumerate(pool_ids)}
                hh=[]
                for ci,co in enumerate(CONDITIONS):
                    use=replay.feat.nested_inputs(pool_ids,p['time'],0,co['coverage'],co['replicate'])
                    digest=hashlib.sha256('\n'.join(use).encode()).hexdigest();ti=time_index[p['time']]
                    assert digest==inputs['input_set_sha'][ci,ti] and len(use)==inputs['actual_input_counts'][ci,ti]
                    ix=np.array([local[s] for s in use]);coef,residual=replay.solve(dict(active=p['active'][ix],innovation=p['innovation'][ix]))
                    max_residual=max(max_residual,residual);hh.append(digest)
                    (allcoef if ci<15 else fullcoef).append(coef)
                input_hashes.append(hh)
            # Match the prior low-coverage and c100 BLAS replay batching separately.
            increments=replay.bank@np.stack(allcoef,axis=1)
            increments100=replay.bank@np.stack(fullcoef,axis=1)
            stats=np.zeros((160,len(ts),3),float);hashes=np.empty((160,len(ts)),dtype='U64')
            refstats=np.zeros((2,len(ts),3),float);rtma_sources=[]
            for j,p in enumerate(cases):
                t=p['time'];rtma,src=reader.load(t);rtma_sources.append(src)
                ref=rtma[land];hrrr=p['ref'][land].astype(np.float64)
                futures=[pool.submit(score_nn,ci,t,ref,hrrr) for ci in range(144)]
                for future in futures:
                    ci,vals,digest,d,hcheck=future.result();stats[ci,j]=vals;hashes[ci,j]=digest
                    checks['neural_fields_read']+=1;checks['neural_old_SSE_checks']+=1;checks['neural_field_hash_checks']+=hcheck
                    checks['max_neural_old_SSE_difference_K2']=max(checks['max_neural_old_SSE_difference_K2'],d)
                for ci in range(16):
                    inc=increments[:,j*15+ci] if ci<15 else increments100[:,j]
                    field=(p['bg'].astype(np.float64)+inc.reshape(replay.shape)).astype(np.float32)
                    digest=hashlib.sha256(field.tobytes()).hexdigest();hashes[144+ci,j]=digest
                    if ci==15:
                        assert digest==oi100hash[t],(t,'OI c100 differs from original field')
                        checks['OI_c100_field_hash_checks']+=1
                    a=field[land].astype(np.float64);e=a-ref;ge=a-hrrr
                    qold=float(oldoi['grid_sse'][ci,time_index[t]]) if ci<15 else oi100[t]
                    diff=abs(float(np.square(ge).sum())-qold);assert diff<1e-6,(t,ci,diff)
                    stats[144+ci,j]=[np.square(e).sum(),np.abs(e).sum(),e.sum()]
                    checks['OI_solutions']+=1;checks['max_OI_old_SSE_difference_K2']=max(checks['max_OI_old_SSE_difference_K2'],diff)
                # Reference/background differences are retained only as contextual diagnostics.
                for k,a in enumerate([p['ref'],p['bg']]):
                    e=a[land].astype(np.float64)-ref;refstats[k,j]=[np.square(e).sum(),np.abs(e).sum(),e.sum()]
            checks['max_OI_solve_residual_K']=max(checks['max_OI_solve_residual_K'],max_residual)
            np.savez_compressed(chunk,times=np.array(ts),stats=stats,reference_stats=refstats,
                counts=np.full(len(ts),int(land.sum()),np.int64),field_hashes=hashes,input_hashes=np.array(input_hashes).T,
                rtma_hashes=np.array([r['sha256'] for r in rtma_sources]))
            dump(receipt,dict(status='complete',contract_sha256=contract_sha,sha256=sha(chunk),
                 rtma_sources=rtma_sources,cumulative_checks=checks))
            elapsed=time.monotonic()-started
            progress=dict(status='running',phase=args.phase,completed_times=start+len(ts),total_times=len(times),
                elapsed_seconds=elapsed,checks=checks,last_time=ts[-1])
            dump(out/'PROGRESS.json',progress)
            print(json.dumps(progress),flush=True)
            del increments,increments100,cases,futures
    pieces=[np.load(p) for p in sorted((out/'chunks').glob('*.npz'))]
    complete={k:np.concatenate([p[k] for p in pieces],axis=1 if k in ['stats','reference_stats','field_hashes','input_hashes'] else 0)
              for k in pieces[0].files}
    assert complete['times'].astype(str).tolist()==times
    for p in pieces:p.close()
    np.savez_compressed(out/'sufficient_statistics.npz',**complete)
    qa=dict(status='PASS',phase=args.phase,times=len(times),configurations=160,land_cells=int(land.sum()),
        records_per_configuration=int(complete['counts'].sum()),elapsed_seconds=time.monotonic()-started,checks=checks,
        all_original_HRRR_SSE_reproduced=True,all_inputs_match_original=True,all_RTMA_geometry_and_valid_times_checked=True,
        no_missing_RTMA_land_values=True,new_neural_inference=False,old_results_modified=False,manuscript_modified=False,
        stats_sha256=sha(out/'sufficient_statistics.npz'))
    if args.phase=='full':
        with np.load(ROOT/'pilot/sufficient_statistics.npz') as pilot:
            ix=[times.index(t) for t in pilot['times'].astype(str)]
            for k in ['stats','reference_stats','field_hashes','input_hashes']:
                np.testing.assert_array_equal(complete[k][:,ix],pilot[k])
            np.testing.assert_array_equal(complete['rtma_hashes'][ix],pilot['rtma_hashes'])
        qa['pilot_full_bitwise_equal']=True
    dump(out/'QA.json',qa);dump(out/'PROGRESS.json',dict(status='complete',**{k:v for k,v in qa.items() if k!='status'}))
    print(json.dumps(qa),flush=True)

if __name__=='__main__':main()
