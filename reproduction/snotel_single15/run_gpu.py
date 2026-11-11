"""GPU-only frozen evaluation; a passed CPU-reference pilot is mandatory."""
from common import *
from neural_gpu import Neural,configure,runtime_signature
import argparse,traceback,torch,msvcrt

def codes():
    return {p.name:sha(p) for p in [ROOT/'run_gpu.py',ROOT/'common.py',ROOT/'neural_gpu.py']}

def field_path(phase,t,s,k):
    return ROOT/phase/SCHEMES[s]/f'seed{SEEDS[k]}'/'fields'/f'analysis-{t}.npy'

def put_field(p,a):
    if p.exists():np.testing.assert_array_equal(np.load(p,allow_pickle=False),a)
    else:arrays(p,array=a)
    return dict(path=str(p),sha256=sha(p))

def cpu_reference(t,s,k):
    reference=read(ROOT/'support/cpu_reference/PILOT_CPU.json')
    assert reference['status']=='PASS'
    row=next(q for q in reference['checks'] if q['time']==t and q['scheme_index']==s and q['seed_index']==k)
    p=ROOT/'support/cpu_reference'/f'{t}_{s}_{k}.npy'
    assert sha(p)==row['field']['sha256']
    return np.load(p,allow_pickle=False)

def reuse_pilot(t,s,k):
    p=field_path('pilot',t,s,k);rec=read(ROOT/'PILOT.json')
    match=next(q for q in rec['checks'] if q['time']==t and q['scheme_index']==s and q['seed_index']==k)
    assert sha(p)==match['field']['sha256']
    return np.load(p,allow_pickle=False),match['field']

def check_score(a,p,k,score):
    expected=a.rtma_old_stats[a.rtma_old_indices[k],p['i']]
    np.testing.assert_allclose(score[2,[3,2,1]],expected,rtol=0,atol=1e-6)

def check_seal():
    q=read(ROOT/'PILOT.json')
    assert q['status']=='PASS' and q['code_sha256']==codes(),'Pilot/code mismatch'
    assert q['protocol_sha256']==sha(ROOT/'PROTOCOL.json'),'Pilot/protocol mismatch'
    assert q['runtime']==runtime_signature(),'GPU/Python/package environment changed; do not mix runs'
    return q

def pilot(a):
    if (ROOT/'PILOT.json').exists():
        check_seal();print('Existing GPU pilot seal is valid.',flush=True);return
    n=Neural(a,threads=4);checks=[];clock=time.monotonic()
    for t in PILOT_TIMES:
        p=a.prepare(t);real=a.sample(p,1);zero=a.sample(p,3)
        for key in ['input_ids','query_ids','background','low_coverage']:
            np.testing.assert_array_equal(real[key],zero[key])
        np.testing.assert_array_equal(real['obs_fields'][1:3],zero['obs_fields'][1:3])
        assert np.count_nonzero(zero['obs_fields'][[0,3,4,5,6,7]])==0
        for s in range(4):
            sample=a.sample(p,s)
            changedobs={key:v.copy() for key,v in p['obs'].items()};hold=np.isin(changedobs['ids'],p['queries'])
            changedobs['obs'][hold]+=10
            for key in ['lat','lon']:changedobs[key][hold]=np.roll(changedobs[key][hold],1)
            changed=a.sample(p,s,changedobs)
            for key in ['obs_fields','low_coverage']:np.testing.assert_array_equal(sample[key],changed[key])
            for k in range(3):
                torch.cuda.synchronize();start=time.monotonic();pred=n.predict(k,sample,p['row']);torch.cuda.synchronize()
                q=dict(time=t,scheme=SCHEMES[s],scheme_index=s,seed=SEEDS[k],seed_index=k,
                       seconds=time.monotonic()-start,heldout_values_and_coordinates_excluded=True)
                q['CPU_reference_gap']=gap(pred,cpu_reference(t,s,k))
                scores,_,_=a.evaluate(pred,p)
                if s==0:
                    archived,_=a.old_single(k,t);q['archived_prediction_gap']=gap(pred,archived)
                    archived_scores,_,_=a.evaluate(archived,p);check_score(a,p,k,archived_scores)
                if s in [2,3]:q['original_forward_gap']=gap(pred,n.contexts[k].predict(sample,p['row']))
                q['field']=put_field(field_path('pilot',t,s,k),pred);q['moments']=scores.tolist();checks.append(q)
                print(json.dumps({key:q[key] for key in ['time','scheme','seed','seconds','CPU_reference_gap']}),flush=True)
    a.verify_immutable()
    rec=dict(status='PASS',settings=dict(threads=4),checks=checks,code_sha256=codes(),protocol_sha256=sha(ROOT/'PROTOCOL.json'),
             stats_sha256=n.stats_hash,runtime=n.runtime,normalization_unchanged=True,zero_geometry_unchanged=True,
             CPU_reference_sha256=sha(ROOT/'support/cpu_reference/PILOT_CPU.json'),
             prespecified_tolerance=dict(max_abs_K=1e-4,rms_K=1e-5),total_seconds=time.monotonic()-clock)
    dump(ROOT/'PILOT.json',rec);print('GPU_PILOT_PASS',flush=True)

def full(a):
    rec=check_seal();n=Neural(a,threads=rec['settings']['threads']);start=time.monotonic();fresh=0
    for i,t in enumerate(a.times):
        cp=ROOT/'full/chunks'/f'{t}.npz';jp=cp.with_suffix('.json')
        if jp.exists():
            q=read(jp);assert q['protocol_sha256']==sha(ROOT/'PROTOCOL.json') and sha(cp)==q['sha256'];continue
        assert not cp.exists(),f'Unsealed chunk requires inspection: {cp}'
        p=a.prepare(t);scores=np.empty((3,4,3,4));gp=np.empty((3,4,len(p['gh']['ids'])),np.float32);sp=np.empty((3,4,226),np.float32)
        bgscore,bggp,bgsp=a.evaluate(p['bg'],p);fields=[]
        for s in range(4):
            sample=a.sample(p,s) if s else None
            for k in range(3):
                if s==0:pred,source=a.old_single(k,t)
                elif t in PILOT_TIMES:pred,source=reuse_pilot(t,s,k)
                else:
                    pred=n.predict(k,sample,p['row']);source=put_field(field_path('full',t,s,k),pred)
                fields.append(dict(source,scheme=SCHEMES[s],seed=SEEDS[k]))
                scores[k,s],gp[k,s],sp[k,s]=a.evaluate(pred,p)
                if s==0:check_score(a,p,k,scores[k,s])
        arrays(cp,valid_time=np.array(t),moments=scores,background_moments=bgscore,
               ghcnh_prediction_k=gp,snotel_prediction_k=sp,background_ghcnh_k=bggp,background_snotel_k=bgsp,
               ghcnh_ids=p['gh']['ids'],ghcnh_observed_k=p['gh']['obs'],snotel_observed_k=p['sobs'],snotel_valid=p['svalid'])
        dump(jp,dict(status='complete',time=t,sha256=sha(cp),fields=fields,source_inputs=p['source'],
                     old_chunk_sha256=p['old_chunk_sha256'],RTMA=p['rtma_meta'],protocol_sha256=sha(ROOT/'PROTOCOL.json')))
        fresh+=1;elapsed=time.monotonic()-start
        state=dict(status='running',device=n.runtime['GPU'],completed_times=i+1,total_times=1460,new_times_this_run=fresh,
                   elapsed_seconds=elapsed,seconds_per_new_time=elapsed/fresh,remaining_seconds=(1459-i)*elapsed/fresh,last_time=t)
        dump(ROOT/'PROGRESS.json',state)
        if fresh%5==0:print(json.dumps(state),flush=True)
    a.verify_immutable()
    for c in n.contexts:assert jhash(c.stats)==rec['stats_sha256']
    dump(ROOT/'COMPUTE_COMPLETE.json',dict(status='COMPUTE_COMPLETE',times=1460,seeds=SEEDS,schemes=SCHEMES,targets=TARGETS,
         weights_and_normalization_frozen=True,runtime=n.runtime,elapsed_seconds=time.monotonic()-start,protocol_sha256=sha(ROOT/'PROTOCOL.json')))
    print('GPU_FULL_COMPUTE_COMPLETE. Next: python aggregate.py',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['pilot','full']);args=ap.parse_args()
    from verify_package import verify
    verify();configure();runtime_signature();torch.set_num_interop_threads(1)
    lock=(ROOT/'RUNNING.lock').open('a+b')
    try:
        lock.seek(0)
        if lock.read(1)==b'':lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        a=Assets();protocol=a.protocol()
        if (ROOT/'PROTOCOL.json').exists():assert read(ROOT/'PROTOCOL.json')==protocol
        else:dump(ROOT/'PROTOCOL.json',protocol)
        if args.phase=='pilot':pilot(a)
        else:full(a)
    finally:lock.close()

if __name__=='__main__':
    try:main()
    except Exception as e:
        dump(ROOT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),args=sys.argv))
        raise
