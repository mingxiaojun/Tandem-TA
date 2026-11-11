from eval_common import *
import argparse,gc
PILOT_INDICES=[0,1,2,15]
def gap(a,b,absolute=1e-4,rms=1e-5):
 d=np.asarray(a,np.float64)-np.asarray(b,np.float64);v=dict(max_abs_K=float(abs(d).max()),rms_K=float(np.sqrt(np.mean(d*d))))
 assert v['max_abs_K']<=absolute and v['rms_K']<=rms,v
 return v

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['pilot','full'],required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--threads',type=int,default=4);ap.add_argument('--pilot-times',type=int,choices=[1,3],default=3);ap.add_argument('--integration-check',action='store_true');a=ap.parse_args()
 runtime=configure(a.device,a.threads);assets=Assets();kind='cuda' if a.device.startswith('cuda') else 'cpu';out=ROOT/('pilot_'+kind if a.phase=='pilot' else 'full_'+kind)
 if a.integration_check:
  assert a.phase=='full';out=ROOT/('integration_'+kind)
 out.mkdir(exist_ok=True)
 # Hold a native byte-range lock; OS releases it automatically on process exit.
 import msvcrt,atexit
 lock=(out/'RUNNING.lock').open('a+b')
 if lock.tell()==0:lock.write(b'0');lock.flush()
 lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);atexit.register(lock.close)
 contract=dict(protocol_sha256=assets.proto_sha,runner_sha256=sha(__file__),adapter_sha256=sha(ROOT/'eval_common.py'),runtime=runtime,integration_check=a.integration_check)
 if (out/'CONTRACT.json').exists():assert read(out/'CONTRACT.json')==contract,'Execution settings changed; use a new run directory'
 else:dump(out/'CONTRACT.json',contract)
 contract_sha=sha(out/'CONTRACT.json')
 items=[m for m in assets.proto['models'] if m['method']=='NoSmooth'];contexts=[Context(assets,m,a.device) for m in items]
 if a.phase=='pilot':
  old=[Context(assets,m,a.device) for m in assets.proto['models'] if m['method']=='Single15']
  selected=assets.proto['pilot_times'][:1] if a.pilot_times==1 else assets.proto['pilot_times'];checks=[];began=time.monotonic();prediction_times=[]
  for t in selected:
   started=time.monotonic();p=assets.prepare(t);prep_seconds=time.monotonic()-started
   for ci in PILOT_INDICES:
    start=time.monotonic();full=assets.sample(p,ci,fast=False);fast=assets.sample(p,ci,fast=True);feature_seconds=time.monotonic()-start
    np.testing.assert_array_equal(full['obs_fields'][:3],fast['obs_fields'][:3]);np.testing.assert_array_equal(full['low_coverage'],fast['low_coverage'])
    for k,c in enumerate(contexts):
     x=c.tensor_sample(full,p['row']);y=c.tensor_sample(fast,p['row'])
     for key in x:
      if key=='meta':assert x[key]==y[key]
      else:torch.testing.assert_close(x[key],y[key],rtol=0,atol=0,equal_nan=True)
     raw=old[k].tensor_sample(full,p['row']);torch.testing.assert_close(x['observations'][:3],raw['observations'][:3],rtol=0,atol=0)
     assert torch.count_nonzero(x['observations'][3])==0
     for key in ['meteor','terrain','latlon','time']:torch.testing.assert_close(x[key],raw[key],rtol=0,atol=0)
     started=time.monotonic();new=c.predict(fast,p['row'],cached=True);seconds=time.monotonic()-started;prediction_times.append(seconds)
     direct=c.predict(full,p['row'],cached=False);cache_gap=gap(new,direct)
     original=old[k].predict(full,p['row'],cached=True);prior=assets.baseline_field(k,ci,t);baseline_gap=gap(original,prior,absolute=5e-4,rms=2e-5)
     st,sp=assets.score(prior,p);np.testing.assert_allclose(st[:,3],assets.base['sse'][k,ci,p['i']],rtol=0,atol=1e-6)
     nst,nsp=assets.score(new,p)
     ck=dict(time=t,seed=items[k]['seed'],condition=assets.conditions[ci]['name'],actual_input_count=len(p['inputs'][ci]),query_count=len(p['query_ids']),retained_inputs_bitwise_equal=True,standardized_smooth_channel_all_zero=True,cache_and_reference_forward=cache_gap,original_single15_replay=baseline_gap,seconds=seconds,feature_construction_check_seconds=feature_seconds,source_preparation_seconds=prep_seconds)
     dest=out/'cases'/f"{t}_seed{items[k]['seed']}_{assets.conditions[ci]['name']}.npz"
     if not dest.exists():arrays(dest,valid_time=np.asarray(t),analysis=new,moments=nst,station_predictions_K=nsp,station_ids=p['gh']['ids'],observed_K=p['gh']['obs'])
     ck['artifact_sha256']=sha(dest);checks.append(ck);print(json.dumps(ck),flush=True)
   del p,full,fast,new,original,prior,direct;gc.collect()
  assets.verify_immutable()
  passed=len(selected)==3
  report=dict(status='PASS' if passed else 'PASS_PARTIAL_PILOT',times=selected,configurations_checked=len(checks),checks=checks,contract_sha256=contract_sha,runtime=runtime,mean_new_forward_seconds=float(np.mean(prediction_times)),approximate_70080_forward_hours=float(np.mean(prediction_times)*70080/3600),elapsed_seconds=time.monotonic()-began,no_training=True,no_full_test_completion_claim=True)
  dump(out/'PILOT.json',report);print(json.dumps({k:v for k,v in report.items() if k!='checks'}),flush=True);return
 pilot=read(ROOT/('pilot_'+kind)/'PILOT.json');assert pilot['status']=='PASS' and pilot['times']==assets.proto['pilot_times'];assert pilot['runtime']==runtime
 pc=read(ROOT/('pilot_'+kind)/'CONTRACT.json');assert pc['adapter_sha256']==contract['adapter_sha256'] and pc['protocol_sha256']==assets.proto_sha
 pilot_hashes={(x['time'],x['seed'],x['condition']):x['artifact_sha256'] for x in pilot['checks']}
 (out/'chunks').mkdir(exist_ok=True);started=time.monotonic();completed=0
 for t in (assets.times[:1] if a.integration_check else assets.times):
  dest=out/'chunks'/f'{t}.npz';receipt=dest.with_suffix('.json')
  if receipt.exists():
   rc=read(receipt);assert rc['contract_sha256']==contract_sha and rc['sha256']==sha(dest);completed+=1;continue
  assert not dest.exists(),'Uncommitted output requires inspection; never overwrite automatically'
  p=assets.prepare(t);stats=np.empty((3,16,2,4),np.float64);preds=np.empty((3,16,len(p['query_ids'])),np.float32);hashes=np.empty((3,16),dtype='U64')
  for ci in range(16):
   sample=assets.sample(p,ci,fast=True)
   for k,c in enumerate(contexts):
    pilotfile=ROOT/('pilot_'+kind)/'cases'/f"{t}_seed{items[k]['seed']}_{assets.conditions[ci]['name']}.npz"
    if t in assets.proto['pilot_times'] and ci in PILOT_INDICES and pilotfile.exists():
     assert sha(pilotfile)==pilot_hashes[t,items[k]['seed'],assets.conditions[ci]['name']]
     with np.load(pilotfile,allow_pickle=False) as z:
      field=z['analysis'];assert str(z['valid_time'])==t;np.testing.assert_array_equal(z['station_ids'],p['gh']['ids']);np.testing.assert_array_equal(z['observed_K'],p['gh']['obs'])
    else:field=c.predict(sample,p['row'],cached=True)
    stats[k,ci],preds[k,ci]=assets.score(field,p);hashes[k,ci]=ash(field)
  arrays(dest,valid_time=np.asarray(t),moments=stats,station_predictions_K=preds,station_ids=p['gh']['ids'],observed_K=p['gh']['obs'],input_hashes=assets.base['input_hashes'][:,p['i']],analysis_float32_sha256=hashes)
  dump(receipt,dict(time=t,contract_sha256=contract_sha,sha256=sha(dest),station_source_sha256=p['source_sha256'],rtma_sha256=p['rtma']['sha256'],query_count=len(p['query_ids']),input_set_hashes_matched=True))
  completed+=1;elapsed=time.monotonic()-started
  dump(out/'PROGRESS.json',dict(status='running',completed_times=completed,total_times=1460,last_time=t,elapsed_seconds=elapsed,runtime=runtime));print(json.dumps(dict(time=t,completed=completed,total=1460,elapsed_seconds=elapsed)),flush=True)
  del p,sample,stats,preds,field;gc.collect()
 assets.verify_immutable()
 if a.integration_check:
  assert completed==1
  dump(out/'INTEGRATION_CHECK.json',dict(status='PASS',scope='One real time, all 48 seed/subset configurations; prediction, scoring, pilot reuse and atomic output; not a full-test result.',times=1,configurations_per_time=48,contract_sha256=contract_sha,runtime=runtime))
  print('INTEGRATION PASS: one time only; complete test remains pending.',flush=True);return
 assert completed==1460
 dump(out/'COMPUTE_COMPLETE.json',dict(status='PASS',times=1460,configurations_per_time=48,results=70080,contract_sha256=contract_sha,runtime=runtime,original_results_unchanged=True))
 print('COMPLETE: 1460 times; run aggregate.py with the same device class.',flush=True)
if __name__=='__main__':main()
