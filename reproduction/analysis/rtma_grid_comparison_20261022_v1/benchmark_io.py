from common import *
import time
from concurrent.futures import ThreadPoolExecutor
configs=configurations()[:144]
times=read(ROOT/'PROTOCOL_LOCKED.json')['times']
def one(ci,t):
    raw=path_for(configs[ci],t).read_bytes()
    return len(raw)
def group(ci,ts):return sum(one(ci,t) for t in ts)
records=[]
for mode,start,workers in [('time_major_4_workers',48,4),('original_batch3_order_1_worker',60,1),('original_batch3_order_2_workers',72,2)]:
    ts=times[start:start+12];begin=time.monotonic()
    order=sorted(range(144),key=lambda i:({'Direct-DL':0,'FiveScale':1,'Single15':2}[configs[i]['model']],configs[i]['seed'],configs[i]['condition_index']))
    if mode.startswith('time_major'):
        tasks=[(i,[t]) for t in ts for i in range(144)]
    else:
        tasks=[(i,ts[k:k+3]) for k in range(0,12,3) for i in order if configs[i]['coverage']<1.]
        tasks += [(i,ts) for i in order if configs[i]['coverage']==1.]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fut=[pool.submit(group,*task) for task in tasks];nb=sum(f.result() for f in fut)
    elapsed=time.monotonic()-begin
    r=dict(mode=mode,start=ts[0],end=ts[-1],bytes=nb,seconds=elapsed,MB_per_second=nb/elapsed/1e6)
    records.append(r);dump(ROOT/'IO_BENCHMARK.json',records);print(json.dumps(r),flush=True)
