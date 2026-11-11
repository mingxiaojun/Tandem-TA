"""Monthly pooled metrics and paired calendar seven-day block uncertainty."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
from pathlib import Path
import numpy as np
from oi_common import atomic_json,hash_file

METHODS = ['GFS','Stage-1','GFS+OI','Stage-1+OI']
COMPARISONS = [('GFS+OI','GFS'),('Stage-1+OI','Stage-1'),('Stage-1+OI','GFS+OI'),('Stage-1','GFS')]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--replicates',type=int,default=5000)
    p.add_argument('--seed',type=int,default=20260930)
    args = p.parse_args()
    if not (args.run/'COMPLETE.json').is_file():
        raise ValueError('Only completed full inference may be summarized')
    with (args.run/'metrics_by_time.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    monthly = {}
    grouped = {}
    for r in rows:
        key = (r['split'],r['valid_time'][:6],r['reference'],r['method'])
        v = monthly.setdefault(key,np.zeros(4))
        v += [int(r['N']),float(r['sum_squared_error']),float(r['sum_absolute_error']),float(r['sum_error'])]
        group = grouped.setdefault((r['split'],r['reference']),{})
        data = group.setdefault(r['valid_time'],{})
        if r['method'] in data:
            raise ValueError('Duplicate per-time statistic')
        data[r['method']] = [int(r['N']),float(r['sum_squared_error'])]
    with (args.run/'metrics_by_month.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['split','month','reference','method','N','RMSE','MAE','bias'])
        for key,values in sorted(monthly.items()):
            n,sse,sae,se=values
            writer.writerow([*key,int(n),np.sqrt(sse/n),sae/n,se/n])
    report = dict(status='COMPLETE',method='paired_nonoverlapping_calendar_seven_day_block_bootstrap',
                  replicates=args.replicates,seed=args.seed,
                  difference_sign='RMSE(first_method)-RMSE(second_method); negative favors first',
                  source_complete_sha256=hash_file(args.run/'COMPLETE.json'),
                  source_metrics_sha256=hash_file(args.run/'metrics_by_time.csv'),groups={})
    for (split,reference),times in sorted(grouped.items()):
        order=sorted(times)
        first_date=datetime.strptime(order[0],'%Y%m%d%H').date()
        blocks={}
        for t in order:
            if set(times[t]) != set(METHODS):
                raise ValueError('Unpaired method membership')
            membership=[times[t][m][0] for m in METHODS]
            if len(set(membership)) != 1:
                raise ValueError('Unpaired N for same reference/time')
            day=datetime.strptime(t,'%Y%m%d%H').date()
            block=(day-first_date).days//7
            val=blocks.setdefault(block,np.zeros(5))
            val[0]+=membership[0]
            val[1:]+=[times[t][m][1] for m in METHODS]
        b=np.array([blocks[k] for k in sorted(blocks)])
        # Reuse exactly the same calendar-block draws for every method and reference.
        rng=np.random.default_rng(args.seed)
        draws=rng.integers(0,len(b),size=(args.replicates,len(b)))
        sums=b[draws].sum(axis=1)
        rmse=np.sqrt(sums[:,1:]/sums[:,0,None])
        total=b.sum(axis=0)
        point=np.sqrt(total[1:]/total[0])
        group=dict(times=len(times),blocks=len(b),N=int(total[0]),comparisons=[])
        for a,c in COMPARISONS:
            ia,ic=METHODS.index(a),METHODS.index(c)
            delta=rmse[:,ia]-rmse[:,ic]
            group['comparisons'].append(dict(first_method=a,second_method=c,
                difference_rmse_k=float(point[ia]-point[ic]),
                ci95_k=np.quantile(delta,[.025,.975]).tolist(),
                bootstrap_fraction_first_lower=float((delta<0).mean())))
        report['groups'][f'{split}:{reference}']=group
    atomic_json(args.run/'paired_seven_day_bootstrap.json',report)
    print('MONTHLY_AND_PAIRED_UNCERTAINTY_COMPLETE')

if __name__=='__main__':
    main()
