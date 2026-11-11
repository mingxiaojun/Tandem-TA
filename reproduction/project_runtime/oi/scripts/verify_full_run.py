"""Independently reconstruct delivered summaries and selected saved-field metrics."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from oi_common import load_config,load_geometry,load_records,load_case,bilinear_stencil,sample_stencil,hash_file,atomic_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    args=p.parse_args()
    cfg,root=load_config(args.config)
    geo=load_geometry(cfg,root)
    marker=json.loads((args.run/'COMPLETE.json').read_text(encoding='utf-8'))
    if marker['status']!='COMPLETE' or marker['split_counts']!={'val':724,'test':1460}:
        raise ValueError('Full completion marker missing or incorrect')
    summary=json.loads((args.run/'summary.json').read_text(encoding='utf-8'))
    if hash_file(args.run/'summary.json')!=marker['summary_sha256']:
        raise ValueError('Summary checksum disagreement')
    with (args.run/'metrics_by_time.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    sums={}
    for r in rows:
        k=(r['split'],r['reference'],r['method'])
        sums.setdefault(k,[]).append([int(r['N']),float(r['sum_squared_error']),float(r['sum_absolute_error']),float(r['sum_error'])])
    maximum_delta=0.0
    for (split,reference,method),parts in sums.items():
        n,sse,sae,se=np.array(parts).sum(axis=0)
        delivered=summary['splits'][split]['metrics'][reference][method]
        if n!=delivered['N']:
            raise ValueError('Pooled membership discrepancy')
        reconstructed=[np.sqrt(sse/n),sae/n,se/n]
        delta=np.max(np.abs(np.array(reconstructed)-[delivered['RMSE'],delivered['MAE'],delivered['bias']]))
        maximum_delta=max(maximum_delta,float(delta))
        if delta>1e-10:
            raise ValueError('Pooled metric reconstruction failed')
    sampled=[]
    maxfielddelta=0.0
    for split in ['val','test']:
        records=load_records(cfg,root,split)
        for j in np.linspace(0,len(records)-1,6,dtype=int):
            record=records[j]
            chunk=args.run/'chunks'/split/record['valid_time']
            delivered=json.loads((chunk/'metrics.json').read_text(encoding='utf-8'))
            case=load_case(record,geo,include_hrrr=True)
            ids=list(case['ids'])
            holdout=np.array([ids.index(s) for s in case['holdout_ids']])
            idx,w=bilinear_stencil(geo['latitude'],geo['longitude'],case['lat'],case['lon'])
            fields={'GFS':case['gfs'],'Stage-1':case['s1'],
                    'GFS+OI':np.load(chunk/'gfs_oi_analysis.npy',allow_pickle=False),
                    'Stage-1+OI':np.load(chunk/'stage1_oi_analysis.npy',allow_pickle=False)}
            land=geo['land']
            with np.load(chunk/'station_predictions.npz',allow_pickle=False) as z:
                if not np.array_equal(z['holdout_station_ids'].astype(str),case['holdout_ids']):
                    raise ValueError('Saved holdout membership disagreement')
                for method,field in fields.items():
                    error=case['hrrr'][land].astype(np.float64)-field[land].astype(np.float64)
                    dsite=case['obs'][holdout].astype(np.float64)-sample_stencil(field,idx,w)[holdout]
                    for reference,d in [('HRRR_land',error),('GHCNh_holdout',dsite)]:
                        observed=delivered['metrics'][reference][method]
                        calculated=[np.sqrt(np.mean(d*d)),np.mean(np.abs(d)),np.mean(d)]
                        delta=float(np.max(np.abs(np.array(calculated)-[observed['RMSE'],observed['MAE'],observed['bias']])))
                        maxfielddelta=max(maxfielddelta,delta)
                        if len(d)!=observed['N'] or delta>1e-10:
                            raise ValueError('Saved field metric disagreement')
            sampled.append(dict(split=split,valid_time=record['valid_time'],input_N=len(case['input_ids']),holdout_N=len(holdout)))
    report=dict(status='PASS',full_times=marker['times'],split_counts=marker['split_counts'],
                complete_sha256=hash_file(args.run/'COMPLETE.json'),
                pooled_metric_reconstruction_max_abs_difference=maximum_delta,
                saved_field_metric_reconstruction_max_abs_difference=maxfielddelta,
                actual_saved_field_checks=sampled,
                scope='all per-time sums reconstruct totals; 12 saved time fields independently reconstruct station and HRRR metrics; runner separately checks all output hashes')
    atomic_json(args.run/'independent_verification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='actual_saved_field_checks'},ensure_ascii=True))

if __name__=='__main__': main()
