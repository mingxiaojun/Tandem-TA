"""Training-only moment estimate of two grid-space background error amplitudes."""
from __future__ import annotations
import os
for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_name] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from oi_common import (load_config, load_geometry, load_records, load_case, bilinear_stencil,
                       sample_stencil, station_q, hash_file, atomic_json)

_GEO = None
def worker_init(config, root):
    global _GEO
    cfg, path = load_config(config, root)
    _GEO = load_geometry(cfg, path)

def process(record):
    data = load_case(record, _GEO, include_hrrr=False)
    lookup = {sid: j for j, sid in enumerate(data['ids'])}
    chosen = np.array([lookup[sid] for sid in data['input_ids']], dtype=np.int64)
    idx, weights = bilinear_stencil(_GEO['latitude'], _GEO['longitude'], data['lat'][chosen], data['lon'][chosen])
    obs = np.asarray(data['obs'][chosen], np.float64)
    bg = np.column_stack([sample_stencil(data['gfs'], idx, weights), sample_stencil(data['s1'], idx, weights)])
    valid = np.isfinite(obs) & np.isfinite(bg).all(axis=1) & (obs > 150) & (obs < 370)
    d = obs[:, None] - bg
    h = hashlib.sha256()
    for value in [data['gfs'], data['s1']]:
        h.update(np.ascontiguousarray(value).tobytes())
    return dict(time=record['valid_time'], fold=record['fold'],
                ids=data['input_ids'][valid], lat=data['lat'][chosen][valid], lon=data['lon'][chosen][valid],
                d=d[valid], q=station_q(_GEO, idx, weights)[valid], rejected=int((~valid).sum()),
                background_arrays_sha256=h.hexdigest())

def pooled_moment(counts, m2, q, observation_variance=1.0):
    counts, m2, q = np.asarray(counts), np.asarray(m2), np.asarray(q)
    good = counts >= 2
    dof = counts[good] - 1
    denominator = float(np.sum(dof*q[good]))
    if denominator <= 0:
        raise ValueError('No supported station variance estimate')
    numerator = np.sum(m2[good], axis=0) - float(dof.sum())*observation_variance
    if np.any(numerator <= 0):
        raise ValueError(f'Nonpositive pooled background variance: {numerator.tolist()}; no clipping applied')
    return numerator/denominator, good, denominator

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 2):
        parser.error('workers>=1 and limit>=2 required')
    cfg, root = load_config(args.config, args.root)
    records = load_records(cfg, root, 'train')
    full_count = len(records)
    if args.limit:
        records = records[:args.limit]
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('Estimation output not empty; choose a new output directory')
    args.out.mkdir(parents=True, exist_ok=True)
    geo = load_geometry(cfg, root)
    station = {}
    digest = hashlib.sha256()
    rejected = 0
    start = time.monotonic()
    executor = None
    if args.workers == 1:
        worker_init(args.config, root)
        results = map(process, records)
    else:
        import multiprocessing
        executor = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'),
                                       initializer=worker_init, initargs=(str(args.config), str(root)))
        results = executor.map(process, records, chunksize=8)
    try:
        for number, result in enumerate(results, 1):
            digest.update(result['time'].encode())
            digest.update(result['background_arrays_sha256'].encode())
            digest.update(np.asarray(result['d'], dtype='<f8').tobytes())
            rejected += result['rejected']
            for sid, la, lo, values, q in zip(result['ids'], result['lat'], result['lon'], result['d'], result['q']):
                digest.update(str(sid).encode())
                digest.update(np.asarray([la,lo,q],dtype='<f8').tobytes())
                item = station.get(str(sid))
                if item is None:
                    item = station[str(sid)] = dict(lat=float(la),lon=float(lo),q=float(q),n=0,
                                                   mean=np.zeros(2),m2=np.zeros(2))
                if item['lat'] != float(la) or item['lon'] != float(lo) or not np.isclose(item['q'], q, rtol=0, atol=1e-12):
                    raise ValueError(f'Station coordinates changed for {sid}; resolve before pooling')
                item['n'] += 1
                difference = values-item['mean']
                item['mean'] += difference/item['n']
                item['m2'] += difference*(values-item['mean'])
            if number % 100 == 0 or number == len(records):
                progress = dict(times=number,expected_times=len(records),unique_input_stations=len(station),
                                station_times=sum(i['n'] for i in station.values()),elapsed_s=round(time.monotonic()-start,1))
                atomic_json(args.out/'progress.json', progress)
                print(json.dumps(progress),flush=True)
    finally:
        if executor:
            executor.shutdown(wait=True,cancel_futures=True)
    ordered = sorted(station)
    counts = np.array([station[s]['n'] for s in ordered])
    m2 = np.array([station[s]['m2'] for s in ordered])
    q = np.array([station[s]['q'] for s in ordered])
    variances, supported, denominator = pooled_moment(counts,m2,q)
    methods = cfg['methods']
    sigma = {method: float(np.sqrt(variances[j])) for j,method in enumerate(methods)}
    stats_path = args.out/'station_statistics.csv'
    with stats_path.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['station_id','latitude','longitude','N','q','supported','mean_gfs_innovation_k',
                         'mean_s1_innovation_k','gfs_innovation_variance_k2','s1_innovation_variance_k2',
                         'gfs_station_background_variance_k2','s1_station_background_variance_k2'])
        for j,sid in enumerate(ordered):
            item = station[sid]
            var = item['m2']/(item['n']-1) if item['n'] >= 2 else [None,None]
            writer.writerow([sid,item['lat'],item['lon'],item['n'],item['q'],bool(supported[j]),*item['mean'],*var,
                             *([v-1.0 for v in var] if item['n']>=2 else [None,None])])
    manifest_hashes = {}
    for name, pattern in [('raw',cfg['data']['raw_manifest_pattern']),('hybrid',cfg['data']['hybrid_manifest_pattern'])]:
        manifest_hashes[name] = hash_file(root/pattern.format(split='train'))
    for fold in ['F1','F2','F3','F4']:
        for split in ['train','val','heldout']:
            manifest_hashes[f'{fold}_{split}'] = hash_file(root/f'runs/threebranch4_run01/fold_plan/{fold}/manifest_{split}.csv')
    dof = counts[supported]-1
    report = dict(status='COMPLETE' if len(records)==full_count and not args.limit else 'SMOKE_ONLY',
        created_utc=datetime.now(timezone.utc).isoformat(),training_only=True,
        times=len(records),expected_times=full_count,first_time=records[0]['valid_time'],last_time=records[-1]['valid_time'],
        sigma_background_k=sigma,sigma_observation_k=1.0,
        background_variance_k2={m:float(variances[j]) for j,m in enumerate(methods)},
        unique_input_stations=len(station),supported_stations=int(supported.sum()),
        station_times=int(counts.sum()),supported_station_times=int(counts[supported].sum()),
        rejected_common_invalid_station_times=rejected,total_degrees_of_freedom=int(dof.sum()),
        mean_q_weighted=float(denominator/dof.sum()),
        pooled_centered_innovation_variance_k2={m:float(m2[supported,j].sum()/dof.sum()) for j,m in enumerate(methods)},
        individual_negative_variance_counts={m:int(((m2[supported,j]/dof)-1.0<0).sum()) for j,m in enumerate(methods)},
        sample_membership_and_used_background_arrays_sha256=digest.hexdigest(),
        geometry_sha256=geo['sha256'],config_sha256=hash_file(args.config),training_manifest_sha256=manifest_hashes,
        station_statistics_sha256=hash_file(stats_path),
        code_sha256={p.name:hash_file(p) for p in [Path(__file__),Path(__file__).with_name('oi_common.py')]},
        elapsed_s=time.monotonic()-start,workers=args.workers,
        scope='train frozen input stations; paired per-station centered innovations minus fixed R; exact HCH diagonal',
        caveats=['fixed R and background-observation independence assumption','OOF fold model proxy for full deployment model',
                 'temporal dependence affects sampling uncertainty; no fitted mean correction to OI inputs'])
    atomic_json(args.out/'estimation_report.json',report)
    if report['status']=='COMPLETE':
        lock = dict(report)
        lock['estimation_report_sha256'] = hash_file(args.out/'estimation_report.json')
        atomic_json(args.out/'parameters.lock.json',lock)
    print(json.dumps(dict(status=report['status'],sigma_background_k=sigma,out=str(args.out)),indent=2),flush=True)

if __name__=='__main__':
    main()
