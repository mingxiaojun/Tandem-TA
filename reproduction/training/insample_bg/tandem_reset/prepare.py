"""Build train/validation caches from source observations after permanent exclusion."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
from .common import (CODE_ROOT, PROTOCOL_ROOT, ROLE_HASH, check_development, code_hash, csv_rows, load_config,
                     protocol, read_json, require_time, resolve_source, roles, sha256,
                     write_csv, write_json)
from .features import (coordinates, nested_inputs, observation_fields, sample_numpy,
                       station_partition, training_coverages)
from .fold_provenance import FOLD_MANIFESTS,fold_manifest_content_evidence
from .parallel import ordered_map, worker_count

def cache_kinds(cfg):
    strategy=cfg.get('background_strategy')
    if strategy is None:return ('raw','hybrid')
    if strategy!='full_in_sample_train_shared_full_validation':raise ValueError('Unknown background sensitivity strategy')
    return ('hybrid',)


NORMALIZATION_REFERENCE=CODE_ROOT/'provenance/biasnet_normalization_stats.frozen.json'
NORMALIZATION_PATH_FIELDS=('dataset_root','terrain_index_npy')


def normalization_content_evidence(path, expected_sha):
    """Accept only JSON serialization and the two unused location-metadata fields.

    The reference bytes must match the ORIGINAL frozen source hash. All other
    fields, including all statistics, training split and sign, remain exact.
    """
    if sha256(NORMALIZATION_REFERENCE)!=expected_sha:
        raise ValueError('Normalization reference does not match the original frozen hash')
    reference=read_json(NORMALIZATION_REFERENCE);actual=read_json(path)
    if not isinstance(reference,dict) or not isinstance(actual,dict):
        raise ValueError('Normalization JSON must be an object')
    def content(value):
        filtered={k:v for k,v in value.items() if k not in NORMALIZATION_PATH_FIELDS}
        return json.dumps(filtered,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
    expected_content=content(reference);actual_content=content(actual)
    if expected_content!=actual_content:
        fields=sorted(k for k in set(reference)|set(actual) if k not in NORMALIZATION_PATH_FIELDS
                      and (k not in reference or k not in actual or
                           json.dumps(reference[k],sort_keys=True)!=json.dumps(actual[k],sort_keys=True)))
        raise ValueError('Normalization content differs in: '+', '.join(fields)+
                         '; compare the server statistics with the frozen reference before training')
    return {'verification':'exact_json_content_except_path_metadata',
            'content_sha256':hashlib.sha256(actual_content).hexdigest(),
            'ignored_metadata_fields':list(NORMALIZATION_PATH_FIELDS),
            'changed_path_fields':[k for k in NORMALIZATION_PATH_FIELDS if reference.get(k)!=actual.get(k)]}


class Moments:
    def __init__(self, n):
        self.n=np.zeros(n,np.float64); self.s=np.zeros(n,np.float64); self.ss=np.zeros(n,np.float64)
    def add(self,x):
        self.merge(self.summarize(x))
    @staticmethod
    def summarize(x):
        x=np.asarray(x,np.float64).reshape(len(x),-1); finite=np.isfinite(x)
        safe=np.where(finite,x,0)
        return finite.sum(1),safe.sum(1),(safe*safe).sum(1)
    def merge(self,summary):
        n,s,ss=summary
        self.n+=n;self.s+=s;self.ss+=ss
    def result(self):
        if np.any(self.n==0):
            raise ValueError('Empty training normalization channel')
        m=self.s/self.n; s=np.sqrt(np.maximum(self.ss/self.n-m*m,1e-12))
        return {'mean':m.tolist(),'std':s.tolist(),'n':self.n.astype(int).tolist()}


def load_grid(cfg):
    root=Path(cfg['dataset_root'])
    lat=np.load(root/'target_lat_1d.npy').astype(np.float64)
    lon=np.load(root/'target_lon_west_1d.npy').astype(np.float64)
    if np.all(lon>0):
        lon=-lon
    yy,xx=np.meshgrid(lat,lon,indexing='ij')
    return lat,lon,yy,xx


def read_observations(path, allowed):
    with np.load(path,allow_pickle=False) as z:
        # Source files may retain all stations. Filtering happens BEFORE temperature values are used.
        ids=z['all_station_id'].astype(str)
        if len(set(ids))!=len(ids):
            raise ValueError(f'Duplicate station IDs: {path}')
        keep=np.asarray([s in allowed for s in ids],bool)
        selected={'ids':ids[keep], 'lat':z['all_lat'][keep].astype(np.float32),
                  'lon':z['all_lon'][keep].astype(np.float32), 'obs':z['all_obs_t2m_k'][keep].astype(np.float32)}
    finite=np.isfinite(selected['obs']) & np.isfinite(selected['lat']) & np.isfinite(selected['lon'])
    return {k:v[finite] for k,v in selected.items()}


def source_tables(cfg, split):
    stations=csv_rows(Path(cfg['station_root'])/f'manifest_stage2_station_contract_{split}.csv')
    backgrounds=csv_rows(Path(cfg['background_root'])/f'manifest_{split}.csv')
    def indexed(rows):
        result={}
        for row in rows:
            require_time(split,row['valid_time'])
            if row['split']!=split or row['valid_time'] in result:
                raise ValueError('Duplicate time or wrong source split')
            result[row['valid_time']]=row
        return result
    a,b=indexed(stations),indexed(backgrounds)
    if set(a)!=set(b):
        raise ValueError('Station/background time sets differ; do not silently intersect')
    return a,b


def _verify_upstream_record(item):
    record,cfg=item
    p=Path(cfg['project_root'])/record['path']
    if record['path']=='biasnet_normalization_stats.json':
        p=Path(cfg['stage1_stats'])
    if not p.is_file():
        return None,f'Missing upstream file: {p}'
    actual=sha256(p);details={'verification':'exact_file_sha256'}
    if actual!=record['sha256']:
        try:
            if record['path']=='biasnet_normalization_stats.json':
                details=normalization_content_evidence(p,record['sha256'])
            elif record['path'] in FOLD_MANIFESTS:
                details=fold_manifest_content_evidence(p,record,cfg)
            else:
                return None,f'SHA256 mismatch: {p}'
        except (ValueError,OSError) as exc:
            return None,f'{p}: {exc}'
    return {'path':record['path'],'verified_file':str(p),'sha256':actual,
            'frozen_sha256':record['sha256'],**details},None


def verify_upstream(cfg, smoke=False, workers=1):
    workers=worker_count(workers)
    if smoke:
        if not cfg.get('synthetic_fixture'):
            raise ValueError('--smoke preparation is restricted to synthetic fixtures')
        return {'synthetic_fixture':True}
    frozen=read_json(PROTOCOL_ROOT/'inputs/upstream_stage1_and_code_sha256.json')
    evidence=[];failures=[]
    # Hashing is I/O-heavy; threads share the frozen references and avoid copies.
    for record,failure in ordered_map(_verify_upstream_record,
            ((record,cfg) for record in frozen['files']),workers,threads=True):
        if failure:failures.append(failure)
        else:evidence.append(record)
    if failures:
        raise ValueError('Upstream verification failed (no files were changed):\n'+'\n'.join(failures))
    return {'files':evidence,'stage1_best_sha256':sha256(cfg['stage1_best'])}


def build_sample(observations, input_ids, query_ids, background, target, lat, lon, zero=False):
    byid={sid:i for i,sid in enumerate(observations['ids'])}
    ii=np.asarray([byid[s] for s in input_ids],dtype=np.int64)
    qi=np.asarray([byid[s] for s in query_ids],dtype=np.int64)
    fields,low=observation_fields(background,lat,lon,observations['lat'][ii],
                                observations['lon'][ii],observations['obs'][ii],zero)
    q=coordinates(lat,lon,observations['lat'][qi],observations['lon'][qi])
    values={'obs_fields':fields,'background':background[None].astype(np.float32),
            'target_delta':target[None].astype(np.float32), 'low_coverage':low,
            'input_ids':np.asarray(input_ids,dtype=str),'query_ids':np.asarray(query_ids,dtype=str),
            'query_target_delta':(observations['obs'][qi]-sample_numpy(background,q)).astype(np.float32),
            'query_observed_k':observations['obs'][qi].astype(np.float32)}
    values.update({'query_'+k:v for k,v in q.items()})
    return values


_PREPARE_CONTEXT = None


def _init_prepare_worker(cfg, output, allowed, lat, lon, frozen_station_hashes, smoke):
    global _PREPARE_CONTEXT
    _PREPARE_CONTEXT=(cfg,Path(output),allowed,lat,lon,frozen_station_hashes,smoke)


def _prepare_time(task):
    cfg,out,allowed,lat,lon,frozen_station_hashes,smoke=_PREPARE_CONTEXT
    split,t,sr,br,fractions=task
    manifests={f'{kind}_{split}':[] for kind in cache_kinds(cfg)}
    partitions=[];summaries=[]
    if not smoke and split=='train':
        expected=('formal',) if cfg.get('background_strategy') else ('F1','F2','F3','F4')
        if br.get('source_model') not in expected:raise ValueError('Training background source model differs from the reviewed strategy')
    paths={k:resolve_source(br[k],cfg) for k in ('gfs_npy','corrected_t2m_npy','hrrr_t2m_npy')}
    source_npz=resolve_source(sr['sample_npz'],cfg)
    station_sha=sha256(source_npz)
    if split=='train' and not smoke and frozen_station_hashes.get(source_npz.name)!=station_sha:
        raise ValueError(f'Training station source differs from frozen inventory: {source_npz}')
    obs=read_observations(source_npz,allowed)
    check_development(obs['ids'])
    if len(obs['ids'])<2:
        raise ValueError(f'{split} {t}: not enough development observations')
    gfs=np.load(paths['gfs_npy'],mmap_mode='r')
    if gfs.shape!=(25,len(lat),len(lon)):
        raise ValueError('A_eq requires all 25 GFS predictors')
    hrrr=np.asarray(np.load(paths['hrrr_t2m_npy']),np.float32).squeeze()
    backgrounds={'raw':np.asarray(gfs[0],np.float32),
                 'hybrid':np.asarray(np.load(paths['corrected_t2m_npy']),np.float32).squeeze()}
    backgrounds={kind:backgrounds[kind] for kind in cache_kinds(cfg)}
    if hrrr.shape!=(len(lat),len(lon)) or any(b.shape!=hrrr.shape for b in backgrounds.values()):
        raise ValueError('Background/reference grid mismatch')
    if any(not np.isfinite(b).all() for b in backgrounds.values()):
        raise ValueError('Background contains non-finite values')
    source_hash={'split':split,'time':t,'station_sha256':station_sha,
                          **{k+'_sha256':sha256(p) for k,p in paths.items()}}
    if not smoke and split=='train' and cfg.get('background_strategy'):
        if source_hash['corrected_t2m_npy_sha256']!=cfg['_insample_field_sha256'].get(t):
            raise ValueError(f'Full Stage-1 training field differs from the frozen sensitivity reference: {t}')
    for r in range(4 if split=='train' else 1):
        pool,query=station_partition(obs['ids'],t,r)
        fraction=fractions[r]
        inputs=nested_inputs(pool,t,r,fraction)
        partition={'split':split,'time':t,'realization':r,'fraction_of_pool':fraction,
                   'candidate_pool':pool,'input_ids':inputs,'query_ids':query}
        digest=hashlib.sha256(json.dumps(partition,sort_keys=True).encode()).hexdigest()
        partitions.append({**partition,'sha256':digest})
        for kind,bg in backgrounds.items():
            sample=build_sample(obs,inputs,query,bg,hrrr-bg,lat,lon)
            p=out/kind/split/f'{t}-r{r:02d}.npz'; p.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(p,**sample)
            manifests[f'{kind}_{split}'].append({'split':split,'valid_time':t,'realization':r,
                'fraction_of_pool':fraction,'sample':p.relative_to(out).as_posix(),
                'sha256':sha256(p),'gfs_npy':br['gfs_npy'],'partition_sha256':digest})
            if split=='train':
                for term,values in (('obs',sample['obs_fields']),('background',sample['background']),('delta',sample['target_delta'])):
                    summaries.append((kind,term,Moments.summarize(values)))
    return {'manifests':manifests,'partitions':partitions,'source_hash':source_hash,
            'summaries':summaries,'pid':os.getpid()}


def prepare(cfg, output, smoke=False, workers=1):
    workers=worker_count(workers);started=time.monotonic()
    print(f'Preparation workers={workers}; one native thread per worker; ordered statistics',flush=True)
    spec=protocol(); provenance=verify_upstream(cfg,smoke,workers)
    if cfg.get('background_strategy'):
        from .insample import sensitivity_protocol, BASE_CODE_SHA256
        spec=sensitivity_protocol(spec)
        receipt=read_json(cfg['source_receipt'])
        if not smoke:
            if (receipt.get('status')!='PASS' or receipt.get('background_strategy')!=cfg['background_strategy']
                or receipt.get('addition_code_sha256')!=code_hash() or receipt.get('role_sha256')!=ROLE_HASH
                or receipt.get('base_code_sha256')!=BASE_CODE_SHA256):raise ValueError('Sensitivity source receipt differs')
            for split in ('train','val'):
                if sha256(Path(cfg['background_root'])/f'manifest_{split}.csv')!=receipt[f'{split}_manifest_sha256']:
                    raise ValueError('Sensitivity background manifest changed after verification')
            from .insample import REFERENCE
            if sha256(REFERENCE)!=receipt['source_reference_sha256']:
                raise ValueError('Sensitivity field reference changed')
            cfg['_insample_field_sha256']=read_json(REFERENCE)['background_field_sha256']
    frozen_station_hashes={} if smoke else {r['file']:r['sha256'] for r in
        read_json(PROTOCOL_ROOT/'inputs/train_station_source_sha256.json')}
    out=Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Choose a fresh cache directory: {out}')
    out.mkdir(parents=True,exist_ok=True)
    allowed={sid for sid,row in roles().items() if row['role']=='development'}
    lat,lon,yy,xx=load_grid(cfg)
    st=read_json(cfg['stage1_stats'])
    terrain=np.load(cfg['terrain_npy']).astype(np.float32)
    if terrain.shape!=(8,len(lat),len(lon)):
        raise ValueError('Expected the frozen eight terrain channels on the common grid')
    mean=np.asarray(st['terrain']['mean'],np.float32)[:,None,None]
    std=np.maximum(np.asarray(st['terrain']['std'],np.float32)[:,None,None],1e-6)
    scale=lambda a:(2*(a-a.min())/max(float(a.max()-a.min()),1e-6)-1).astype(np.float32)
    np.savez_compressed(out/'static.npz',terrain=np.nan_to_num((terrain-mean)/std),
                        latlon=np.stack([scale(yy),scale(xx)]),longitude=xx.astype(np.float32),
                        latitude_axis=lat,longitude_axis=lon)
    moment={k:{'obs':Moments(8),'background':Moments(1),'delta':Moments(1)} for k in cache_kinds(cfg)}
    manifests={f'{kind}_{split}':[] for kind in cache_kinds(cfg) for split in ('train','val')}
    partitions=[]; source_hashes=[];worker_pids=set()
    for split in ('train','val'):
        sm,bm=source_tables(cfg,split)
        expected=spec['time_split']['counts']['train' if split=='train' else 'validation']
        if not smoke and len(sm)!=expected:
            raise ValueError(f'{split}: expected {expected} common times, got {len(sm)}')
        cover=training_coverages(sm)
        tasks=((split,t,sm[t],bm[t],
                [cover[(t,r)] for r in range(4)] if split=='train' else [1.0])
               for t in sorted(sm))
        # One worker owns every realization and both A/B backgrounds of a time.
        # Merge each sample's float64 sums in the ORIGINAL serial order.
        results=ordered_map(_prepare_time,tasks,workers,initializer=_init_prepare_worker,
            initargs=(cfg,str(out),allowed,lat,lon,frozen_station_hashes,smoke))
        for nt,result in enumerate(results,1):
            partitions.extend(result['partitions']);source_hashes.append(result['source_hash'])
            worker_pids.add(result['pid'])
            for name,rows in result['manifests'].items():manifests[name].extend(rows)
            for kind,term,summary in result['summaries']:moment[kind][term].merge(summary)
            if nt%100==0 or nt==len(sm):
                print(f'{split}: {nt}/{len(sm)} source times prepared',flush=True)
    write_json(out/'partitions.json',partitions); write_json(out/'source_hashes.json',source_hashes)
    manifest_hashes={}
    for name,rows in manifests.items():
        write_csv(out/f'{name}.csv',rows); manifest_hashes[name]=sha256(out/f'{name}.csv')
    for kind in cache_kinds(cfg):
        stats={k:v.result() for k,v in moment[kind].items()}
        # Observation mask and normalized distance retain their defined physical encoding.
        for i in (1,2):
            stats['obs']['mean'][i]=0.;stats['obs']['std'][i]=1.
        stats.update({'gfs':st['gfs'],'role_sha256':ROLE_HASH,'fit_split':'train',
                      'partition_sha256':sha256(out/'partitions.json'),'background':stats['background'],
                      'static_sha256':sha256(out/'static.npz'),'kind':kind})
        write_json(out/f'{kind}_stats.json',stats)
    write_json(out/'dataset_contract.json',{'schema':1,'role_sha256':ROLE_HASH,'protocol_id':spec['protocol_id'],
        'builder_code_sha256':code_hash(),
        'partitions_sha256':sha256(out/'partitions.json'),'source_hashes_sha256':sha256(out/'source_hashes.json'),
        'manifests':manifest_hashes,'stats':{k:sha256(out/f'{k}_stats.json') for k in cache_kinds(cfg)},
        'static_sha256':sha256(out/'static.npz'),'splits':['train','val'],'synthetic_fixture':bool(smoke),
        'counts':{k:len(v) for k,v in manifests.items()},'upstream':provenance,
        **({'background_strategy':cfg['background_strategy'],'background_source_receipt':receipt} if cfg.get('background_strategy') else {})})
    write_json(out/'preparation_runtime.json',{'workers':workers,'worker_pids':sorted(worker_pids),
        'process_start_method':'spawn' if workers>1 else 'in_process',
        'native_threads_per_worker':1,'reduction_order':'split/time/realization/background/term',
        'elapsed_seconds':time.monotonic()-started,'builder_code_sha256':code_hash()})
    print('Prepared train/validation only. No final-test cache was read or generated.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--smoke',action='store_true')
    p.add_argument('--workers',type=int,default=0,help='CPU processes; 0 uses allocated Slurm CPUs, otherwise 1')
    a=p.parse_args();prepare(load_config(a.config),a.output,a.smoke,a.workers)


if __name__=='__main__':
    main()
