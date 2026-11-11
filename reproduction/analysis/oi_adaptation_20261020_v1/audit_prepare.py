"""Read-only reset validation inventory; does not run any OI solve or search."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return list(csv.DictReader(Path(path).open(encoding='utf-8-sig', newline='')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args=parser.parse_args()
    p=args.project
    rolepath=p/'reset_training_v1/protocol/stations/station_roles.csv'
    assert sha(rolepath)=='e427d77fbd98071c86655aac67dd9ab7ad5d3a36b2770a17a25ff9a50cb611e4'
    roles=rows(rolepath)
    allowed={r['station_id'] for r in roles if r['role']=='development'}
    held={r['station_id'] for r in roles if r['role']=='permanent_holdout'}
    assert len(allowed)==447 and len(held)==112 and not allowed&held
    featurepath=p/'reset_training_v1/tandem_reset/features.py'
    spec=importlib.util.spec_from_file_location('reset_features_oi_audit',featurepath)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    bgmanifest=p/'runs/threebranch4_run01/backgrounds/hybrid/manifest_val.csv'
    bgrows=rows(bgmanifest);assert len(bgrows)==724
    rawmanifest=p/'reset_runs/grs_reset_parallel_20261007_v103/cache/raw_val.csv'
    rawrows={r['valid_time']:r for r in rows(rawmanifest)}
    source=[];all_inputs=set();all_queries=set();coord={};counts=[];cache_checks=[]
    def mapped(value):
        old='/online1/linxin_group/wangmingming/AI/TandemDA_ThreeBranch_4Fold/'
        assert value.startswith(old)
        return p/value[len(old):]
    for r in bgrows:
        t=r['valid_time'];assert '2025010100'<=t<='2025063018' and r['split']=='val'
        bg=mapped(r['corrected_t2m_npy'])
        if not bg.is_file():raise FileNotFoundError(bg)
        station=p/f'runs/threebranch4_run01/stage2_rational_product_9ch/station_contract/samples/val/stage2-val-valid-{t}-r00.npz'
        with np.load(station,allow_pickle=False) as z:
            ids=z['all_station_id'].astype(str);assert len(ids)==len(set(ids))
            keep=np.array([sid in allowed for sid in ids])
            sid=ids[keep];la=z['all_lat'][keep].astype(np.float32);lo=z['all_lon'][keep].astype(np.float32);obs=z['all_obs_t2m_k'][keep].astype(np.float32)
        good=np.isfinite(obs)&np.isfinite(la)&np.isfinite(lo)
        sid,la,lo=sid[good],la[good],lo[good]
        pool,query=module.station_partition(sid,t,0);inputs=module.nested_inputs(pool,t,0,1.)
        assert not set(inputs)&set(query) and not (set(inputs)|set(query))&held
        assert set(inputs)|set(query)==set(sid)
        for s,a,b in zip(sid,la,lo):
            point=(float(a),float(b))
            if s in coord:assert coord[s]==point,(s,coord[s],point)
            coord[s]=point
        all_inputs.update(inputs);all_queries.update(query);counts.append((len(inputs),len(query)))
        cache=p/'reset_runs/grs_reset_parallel_20261007_v103/cache'/rawrows[t]['sample']
        if cache.is_file():
            assert sha(cache)==rawrows[t]['sha256']
            with np.load(cache,allow_pickle=False) as z:
                assert inputs==z['input_ids'].astype(str).tolist()
                assert query==z['query_ids'].astype(str).tolist()
            cache_checks.append(t)
        source.append({'valid_time':t,'station_path':str(station),'station_sha256':sha(station),
                       'background_path':str(bg),'background_bytes':bg.stat().st_size,
                       'background_mtime_ns':bg.stat().st_mtime_ns,'input_count':len(inputs),'query_count':len(query)})
    assert len(set(s['valid_time'] for s in source))==724
    counts=np.array(counts)
    result={'status':'PREPARATION_AUDIT_PASS','OI_search_run':False,'OI_pilot_run':False,'test_read':False,
            'validation_times':724,'first_time':min(s['valid_time'] for s in source),
            'last_time':max(s['valid_time'] for s in source),'allowed_station_count':447,'permanent_holdout_excluded':112,
            'input_unique':len(all_inputs),'query_unique':len(all_queries),'input_records':int(counts[:,0].sum()),
            'query_records':int(counts[:,1].sum()),'input_min_max':[int(counts[:,0].min()),int(counts[:,0].max())],
            'query_min_max':[int(counts[:,1].min()),int(counts[:,1].max())],
            'coordinates_time_invariant':True,'downloaded_raw_caches_verified':cache_checks,
            'legacy_source_role_fields_ignored':True,'role_sha256':sha(rolepath),
            'code_sha256':{str(featurepath):sha(featurepath)},
            'manifest_sha256':{str(bgmanifest):sha(bgmanifest),str(rawmanifest):sha(rawmanifest)},
            'background_full_hashes_pending_before_execution':True,'sources':source}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'validation_data_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('sources','code_sha256','manifest_sha256')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
