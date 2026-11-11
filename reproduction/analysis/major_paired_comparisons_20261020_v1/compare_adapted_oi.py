"""Test-only paired effects after immutable validation-only OI selection."""
from pathlib import Path
import csv,json,math
import numpy as np
from compute_paired_intervals import HERE,WS,sha,dump,write_csv

def readcsv(p):
    return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))

def daily(path,population,dates,expected_counts):
    rows=[r for r in readcsv(path) if r['population']==population]
    assert len(rows)==1460 and len({r['time'] for r in rows})==1460
    bytime={r['time']:r for r in rows}
    times=[str(d)+h for d in dates for h in ['00','06','12','18']]
    assert sorted(bytime)==times
    q=np.array([float(bytime[t]['sse_K2']) for t in times]).reshape(365,4).sum(axis=1)
    n=np.array([int(bytime[t]['records']) for t in times]).reshape(365,4).sum(axis=1)
    assert np.array_equal(n,expected_counts)
    assert np.isfinite(q).all() and (q>=0).all()
    return q,n

def main():
    adaptation=WS/'analysis_outputs/oi_adaptation_20261020_v1'
    replay=WS/'analysis_outputs/oi_full_test_replay_20261020_v1'
    original=json.loads((replay/'original_full/RESULTS.json').read_text(encoding='utf-8'))
    adapted=json.loads((replay/'adapted_full/RESULTS.json').read_text(encoding='utf-8'))
    assert original['status']==adapted['status']=='complete'
    selected=adaptation/'selected_parameters.json'
    seal=json.loads((adaptation/'selection_seal.json').read_text(encoding='utf-8'))
    assert seal['selected_parameters_sha256']==sha(selected)
    assert seal['test_used_for_selection'] is False and seal['selection_split']=='val'
    assert json.loads(selected.read_text(encoding='utf-8'))['status']=='SELECTED_AND_FROZEN_BEFORE_TEST'
    oldcheck=json.loads((replay/'original_full/ORIGINAL_ARCHIVE_CHECK.json').read_text(encoding='utf-8'))
    assert oldcheck['status']=='PASS'
    keycheck=json.loads((replay/'COMMON_STATION_KEY_CHECK.json').read_text(encoding='utf-8'))
    # Retain complete source-level key audit, without inventing its schema.
    weights_file=HERE/'bootstrap_date_weights.npz'
    with np.load(weights_file,allow_pickle=False) as z:
        weights=z['weights'].astype(float); dates=z['dates'].astype(str)
    source=WS/'analysis_outputs/oi_provenance_20261020_v1/sources/fig04_accuracy/daily_bootstrap_statistics.npz'
    fig9=WS/'.review_tmp/chapter44_20261017/fig9_audit/verified_inputs'
    with np.load(source,allow_pickle=False) as z:
        aiq=z['daily_ai_sse_k2'].sum(axis=2)
        ain=z['daily_ai_count'].sum(axis=1)
    with np.load(fig9/'05_full_test_sufficient_statistics.npz',allow_pickle=False) as z:
        landq=z['grid_sse'].reshape(256,365,4).sum(axis=2)
        landn=z['grid_count'].reshape(365,4).sum(axis=1)
    cfg=json.loads((fig9/'04_ACTUAL_CONFIGURATION_ORDER.json').read_text(encoding='utf-8'))
    ids=[i for i,c in enumerate(cfg) if c['model']=='B' and c['coverage']==1.]
    assert [cfg[i]['seed'] for i in ids]==[2026,2027,2028]
    rows=[];stats=[];newfiles=[]
    for pop,q,n in [('GHCNh_holdout',aiq[0,3:6],ain[0]),
                    ('HRRR_full_grid',aiq[1,3:6],ain[1]),
                    ('HRRR_land',landq[ids],landn)]:
        oq,on=daily(replay/'original_full/per_time_sufficient_statistics.csv',pop,dates,n)
        nq,nn=daily(replay/'adapted_full/per_time_sufficient_statistics.csv',pop,dates,n)
        assert np.array_equal(on,nn)
        allq=np.vstack([q,oq,nq])
        annual=np.sqrt(allq.sum(axis=1)/n.sum())
        boot=np.sqrt((weights@allq.T)/(weights@n)[:,None])
        assert abs(annual[3]-original['summary'][pop]['RMSE_K'])<1e-12
        assert abs(annual[4]-adapted['summary'][pop]['RMSE_K'])<1e-12
        for label,ia,ib in [('TandemDA minus validation-adapted Stage1+OI',[0,1,2],[4]),
                            ('Validation-adapted Stage1+OI minus original Stage1+OI',[4],[3])]:
            diffs=boot[:,ia].mean(axis=1)-boot[:,ib].mean(axis=1)
            lo,hi=map(float,np.percentile(diffs,[2.5,97.5]))
            ma,mb=map(float,[annual[ia].mean(),annual[ib].mean()])
            rows.append(dict(population=pop,contrast=label,coverage_percent=100,rmse_method_a_k=ma,
                rmse_method_b_k=mb,rmse_difference_k=ma-mb,ci95_lower_k=lo,ci95_upper_k=hi,
                records=int(n.sum()),bootstrap_replicates=2000,circular_block_days=7,
                bootstrap_seed=2026101409,interval_scope='Conditional temporal; fixed validation-selected OI and neural models'))
        for name,r in [('original',original),('validation_adapted',adapted)]:
            m=r['summary'][pop]
            stats.append(dict(population=pop,configuration=name,records=m['records'],
                              bias_k=m['bias_K'],mae_k=m['MAE_K'],rmse_k=m['RMSE_K']))
    for p in [selected,adaptation/'selection_seal.json',replay/'original_full/RESULTS.json',
              replay/'original_full/ORIGINAL_ARCHIVE_CHECK.json',replay/'adapted_full/RESULTS.json',
              replay/'original_full/per_time_sufficient_statistics.csv',
              replay/'adapted_full/per_time_sufficient_statistics.csv',replay/'COMMON_STATION_KEY_CHECK.json']:
        newfiles.append(dict(path=str(p),sha256=sha(p)))
    write_csv(HERE/'adapted_oi_paired_intervals.csv',rows)
    write_csv(HERE/'original_and_adapted_oi_test_metrics.csv',stats)
    result=dict(status='complete',rows=rows,test_metrics=stats,selected_parameters=json.loads(selected.read_text(encoding='utf-8')),
        original_archive_check=oldcheck,common_station_key_check=keycheck,sources=newfiles,
        bootstrap_weights_sha256=sha(weights_file),script_sha256=sha(__file__),
        new_selection_on_test=False,original_results_preserved=True)
    dump(HERE/'ADAPTED_OI_COMPARISON.json',result)
    print(json.dumps(dict(status='complete',rows=rows,test_metrics=stats),ensure_ascii=False))

if __name__=='__main__':main()
