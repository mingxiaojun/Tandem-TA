"""Pool fixed-seed RMSEs and compute paired intervals with shared date blocks."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
full_qa=json.loads((P/'full/QA.json').read_text(encoding='utf-8'))
assert full_qa['status']=='PASS' and full_qa['pilot_full_stats_bitwise_match']
with np.load(P/'full/sufficient_statistics.npz') as z:
    stats=z['stats'];times=z['times'].astype(str);labels=z['group_labels'].astype(str);pops=z['populations'].astype(str)
assert stats.shape==(2,7,1460,7,4)
assert len(set(times))==1460
for p in range(2):
    for m in range(1,7):np.testing.assert_array_equal(stats[p,0,:,:,0],stats[p,m,:,:,0])
day=stats.reshape(2,7,365,4,7,4).sum(axis=3)
total=stats.sum(axis=2)
with np.load(P.parent/'major_paired_comparisons_20261020_v1/bootstrap_date_weights.npz') as z:
    weights=z['weights'].astype(np.float64)
    assert weights.shape==(2000,365) and (weights.sum(axis=1)==365).all()
    assert int(z['seed'])==2026101409 and int(z['block_days'])==7
    np.testing.assert_array_equal(z['dates'],times.reshape(365,4)[:,0].astype('U8'))
methods=['TandemDA','Single15','Adapted OI'];ixs=[np.array([0,1,2]),np.array([3,4,5]),np.array([6])]
pairs=[(0,2),(1,2),(0,1)]
meta=pd.read_csv(P/'holdout_terrain_metadata.csv')
rows=[];contrasts=[];seed_rows=[];draws=np.empty((2,7,2000,3),np.float64)
for p,pop in enumerate(pops):
    for g,label in enumerate(labels):
        scheme='Relief' if g<3 else 'TPI' if g<6 else 'Overall'
        number=g if g<3 else g-3
        if g<6:
            col='Relief3_land_tertiles' if g<3 else 'TPI3_halfSD'
            subset=meta[(meta[col]==number)&(meta.valid_records>0)]
        else:subset=meta[meta.valid_records>0]
        units=len(subset) if p==0 else int(stats[p,0,0,g,0])
        n=total[p,:,g,0];q=total[p,:,g,1]
        annual=np.sqrt(q/n);bias=total[p,:,g,2]/n;mae=total[p,:,g,3]/n
        b=np.sqrt((weights@day[p,:,:,g,1].T)/(weights@day[p,:,:,g,0].T))
        boot=np.column_stack([b[:,ix].mean(axis=1) for ix in ixs])
        assert np.isfinite(boot).all()
        points=np.array([annual[ix].mean() for ix in ixs])
        for m,(method,ix) in enumerate(zip(methods,ixs)):
            lo,hi=np.quantile(boot[:,m],[.025,.975])
            rows.append(dict(population=pop,grouping=scheme,group=label,method=method,spatial_units=units,
                records_per_configuration=int(n[ix[0]]),test_times_with_records=int((stats[p,ix[0],:,g,0]>0).sum()),
                RMSE_K=float(points[m]),MAE_K=float(mae[ix].mean()),bias_K=float(bias[ix].mean()),
                seed_SD_RMSE_K=float(annual[ix].std(ddof=1)) if len(ix)>1 else None,
                RMSE_CI95_low_K=float(lo),RMSE_CI95_high_K=float(hi),
                configurations=len(ix),support_note='2 stations only; not representative of mountain ridges' if p==0 and g==5 else ''))
            for k in ix:
                seed_rows.append(dict(population=pop,grouping=scheme,group=label,method=method,
                    seed=[2026,2027,2028,2026,2027,2028,None][k],RMSE_K=float(annual[k]),MAE_K=float(mae[k]),bias_K=float(bias[k]),records=int(n[k])))
        for c,(a,bm) in enumerate(pairs):
            diff=boot[:,a]-boot[:,bm];draws[p,g,:,c]=diff
            lo,hi=np.quantile(diff,[.025,.975]);delta=points[a]-points[bm]
            contrasts.append(dict(population=pop,grouping=scheme,group=label,comparison=methods[a]+' minus '+methods[bm],
                delta_RMSE_K=float(delta),CI95_low_K=float(lo),CI95_high_K=float(hi),
                interval_direction='below zero' if hi<0 else 'above zero' if lo>0 else 'crosses zero',
                spatial_units=units,records=int(n[0]),
                support_note='2 stations only; time interval does not establish spatial generality' if p==0 and g==5 else ''))
scores=pd.DataFrame(rows);contrast=pd.DataFrame(contrasts)
scores.to_csv(P/'stratified_scores.csv',index=False,encoding='utf-8-sig')
contrast.to_csv(P/'paired_RMSE_intervals.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(seed_rows).to_csv(P/'scores_by_seed.csv',index=False,encoding='utf-8-sig')
scores[scores.grouping=='Relief'].to_csv(P/'primary_relief_scores.csv',index=False,encoding='utf-8-sig')
contrast[contrast.grouping=='Relief'].to_csv(P/'primary_relief_paired_intervals.csv',index=False,encoding='utf-8-sig')
np.savez_compressed(P/'paired_bootstrap_draws.npz',draws=draws,populations=pops,groups=labels,
                    comparisons=np.array([methods[a]+' minus '+methods[b] for a,b in pairs]))
# Independent station-level aggregation from separately saved per-station squared errors.
with np.load(P/'full/station_sufficient_statistics.npz') as z:
    q=z['sse_K2'];n=z['n'];ids=z['station_ids'].astype(str)
assert ids.tolist()==meta.station_id.tolist()
max_diff=0.
for g in range(7):
    mask=np.ones(len(meta),bool) if g==6 else meta['Relief3_land_tertiles' if g<3 else 'TPI3_halfSD'].to_numpy()==(g if g<3 else g-3)
    qs=q[:,:,mask].sum(axis=2);ns=n[:,mask].sum(axis=1)
    max_diff=max(max_diff,float(np.max(np.abs(qs-stats[0,:,:,g,1]))))
    np.testing.assert_allclose(qs,stats[0,:,:,g,1],rtol=0,atol=1e-8)
    np.testing.assert_array_equal(ns,stats[0,0,:,g,0])
expected=[[1.773019003871435,1.7607059475637123,1.766568375774992],
          [1.0801710012324934,1.0765477635771805,1.1457917219509524]]
for p,pop in enumerate(pops):
    actual=scores[(scores.population==pop)&(scores.grouping=='Overall')].RMSE_K.to_numpy()
    np.testing.assert_allclose(actual,expected[p],rtol=0,atol=1e-10)
    # Reconstruct each configuration's whole-population RMSE from primary disjoint groups.
    np.testing.assert_allclose(total[p,:,0:3].sum(axis=1),total[p,:,6],rtol=2e-14,atol=1e-5)
# Reproduce previously published whole-population paired intervals independently
# of this new stratification, using the same frozen date weights.
previous=pd.read_csv(P.parent/'major_paired_comparisons_20261020_v1/adapted_oi_paired_intervals.csv')
for pop,old_pop in zip(pops,['GHCNh_holdout','HRRR_land']):
    a=contrast[(contrast.population==pop)&(contrast.grouping=='Overall')&(contrast.comparison=='TandemDA minus Adapted OI')].iloc[0]
    b=previous[(previous.population==old_pop)&(previous.contrast=='TandemDA minus validation-adapted Stage1+OI')].iloc[0]
    np.testing.assert_allclose([a.delta_RMSE_K,a.CI95_low_K,a.CI95_high_K],[b.rmse_difference_k,b.ci95_lower_k,b.ci95_upper_k],rtol=0,atol=1e-10)
qa=dict(status='PASS',entire_archive_RMSE_reproduced=True,station_level_independent_SSE_max_difference=max_diff,
    previous_whole_population_paired_intervals_reproduced=True,
    bootstrap_replicates=2000,shared_block_days=7,bootstrap_seed=2026101409,
    neural_seeds=[2026,2027,2028],OI_configurations=1,new_training=False,new_neural_inference=False,
    primary_results_are_descriptive_stratified_comparisons=True,
    intervals_are_conditional_on_observed_sites_and_fixed_models=True,
    source_hashes={str(f):sha(f) for f in [P/'PROTOCOL_LOCKED.json',P/'full/sufficient_statistics.npz',P/'full/station_sufficient_statistics.npz',P.parent/'major_paired_comparisons_20261020_v1/bootstrap_date_weights.npz',Path(__file__)]})
dump(P/'AGGREGATION_QA.json',qa)
print(scores[scores.grouping=='Relief'][['population','group','method','RMSE_K','spatial_units','records_per_configuration']].to_string(index=False))
print(contrast[contrast.grouping=='Relief'][['population','group','comparison','delta_RMSE_K','CI95_low_K','CI95_high_K']].to_string(index=False))
