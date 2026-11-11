"""Calendar-block paired intervals; pool within configuration, then average."""
from common import *
from itertools import combinations

def main():
    qa=read(ROOT/'full/QA.json');assert qa['status']=='PASS' and qa['times']==1460
    protocol=read(ROOT/'PROTOCOL_LOCKED.json');configs=protocol['configurations']
    with np.load(ROOT/'full/sufficient_statistics.npz') as z:
        stats=z['stats'];counts=z['counts'];times=z['times'].astype(str);reference=z['reference_stats']
    assert stats.shape==(160,1460,3) and np.all(counts==346174)
    with np.load(BOOT) as z:
        w=z['weights'].astype(float);dates=z['dates'].astype(str)
        assert int(z['seed'])==2026101409 and int(z['block_days'])==7
    np.testing.assert_array_equal(dates,times.reshape(365,4)[:,0].astype('U8'))
    assert w.shape==(2000,365) and np.all(w.sum(axis=1)==365)
    annual=stats.sum(axis=1)/counts.sum();annual[:,0]=np.sqrt(annual[:,0])
    daily=stats.reshape(160,365,4,3).sum(axis=2)
    dn=counts.reshape(365,4).sum(axis=1)
    boot=np.stack([(w@daily[:,:,k].T)/(w@dn)[:,None] for k in range(3)],axis=-1)
    boot[:,:,0]=np.sqrt(boot[:,:,0])
    names=['Single15','FiveScale','Direct-DL','Stage1+OI'];metrics=['RMSE_K','MAE_K','Bias_K']
    rows=[];configuration_rows=[];paired=[];distributions={};averages={}
    for i,c in enumerate(configs):
        configuration_rows.append(dict(model=c['model'],seed=c['seed'],coverage_percent=int(c['coverage']*100),
            replicate=c['replicate'],records=int(counts.sum()),**dict(zip(metrics,map(float,annual[i])))))
    for cov in [.25,.5,.75,1.]:
        for name in names:
            ids=[i for i,c in enumerate(configs) if c['model']==name and c['coverage']==cov]
            expected=(1 if name=='Stage1+OI' else 3)*(1 if cov==1. else 5);assert len(ids)==expected
            values=annual[ids].mean(axis=0);b=boot[:,ids].mean(axis=1)
            distributions[(name,cov)]=b;averages[(name,cov)]=values
            row=dict(model=name,coverage_percent=int(cov*100),times=1460,land_cells=346174,
                matched_grid_time_records=int(counts.sum()),neural_seeds=0 if name=='Stage1+OI' else 3,input_subsets=1 if cov==1. else 5)
            for k,metric in enumerate(metrics):
                lo,hi=np.quantile(b[:,k],[.025,.975]);row.update({metric:float(values[k]),metric+'_CI95_low':float(lo),metric+'_CI95_high':float(hi)})
            seed_means=[annual[[i for i in ids if configs[i]['seed']==s],0].mean() for s in [2026,2027,2028]] if name!='Stage1+OI' else []
            row['RMSE_seed_SD_K']=float(np.std(seed_means,ddof=1)) if seed_means else None
            repmeans=[annual[[i for i in ids if configs[i]['replicate']==r],0].mean() for r in range(5)] if cov!=1 else []
            row['RMSE_input_subset_SD_K']=float(np.std(repmeans,ddof=1)) if repmeans else None
            rows.append(row)
        for left,right in combinations(names,2):
            diff=distributions[(left,cov)]-distributions[(right,cov)]
            value=averages[(left,cov)]-averages[(right,cov)]
            for k,metric in enumerate(metrics):
                lo,hi=np.quantile(diff[:,k],[.025,.975])
                paired.append(dict(left=left,right=right,coverage_percent=int(cov*100),metric=metric,
                    difference_K=float(value[k]),CI95_low_K=float(lo),CI95_high_K=float(hi),
                    interval_excludes_zero=bool(lo>0 or hi<0),difference_sign='left minus right'))
    refs=[]
    for i,name in enumerate(['HRRR','Stage1']):
        v=reference[i].sum(axis=0)/counts.sum();v[0]=np.sqrt(v[0]);refs.append(dict(reference=name,**dict(zip(metrics,map(float,v)))))
    csvwrite(ROOT/'RTMA_grid_scores.csv',rows)
    csvwrite(ROOT/'RTMA_grid_scores_by_seed_and_subset.csv',configuration_rows)
    csvwrite(ROOT/'RTMA_paired_RMSE_intervals.csv',[r for r in paired if r['metric']=='RMSE_K'])
    csvwrite(ROOT/'RTMA_paired_all_metrics_intervals.csv',paired)
    csvwrite(ROOT/'RTMA_reference_context.csv',refs)
    np.savez_compressed(ROOT/'bootstrap_metrics.npz',metrics=boot,weights=w,dates=dates)
    result=dict(status='complete',methods=names,coverages=[25,50,75,100],test_times=1460,land_cells=346174,
        grid_time_pairs_per_configuration=int(counts.sum()),metrics=rows,paired_RMSE=[r for r in paired if r['metric']=='RMSE_K'],
        reference_context=refs,neural_predictions_reused=210240,OI_frozen_solutions=23360,
        uncertainty='2000 common 7-day circular date blocks, percentile95%; conditional on frozen models and input subsets; no multiple-comparison adjustment',
        estimator='annual pooled metrics within each actual seed/subset, then equal average; never score an ensemble mean field',
        original_results_modified=False,manuscript_modified=False,new_neural_inference=False,new_training=False,
        interpolation_QA=read(ROOT/'INTERPOLATION_QA.json'),full_QA=qa,
        sources=[dict(path=str(p),sha256=sha(p)) for p in [ROOT/'PROTOCOL_LOCKED.json',ROOT/'full/sufficient_statistics.npz',BOOT,Path(__file__)]])
    dump(ROOT/'RESULTS.json',result)
    print(json.dumps(dict(status='complete',scores=[{k:r[k] for k in ['model','coverage_percent','RMSE_K','MAE_K','Bias_K']} for r in rows],
                          Single15_paired=[r for r in paired if r['metric']=='RMSE_K' and r['left']=='Single15']),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
