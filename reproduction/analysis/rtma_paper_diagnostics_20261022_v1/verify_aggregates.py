"""Independent consistency checks for the RTMA manuscript rescore."""
from pathlib import Path
import json,csv,sys,os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import numpy as np
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1];W=WS/'.review_tmp/rtma_manuscript_revision_20261022'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
rows=lambda p:list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
report={'status':'RUNNING','checks':0,'max_absolute_difference':0.}
def close(x,y,tol=1e-9):
    x=np.asarray(x,float);y=np.asarray(y,float);gap=float(np.max(np.abs(x-y)))
    assert gap<=tol,(gap,tol,x,y)
    report['checks']+=1;report['max_absolute_difference']=max(report['max_absolute_difference'],gap)

def main():
    assert load(ROOT/'full/QA.json')['status']=='PASS'
    r=load(ROOT/'PAPER_RESULTS.json')
    z=np.load(ROOT/'full/statistics.npz');a=z['stats'];sp=z['spatial'];di=z['distance'];hr=z['hrrr_stats'];times=z['times'].astype(str)
    assert times[0]=='2025070100' and times[-1]=='2026063018' and len(set(times))==1460
    close(a[:,:,1:].sum(2),a[:,:,0],tol=2e-6)
    close(a[:,:,0,0],346174,tol=0)
    close(sp[:,0].sum(1),a[:,:,0,1].sum(1),tol=.001)
    close(sp[:,1].sum(1),a[:,:,0,2].sum(1),tol=.001)
    prior=rows(ROOT.parent/'rtma_grid_comparison_20261022_v1/RTMA_grid_scores.csv')
    for rr in prior:
        if int(rr['coverage_percent'])!=100:continue
        for field,key in [('RMSE_K','RMSE'),('MAE_K','MAE'),('Bias_K','Bias')]:
            close(r['table3'][rr['model']]['RTMA'][key]['mean'],float(rr[field]))
    # Reproduce former HRRR-land scores with the exact source fields, verifying scenario identity.
    old=rows(W/'figures/fig10/source_data/metrics_by_seed.csv')
    for scheme,ids in [('GHCNh-only',[3,4,5]),('SNOTEL-only',[17,18,19]),('Joint',[23,24,25])]:
      for i,seed in zip(ids,[2026,2027,2028]):
        v=next(x for x in old if x['Target']=='HRRR land grid' and x['InputScheme']==scheme and int(x['Seed'])==seed)
        close(np.sqrt(hr[i,:,0].sum()/(346174*1460)),float(v['RMSE_K']),1e-8)
        close(hr[i,:,1].sum()/(346174*1460),float(v['Bias_K']),1e-8)
        close(hr[i,:,2].sum()/(346174*1460),float(v['MAE_K']),1e-8)
    with np.load('H:/TandemDA_ThreeBranch_4Fold/workbench/paper_figures_20261015_v16/fig06_network_distance/daily_sufficient_statistics.npz') as old:
        close(di[0,:,:,0],old['grid_count'],tol=0)
    # Independent paired CIs, all times and group-specific counts pooled before taking square roots.
    weights=np.load(ROOT.parent/'major_paired_comparisons_20261020_v1/bootstrap_date_weights.npz')['weights']
    from collections import defaultdict
    terrain=np.load(ROOT.parent/'figure4_baseline_update_20261021_v1/four_method_sufficient_statistics.npz')['stats'][0]
    ids_grid={'Single15':[9,10,11],'FiveScale':[3,4,5],'Direct-DL':[0,1,2],'Stage1+OI':[26]}
    ids_st={'Single15':[6,7,8],'FiveScale':[3,4,5],'Direct-DL':[0,1,2],'Stage1+OI':[9]}
    def annual_boot(x,ids,g):
        count=x[ids,:,g,0];sse=x[ids,:,g,1]
        point=np.sqrt(sse.sum(1)/count.sum(1)).mean()
        b=[]
        for weight in weights:
            ww=np.repeat(weight,4)
            b.append(np.sqrt((sse*ww).sum(1)/(count*ww).sum(1)).mean())
        return point,np.array(b)
    for population,x,ids,offset in [('GHCNh permanent holdouts',terrain,ids_st,0),('RTMA land',a,ids_grid,1)]:
      for group,gi in [('Low relief',0),('Medium relief',1),('High relief',2)]:
        values={m:annual_boot(x,ix,gi+offset) for m,ix in ids.items()}
        for rr in r['relief_pairs']:
            if rr['population']!=population or rr['group']!=group:continue
            left,right=values['Single15'],values[rr['comparator']]
            close([left[0]-right[0],*np.percentile(left[1]-right[1],[2.5,97.5])],[rr['difference'],rr['lo'],rr['hi']],1e-11)
    # All prior held-out grouped scores are preserved exactly.
    new=rows(ROOT/'relief_scores.csv');old=rows(ROOT.parent/'figure4_baseline_update_20261021_v1/relief_four_methods.csv')
    for rr in new:
        if not rr['population'].startswith('GHCNh'):continue
        method='TandemDA' if rr['method']=='FiveScale' else rr['method']
        oo=next(x for x in old if x['population']==rr['population'] and x['method']==method and x['group']==rr['group'])
        close(float(rr['RMSE_K']),float(oo['RMSE_K']),1e-11)
    report.update(status='PASS',scope='all 1460 times; 346174 common land cells; source/scenario identity, aggregation and independent terrain paired intervals verified',new_training=False)
    (ROOT/'FINAL_VERIFICATION.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))

if __name__=='__main__':main()
