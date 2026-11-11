from pathlib import Path
import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import numpy as np
W=Path(__file__).resolve().parent;WS=W.parents[1];F=W/'figures';R=WS/'analysis_outputs/rtma_paper_diagnostics_20261022_v1'
sys.path.insert(0,str(WS/'analysis_outputs/rtma_grid_comparison_20261022_v1'));import common as c
from csv import DictReader
z=np.load(W/'figures/fig05/figure05_data.npz');out={k:z[k] for k in z.files};z.close()
with np.load('H:/TandemDA_ThreeBranch_4Fold/workbench/paper_figures_20261015_v16/fig06_network_distance/daily_sufficient_statistics.npz') as z:
    den=z['station_count'].sum();zero=z['station_zero_sse'].sum((1,2))/den;real=z['station_real_sse'].sum((1,2))/den
out['left_mse_k2'][1]=[4.012814278508742,zero[9:12].mean(),real[9:12].mean()]
inp=c.read(R/'SINGLE15_INPUT_QA.json');assert inp['status']=='PASS'
out['right_rmse_k'][2]=[np.mean(inp['per_seed_RMSE']),np.sqrt(real[9:12]).mean()]
np.savez_compressed(F/'fig05/figure05_data.npz',**out)
old=c.read(c.OLD/'04_ACTUAL_CONFIGURATION_ORDER.json');s=np.load(c.OLD/'05_full_test_sufficient_statistics.npz');nn=s['station_count'].sum()
oi=np.load(c.OICOV/'adapted_full/sufficient_statistics.npz')
oi100=list(DictReader((c.OIPREV/'adapted_full/per_time_sufficient_statistics.csv').open(encoding='utf-8-sig')))
oi100=[r for r in oi100 if r['population']=='GHCNh_holdout']
rtma=c.read(c.ROOT/'RESULTS.json');names=['Single15','FiveScale','Direct-DL','Stage1+OI'];keys=['S','B','A','Stage1+OI']
result=np.empty((2,4,4))
for mi,(m,key) in enumerate(zip(names,keys)):
    for ci,cv in enumerate([.25,.5,.75,1.]):
        if m!='Stage1+OI':
            ix=[i for i,v in enumerate(old) if v['model']==key and v['coverage']==cv];v=np.sqrt(s['station_sse'][ix].sum(1)/nn).mean()
        elif cv==1.:v=np.sqrt(sum(float(r['sse_K2'])for r in oi100)/sum(int(r['records'])for r in oi100))
        else:
            ix=[i for i,v in enumerate(c.CONDITIONS[:15])if v['coverage']==cv];cn=oi['station_count'];cn=cn.sum() if cn.ndim==1 else cn[ix].sum(1)
            v=np.sqrt(oi['station_sse'][ix].sum(1)/cn).mean()
        rr=next(x for x in rtma['metrics']if x['model']==m and x['coverage_percent']==cv*100)
        result[:,mi,ci]=[v,rr['RMSE_K']]
np.savez_compressed(F/'fig09/figure09_data.npz',rmse_k=result,models=np.array(keys),display_names=np.array(names),coverage=np.array([.25,.5,.75,1.]))
c.dump(W/'ready_figure_data_audit.json',dict(status='PASS',figure5=out['right_rmse_k'].tolist(),figure9=result.tolist(),prior_full_RTMA_QA=str(c.ROOT/'FINAL_VERIFICATION.json')))
print(result)
