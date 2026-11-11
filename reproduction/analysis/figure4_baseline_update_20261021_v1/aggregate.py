from pathlib import Path
import json,hashlib,itertools
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;TERR=HERE.parent/'terrain_accuracy_strata_20261021_v1'
assert json.loads((HERE/'full/QA.json').read_text())['status']=='PASS'
with np.load(HERE/'full/directDL_sufficient_statistics.npz') as z:ast=z['stats'];times=z['times'].astype(str)
with np.load(TERR/'full/sufficient_statistics.npz') as z:old=z['stats'][:,:,:,[0,1,2,6],:];np.testing.assert_array_equal(times,z['times'].astype(str))
stats=np.concatenate([ast,old],axis=1);assert stats.shape==(2,10,1460,4,4)
for p in range(2):
 for i in range(1,10):np.testing.assert_array_equal(stats[p,0,:,:,0],stats[p,i,:,:,0])
with np.load(HERE.parent/'major_paired_comparisons_20261020_v1/bootstrap_date_weights.npz') as z:
 weights=z['weights'].astype(float);assert weights.shape==(2000,365) and int(z['block_days'])==7 and int(z['seed'])==2026101409
day=stats.reshape(2,10,365,4,4,4).sum(3);tot=stats.sum(2)
methods=['Direct-DL','TandemDA','Single15','Stage1+OI'];ixs=[[0,1,2],[3,4,5],[6,7,8],[9]]
pops=['GHCNh permanent holdouts','HRRR land'];groups=['Low relief','Medium relief','High relief','All']
rows=[];pairs=[]
for p,pop in enumerate(pops):
 for g,group in enumerate(groups):
  n=tot[p,:,g,0];q=tot[p,:,g,1];annual=np.sqrt(q/n)
  b=np.sqrt(weights@day[p,:,:,g,1].T/(weights@day[p,:,:,g,0].T));boot=np.column_stack([b[:,ix].mean(1) for ix in ixs])
  units=([57,32,22,111][g] if p==0 else int(stats[p,0,0,g,0]));point=np.array([annual[ix].mean() for ix in ixs])
  for j,method in enumerate(methods):
   lo,hi=np.quantile(boot[:,j],[.025,.975]);ix=ixs[j]
   rows.append(dict(population=pop,group=group,method=method,spatial_units=units,records_per_configuration=int(n[ix[0]]),RMSE_K=point[j],RMSE_CI95_low_K=lo,RMSE_CI95_high_K=hi,configurations=len(ix),seed_SD_RMSE_K=annual[ix].std(ddof=1) if len(ix)>1 else None))
  for a,b in itertools.combinations(range(4),2):
   delta=boot[:,a]-boot[:,b];lo,hi=np.quantile(delta,[.025,.975])
   pairs.append(dict(population=pop,group=group,comparison=methods[a]+' minus '+methods[b],delta_RMSE_K=point[a]-point[b],CI95_low_K=lo,CI95_high_K=hi,interval_direction='below zero' if hi<0 else 'above zero' if lo>0 else 'crosses zero'))
scores=pd.DataFrame(rows);diff=pd.DataFrame(pairs)
previous=pd.read_csv(TERR/'primary_relief_scores.csv').replace({'method':{'Adapted OI':'Stage1+OI'}})
for _,row in previous.iterrows():
 new=scores[(scores.population==row.population)&(scores.group==row.group)&(scores.method==row.method)].iloc[0]
 np.testing.assert_allclose(new[['RMSE_K','RMSE_CI95_low_K','RMSE_CI95_high_K']].to_numpy(float),row[['RMSE_K','RMSE_CI95_low_K','RMSE_CI95_high_K']].to_numpy(float),rtol=0,atol=1e-12)
scores[scores.group!='All'].to_csv(HERE/'relief_four_methods.csv',index=False,encoding='utf-8-sig')
diff[diff.group!='All'].to_csv(HERE/'relief_paired_intervals.csv',index=False,encoding='utf-8-sig')
scores.to_csv(HERE/'scores_with_overall.csv',index=False,encoding='utf-8-sig')
np.savez_compressed(HERE/'four_method_sufficient_statistics.npz',stats=stats,times=times,methods=np.array(methods))
(HERE/'AGGREGATION_QA.json').write_text(json.dumps({'status':'PASS','unchanged_existing_stratified_results':True,'three_DirectDL_seeds':True,'shared_2000_seven_day_blocks':True,'same_samples':True,'no_training':True,'primary_groups':[57,32,22]},indent=2),encoding='utf-8')
print(scores.to_string(index=False));print(diff[(diff.group!='All')&(diff.comparison=='Direct-DL minus TandemDA')].to_string(index=False))
