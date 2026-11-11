"""Independent audit: explicit bootstrap date selection, no main-script imports."""
from pathlib import Path
import csv,json,hashlib,math,datetime
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
P=ROOT/'analysis_outputs/major_paired_comparisons_20261020_v1'
primary=list(csv.DictReader((P/'primary_paired_rmse_intervals.csv').open(encoding='utf-8-sig')))
perseed=list(csv.DictReader((P/'primary_annual_scores_by_seed.csv').open(encoding='utf-8-sig')))
reported=json.loads((P/'RESULTS.json').read_text(encoding='utf-8'))
protocol=json.loads((P/'PROTOCOL.json').read_text(encoding='utf-8'))
checks=[]
def require(condition,message,**details):
 checks.append({'check':message,'pass':bool(condition),**details})
 if not condition: raise AssertionError(message)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for rec in reported['source_files']:
 require(sha(rec['path'])==rec['sha256'],'Recorded source SHA256 matches',path=rec['path'],sha256=rec['sha256'])
require(sha(P/'complete_full_grid.py')==reported['script_sha256'],'Recorded complete script SHA256 matches')
require(sha(P/'bootstrap_date_weights.npz')==reported['paired_date_weights_sha256'],'Recorded bootstrap weights SHA256 matches')
require(protocol==reported['protocol'],'Result protocol equals locked protocol')
require(protocol['bootstrap_replicates']==2000 and protocol['bootstrap_seed']==2026101409 and protocol['circular_calendar_block_days']==7,'Locked 2000 replicate / 7 day / seed 2026101409 settings')
S=ROOT/'.review_tmp/chapter44_20261017/fig9_audit/verified_inputs'
fig9=np.load(S/'05_full_test_sufficient_statistics.npz',allow_pickle=False)
times=fig9['times'].astype(str)
require(len(times)==1460,'1460 exact times in preserved Figure09 source')
parsed=[datetime.datetime.strptime(t,'%Y%m%d%H') for t in times]
require(parsed[0]==datetime.datetime(2025,7,1) and parsed[-1]==datetime.datetime(2026,6,30,18),'Test date boundaries match')
require(all(b-a==datetime.timedelta(hours=6) for a,b in zip(parsed[:-1],parsed[1:])),'All 1460 test times continuous at 6 hourly intervals')
require(np.array_equal(fig9['grid_count'],np.full(1460,346174)),'Land has 346174 cells at each time')
require(int(fig9['grid_count'].sum())==505414040,'Land annual records 505414040')
require(int(fig9['station_count'].sum())==136290,'Station annual records 136290')
F=OUT/'sources/fig04_accuracy'
z=np.load(F/'daily_bootstrap_statistics.npz',allow_pickle=False)
dates=z['dates'].astype(str)
require(len(dates)==365 and all(datetime.date.fromisoformat(b)-datetime.date.fromisoformat(a)==datetime.timedelta(days=1) for a,b in zip(dates[:-1],dates[1:])),'Original daily source has 365 consecutive dates')
require([dt.strftime('%Y-%m-%d') for dt in parsed[::4]]==dates.tolist(),'Fig04 dates align exactly with Fig09 4 times per day')
# Independent sample generation: fill each bootstrap row block by block, then use
# explicit date indices rather than multiplying aggregate date weights.
rng=np.random.default_rng(2026101409)
start_table=rng.integers(0,365,size=(2000,53))
selected=np.empty((2000,365),dtype=np.int64)
weight_check=np.zeros((2000,365),dtype=np.int16)
for b in range(2000):
 draw=[]
 for start in start_table[b]:
  for offset in range(7):
   if len(draw)==365: break
   draw.append((int(start)+offset)%365)
  if len(draw)==365: break
 selected[b]=draw
 for day in draw: weight_check[b,day]+=1
saved=np.load(P/'bootstrap_date_weights.npz',allow_pickle=False)
require(np.array_equal(weight_check,saved['weights']),'Every bootstrap date weight independently reproduced by explicit block loops')
require(np.all(weight_check.sum(1)==365),'Every replicate resamples exactly 365 dates')
require(int(saved['seed'])==2026101409 and int(saved['block_days'])==7,'Saved randomization metadata matches protocol')
annual_csv=list(csv.DictReader((F/'annual_metrics_current.csv').open(encoding='utf-8-sig')))
def percentile_linear(values,percent):
 ordered=sorted(float(v) for v in values)
 loc=(len(ordered)-1)*percent/100
 lower=int(math.floor(loc));fraction=loc-lower
 return ordered[lower]*(1-fraction)+ordered[min(lower+1,len(ordered)-1)]*fraction
recomputed=[];max_delta=0.;annual_delta=0.;reference_delta=0.
for domain_id,population in enumerate(['GHCNh permanent holdouts','HRRR full-grid reference, including ocean']):
 count=np.sum(z['daily_ai_count'][domain_id],axis=0)
 oi_count=np.sum(z['daily_oi_count'][domain_id],axis=0)
 require(np.array_equal(count,oi_count),'AI and OI use identical per-date counts',population=population)
 require(int(count.sum())==[136290,546527640][domain_id],'Correct full-domain annual count',population=population,records=int(count.sum()))
 if domain_id==1:require(np.all(count==374334*4),'Full grid has 374334 cells times 4 UTC cycles each day')
 daily_ai=np.sum(z['daily_ai_sse_k2'][domain_id],axis=1)
 daily_oi=np.sum(z['daily_oi_sse_k2'][domain_id],axis=0)
 require(daily_ai.shape==(6,365) and daily_oi.shape==(365,),'Six neural configurations and exactly one deterministic OI configuration')
 all_daily=np.vstack((daily_ai,daily_oi))
 annual=np.array([math.sqrt(math.fsum(row)/int(count.sum())) for row in all_daily])
 boot=np.empty((2000,7),dtype=np.float64)
 for b,ids in enumerate(selected):
  denominator=int(count[ids].sum())
  for m in range(7):boot[b,m]=math.sqrt(float(all_daily[m,ids].sum())/denominator)
 methods=[('Direct-DL',str(s),'A') for s in [2026,2027,2028]]+[('TandemDA',str(s),'B') for s in [2026,2027,2028]]+[('Stage1+OI','','Stage-1+OI')]
 for mi,(method,seed,key) in enumerate(methods):
  rr=next(r for r in perseed if r['population']==population and r['method']==method and r['seed']==seed)
  annual_delta=max(annual_delta,abs(float(rr['rmse_k'])-annual[mi]))
  rr2=next(r for r in annual_csv if r['domain']==['permanent_holdout','HRRR_full_grid'][domain_id] and r['model']==key and r['seed']==seed)
  reference_delta=max(reference_delta,abs(float(rr2['RMSE_K'])-annual[mi]))
 # Average three separately computed RMSE values; OI contributes just one.
 for comparator,indices in [('Direct-DL',[0,1,2]),('Stage1+OI',[6])]:
  contrast='TandemDA minus '+comparator
  a=float(sum(annual[3:6])/3);c=float(sum(annual[indices])/len(indices))
  draws=[float(sum(row[3:6])/3-sum(row[indices])/len(indices)) for row in boot]
  result={'population':population,'contrast':contrast,'rmse_tandemda_k':a,'rmse_comparator_k':c,'rmse_difference_k':a-c,'ci95_lower_k':percentile_linear(draws,2.5),'ci95_upper_k':percentile_linear(draws,97.5),'rmse_reduction_percent':100*(c-a)/c}
  rr=next(r for r in primary if r['population']==population and r['contrast']==contrast)
  err=max(abs(result[k]-float(rr[k])) for k in result if k not in {'population','contrast'})
  max_delta=max(max_delta,err)
  require(int(rr['tandemda_configurations'])==3 and int(rr['comparator_configurations'])==len(indices),'Reported counts reflect 3 neural seeds and single OI',population=population,contrast=contrast)
  result['max_abs_reported_numeric_difference']=err
  result['display_6dp']={k:f'{result[k]:.6f}' for k in ['rmse_difference_k','ci95_lower_k','ci95_upper_k']}
  result['reported_display_6dp']={k:f'{float(rr[k]):.6f}' for k in ['rmse_difference_k','ci95_lower_k','ci95_upper_k']}
  require(result['display_6dp']==result['reported_display_6dp'],'Reported six-decimal rounding agrees',population=population,contrast=contrast)
  recomputed.append(result)
require(len(primary)==4,'Exactly four primary comparison intervals')
require(annual_delta<1e-12,'Separately computed annual scores equal reported per-seed values',max_abs_difference_K=annual_delta)
require(reference_delta<1e-12,'Separately computed annual scores equal original annual CSV',max_abs_difference_K=reference_delta)
require(max_delta<1e-11,'Independent explicit-index percentile intervals equal all four reported intervals',max_abs_numeric_difference=max_delta)
require(all(r['ci95_upper_k']<0 for r in recomputed),'All four pointwise intervals below zero')
result={'status':'PASS','created_local_date':'2026-10-20','audit_scope':'four primary paired RMSE intervals; source identity; temporal units; estimator; circular block bootstrap; OI seed handling; land/full distinction; rounding','implementation':'Independent block-by-block explicit date indexing and per-model scalar RMSE, manual linear percentile interpolation; no import or execution of primary scripts','independent_script_sha256':sha(__file__),'checks':checks,'independent_rows':recomputed,'max_abs_primary_numeric_difference':max_delta,'max_abs_perseed_annual_difference_K':annual_delta,'max_abs_original_annual_difference_K':reference_delta,'interpretation_limits':['Conditional temporal uncertainty with fixed trained models, original input subsets and Stage1 background','No spatial/first-stage retraining uncertainty','Pointwise intervals; no familywise multiple comparison correction'],'new_OI_or_neural_inference':False,'primary_outputs_modified':False}
(OUT/'INDEPENDENT_CHECK.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':result['status'],'checks':len(checks),'max_abs_primary_numeric_difference':max_delta,'max_abs_perseed_annual_difference_K':annual_delta,'independent_rows':recomputed},ensure_ascii=False,indent=2))
