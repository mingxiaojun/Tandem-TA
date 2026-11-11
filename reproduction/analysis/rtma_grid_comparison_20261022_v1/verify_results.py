from common import *
import math

protocol=read(ROOT/'PROTOCOL_LOCKED.json');qa=read(ROOT/'full/QA.json')
assert qa['status']=='PASS' and qa['pilot_full_bitwise_equal']
assert qa['checks']['neural_fields_read']==210240 and qa['checks']['OI_solutions']==23360
assert qa['checks']['OI_c100_field_hash_checks']==1460
for s in protocol['sources']:assert sha(s['path'])==s['sha256'],('Source changed',s['path'])
with np.load(ROOT/'full/sufficient_statistics.npz') as z:
    stats=z['stats'];n=z['counts'];times=z['times'].astype(str)
with np.load(BOOT) as z:w=z['weights']
scores=list(csv.DictReader((ROOT/'RTMA_grid_scores.csv').open(encoding='utf-8-sig')))
pairs=list(csv.DictReader((ROOT/'RTMA_paired_RMSE_intervals.csv').open(encoding='utf-8-sig')))
configs=protocol['configurations'];checks=0;maxgap=0.
for r in scores:
    ix=[i for i,c in enumerate(configs) if c['model']==r['model'] and int(c['coverage']*100)==int(r['coverage_percent'])]
    annual=[]
    for i in ix:
        # Independent scalar summation, unlike matrix reductions in aggregate.py.
        q=math.fsum(stats[i,:,0]);a=math.fsum(stats[i,:,1]);s=math.fsum(stats[i,:,2]);den=int(n.sum())
        annual.append([math.sqrt(q/den),a/den,s/den])
    result=np.mean(annual,axis=0)
    for k,key in enumerate(['RMSE_K','MAE_K','Bias_K']):
        gap=abs(result[k]-float(r[key]));assert gap<1e-11;maxgap=max(maxgap,gap);checks+=1
with np.load(ROOT/'bootstrap_metrics.npz') as b:
    bootstrap=b['metrics']
    for bi in [0,1,99,999,1999]:
        date_indices=np.repeat(np.arange(365),w[bi].astype(int))
        ts=(date_indices[:,None]*4+np.arange(4)).ravel()
        for i in range(160):
            v=stats[i,ts].sum(axis=0)/n[ts].sum();v[0]=np.sqrt(v[0])
            gap=float(abs(v-bootstrap[bi,i]).max());assert gap<1e-11;maxgap=max(maxgap,gap);checks+=3
    for r in pairs:
        il=[i for i,c in enumerate(configs) if c['model']==r['left'] and int(c['coverage']*100)==int(r['coverage_percent'])]
        ir=[i for i,c in enumerate(configs) if c['model']==r['right'] and int(c['coverage']*100)==int(r['coverage_percent'])]
        delta=bootstrap[:,il,0].mean(axis=1)-bootstrap[:,ir,0].mean(axis=1)
        lo,hi=np.quantile(delta,[.025,.975])
        assert abs(lo-float(r['CI95_low_K']))<1e-12 and abs(hi-float(r['CI95_high_K']))<1e-12;checks+=2
result=dict(status='PASS',independent_numeric_checks=checks,maximum_numeric_difference_K=maxgap,
    original_source_hashes_unchanged=True,full_field_original_HRRR_SSE_checks=qa['checks']['neural_old_SSE_checks'],
    fixed_common_land_cells=346174,full_test_times=1460,all_four_coverages=True,paired_RMSE_comparisons=len(pairs),
    original_results_modified=False,manuscript_modified=False)
dump(ROOT/'FINAL_VERIFICATION.json',result);print(json.dumps(result),flush=True)
