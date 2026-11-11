"""Independent daily-CSV paired-CI check after immutable OI validation selection.

Does not import the root comparison module or read OI per-time CSV. Independently
regenerates circular calendar block weights and uses direct daily sufficient sums.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import csv,hashlib,json,math
from datetime import date,timedelta
import numpy as np

HERE=Path(__file__).resolve().parent;WS=HERE.parents[1]
REPLAY=WS/'analysis_outputs/oi_full_test_replay_20261020_v1'
ROOT=WS/'analysis_outputs/major_paired_comparisons_20261020_v1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvread(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def percentile(x,p):
    s=np.sort(np.asarray(x,np.float64));pos=(len(s)-1)*p;lo=math.floor(pos);hi=math.ceil(pos)
    return float(s[lo]+(s[hi]-s[lo])*(pos-lo))


def main():
    dates=[(date(2025,7,1)+timedelta(days=i)).strftime('%Y%m%d') for i in range(365)]
    rng=np.random.default_rng(2026101409);weights=np.empty((2000,365),np.int16)
    for rep in range(2000):
        starts=rng.integers(0,365,size=53)
        chosen=np.concatenate([(np.arange(start,start+7)%365) for start in starts])[:365]
        weights[rep]=np.bincount(chosen,minlength=365)
    assert np.all(weights.sum(axis=1)==365)
    np.savez_compressed(HERE/'independently_regenerated_bootstrap_weights.npz',weights=weights,dates=np.array(dates),seed=2026101409,block_days=7)
    with np.load(ROOT/'bootstrap_date_weights.npz') as z:
        assert np.array_equal(weights,z['weights']) and dates==z['dates'].astype(str).tolist()
    selected=HERE/'selected_parameters.json';seal=HERE/'selection_seal.json'
    expected_selected='b9f86e842b155dc64929b5dd184de647d5c6fb8dc2919798170e579eb0d4a009'
    expected_seal='2711f178f5e52b1d435709c4c8b55721bbda40cbde2b6c726b706192cd67691b'
    assert sha(selected)==sha(REPLAY/'selected_parameters.json')==expected_selected
    assert sha(seal)==sha(REPLAY/'selection_seal.json')==expected_seal
    selection=json.loads(selected.read_text(encoding='utf-8'))
    assert selection['selection_split']=='val' and selection['test_used_for_selection'] is False
    assert selection['best']['query_records']==88787
    scores=csvread(HERE/'all_validation_scores.csv');assert len(scores)==100
    assert len(list((HERE/'compact_val').glob('*.npz')))==724
    assert all(int(r['query_records'])==88787 for r in scores)
    reported=json.loads((ROOT/'ADAPTED_OI_COMPARISON.json').read_text(encoding='utf-8'))
    sources=[];oi={};dailychecks=[]
    expectedN={'GHCNh_holdout':136290,'HRRR_full_grid':546527640,'HRRR_land':505414040}
    for name in ('original','adapted'):
        p=REPLAY/f'{name}_full/per_day_sufficient_statistics.csv';sources.append({'path':str(p),'sha256':sha(p)})
        table=csvread(p);assert len(table)==365*3
        summary=json.loads((REPLAY/f'{name}_full/RESULTS.json').read_text(encoding='utf-8'))
        for pop,total in expectedN.items():
            sub=[r for r in table if r['population']==pop]
            lookup={r['date']:r for r in sub};assert len(sub)==len(lookup)==365 and set(lookup)==set(dates)
            q=np.array([float(lookup[d]['sse_K2']) for d in dates]);n=np.array([int(lookup[d]['records']) for d in dates],np.int64)
            assert int(n.sum())==total and np.isfinite(q).all() and np.all(q>=0)
            rm=math.sqrt(math.fsum(q.tolist())/total)
            bs=math.fsum(float(v['signed_error_sum_K']) for v in sub)/total
            ma=math.fsum(float(v['absolute_error_sum_K']) for v in sub)/total
            ref=summary['summary'][pop]
            assert max(abs(rm-ref['RMSE_K']),abs(bs-ref['bias_K']),abs(ma-ref['MAE_K']))<1e-12
            oi[(name,pop)]=(q,n)
            dailychecks.append({'configuration':name,'population':pop,'records':total,'daily_RMSE_K':rm,'Bias_K':bs,'MAE_K':ma})
        protocol=json.loads((REPLAY/f'{name}_full_PROTOCOL.json').read_text(encoding='utf-8'))
        assert protocol['test_parameter_selection'] is False
        assert protocol['field_rounding']=='float32(BG_float64+increment_float64), then reset float32 bilinear sampling'
    fig4=WS/'analysis_outputs/oi_provenance_20261020_v1/sources/fig04_accuracy/daily_bootstrap_statistics.npz'
    with np.load(fig4) as z:
        assert [s.replace('-','') for s in z['dates'].astype(str)]==dates
        aiq=z['daily_ai_sse_k2'];ain=z['daily_ai_count']
        gh=np.array([[math.fsum(aiq[0,si,:,d].tolist()) for d in range(365)] for si in (3,4,5)])
        full=np.array([[math.fsum(aiq[1,si,:,d].tolist()) for d in range(365)] for si in (3,4,5)])
        ghn=ain[0].sum(axis=0);fulln=ain[1].sum(axis=0)
    fig9=WS/'.review_tmp/chapter44_20261017/fig9_audit/verified_inputs'
    configs=json.loads((fig9/'04_ACTUAL_CONFIGURATION_ORDER.json').read_text(encoding='utf-8'))
    bi=[]
    for seed in (2026,2027,2028):
        ix=[i for i,c in enumerate(configs) if c['model']=='B' and c['seed']==seed and c['coverage']==1.]
        assert len(ix)==1;bi.append(ix[0])
    with np.load(fig9/'05_full_test_sufficient_statistics.npz') as z:
        times=z['times'].astype(str);sse=z['grid_sse'];cnt=z['grid_count']
        byday={d:np.where(np.array([t[:8] for t in times])==d)[0] for d in dates}
        assert all(len(ix)==4 for ix in byday.values())
        land=np.array([[math.fsum(sse[si,byday[d]].tolist()) for d in dates] for si in bi])
        landn=np.array([int(cnt[byday[d]].sum()) for d in dates])
    populations=[('GHCNh_holdout',gh,ghn),('HRRR_full_grid',full,fulln),('HRRR_land',land,landn)]
    daily_ai=[]
    for pop,q,n in populations:
        for si,seed in enumerate((2026,2027,2028)):
            for di,d in enumerate(dates):daily_ai.append({'date':d,'population':pop,'seed':seed,'records':int(n[di]),'sse_K2':float(q[si,di])})
    with (HERE/'independent_tandemda_daily_sums.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(daily_ai[0]));w.writeheader();w.writerows(daily_ai)
    out=[];maxdelta=0.
    for pop,q,n in populations:
        oq,on=oi[('original',pop)];nq,nn=oi[('adapted',pop)]
        assert np.array_equal(n,on) and np.array_equal(n,nn)
        denominator=weights.astype(np.float64)@n
        # Three fixed neural models; one deterministic OI per configuration.
        boot_ai=np.mean(np.sqrt((weights.astype(np.float64)@q.T)/denominator[:,None]),axis=1)
        boot_old=np.sqrt((weights.astype(np.float64)@oq)/denominator)
        boot_new=np.sqrt((weights.astype(np.float64)@nq)/denominator)
        annual_ai=np.mean([math.sqrt(math.fsum(v.tolist())/int(n.sum())) for v in q])
        annual_old=math.sqrt(math.fsum(oq.tolist())/int(n.sum()));annual_new=math.sqrt(math.fsum(nq.tolist())/int(n.sum()))
        for label,point,draw in [
            ('TandemDA minus validation-adapted Stage1+OI',annual_ai-annual_new,boot_ai-boot_new),
            ('Validation-adapted Stage1+OI minus original Stage1+OI',annual_new-annual_old,boot_new-boot_old)]:
            lo,hi=percentile(draw,.025),percentile(draw,.975)
            ref=next(r for r in reported['rows'] if r['population']==pop and r['contrast']==label)
            delta=max(abs(point-ref['rmse_difference_k']),abs(lo-ref['ci95_lower_k']),abs(hi-ref['ci95_upper_k']))
            maxdelta=max(maxdelta,delta);assert delta<1e-12
            out.append({'population':pop,'contrast':label,'difference_K':float(point),'ci95_lower_K':lo,'ci95_upper_K':hi,
                        'max_abs_difference_from_root_K':delta,'records':int(n.sum()),'OI_configurations':1,
                        'neural_configurations':3 if label.startswith('TandemDA') else 0,
                        'CI_contains_zero':lo<=0<=hi})
    station=next(r for r in out if r['population']=='GHCNh_holdout' and r['contrast'].startswith('TandemDA'))
    assert station['difference_K']>0 and station['CI_contains_zero']
    assert all(r['ci95_upper_K']<0 for r in out if not (r['population']=='GHCNh_holdout' and r['contrast'].startswith('TandemDA')))
    result={'status':'PASS','comparison_rows':out,'max_abs_root_result_difference_K':maxdelta,
            'dates':365,'circular_calendar_block_days':7,'bootstrap_replicates':2000,'bootstrap_seed':2026101409,
            'weights_independently_regenerated_and_equal':True,'OI_daily_CSV_used_not_root_per_time_aggregation':True,
            'test_score_convention':'production float32 full analysis then reset bilinear; not training validation residual convention',
            'original_selected_parameter_files_and_seal_unchanged':True,'selection_candidates':100,'selection_validation_times':724,
            'selection_query_records':88787,'test_counts':expectedN,'one_deterministic_OI_not_three_pseudoseeds':True,
            'daily_metric_checks':dailychecks,'sources':sources,
            'root_comparison_sha256':sha(ROOT/'ADAPTED_OI_COMPARISON.json'),'root_script_sha256':sha(ROOT/'compare_adapted_oi.py'),
            'selected_parameter_sha256':sha(selected),'selection_seal_sha256':sha(seal),
            'interpretation':'GHCNh mean RMSE slightly favors adapted OI but temporal interval crosses zero; both HRRR grid populations favor TandemDA; adapted OI improves on fixed OI in all three populations. Intervals conditional on frozen models/selected OI; no equivalence or universal superiority claim.'}
    (HERE/'INDEPENDENT_TEST_COMPARISON_CHECK.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'max_difference':maxdelta,'rows':out},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
