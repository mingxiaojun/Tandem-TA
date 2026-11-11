"""Paired calendar-block intervals from immutable reset-run statistics.

No inference, training, selection, or changes to the original result files.
Primary comparisons: TandemDA minus Direct-DL / fixed Stage1+OI at c100.
The existing Figure09 source contains land grids, NOT the Table3 full grid.
"""
from pathlib import Path
import csv, hashlib, json
import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
SRC = WS / '.review_tmp/chapter44_20261017/fig9_audit/verified_inputs'
NBOOT, SEED, BLOCK = 2000, 2026101409, 7
NAMES = {'A':'Direct-DL', 'B':'TandemDA', 'D':'NoTerrain', 'S':'Single15',
         'F':'Single15-NoTerrain', 'Stage-1+OI':'Stage1+OI'}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def dump(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                allow_nan=False)+'\n', encoding='utf-8')

def write_csv(p, rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    inputs = [SRC/'05_full_test_sufficient_statistics.npz',
              SRC/'04_ACTUAL_CONFIGURATION_ORDER.json',
              SRC/'07_annual_actual_configuration_scores.csv',
              SRC/'00_figure09_data.npz']
    expected = ['a9721bfa6088b6fb117592dbc97a222ae3b6a986f3fa9bae3d40094ddbbdc0bd',
                'd895214765aa7a1758760841789d703f440733809905ee7c4c91c01ac53a6ae3']
    for p, h in zip(inputs,expected):
        assert sha(p)==h,(str(p),'source hash changed')
    protocol = dict(analysis='major paired RMSE comparisons',source_revision='reset / c100 and Fig09 frozen coverage configurations',
        bootstrap_replicates=NBOOT,bootstrap_seed=SEED,circular_calendar_block_days=BLOCK,
        point_estimator='Mean of separately pooled annual configuration RMSEs; equal seed and actual subset weights',
        resampling='One shared 365-day date-weight vector per replicate for every method, seed, subset and evaluation population',
        independent_units='Calendar time blocks; seeds and input subsets are fixed conditions, not additional observations',
        primary_comparisons=['TandemDA minus Direct-DL','TandemDA minus fixed Stage1+OI'],
        primary_coverage_percent=100,primary_populations=['GHCNh permanent holdouts','HRRR full-grid reference, including ocean'],
        additional_populations=['HRRR land grid'],additional_coverage_percent=[25,50,75],
        confidence_interval='Pointwise percentile 95%; no multiple-comparison adjustment',
        old_outputs_preserved=True,new_inference=False,new_training=False,test_used_for_selection=False)
    pp=HERE/'PROTOCOL.json'
    if pp.exists(): assert json.loads(pp.read_text(encoding='utf-8'))==protocol
    else: dump(pp,protocol)
    s=np.load(inputs[0],allow_pickle=False)
    cfg=json.loads(inputs[1].read_text(encoding='utf-8'))
    archived=list(csv.DictReader(inputs[2].open(encoding='utf-8-sig')))
    times=s['times'].astype(str)
    assert len(cfg)==256 and times.shape==(1460,)
    assert np.all(times.reshape(365,4)[:,0].astype('U8') ==
                  times.reshape(365,4)[:,-1].astype('U8'))
    assert np.array_equal(s['grid_count'],np.full(1460,346174))
    assert int(s['station_count'].sum())==136290
    rng=np.random.default_rng(SEED)
    starts=rng.integers(0,365,size=(NBOOT,53))
    ix=((starts[:,:,None]+np.arange(BLOCK))%365).reshape(NBOOT,-1)[:,:365]
    weights=np.array([np.bincount(row,minlength=365) for row in ix],dtype=np.int16)
    assert np.all(weights.sum(axis=1)==365)
    np.savez_compressed(HERE/'bootstrap_date_weights.npz',weights=weights,
                        dates=times.reshape(365,4)[:,0].astype('U8'),seed=SEED,block_days=BLOCK)
    results=[];scores=[];checks=[]
    old=np.load(inputs[3],allow_pickle=False)
    for di,(domain,prefix,csvdomain) in enumerate([
            ('GHCNh permanent holdouts','station','permanent_holdout'),
            ('HRRR land grid','grid','HRRR_land')]):
        sse=s[prefix+'_sse'];count=s[prefix+'_count']
        assert sse.shape==(256,1460) and np.isfinite(sse).all() and (sse>=0).all()
        daily=sse.reshape(256,365,4).sum(axis=2)
        dc=count.reshape(365,4).sum(axis=1)
        annual=np.sqrt(daily.sum(axis=1)/dc.sum())
        boot=np.sqrt((weights.astype(float)@daily.T)/(weights@dc)[:,None])
        for i,c in enumerate(cfg):
            rr=next(v for v in archived if v['domain']==csvdomain and v['model']==c['model']
                and str(v['seed'])==('' if c['seed'] is None else str(c['seed'])) and float(v['coverage'])==c['coverage']
                and int(v['realization'])==c['realization'])
            assert abs(annual[i]-float(rr['rmse_k']))<1e-12
            scores.append(dict(population=domain,method=NAMES[c['model']],seed=c['seed'],
                coverage_percent=int(c['coverage']*100),subset=c['realization'],
                records=int(dc.sum()),rmse_k=float(annual[i])))
        for cv,cov in enumerate([.25,.5,.75,1.]):
            for comparator in ['A','Stage-1+OI']:
                ib=[i for i,c in enumerate(cfg) if c['model']=='B' and c['coverage']==cov]
                ic=[i for i,c in enumerate(cfg) if c['model']==comparator and c['coverage']==cov]
                assert len(ib)==(3 if cov==1 else 15)
                assert len(ic)==((1 if cov==1 else 5) if comparator=='Stage-1+OI' else len(ib))
                diffs=boot[:,ib].mean(axis=1)-boot[:,ic].mean(axis=1)
                lo,hi=np.percentile(diffs,[2.5,97.5])
                m1,m2=annual[ib].mean(),annual[ic].mean()
                results.append(dict(population=domain,coverage_percent=int(100*cov),
                    contrast='TandemDA minus '+NAMES[comparator],rmse_tandemda_k=float(m1),
                    rmse_comparator_k=float(m2),rmse_difference_k=float(m1-m2),
                    ci95_lower_k=float(lo),ci95_upper_k=float(hi),
                    rmse_reduction_percent=float(100*(m2-m1)/m2),records=int(dc.sum()),
                    tandemda_configurations=len(ib),comparator_configurations=len(ic),
                    result_role='primary station' if cov==1 and prefix=='station' else 'additional coverage or land',
                    interval_scope='Conditional temporal; fixed models and input subsets'))
            # Reproduce accepted B-S intervals as an independent source/weight check.
            ib=[i for i,c in enumerate(cfg) if c['model']=='B' and c['coverage']==cov]
            iss=[i for i,c in enumerate(cfg) if c['model']=='S' and c['coverage']==cov]
            q=np.percentile(boot[:,ib].mean(axis=1)-boot[:,iss].mean(axis=1),[2.5,97.5])
            err=float(abs(q-old['contrast_ci95_k'][:,di,0,cv]).max())
            assert err<1e-11,(domain,cov,err)
            checks.append(dict(check='reproduce accepted TandemDA-Single15 interval',population=domain,
                               coverage_percent=int(100*cov),max_abs_ci_difference_k=err))
    write_csv(HERE/'paired_rmse_intervals_station_and_land.csv',results)
    write_csv(HERE/'annual_configuration_scores.csv',scores)
    dump(HERE/'RESULTS_station_and_land.json',dict(status='complete_station_and_land_full_grid_pending',
        protocol=protocol,source_files=[dict(path=str(p),sha256=sha(p)) for p in inputs],
        rows=results,checks=checks,source_annual_scores_independently_reproduced=True,
        full_grid='Not substituted by land; requires original Table3 full-grid per-time sums',
        script_sha256=sha(__file__)))
    print(json.dumps(dict(status='complete_station_and_land_full_grid_pending',rows=len(results),
        primary_station_rows=[r for r in results if r['result_role']=='primary station'],
        max_accepted_interval_replay_error_k=max(c['max_abs_ci_difference_k'] for c in checks)),ensure_ascii=False))

if __name__=='__main__':main()
