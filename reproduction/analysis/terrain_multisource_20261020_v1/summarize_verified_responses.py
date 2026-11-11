"""Describe verified multi-source effects and separate time/source uncertainty."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path('H:/TandemDA_ThreeBranch_4Fold/reset_runs/full_domain_propagation_validation_20261013_v1')
OUT=Path(__file__).resolve().parent
MODELS=('B','D','S','F');SEEDS=(2026,2027,2028)


def main():
    assert json.loads((OUT/'REUSE_AUDIT.json').read_text(encoding='utf-8'))['status']=='pass'
    data=pd.read_csv(ROOT/'paired_responses_all_seeds.csv',dtype={'source_id':str,'pair_anchor_date':str},float_precision='round_trip')
    sources=pd.read_csv(OUT/'audited_source_roster.csv',dtype={'station_id':str})
    sindex={sid:i for i,sid in enumerate(sources.station_id)}
    nboot=5000;rng=np.random.default_rng(20261014)
    starts=rng.integers(0,365,size=(nboot,53))
    days=((starts[:,:,None]+np.arange(7))%365).reshape(nboot,-1)[:,:365]
    weights=np.zeros((nboot,365));np.add.at(weights,(np.repeat(np.arange(nboot),365),days.ravel()),1)
    source_weights=rng.multinomial(24,np.full(24,1/24),size=nboot)
    rows=[];bydir={};invalid=[]
    for (factor,direction),q in data.groupby(['factor','direction']):
        si=np.array([sindex[x] for x in q.source_id]);di=q.calendar_index.to_numpy(int)
        values=q[[f'delta_G_{m}_{s}' for m in MODELS for s in SEEDS]].to_numpy()
        count=np.zeros((24,365));sums=np.zeros((24,365,12))
        np.add.at(count,(si,di),1);np.add.at(sums,(si,di),values)
        totals=count.sum(1);present=totals>0
        source_values=sums.sum(1)[present]/totals[present,None]
        mean=source_values.mean(0).reshape(4,3)
        den=weights@count.T
        num=(weights@sums.transpose(1,0,2).reshape(365,-1)).reshape(nboot,24,12)
        average=np.divide(num,den[:,:,None],out=np.full_like(num,np.nan),where=den[:,:,None]>0)
        temporal=np.nanmean(average,axis=1).reshape(nboot,4,3).mean(2)
        source_numerator=source_weights[:,present]@source_values.reshape(present.sum(),4,3).mean(2)
        source_denominator=source_weights[:,present].sum(1)[:,None]
        spatial=np.divide(source_numerator,source_denominator,out=np.full_like(source_numerator,np.nan),where=source_denominator>0)
        invalid.append(dict(factor=factor,direction=int(direction),present_sources=int(present.sum()),
                            source_bootstraps_with_no_supported_source=int((source_denominator[:,0]==0).sum()),
                            requested_bootstraps=5000,source_CI_rule='nanquantile over supported source resamples; no missing-direction substitution'))
        bydir[(factor,int(direction))]=(mean,temporal,spatial)
        for im,m in enumerate(MODELS):
            rows.append(dict(scope='direction',factor=factor,direction=int(direction),model=m,
                theta=float(mean[im].mean()),time95_lower=float(np.quantile(temporal[:,im],.025)),time95_upper=float(np.quantile(temporal[:,im],.975)),
                source95_lower=float(np.nanquantile(spatial[:,im],.025)),source95_upper=float(np.nanquantile(spatial[:,im],.975)),
                sources=int(present.sum()),pairs=len(q),interval='pointwise descriptive; time and source intervals separate'))
    for factor,dweights in {'ridge':{0:1.},'elevation':{-1:.5,1:.5},'background':{-1:.5,1:.5}}.items():
        mean=sum(w*bydir[(factor,d)][0] for d,w in dweights.items())
        temporal=sum(w*bydir[(factor,d)][1] for d,w in dweights.items())
        spatial=sum(w*bydir[(factor,d)][2] for d,w in dweights.items())
        q=data[data.factor==factor]
        for im,m in enumerate(MODELS):
            rows.append(dict(scope='direction_balanced',factor=factor,direction='balanced',model=m,
                theta=float(mean[im].mean()),time95_lower=float(np.quantile(temporal[:,im],.025)),time95_upper=float(np.quantile(temporal[:,im],.975)),
                source95_lower=float(np.nanquantile(spatial[:,im],.025)),source95_upper=float(np.nanquantile(spatial[:,im],.975)),
                sources=int(q.source_id.nunique()),pairs=len(q),interval='pointwise descriptive; time and source intervals separate'))
    pd.DataFrame(rows).to_csv(OUT/'model_effects_time_and_source_intervals.csv',index=False)
    source_effects=pd.read_csv(OUT/'independently_recomputed_source_effects.csv',dtype={'source_id':str})
    ridge=source_effects[source_effects.factor=='ridge']
    q=data[data.factor=='ridge']
    counts=dict(ridge_unique_native_receiver_pairs=len(q.drop_duplicates(['source_id','receiver_low','receiver_high'])),
                ridge_source_times=len(set(q.job_low)|set(q.job_high)),ridge_dates=int(q.pair_anchor_date.nunique()),ridge_sources=len(ridge),
                source_mean_raw_high_minus_low={m:float(ridge[m].mean()) for m in MODELS},
                sources_with_negative_high_minus_low={m:int((ridge[m]<0).sum()) for m in MODELS},
                sources_B_minus_S_high_minus_low_positive=int((ridge.B-ridge.S>0).sum()),
                inference='Positive B-S in high-minus-low indicates B is less negative, not greater raw low-minus-high attenuation. It must not be renamed as a broad five-scale advantage.',
                source_bootstrap_support=invalid)
    (OUT/'SCIENTIFIC_SUPPORT_SUMMARY.json').write_text(json.dumps(counts,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(counts,ensure_ascii=False,indent=2))
    print(pd.DataFrame(rows).query("scope == 'direction_balanced'").to_string(index=False))


if __name__=='__main__':main()
