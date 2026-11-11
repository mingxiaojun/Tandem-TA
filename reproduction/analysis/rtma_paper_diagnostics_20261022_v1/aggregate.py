from pathlib import Path
import sys,os,json
sys.dont_write_bytecode=True
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import numpy as np
import pandas as pd
from recompute import ROOT,WS,CONFIGS,FIG,c
W=WS/'.review_tmp/rtma_manuscript_revision_20261022';F=W/'figures'
NAMES=['Single15','FiveScale','Direct-DL','Stage1+OI']
def dump(p,x):c.dump(p,x)
def summary(x):
    return dict(mean=float(np.mean(x)),SD=float(np.std(x,ddof=1)) if len(x)>1 else None)
def diff(point,draw):
    return dict(difference=float(point),lo=float(np.quantile(draw,.025)),hi=float(np.quantile(draw,.975)))

def main():
    assert c.read(ROOT/'full/QA.json')['status']=='PASS'
    with np.load(ROOT/'full/statistics.npz') as z:
        a=z['stats'];sp=z['spatial'];di=z['distance'];land=z['land'];times=z['times'].astype(str);hr=z['hrrr_stats']
    with np.load(c.BOOT) as z:w=z['weights'].astype(float)
    assert a.shape==(30,1460,4,4) and w.shape==(2000,365)
    def convert(m):return np.stack([np.sqrt(m[...,1]/m[...,0]),m[...,3]/m[...,0],m[...,2]/m[...,0]],axis=-1)
    an=convert(a.sum(axis=1))
    daily=a.reshape(30,365,4,4,4).sum(axis=2)
    wb=np.einsum('bd,mdgk->bmgk',w,daily,optimize=True);boot=convert(wb)
    stats_station=np.load(ROOT/'station_stats.npz');st=stats_station['per_time']
    # Stored station columns n,SSE,AE,SE; grid columns n,SSE,SE,AE.
    st=st[:,:,[0,1,3,2]]
    oi=pd.read_csv(c.OIPREV/'adapted_full/per_time_sufficient_statistics.csv',dtype={'time':str})
    oi=oi[oi.population=='GHCNh_holdout'].set_index('time').loc[times]
    oiarr=oi[['records','sse_K2','signed_error_sum_K','absolute_error_sum_K']].to_numpy()
    st=np.concatenate([st,oiarr[None]],axis=0)
    sb=convert(np.einsum('bd,mdk->bmk',w,st.reshape(18,365,4,4).sum(axis=2),optimize=True))
    sa=convert(st.sum(axis=1))
    grouped={m:[i for i,q in enumerate(CONFIGS) if q['method']==m and q['scenario']=='GHCNh-only'] for m in NAMES+['FiveScale-NoTerrain','Single15-NoTerrain','NoBGReg','InSampleBG','Stage1','GFS','HRRR']}
    table={}
    for m,ix in grouped.items():
        row={'RTMA':{k:summary(an[ix,0,j]) for j,k in enumerate(['RMSE','MAE','Bias'])}}
        if m not in ['Stage1','GFS','HRRR']:
            si=[17] if m=='Stage1+OI' else ix
            row['holdout']={k:summary(sa[si,j]) for j,k in enumerate(['RMSE','MAE','Bias'])}
        table[m]=row
    # All four coverages: same actual configuration pools and shared date weights.
    oldcfg=c.read(c.OLD/'04_ACTUAL_CONFIGURATION_ORDER.json')
    with np.load(c.OLD/'05_full_test_sufficient_statistics.npz') as z:
        sn=z['station_count'];ss=z['station_sse']
    with np.load(c.OICOV/'adapted_full/sufficient_statistics.npz') as z:
        oiss=z['station_sse'];oin=z['station_count']
    rt=c.read(c.ROOT/'RESULTS.json');rtdraw=np.load(c.ROOT/'bootstrap_metrics.npz')['metrics'];rtcfg=c.configurations()
    cover=[];cscores=[]
    for cv in [.25,.5,.75,1.]:
        vals={};draws={}
        for m,key in [('Single15','S'),('FiveScale','B'),('Direct-DL','A')]:
            ix=[i for i,q in enumerate(oldcfg) if q['model']==key and q['coverage']==cv]
            v=ss[ix];n=sn
            if n.ndim==1:den=n.sum();bd=w@n.reshape(365,4).sum(axis=1)
            else:raise AssertionError(n.shape)
            va=np.sqrt(v.sum(axis=1)/den).mean()
            dr=np.sqrt((w@v.reshape(len(ix),365,4).sum(axis=2).T)/bd[:,None]).mean(axis=1)
            vals[m]=va;draws[m]=dr
        if cv==1.:vals['Stage1+OI']=sa[17,0];draws['Stage1+OI']=sb[:,17,0]
        else:
            ix=[i for i,q in enumerate(c.CONDITIONS[:15]) if q['coverage']==cv]
            v=oiss[ix];n=oin if oin.ndim==1 else oin[ix]
            if n.ndim==2:assert np.all(n==n[0]);n=n[0]
            vals['Stage1+OI']=np.sqrt(v.sum(axis=1)/n.sum()).mean()
            draws['Stage1+OI']=np.sqrt((w@v.reshape(len(ix),365,4).sum(axis=2).T)/(w@n.reshape(365,4).sum(axis=1))[:,None]).mean(axis=1)
        for m in NAMES:
            rr=next(r for r in rt['metrics'] if r['model']==m and r['coverage_percent']==int(cv*100))
            cscores.append(dict(method=m,coverage=int(cv*100),holdout=float(vals[m]),RTMA=float(rr['RMSE_K'])))
        for m in ['FiveScale','Direct-DL','Stage1+OI']:
            rp=next(r for r in rt['paired_RMSE'] if r['left']=='Single15' and r['right']==m and r['coverage_percent']==int(cv*100))
            cover.append(dict(coverage=int(cv*100),comparator=m,holdout=diff(vals['Single15']-vals[m],draws['Single15']-draws[m]),RTMA=dict(difference=rp['difference_K'],lo=rp['CI95_low_K'],hi=rp['CI95_high_K'])))
    # Terrain: replace the grid side and retain identical station sufficient statistics.
    terrain=np.load(ROOT.parent/'figure4_baseline_update_20261021_v1/four_method_sufficient_statistics.npz')['stats'][0]
    # configuration order from original generator: Direct(3),FiveScale(3),Single15(3),OI(1)
    tr_an=convert(terrain.sum(axis=1));tr_boot=convert(np.einsum('bd,mdgk->bmgk',w,terrain.reshape(10,365,4,4,4).sum(axis=2),optimize=True))
    trids={'Direct-DL':list(range(3)),'FiveScale':list(range(3,6)),'Single15':list(range(6,9)),'Stage1+OI':[9]}
    relief=[];reliefpairs=[]
    for population in ['GHCNh permanent holdouts','RTMA land']:
      for g,gn in enumerate(['Low relief','Medium relief','High relief']):
        vals={};draws={}
        for m in NAMES:
            ix=trids[m] if population.startswith('GHCNh') else grouped[m]
            vv=tr_an[ix,g,0] if population.startswith('GHCNh') else an[ix,g+1,0]
            dd=tr_boot[:,ix,g,0].mean(axis=1) if population.startswith('GHCNh') else boot[:,ix,g+1,0].mean(axis=1)
            vals[m]=vv.mean();draws[m]=dd
            ns=[57,32,22][g] if population.startswith('GHCNh') else [115392,115404,115378][g]
            relief.append(dict(population=population,group=gn,method=m,spatial_units=ns,RMSE_K=float(vv.mean()),RMSE_CI95_low_K=float(np.quantile(dd,.025)),RMSE_CI95_high_K=float(np.quantile(dd,.975)),configurations=len(ix),seed_SD_RMSE_K=float(vv.std(ddof=1)) if len(ix)>1 else None))
        for m in ['Direct-DL','FiveScale','Stage1+OI']:
            reliefpairs.append(dict(population=population,group=gn,comparator=m,**diff(vals['Single15']-vals[m],draws['Single15']-draws[m])))
    c.csvwrite(ROOT/'relief_scores.csv',relief);c.csvwrite(ROOT/'relief_paired.csv',reliefpairs)
    # FiveScale SNOTEL scenarios: only the reference changes, predictions do not.
    snet={};snpairs={}
    for scenario in ['GHCNh-only','SNOTEL-only','SNOTEL-only (zero)','Joint']:
        ix=[i for i,q in enumerate(CONFIGS) if q['method']=='FiveScale' and q['scenario']==scenario]
        snet[scenario]={'RMSE':summary(an[ix,0,0]),'MAE':summary(an[ix,0,1]),'Bias':summary(an[ix,0,2]),'per_seed_RMSE':an[ix,0,0].tolist()}
    snet['Stage1']={'RMSE':summary(an[[27],0,0]),'MAE':summary(an[[27],0,1]),'Bias':summary(an[[27],0,2]),'per_seed_RMSE':an[[27],0,0].tolist()}
    scids={s:[i for i,q in enumerate(CONFIGS) if q['method']=='FiveScale' and q['scenario']==s] for s in snet if s!='Stage1'};scids['Stage1']=[27]
    for left,right in [('Joint','GHCNh-only'),('Joint','SNOTEL-only'),('SNOTEL-only','Stage1'),('SNOTEL-only','SNOTEL-only (zero)'),('Joint','Stage1')]:
        il,ir=scids[left],scids[right]
        snpairs[left+' minus '+right]=diff(an[il,0,0].mean()-an[ir,0,0].mean(),boot[:,il,0,0].mean(axis=1)-boot[:,ir,0,0].mean(axis=1))
    # Figure 3.
    geo=c.geometry();base=np.load(F/'fig03/figure03_data.npz');z={k:base[k] for k in base.files};base.close()
    maps=np.full((2,*land.shape),np.nan);maps[:,land]=-sp[[28,27],1]/1460
    heat=np.zeros((2,12,4));mons=sorted(set(t[:6] for t in times))
    for j,mi in enumerate([28,27]):
      for m,month in enumerate(mons):
       for h,hour in enumerate(['00','06','12','18']):
        ix=np.array([t[:6]==month and t[8:]==hour for t in times]);heat[j,m,h]=-a[mi,ix,0,2].sum()/a[mi,ix,0,0].sum()
    z.update(annual_bias_k=maps,month_utc_signed_bias_k=heat);np.savez_compressed(F/'fig03/figure03_data.npz',**z)
    # Figure 4, main Single15 versus Direct and OI; retain physical layout.
    with np.load(F/'fig04/figure04_data.npz') as zz:z={k:zz[k] for k in zz.files}
    monthly=np.zeros((2,2,3,12));monthly[0,0]=stats_station['monthly'][0:3];monthly[0,1]=stats_station['monthly'][9:12]
    moi=np.zeros((2,12))
    for m,month in enumerate(mons):
        ti=np.array([t.startswith(month) for t in times]);moi[0,m]=np.sqrt(st[17,ti,1].sum()/st[17,ti,0].sum())
        for k,ix in enumerate([list(range(3)),list(range(9,12))]):monthly[1,k,:,m]=convert(a[ix][:,ti,0].sum(axis=1))[:,0]
        moi[1,m]=convert(a[26,ti,0].sum(axis=0))[0]
    rm=np.sqrt(sp[:,0]/1460);dmap=np.full((2,*land.shape),np.nan)
    dmap[0,land]=rm[9:12].mean(axis=0)-rm[:3].mean(axis=0);dmap[1,land]=rm[9:12].mean(axis=0)-rm[26]
    z.update(models=np.array(['A','S','Stage1+OI']),monthly_ai_rmse_k=monthly,monthly_oi_rmse_k=moi,map_delta_rmse_k=dmap)
    np.savez_compressed(F/'fig04/figure04_data.npz',**z)
    with np.load(F/'fig04/boxplot_data.npz') as zz:z={k:zz[k] for k in zz.files}
    positions=[stats_station['ids'].astype(str).tolist().index(s) for s in z['station_ids'].astype(str)]
    sr=stats_station['station_rmse'];z['station_values_k']=(sr[9:12][:,positions]-sr[:3][:,positions]).mean(axis=0)
    z['station_seed_delta_k']=sr[9:12][:,positions]-sr[:3][:,positions];z['station_rmse_k']=np.stack([sr[:3][:,positions],sr[9:12][:,positions]])
    z['grid_values_k']=dmap[0,land];np.savez_compressed(F/'fig04/boxplot_data.npz',**z)
    spatial_notes=dict(holdout_improved_percent=float(100*(z['station_values_k']<0).mean()),RTMA_improved_vs_Direct_percent=float(100*(dmap[0,land]<0).mean()),RTMA_improved_vs_OI_percent=float(100*(dmap[1,land]<0).mean()),elevation_station_mean=[float(z['station_values_k'][z['station_groups']==g].mean()) for g in range(4)],elevation_grid_mean=[float(z['grid_values_k'][z['grid_groups']==g].mean()) for g in range(4)])
    # Figure 5, Single15 station-only zero-innovation evidence.
    with np.load(FIG/'fig06_network_distance/daily_sufficient_statistics.npz') as zz:
        old6={k:zz[k] for k in zz.files}
    den=old6['station_count'].sum();zero_mse=old6['station_zero_sse'].sum(axis=(1,2))/den;real_mse=old6['station_real_sse'].sum(axis=(1,2))/den
    with np.load(F/'fig05/figure05_data.npz') as zz:z={k:zz[k] for k in zz.files}
    z['left_mse_k2'][1]=[4.012814278508742,zero_mse[9:12].mean(),real_mse[9:12].mean()]
    inputs=c.read(ROOT/'SINGLE15_INPUT_QA.json');assert inputs['status']=='PASS' and inputs['records']==366911
    z['right_rmse_k'][2]=[np.mean(inputs['per_seed_RMSE']),np.sqrt(real_mse[9:12]).mean()]
    np.savez_compressed(F/'fig05/figure05_data.npz',**z)
    obsnotes=dict(Single15_zero_MSE=float(zero_mse[9:12].mean()),Single15_real_MSE=float(real_mse[9:12].mean()),Single15_input_RMSE=float(np.mean(inputs['per_seed_RMSE'])))
    # Figure 6 changes the grid error comparison to the common corrected background.
    annual_di=di.sum(axis=1);dv=annual_di[:,:,1]/annual_di[:,:,0]
    db=np.einsum('bd,mdgk->bmgk',w,di.reshape(18,365,4,7,3).sum(axis=2),optimize=True);db=db[:,:,:,1]/db[:,:,:,0]
    with np.load(F/'fig06/figure06_plot_data.npz') as zz:z={k:zz[k] for k in zz.files}
    delta=np.stack([dv[i:i+3].mean(axis=0)-dv[17] for i in [0,3,6,9,12]])
    delta_ci=np.stack([np.quantile(db[:,i:i+3].mean(axis=1)-db[:,17],[.025,.975],axis=0) for i in [0,3,6,9,12]],axis=1)
    real=np.stack([dv[i:i+3].mean(axis=0) for i in [0,3,6,9,12]])
    realci=np.stack([np.quantile(db[:,i:i+3].mean(axis=1),[.025,.975],axis=0) for i in [0,3,6,9,12]],axis=1)
    z.update(grid_delta_mae_k=delta,grid_delta_mae_ci95_k=delta_ci,grid_real_mae_k=real,grid_real_mae_ci95_k=realci)
    np.savez_compressed(F/'fig06/figure06_plot_data.npz',**z)
    distance_notes=dict(Single15_response=z['response_mean_k'][3].tolist(),Single15_grid_gain=delta[3].tolist(),Single15_grid_gain_CI=delta_ci[:,3].tolist(),Single15_holdout_gain=z['station_delta_rmse_k'][3].tolist())
    # Figure 9 only the four core methods evaluated at all coverages against RTMA.
    arr=np.zeros((2,4,4))
    for mi,m in enumerate(NAMES):
      for ci,cv in enumerate([25,50,75,100]):
        r=next(r for r in cscores if r['method']==m and r['coverage']==cv);arr[:,mi,ci]=[r['holdout'],r['RTMA']]
    np.savez_compressed(F/'fig09/figure09_data.npz',rmse_k=arr,models=np.array(['S','B','A','Stage1+OI']),display_names=np.array(NAMES),coverage=np.array([.25,.5,.75,1.]))
    # Figure 10 values injected by the source-preserving plot wrapper.
    dump(F/'fig10/RTMA_values.json',snet)
    result=dict(status='PASS',table3=table,coverage_pairs=cover,coverage_scores=cscores,relief_pairs=reliefpairs,SNOTEL_RTMA=snet,SNOTEL_RTMA_pairs=snpairs,background_heat_range=[list(map(float,[v.min(),v.max()])) for v in heat],spatial=spatial_notes,observation=obsnotes,distance=distance_notes,monthly_differences=dict(holdout_S_minus_D=(monthly[0,1].mean(axis=0)-monthly[0,0].mean(axis=0)).tolist(),RTMA_S_minus_D=(monthly[1,1].mean(axis=0)-monthly[1,0].mean(axis=0)).tolist(),holdout_S_minus_OI=(monthly[0,1].mean(axis=0)-moi[0]).tolist(),RTMA_S_minus_OI=(monthly[1,1].mean(axis=0)-moi[1]).tolist()))
    dump(ROOT/'PAPER_RESULTS.json',result)
    np.savez_compressed(ROOT/'bootstrap_and_metrics.npz',annual=an,bootstrap=boot,station_annual=sa,station_bootstrap=sb)
    print(json.dumps({k:result[k] for k in ['status','table3','background_heat_range','spatial','observation','SNOTEL_RTMA_pairs']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
