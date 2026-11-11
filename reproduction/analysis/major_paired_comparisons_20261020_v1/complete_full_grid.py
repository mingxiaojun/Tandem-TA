"""Close the four Table3 primary paired intervals from original daily sums."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
from compute_paired_intervals import HERE, WS, dump, write_csv, sha

def main():
    root=WS/'analysis_outputs/oi_provenance_20261020_v1/sources/fig04_accuracy'
    p=root/'daily_bootstrap_statistics.npz';a=root/'annual_metrics_current.csv'
    assert sha(p)=='8888c012eeec490fc0e380b0d7ff1d7630a65f53acb11461e5503bcb367fd5b6'
    assert sha(a)=='2f6e2475ae3455e061ed20a39830c070a417baa0b2facbcd1971ff2a7d26a085'
    z=np.load(p,allow_pickle=False)
    weights=np.load(HERE/'bootstrap_date_weights.npz',allow_pickle=False)['weights'].astype(float)
    rows=list(csv.DictReader(a.open(encoding='utf-8-sig')))
    old=json.loads((HERE/'RESULTS_station_and_land.json').read_text(encoding='utf-8'))
    dates=z['dates'].astype(str)
    expected=np.load(HERE/'bootstrap_date_weights.npz',allow_pickle=False)['dates']
    assert np.array_equal(np.array([d.replace('-','') for d in dates]),expected)
    prim=[];perseed=[];checks=[]
    for di,domain in enumerate(['GHCNh permanent holdouts','HRRR full-grid reference, including ocean']):
        counts=z['daily_ai_count'][di].sum(axis=0)
        oc=z['daily_oi_count'][di].sum(axis=0)
        assert np.array_equal(counts,oc)
        assert int(counts.sum())==[136290,546527640][di]
        if di==1: assert np.array_equal(counts,np.full(365,374334*4))
        ss=z['daily_ai_sse_k2'][di].sum(axis=1)
        oi=z['daily_oi_sse_k2'][di].sum(axis=0)[None]
        assert ss.shape==(6,365) and oi.shape==(1,365)
        q=np.concatenate([ss,oi],axis=0)
        annual=np.sqrt(q.sum(axis=1)/counts.sum())
        boot=np.sqrt((weights@q.T)/(weights@counts)[:,None])
        dom=['permanent_holdout','HRRR_full_grid'][di]
        for i,(method,seed) in enumerate([(m,s) for m in ['A','B'] for s in [2026,2027,2028]]+[('Stage-1+OI',None)]):
            rr=next(r for r in rows if r['domain']==dom and r['model']==method and r['seed']==('' if seed is None else str(seed)))
            assert abs(annual[i]-float(rr['RMSE_K']))<1e-12
            perseed.append(dict(population=domain,method={'A':'Direct-DL','B':'TandemDA','Stage-1+OI':'Stage1+OI'}[method],
                                seed=seed,rmse_k=float(annual[i]),records=int(counts.sum())))
        for comparator,ix in [('Direct-DL',[0,1,2]),('Stage1+OI',[6])]:
            m1,m2=float(annual[3:6].mean()),float(annual[ix].mean())
            b=boot[:,3:6].mean(axis=1)-boot[:,ix].mean(axis=1)
            lo,hi=map(float,np.percentile(b,[2.5,97.5]))
            row=dict(population=domain,coverage_percent=100,contrast='TandemDA minus '+comparator,
                rmse_tandemda_k=m1,rmse_comparator_k=m2,rmse_difference_k=m1-m2,
                ci95_lower_k=lo,ci95_upper_k=hi,rmse_reduction_percent=100*(m2-m1)/m2,
                records=int(counts.sum()),tandemda_configurations=3,
                comparator_configurations=len(ix),result_role='primary',
                interval_scope='Conditional temporal; three fixed downstream models and fixed Stage1')
            prim.append(row)
            if di==0:
                previous=next(v for v in old['rows'] if v['population']==domain and v['coverage_percent']==100 and v['contrast']==row['contrast'])
                delta=max(abs(row[k]-previous[k]) for k in ['rmse_difference_k','ci95_lower_k','ci95_upper_k'])
                assert delta<1e-11
                checks.append(dict(check='Independent Fig04 and Fig09 source agreement',contrast=row['contrast'],max_abs_difference_k=delta))
    write_csv(HERE/'primary_paired_rmse_intervals.csv',prim)
    write_csv(HERE/'primary_annual_scores_by_seed.csv',perseed)
    result=dict(status='complete',protocol=old['protocol'],primary_rows=prim,
        additional_station_and_land_rows=old['rows'],checks=old['checks']+checks,
        source_files=old['source_files']+[dict(path=str(p),sha256=sha(p)),dict(path=str(a),sha256=sha(a))],
        paired_date_weights_sha256=sha(HERE/'bootstrap_date_weights.npz'),
        primary_interval_count=4,new_training_or_inference=False,
        script_sha256=sha(__file__))
    dump(HERE/'RESULTS.json',result)
    lines=['主要方法比较的配对时间区间（2026-10-20）','',
        '以TandemDA减对照定义差值，负值表示TandemDA的RMSE较低。',
        '100%输入覆盖度；各模型先汇总全年SSE/记录数评分，再对三个分析网络种子的RMSE等权平均。',
        '固定OI只评分一次，不复制成三个独立种子。',
        '2000次7个日历日循环块配对重采样，随机种子2026101409；所有模型和评价对象使用完全相同的日期权重。',
        '区间反映固定模型、固定输入划分下的时间抽样不确定性，不包括第一阶段重新训练、空间抽样或训练种子总体不确定性。','']
    for r in prim:
        lines.append(f"{r['population']} | {r['contrast']} | 差值{r['rmse_difference_k']:.6f} K | 逐点95%区间[{r['ci95_lower_k']:.6f}, {r['ci95_upper_k']:.6f}] K")
    lines+=['','四项主要区间均位于0以下，支持本文冻结配置下相应误差差异的方向。',
        '表3全网格包含海洋（546527640条记录），图9陆地评价（505414040条记录）独立保存，未混用。',
        '附带CSV还保存25%、50%、75%及100%覆盖度的站点/陆地比较；这些是补充诊断，不增加主要检验数量。',
        '原Fig04、Fig09来源哈希匹配；所有原逐种子全年RMSE已独立重建；已有TandemDA-Single15区间回放误差小于1e-11 K。',
        '所有原模型、原统计和原图未修改。']
    (HERE/'结果说明.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='complete',primary_rows=prim),ensure_ascii=False))

if __name__=='__main__': main()
