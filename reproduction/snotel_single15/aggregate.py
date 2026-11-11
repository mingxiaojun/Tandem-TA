"""Summarize only a completely sealed 1460-time run; paired temporal intervals."""
from common import *

def metrics(s):
    assert np.all(s[...,0]>0)
    return np.stack([np.sqrt(s[...,3]/s[...,0]),s[...,2]/s[...,0],s[...,1]/s[...,0]],axis=-1)

def write_csv(name,rows):
    p=destination(ROOT/name)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    from verify_package import verify
    verify()
    if (ROOT/'FINAL_VERIFICATION.json').exists():
        final=read(ROOT/'FINAL_VERIFICATION.json')
        assert final['status']=='PASS'
        for name,key in [('RESULTS.json','results_sha256'),('scores.csv','scores_sha256'),('paired_intervals.csv','paired_sha256')]:
            assert sha(ROOT/name)==final[key],name
        print('Existing complete aggregation verified.',flush=True)
        return
    done=read(ROOT/'COMPUTE_COMPLETE.json');proto=read(ROOT/'PROTOCOL.json');assert done['times']==1460
    assert done['protocol_sha256']==sha(ROOT/'PROTOCOL.json')
    stats=[];bg=[];times=[];ghids=set();source_hashes=[]
    for p in sorted((ROOT/'full/chunks').glob('*.npz')):
        receipt=read(p.with_suffix('.json'));assert receipt['protocol_sha256']==done['protocol_sha256'] and receipt['sha256']==sha(p)
        with np.load(p,allow_pickle=False) as z:
            t=str(z['valid_time']);assert t==p.stem==receipt['time']
            stats.append(z['moments']);bg.append(z['background_moments']);times.append(t);ghids.update(z['ghcnh_ids'].astype(str))
        source_hashes.append(receipt['sha256'])
    assert len(times)==1460 and times[0]=='2025070100' and times[-1]=='2026063018' and len(ghids)==111
    stats=np.asarray(stats);bg=np.asarray(bg);assert stats.shape==(1460,3,4,3,4)
    for k in range(3):
        for s in range(4):np.testing.assert_array_equal(stats[:,k,s,:,0],bg[:,:,0])
    records=bg[:,:,0].sum(axis=0).astype(np.int64);np.testing.assert_array_equal(records,[136290,327884,505414040])
    bootfile=ROOT/'support/bootstrap_date_weights.npz'
    with np.load(bootfile,allow_pickle=False) as z:
        weights=z['weights'].astype(float);dates=z['dates'].astype(str);seed=int(z['seed']);block=int(z['block_days'])
    assert weights.shape==(2000,365) and seed==2026101409 and block==7
    np.testing.assert_array_equal(dates,np.asarray(times).reshape(365,4)[:,0].astype('U8'))
    np.testing.assert_array_equal(weights.sum(axis=1),np.full(2000,365))
    byseed=metrics(stats.sum(axis=0));point=byseed.mean(axis=0)
    daily=stats.reshape(365,4,3,4,3,4).sum(axis=1)
    bs=weights@daily.reshape(365,-1);bs=metrics(bs.reshape(2000,3,4,3,4)).mean(axis=1)
    bgpoint=metrics(bg.sum(axis=0));bgdaily=bg.reshape(365,4,3,4).sum(axis=1)
    bgbs=metrics((weights@bgdaily.reshape(365,-1)).reshape(2000,3,4))
    from_expected=read(ROOT/'support/PAPER_RESULTS.json')['table3']['Single15']
    np.testing.assert_allclose(point[0,0,0],from_expected['holdout']['RMSE']['mean'],rtol=0,atol=1e-10)
    np.testing.assert_allclose(point[0,2,0],from_expected['RTMA']['RMSE']['mean'],rtol=0,atol=1e-10)
    metricnames=['RMSE','MAE','Bias'];rows=[];seeds=[]
    for s,scheme in enumerate(SCHEMES+['Stage1']):
        for ti,target in enumerate(TARGETS):
            for mi,metric in enumerate(metricnames):
                val=point[s,ti,mi] if s<4 else bgpoint[ti,mi]
                boots=bs[:,s,ti,mi] if s<4 else bgbs[:,ti,mi]
                lo,hi=np.percentile(boots,[2.5,97.5])
                rows.append(dict(method='Single15' if s<4 else 'Stage1',scenario=scheme,target=target,metric=metric,
                    value_K=float(val),CI95_low_K=float(lo),CI95_high_K=float(hi),seed_SD_K=float(byseed[:,s,ti,mi].std(ddof=1)) if s<4 else '',
                    matched_records=int(records[ti]),test_times=1460,seeds=3 if s<4 else 1))
                if s<4:
                    for k,seedid in enumerate(SEEDS):seeds.append(dict(scenario=scheme,target=target,metric=metric,seed=seedid,value_K=float(byseed[k,s,ti,mi])))
    pairs=[]
    for left,right in [(0,4),(1,4),(2,4),(3,4),(1,0),(2,0),(1,3),(2,1)]:
        for ti,target in enumerate(TARGETS):
            for mi,metric in enumerate(metricnames):
                rv=point[right,ti,mi] if right<4 else bgpoint[ti,mi]
                rb=bs[:,right,ti,mi] if right<4 else bgbs[:,ti,mi]
                delta=point[left,ti,mi]-rv;dist=bs[:,left,ti,mi]-rb;lo,hi=np.percentile(dist,[2.5,97.5])
                pairs.append(dict(left=SCHEMES[left],right=(SCHEMES+['Stage1'])[right],target=target,metric=metric,
                    difference_K=float(delta),CI95_low_K=float(lo),CI95_high_K=float(hi),interval_excludes_zero=bool(lo>0 or hi<0),
                    direction='left minus right; negative is lower RMSE/MAE; Bias requires magnitude interpretation'))
    write_csv('scores.csv',rows);write_csv('scores_by_seed.csv',seeds);write_csv('paired_intervals.csv',pairs)
    arrays(ROOT/'sufficient_statistics_and_bootstrap.npz',times=np.asarray(times),moments=stats,background_moments=bg,
           point_metrics=point,seed_metrics=byseed,bootstrap_metrics=bs,background_point=bgpoint,background_bootstrap=bgbs)
    for p,h in proto['immutable_sources'].items():assert sha(p)==h,p
    result=dict(status='PASS',test_times=1460,seeds=SEEDS,targets=TARGETS,scenarios=SCHEMES,
        GHCNh_effective_holdouts=len(ghids),matched_records=records.tolist(),scores=rows,paired_intervals=pairs,
        protocol_sha256=sha(ROOT/'PROTOCOL.json'),pilot_sha256=sha(ROOT/'PILOT.json'),aggregation_sha256=sha(__file__),
        bootstrap_weights_sha256=sha(bootfile),chunk_sha256=source_hashes,original_sources_unchanged=True,
        limits='Conditional temporal intervals for frozen models and fixed station split; RTMA is an operational reference, not independent truth. SNOTEL innovations may include observation, representation and background errors.')
    dump(ROOT/'RESULTS.json',result)
    text=['Single15 SNOTEL冻结推理与评价','完整测试：1460个时次；种子2026、2027、2028；权重和标准化统计量冻结。',
          'RMSE先按每个种子汇总，再取三种子平均；区间使用与既有结果一致的7日时间块、2000次配对重采样。',
          '评价对象：111个有效GHCNh永久留出站、226个SNOTEL留出站、346174个RTMA陆地格点。','',
          '情景 | GHCNh留出站RMSE(K) | SNOTEL留出站RMSE(K) | RTMA陆地格点RMSE(K)']
    for s,name in enumerate(SCHEMES+['Stage1']):
        vals=point[s,:,0] if s<4 else bgpoint[:,0]
        text.append(name+' | '+' | '.join(f'{v:.6f}' for v in vals))
    text += ['', '主要配对差值（前者减后者；负值表示RMSE下降）：']
    for q in pairs:
        if q['metric']=='RMSE' and (q['left'],q['right']) in [('SNOTEL-only','Stage1'),('Joint','GHCNh-only'),('SNOTEL-only','SNOTEL-zero')]:
            text.append(f"{q['left']} − {q['right']}，{q['target']}：{q['difference_K']:+.6f} K；95%区间[{q['CI95_low_K']:+.6f}, {q['CI95_high_K']:+.6f}] K")
    text += ['', 'SNOTEL-zero是同几何物理零新息对照，并非标准化后置零的训练消融。',
             '本轮未改动旧结果、模型或标准化统计量；未开展OI搜索或重新训练。',
             '数据表用于评价当前配置的跨站网收益与取舍，不自动代表普遍零样本迁移成功。']
    destination(ROOT/'结果说明.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
    dump(ROOT/'FINAL_VERIFICATION.json',dict(status='PASS',results_sha256=sha(ROOT/'RESULTS.json'),
         scores_sha256=sha(ROOT/'scores.csv'),paired_sha256=sha(ROOT/'paired_intervals.csv'),original_sources_unchanged=True))
    print(json.dumps(dict(status='PASS',Single15_RMSE=point[:,:,0].tolist(),Stage1_RMSE=bgpoint[:,0].tolist()),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
