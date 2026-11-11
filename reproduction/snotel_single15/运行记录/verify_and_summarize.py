"""Post-run audit and Chinese explanation; never performs model inference."""
from pathlib import Path
import argparse, csv, datetime as dt, hashlib, io, json, math, os, sys, time, traceback
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
REC=ROOT/'运行记录'
SCENARIOS=['GHCNh-only','SNOTEL-only','Joint','SNOTEL-zero']
TARGETS=['GHCNh holdouts','SNOTEL holdouts','RTMA land grid']
SEEDS=[2026,2027,2028]
METRICS=['RMSE','MAE','Bias']
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''): h.update(b)
    return h.hexdigest()
def write(p,v):
    p=Path(p); temp=p.with_suffix(p.suffix+'.audit_tmp')
    temp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8'); os.replace(temp,p)
def stamp(): return dt.datetime.now(dt.timezone.utc).isoformat()
def moment(pred,obs):
    e=np.asarray(pred,np.float64)-np.asarray(obs,np.float64)
    assert np.isfinite(e).all()
    return np.array([e.size,np.sum(e),np.sum(np.abs(e)),np.sum(e*e)],np.float64)
def metric(x):
    assert np.all(x[...,0]>0)
    return np.stack((np.sqrt(x[...,3]/x[...,0]),x[...,2]/x[...,0],x[...,1]/x[...,0]),axis=-1)
def fsum_axis0(values):
    flat=values.reshape(values.shape[0],-1)
    return np.array([math.fsum(flat[:,j]) for j in range(flat.shape[1])]).reshape(values.shape[1:])
def csvread(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def wait_until_complete():
    print('Waiting for the authorized full computation and aggregation; no inference is launched by this worker.',flush=True)
    while not (ROOT/'FINAL_VERIFICATION.json').exists():
        state=read(REC/'PIPELINE_STATUS.json')
        if state['status']=='failed': raise RuntimeError('Authorized pipeline failed at '+state['phase'])
        time.sleep(15)
    print('Aggregation completion found. Starting independent audit.',flush=True)
def audit():
    done=read(ROOT/'COMPUTE_COMPLETE.json'); final=read(ROOT/'FINAL_VERIFICATION.json')
    proto=read(ROOT/'PROTOCOL.json'); pilot=read(ROOT/'PILOT.json'); settings=read(REC/'FROZEN_SETTINGS_MATCH.json')
    assert done['status']=='COMPUTE_COMPLETE' and done['times']==1460 and final['status']==pilot['status']==settings['status']=='PASS'
    assert len(pilot['checks'])==36 and done['runtime']==pilot['runtime']
    assert done['protocol_sha256']==pilot['protocol_sha256']==sha(ROOT/'PROTOCOL.json')
    assert proto['seeds']==SEEDS and proto['schemes']==SCENARIOS and proto['targets']==TARGETS
    for name,key in [('RESULTS.json','results_sha256'),('scores.csv','scores_sha256'),('paired_intervals.csv','paired_sha256')]: assert sha(ROOT/name)==final[key]
    result=read(ROOT/'RESULTS.json')
    assert result['test_times']==1460 and result['seeds']==SEEDS and result['protocol_sha256']==sha(ROOT/'PROTOCOL.json')
    for name,digest in proto['immutable_sources'].items(): assert sha(name)==digest,name
    manifest=read(ROOT/'PACKAGE_MANIFEST.json')
    for row in manifest['files']:
        p=ROOT/row['path']; assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],row['path']
    sys.path.insert(0,str(ROOT))
    from common import Assets
    assets=Assets()  # Data and provenance only. No Neural object or model forward is used.
    times=assets.times
    chunkdir=ROOT/'full/chunks'
    assert sorted(p.stem for p in chunkdir.glob('*.npz'))==times
    assert sorted(p.stem for p in chunkdir.glob('*.json'))==times
    assert not list((ROOT/'full').rglob('*.part'))
    selected={t for t in times if t[6:]=='0100'}|set(proto['pilot_times'])
    assert len(selected)==14
    stats=[]; backgrounds=[]; identities=set(); unique_fields=set(); expected_new=set(); sampled_field_checks=0
    bytes_checked=0; station_stat_gap=0.; sampled_grid_gap=0.; rtma_hashes=0; source_array_hashes=0
    for i,t in enumerate(times):
        npz=chunkdir/f'{t}.npz'; receipt=read(npz.with_suffix('.json'))
        raw=npz.read_bytes(); assert hashlib.sha256(raw).hexdigest()==receipt['sha256']
        assert receipt['status']=='complete' and receipt['time']==t and receipt['protocol_sha256']==done['protocol_sha256']
        with np.load(io.BytesIO(raw),allow_pickle=False) as f: z={k:f[k] for k in f.files}
        assert str(z['valid_time'])==t and z['moments'].shape==(3,4,3,4)
        old=read(assets.rc.PROJECT/'reset_runs/joint_ghcnh_snotel_validation_20261019_v1/chunks'/f'{t}.json')
        assert old['chunk_sha256']==receipt['old_chunk_sha256'] and old['source_inputs']==receipt['source_inputs']
        inp=receipt['source_inputs']
        for key in ['GHCNh_input_ids','SNOTEL_input_ids','Joint_input_ids']:
            assert not set(inp[key])&assets.forbidden and len(inp[key])==len(set(inp[key]))
        assert set(inp['Joint_input_ids'])==set(inp['GHCNh_input_ids'])|set(inp['SNOTEL_input_ids'])
        source=assets.m['common'].resolve_source(assets.sm[t]['sample_npz'],assets.cfg)
        assert sha(source)==inp['GHCNh_source_sha256']
        for name,digestkey in [('corrected_t2m_npy','background_array_sha256'),('hrrr_t2m_npy','reference_array_sha256')]:
            p=assets.m['common'].resolve_source(assets.bm[t][name],assets.cfg)
            a=np.asarray(np.load(p,allow_pickle=False),np.float32).squeeze()
            assert hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()==inp[digestkey]
            source_array_hashes+=1
        assert sha(receipt['RTMA']['path'])==receipt['RTMA']['sha256']; rtma_hashes+=1
        assert receipt['RTMA']['common_land_cells']==346174
        ghobs=z['ghcnh_observed_k']; sobs=z['snotel_observed_k']; valid=z['snotel_valid'].astype(bool)
        np.testing.assert_array_equal(sobs,assets.sobs[i,assets.V]); np.testing.assert_array_equal(valid,np.isfinite(sobs))
        identities.update(z['ghcnh_ids'].astype(str)); assert not set(z['ghcnh_ids'].astype(str))&set(inp['Joint_input_ids'])
        for k in range(3):
            for s in range(4):
                for ti,(pred,obs) in enumerate([(z['ghcnh_prediction_k'][k,s],ghobs),(z['snotel_prediction_k'][k,s,valid],sobs[valid])]):
                    recomputed=moment(pred,obs); saved=z['moments'][k,s,ti]
                    station_stat_gap=max(station_stat_gap,float(np.abs(recomputed-saved).max()))
                    np.testing.assert_allclose(recomputed,saved,rtol=1e-12,atol=1e-8)
                np.testing.assert_array_equal(z['moments'][k,s,:,0],z['background_moments'][:,0])
        for ti,(pred,obs) in enumerate([(z['background_ghcnh_k'],ghobs),(z['background_snotel_k'][valid],sobs[valid])]):
            np.testing.assert_allclose(moment(pred,obs),z['background_moments'][ti],rtol=1e-12,atol=1e-8)
        assert len(receipt['fields'])==12
        assert {(q['scheme'],q['seed']) for q in receipt['fields']}=={(s,k) for s in SCENARIOS for k in SEEDS}
        sample=assets.prepare(t) if t in selected else None
        for entry in receipt['fields']:
            p=Path(entry['path']); data=p.read_bytes(); assert hashlib.sha256(data).hexdigest()==entry['sha256']
            bytes_checked+=len(data); unique_fields.add(str(p))
            a=np.load(io.BytesIO(data),allow_pickle=False); assert a.shape==(534,701) and a.dtype==np.float32 and np.isfinite(a).all()
            if entry['scheme']!='GHCNh-only':
                assert p.is_relative_to(ROOT/'full') or (t in proto['pilot_times'] and p.is_relative_to(ROOT/'pilot'))
                if p.is_relative_to(ROOT/'full'): expected_new.add(str(p))
            else: assert p.is_relative_to(assets.manifests[SEEDS.index(entry['seed'])][0])
            if sample is not None:
                k,s=SEEDS.index(entry['seed']),SCENARIOS.index(entry['scheme'])
                gp=assets.m['features'].sample_numpy(a,sample['gcoords'])
                sp=assets.m['features'].sample_numpy(a,assets.scoords)
                np.testing.assert_array_equal(gp,z['ghcnh_prediction_k'][k,s]); np.testing.assert_array_equal(sp,z['snotel_prediction_k'][k,s])
                grid=moment(a[assets.land],sample['rtma'][assets.land]); saved=z['moments'][k,s,2]
                sampled_grid_gap=max(sampled_grid_gap,float(np.abs(grid-saved).max()))
                np.testing.assert_allclose(grid,saved,rtol=1e-12,atol=1e-6); sampled_field_checks+=1
        if sample is not None:
            np.testing.assert_allclose(moment(sample['bg'][assets.land],sample['rtma'][assets.land]),z['background_moments'][2],rtol=1e-12,atol=1e-6)
        stats.append(z['moments']); backgrounds.append(z['background_moments'])
        if (i+1)%100==0 or i==1459:
            progress=dict(status='running',phase='independent_audit',checked_times=i+1,total_times=1460,updated_UTC=stamp())
            write(ROOT/'INDEPENDENT_PROGRESS.json',progress); print(json.dumps(progress),flush=True)
    assert len(identities)==111 and len(unique_fields)==17520 and len(expected_new)==13113
    assert {str(p) for p in (ROOT/'full').rglob('*.npy')}==expected_new
    stats=np.asarray(stats); bg=np.asarray(backgrounds)
    records=fsum_axis0(bg)[:,0].astype(np.int64); np.testing.assert_array_equal(records,[136290,327884,505414040])
    byseed=metric(fsum_axis0(stats)); point=np.mean(byseed,axis=0); bgpoint=metric(fsum_axis0(bg))
    with np.load(ROOT/'support/bootstrap_date_weights.npz',allow_pickle=False) as f:
        weights=f['weights'].astype(np.float64); dates=f['dates'].astype(str)
        assert int(f['block_days'])==7 and int(f['seed'])==2026101409
    assert weights.shape==(2000,365); np.testing.assert_array_equal(weights.sum(1),np.full(2000,365))
    np.testing.assert_array_equal(dates,[times[i][:8] for i in range(0,1460,4)])
    daily=np.stack([fsum_axis0(stats[d*4:d*4+4]) for d in range(365)])
    bgdaily=np.stack([fsum_axis0(bg[d*4:d*4+4]) for d in range(365)])
    boots=metric(np.einsum('bd,dksqm->bksqm',weights,daily,optimize=False)).mean(axis=1)
    bgboots=metric(np.einsum('bd,dqm->bqm',weights,bgdaily,optimize=False))
    scores=csvread('scores.csv'); seeds=csvread('scores_by_seed.csv'); pairs=csvread('paired_intervals.csv')
    assert len(scores)==45 and len(seeds)==108 and len(pairs)==72
    max_score_gap=max_ci_gap=max_pair_gap=0.
    for r in scores:
        ti,mi=TARGETS.index(r['target']),METRICS.index(r['metric']); si=(SCENARIOS+['Stage1']).index(r['scenario'])
        value=point[si,ti,mi] if si<4 else bgpoint[ti,mi]
        dist=boots[:,si,ti,mi] if si<4 else bgboots[:,ti,mi]
        ci=np.percentile(dist,[2.5,97.5])
        max_score_gap=max(max_score_gap,abs(float(r['value_K'])-float(value)))
        max_ci_gap=max(max_ci_gap,float(np.max(np.abs(ci-np.array([float(r['CI95_low_K']),float(r['CI95_high_K'])])))))
        np.testing.assert_allclose(float(r['value_K']),value,rtol=0,atol=1e-10)
        np.testing.assert_allclose([float(r['CI95_low_K']),float(r['CI95_high_K'])],ci,rtol=0,atol=1e-10)
        assert int(r['matched_records'])==records[ti] and int(r['test_times'])==1460
        if si<4: np.testing.assert_allclose(float(r['seed_SD_K']),np.std(byseed[:,si,ti,mi],ddof=1),rtol=0,atol=1e-10)
    for r in seeds:
        val=byseed[SEEDS.index(int(r['seed'])),SCENARIOS.index(r['scenario']),TARGETS.index(r['target']),METRICS.index(r['metric'])]
        np.testing.assert_allclose(float(r['value_K']),val,rtol=0,atol=1e-10)
    for r in pairs:
        li=SCENARIOS.index(r['left']); ri=(SCENARIOS+['Stage1']).index(r['right']); ti=TARGETS.index(r['target']); mi=METRICS.index(r['metric'])
        ref=point[ri,ti,mi] if ri<4 else bgpoint[ti,mi]
        rb=boots[:,ri,ti,mi] if ri<4 else bgboots[:,ti,mi]
        value=point[li,ti,mi]-ref; ci=np.percentile(boots[:,li,ti,mi]-rb,[2.5,97.5])
        max_pair_gap=max(max_pair_gap,abs(float(r['difference_K'])-float(value)))
        np.testing.assert_allclose(float(r['difference_K']),value,rtol=0,atol=1e-10)
        np.testing.assert_allclose([float(r['CI95_low_K']),float(r['CI95_high_K'])],ci,rtol=0,atol=1e-10)
        assert (r['interval_excludes_zero'].lower()=='true')==bool(ci[0]>0 or ci[1]<0)
    def score(s,t): return next(float(r['value_K']) for r in scores if (r['scenario'],r['target'],r['metric'])==(s,t,'RMSE'))
    def pair(l,r,t): return next(q for q in pairs if (q['left'],q['right'],q['target'],q['metric'])==(l,r,t,'RMSE'))
    lines=['# Single15 接入 SNOTEL：全年评价结果与复现说明','',
        '**状态：1460 个时次计算、原汇总检查及独立复核全部通过。**','',
        '本试验使用已训练的 15 km Single15，比较不同观测站网输入的条件收益和代价。下列神经网络 RMSE 先按种子汇总，再对三个种子的 RMSE 取等权平均。', '',
        '| 输入情景 | GHCNh 留出站 RMSE（K） | SNOTEL 留出站 RMSE（K） | RTMA 陆地格点 RMSE（K） |',
        '|---|---:|---:|---:|']
    for scenario in SCENARIOS+['Stage1']: lines.append('| '+scenario+' | '+' | '.join(f'{score(scenario,t):.6f}' for t in TARGETS)+' |')
    lines+=['','## 主要配对差异','', '以下差值均为前者减后者；RMSE 差值为负表示下降。95% 区间使用原定 7 日循环时间块、2000 次配对重采样。','',
        '| 对比 | 评价对象 | RMSE 差值（K） | 95% 时间块区间（K） |','|---|---|---:|---|']
    target_cn=dict(zip(TARGETS,['GHCNh 永久留出站','SNOTEL 留出站','RTMA 陆地格点']))
    for left,right in [('Joint','GHCNh-only'),('SNOTEL-only','SNOTEL-zero'),('SNOTEL-only','Stage1')]:
        for target in TARGETS:
            r=pair(left,right,target)
            lines.append(f"| {left} − {right} | {target_cn[target]} | {float(r['difference_K']):+.6f} | [{float(r['CI95_low_K']):+.6f}, {float(r['CI95_high_K']):+.6f}] |")
    joint=pair('Joint','GHCNh-only','SNOTEL holdouts'); zero=pair('SNOTEL-only','SNOTEL-zero','SNOTEL holdouts')
    def describe(r):
        d=float(r['difference_K']); lo,hi=float(r['CI95_low_K']),float(r['CI95_high_K'])
        direction='下降' if d<0 else '上升' if d>0 else '不变'
        bound='区间不含零' if lo>0 or hi<0 else '区间包含零'
        return f'RMSE {direction} {abs(d):.6f} K，95% 区间 [{lo:+.6f}, {hi:+.6f}] K（{bound}）'
    lines+=['', '对 SNOTEL 留出站，联合输入相对原 GHCNh-only 的结果为：'+describe(joint)+'。',
        '对 SNOTEL 留出站，SNOTEL-only 相对同几何零新息对照的结果为：'+describe(zero)+'。', '',
        '收益与代价应同时结合上表的 GHCNh 留出站和 RTMA 结果解读，不能从 SNOTEL 站点上的结果推断对所有区域或站网都有效。','',
        '## 冻结实验设置','',
        '- 测试期：2025-07-01 00 UTC 至 2026-06-30 18 UTC，每日 00/06/12/18 UTC，共 1460 个时次。',
        '- 模型：Single15；种子 2026、2027、2028；原权重、标准化统计量、输入池及站点角色固定，未重新训练或选模。',
        '- 输入：既有 c100/r00 GHCNh 输入池；固定 528 个 SNOTEL 输入站；Joint 为两者并集；两类留出站均排除在输入之外。',
        '- SNOTEL-zero：保留站点身份、位置、可用性、掩膜和距离，在特征构建及标准化之前将物理新息置零。',
        '- 评价：GHCNh 固定 112 个留出身份，其中 111 个有有效测试记录，共 136290 条；SNOTEL 留出站 226 个，共 327884 条；固定 RTMA 陆地格点 346174 个，共 505414040 个格点时次。',
        '- RTMA：原生 Lambert 投影下四角均有限的双线性插值，使用原陆地掩膜，不外推、不作高程订正。RTMA 是参考分析产品，不能称为独立真值。',
        '- 计算：RTX 5070 Ti；FP32、batch size=1；TF32、AMP、torch.compile 关闭。',
        f"- 实际环境：Python {pilot['runtime']['python']}；PyTorch {pilot['runtime']['torch']}；CUDA {pilot['runtime']['cuda']}；可执行文件为 E:\\miniconda\\envs\\pytorch\\python.exe。",
        '- 新目录以相同 36 组重新封存路径，并与原验证目录核对科学设置、代码、标准化及运行环境一致。原 CPU 中断结果没有混入本次。','',
        '## 独立核查范围','',
        '- 全部 1460 个时次的 NPZ/JSON 对应、SHA256、样本数量、三个种子和四种情景矩阵均核对完整。',
        '- 全部 17520 份参与评分的预测场均回读核验哈希、形状、类型及有限性；新增 full 预测场为 13113 份，另复用本目录 pilot 中 27 份新增情景预测。',
        '- 全部时次的 GHCNh/SNOTEL 站点评分由保存的预测和观测独立复算；全部 1460 份 RTMA 文件、2920 个背景/HRRR 源数组及锁定源文件核验哈希。',
        '- 每月首日 00 UTC 加三个固定 pilot 时次，共 14 个预先确定时次，重新采样预测场及复算 RTMA 网格充分统计量，共检查 168 份预测场；未对其余时次重复网格插值和评分。',
        '- 使用 math.fsum 独立汇总全部时次，并复算所有点估计、种子标准差、2000 次时间块区间及全部配对差值。',
        '- 具体误差上限、哈希和审计脚本标识见 INDEPENDENT_VERIFICATION.json；机器复核不替代作者对科学解释的审阅。','',
        '## 文件入口与复现','',
        '- scores.csv：四个输入情景和 Stage1 的 RMSE、MAE、Bias、区间、种子标准差及样本数量。',
        '- scores_by_seed.csv：三个种子的独立指标；paired_intervals.csv：情景配对差值和区间。',
        '- RESULTS.json、FINAL_VERIFICATION.json：原流程汇总及完成凭据；INDEPENDENT_VERIFICATION.json：本次独立审计凭据。',
        '- PROTOCOL.json、PILOT.json、GPU_ENVIRONMENT.json：固定设置、小批量及实际环境记录；运行记录目录保存执行日志与审计脚本。',
        '- full/chunks：逐时次充分统计量、站点预测及场文件引用/哈希；full 下三个新增情景保存预测场；pilot 保存 36 组验证场。',
        '- GHCNh-only 原完整预测按实验设置从既有 H:\\TandemDA_ThreeBranch_4Fold 结果复用，没有复制到本文件夹；源路径及 SHA256 均保存在逐时次记录中。',
        '- 独立复核可用同一 Python 执行“运行记录/verify_and_summarize.py”；计算断点恢复沿用原 run_gpu.py full，不改变环境、代码、模型或协议。',
        '- 附带运行说明.md 保持源包原文，部分示例路径仍指向源包；本次实际输出路径以本文件及 PROTOCOL.json 为准。','',
        '## 解释边界','',
        '区间仅描述固定模型、固定站点划分和输入集合条件下的时间抽样不确定性，未作多重比较校正；三个神经种子不等同于独立地理重复。此项目没有直接检验 NoSmooth 消融，也不自动修改论文或图件。',
        '', '核查与说明整理遵循本机 scientific-writing 2.3 技能的证据对应原则；该技能仅用于流程，试验结论的证据是本目录的模型记录和数值输出。',
        '', '流程软件参考：Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. arXiv:2609.00065. [DOI](https://doi.org/10.48550/arXiv.2609.00065)。文献元数据已于 2026-10-25 对照 arXiv 当前页面核验；该文献不是本气象试验结果的证据。',
        '', '生成时间（UTC）：'+stamp()]
    report=ROOT/'README_实验与结果说明.md'; report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    summary=dict(status='PASS',verified_UTC=stamp(),human_scientific_review=False,test_times=1460,seeds=SEEDS,scenarios=SCENARIOS,targets=TARGETS,
        matched_records=records.tolist(),verified_unique_prediction_fields=len(unique_fields),new_full_prediction_fields=len(expected_new),pilot_new_fields_reused=27,
        prediction_bytes_read=bytes_checked,RTMA_file_hashes_verified=rtma_hashes,background_and_HRRR_array_hashes_verified=source_array_hashes,
        grid_and_station_field_sample_times=sorted(selected),sampled_prediction_fields=sampled_field_checks,all_times_station_moment_max_abs_gap=station_stat_gap,
        sampled_grid_moment_max_abs_gap=sampled_grid_gap,independent_point_metric_max_abs_gap_K=max_score_gap,
        independent_CI_max_abs_gap_K=max_ci_gap,independent_paired_metric_max_abs_gap_K=max_pair_gap,
        sealed_package_files_verified=len(manifest['files']),immutable_sources_verified=len(proto['immutable_sources']),settings_identical_to_original_pilot=True,
        runtime=pilot['runtime'],source_final_verification_sha256=sha(ROOT/'FINAL_VERIFICATION.json'),results_sha256=sha(ROOT/'RESULTS.json'),
        scores_sha256=sha(ROOT/'scores.csv'),paired_intervals_sha256=sha(ROOT/'paired_intervals.csv'),report_sha256=sha(report),audit_script_sha256=sha(Path(__file__)),
        limitation='All fields hashed and all saved station statistics recomputed; field sampling and RTMA grid statistics repeated at 14 prespecified times, not all times.')
    write(ROOT/'INDEPENDENT_VERIFICATION.json',summary)
    write(ROOT/'INDEPENDENT_PROGRESS.json',dict(status='PASS',phase='complete',checked_times=1460,total_times=1460,updated_UTC=stamp()))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    print('INDEPENDENT_AUDIT_AND_CHINESE_REPORT_PASS',flush=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--wait',action='store_true'); ap.add_argument('--self-check',action='store_true'); args=ap.parse_args()
    if args.self_check:
        assert (ROOT/'运行记录/RUN_PREPARATION.json').is_file() and read(REC/'FROZEN_SETTINGS_MATCH.json')['status']=='PASS'
        print('POSTRUN_SCRIPT_READY: waits for completion, audits and writes report; no inference entry point.',flush=True); return
    import msvcrt
    lock=(REC/'POSTRUN_AUDIT.lock').open('a+b'); lock.seek(0)
    if lock.read(1)==b'': lock.write(b'0'); lock.flush()
    lock.seek(0); msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    try:
        if args.wait: wait_until_complete()
        audit()
    finally: lock.close()
if __name__=='__main__':
    try: main()
    except Exception as exc:
        write(ROOT/'INDEPENDENT_FAILURE.json',dict(status='FAIL',updated_UTC=stamp(),error=repr(exc),traceback=traceback.format_exc()))
        traceback.print_exc(); raise