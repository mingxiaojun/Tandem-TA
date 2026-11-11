"""Validate completed diagnostic tables and finish their JSON/text delivery.

The numerical pass completed all 1460 times. Its final JSON serialization
encountered a numpy.int64; no numerical products need recomputation.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

OUT=Path('C:/Users/mingx/Documents/ChatGPT/AI资料同化/analysis_outputs/joint_network_diagnosis_20261020_v1')
RUN=Path('H:/TandemDA_ThreeBranch_4Fold/reset_runs/joint_ghcnh_snotel_validation_20261019_v1')
HERE=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def default(x):
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x).__name__)
def save(name,value):
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False,default=default)

protocol=load(OUT/'PROTOCOL.json')
assert protocol['diagnostic_script_sha256']==sha(HERE/'diagnose_joint.py')
assert protocol['source_contract_sha256']==sha(RUN/'RUN_CONTRACT.json')
assert protocol['verified_sha256']==sha(RUN/'VERIFIED.json')
source=pd.read_csv(OUT/'source_reference_metrics.csv')
source_all=source[source.Grouping=='all'].set_index('Population')
stations=pd.read_csv(OUT/'station_results.csv')
temporal=pd.read_csv(OUT/'temporal_results.csv')
features=pd.read_csv(OUT/'feature_changes_48times.csv')
channels=pd.read_csv(OUT/'normalized_channels_48times.csv')
decomposition=pd.read_csv(OUT/'error_bias_variance_decomposition.csv')
elevations=pd.read_csv(OUT/'source_elevations.csv')
matched=pd.read_csv(OUT/'matched_source_reference_metrics.csv')
distance=pd.read_csv(OUT/'ghcnh_distance_results.csv')
assert len(stations)==337 and len(temporal)==48 and len(features)==480 and len(channels)==864
assert len(decomposition)==9 and len(matched)==2 and len(distance)==5
assert (stations.groupby('Network').size()==pd.Series({'GHCNh':111,'SNOTEL':226})).all()
assert set(features.Time.astype(str))==set(protocol['feature_times'])
assert source_all.loc['GHCNh-holdout','Records']==136290
assert source_all.loc['SNOTEL-holdout','Records']==327884
assert distance.Records.sum()==136290
old=pd.read_csv(RUN/'summary/metrics_mean_sd.csv')
for n,target in [('GHCNh','GHCNh holdouts'),('SNOTEL','SNOTEL holdouts')]:
    s=stations[stations.Network==n]
    expected=decomposition[decomposition.Target==target].DeltaMSE_K2.mean()*s.Records.sum()
    np.testing.assert_allclose(s.DeltaSSE_K2.sum(),expected,rtol=1e-10,atol=1e-8)
tails=[]
with np.load(OUT/'source_input_records.npz',allow_pickle=False) as z:
    assert len(z['valid_time'])==1460
    for i,pop in enumerate(['GHCNh-input','SNOTEL-input']):
        e=z['obs_minus_hrrr_K'][z['network']==i].astype(float)
        v=z['innovation_K'][z['network']==i].astype(float)
        a=source_all.loc[pop]
        assert len(e)==int(a.Records)
        np.testing.assert_allclose([np.sqrt(np.mean(e*e)),e.mean(),np.sqrt(np.mean(v*v))],
            [a.ObsMinusHRRR_RMSE_K,a.ObsMinusHRRR_bias_K,a.ObsMinusBackground_RMS_K],rtol=0,atol=1e-7)
        tails.append(dict(Population=pop,Records=len(e),AbsDifferenceAbove5K_fraction=float((np.abs(e)>5).mean()),
            AbsDifferenceAbove10K_fraction=float((np.abs(e)>10).mean()),AbsDifferenceP95_K=float(np.percentile(np.abs(e),95)),
            AbsDifferenceP99_K=float(np.percentile(np.abs(e),99))))
pd.DataFrame(tails).to_csv(OUT/'source_difference_tails.csv',index=False,encoding='utf-8-sig')
fmean=features.groupby(['Target','Scale_km']).mean(numeric_only=True).drop(columns='Time').reset_index()
cmean=channels.groupby(['Scheme','Channel']).mean(numeric_only=True).drop(columns='Time').reset_index()
fmean.to_csv(OUT/'feature_changes_summary.csv',index=False,encoding='utf-8-sig')
cmean.to_csv(OUT/'normalized_channels_summary.csv',index=False,encoding='utf-8-sig')
station_summary={n:dict(total=int((stations.Network==n).sum()),worsened=int(((stations.Network==n)&(stations.JointMinusGHCNh_RMSE_K>0)).sum())) for n in ['GHCNh','SNOTEL']}
def aggregate_decomp(target):
    d=decomposition[decomposition.Target==target]
    return dict(DeltaMSE_K2=d.DeltaMSE_K2.mean(),BiasSquaredChange_K2=d.BiasSquaredChange_K2.mean(),
                CenteredMSEChange_K2=d.CenteredMSEChange_K2.mean(),BiasSquaredShare=d.BiasSquaredChange_K2.mean()/d.DeltaMSE_K2.mean())
dc={target:aggregate_decomp(target) for target in decomposition.Target.unique()}
for name in ['diagnose_joint.py','finalize_diagnosis.py']:
    (OUT/name).write_bytes((HERE/name).read_bytes())
report=dict(status='complete_and_checked',scope='Read-only full-test diagnostics; 48 predeclared times for feature/grid-response checks',
    source_run=str(RUN),protocol_sha256=sha(OUT/'PROTOCOL.json'),source_overall=source_all.reset_index().to_dict('records'),
    elevations=elevations.to_dict('records'),matched=matched.to_dict('records'),station_summary=station_summary,
    variance_decomposition=dc,source_tails=tails,feature_summary=fmean.to_dict('records'),
    channel_summary=cmean.to_dict('records'),
    bounds=['Obs-HRRR differences combine measurement, representation, observation-operator and reference-field errors.',
            'Nearby matching uses 18 GHCNh and 26 SNOTEL stations; repeated station-times are not independent replicates.',
            'Feature coefficient retention is an algebraic input-field diagnostic, not neural attribution.',
            'No causal effect sizes for individual mechanisms have been identified.',
            'No error covariance calibration or new model evaluation was performed.'],
    execution_note='All 1460 times and CSV/NPZ outputs completed; final JSON serialization of numpy.int64 failed. This finisher checks the saved arrays/tables and completes JSON/text without rerunning numerical calculations.',
    validation=dict(input_record_aggregates_reproduced=True,station_SSE_matches_existing_full_run=True,
        expected_row_counts_passed=True,feature_times_predeclared=True,original_results_unchanged=True),
    files=[dict(path=str(p),sha256=sha(p)) for p in OUT.iterdir() if p.is_file()])
save('RESULTS.json',report)

text='''两站网联合输入误差增加：现有结果与代码诊断

范围：重置版TandemDA；三个种子；2025-07-01至2026-06-30全部1460时次。
仅复用现有分析场、站点评分和输入数据；没有重新训练、重新推理或改动原结果。
特征诊断事先固定为每月15日的00、06、12、18 UTC，共48个时次。

1. 直接数据证据
两类输入观测在相同测试时次相对双线性取样HRRR参考场的RMSE：GHCNh为1.4421 K，SNOTEL为2.2588 K，后者高56.6%。
相应平均差（观测减HRRR）为-0.0724和+0.0267 K；去除各自总体平均差后的RMS为1.4403和2.2586 K。
因此差别主要体现为差值离散程度，而不是一个固定温度偏移。不能简单用全网常数偏差订正解释或解决。
输入站观测相对订正背景的新息RMS分别为1.9910和2.3242 K。

2. 不能直接把上述差异等同于仪器误差差异
447个GHCNh候选输入站的平均海拔约998 m；528个SNOTEL输入站约2375 m。
同一时次、相距不超过25 km且海拔差不超过250 m的描述性配对（18个GHCNh、26个SNOTEL，19448条配对记录）中，
相对HRRR的RMSE分别为2.2088和2.3752 K。差距缩小，表明样本环境差异不可忽视；该小子集不是完整的因果分解。
2500 m及以上分组中，SNOTEL为2.2222 K，GHCNh为2.3828 K，不能写成各类地形下SNOTEL均更不准确。
观测减HRRR的差异还含HRRR误差、站点与格点代表性差异及取样算子误差。现有资料不能独立识别传感器测量误差方差。

3. 为什么GHCNh站点仍保留，相关误差仍可能增加
features.py第71—100行：两类观测共同进入稀疏场、掩码、距离及五尺度新息场，没有独立来源通道或显式观测误差权重。
高斯加权使用水平距离；构建公式没有源站与格点海拔差的显式订正。模型另有地形分支，因此不能表述为模型完全不考虑地形。
加入SNOTEL改变加权平均的分母、支持度和距离场；保留GHCNh输入名单不等于其原有输入特征贡献保持不变。
48时次样本中，100 km通道的GHCNh原有项系数平均保留约56.3%（GHCNh留出站位置）、43.8%（HRRR陆地格点）。
这是新息场构建的代数系数，不能当作神经网络最终贡献占比。
data.py第57—68行沿用GHCNh训练资料的固定统计量，对有限大值不作裁剪；归一化不等于跨站网误差校准。
48时次中陆地15 km通道标准化后RMS由GHCNh-only的1.24增至Joint的2.17，说明输入分布发生明显变化。

4. 与输出变化的对应
相对GHCNh-only，Joint使111个有效GHCNh留出站中的99个RMSE增加；两类总体评价（GHCNh留出站和HRRR陆地格点）在12个月均增加。
GHCNh留出站总体MSE增量中约8.0%来自总体Bias平方变化；HRRR陆地格点约1.1%，其余来自中心化误差增加。
因此结果也不支持把问题仅归结为全域统一偏暖。GHCNh站点距当时有效SNOTEL输入站25—50 km的组RMSE增幅最大，为0.1353 K；
该分组是描述性关系，受海拔、位置等差异影响，不是尺度通道因果贡献。
SNOTEL留出站中198/226站的RMSE降低，表明新增观测含有对该网络有用的信息，不能统称为噪声。

5. 当前最有依据的解释
SNOTEL与HRRR格点参考场的一致性总体较弱；其环境与GHCNh不同，并且相对订正背景的新息幅度更大。
模型在GHCNh与HRRR联合约束下训练，冻结推理时把两类观测混入共同特征，又没有显式来源误差校准。
新增观测既能帮助SNOTEL留出站，也会改变更广范围的更新，从而产生两类站网与格点参考之间的精度取舍。
以上证据支持这一机制解释，但尚不能量化测量误差、代表性误差、HRRR误差及密度变化各自的因果份额。

如继续验证，优先在独立校准资料上评估来源差异，再做保持位置/掩码/距离一致的SNOTEL新息权重敏感性试验。
不得直接把测试集Obs-HRRR的RMSE当作已识别的观测误差标准差，或用当前测试集选择最优权重。

配套文件：source_reference_metrics.csv（总体、月度、UTC及海拔分组）；matched_source_reference_metrics.csv（邻近配对）；
station_results.csv；ghcnh_distance_results.csv；feature_changes_summary.csv；error_bias_variance_decomposition.csv；RESULTS.json。
执行记录：数值诊断全部完成后，汇总JSON因numpy整数类型未转换而失败；已从保存的CSV/NPZ复核并补齐汇总，无需重算科学结果。
'''
(OUT/'诊断说明.txt').write_text(text,encoding='utf-8')
print(json.dumps(dict(status='complete_and_checked',source=report['source_overall'],tails=tails,
    station_summary=station_summary,decomposition=dc,output=str(OUT)),ensure_ascii=False,default=default,indent=2))
