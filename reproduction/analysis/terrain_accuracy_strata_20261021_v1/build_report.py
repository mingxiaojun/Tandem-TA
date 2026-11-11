"""Create a short audit report from completed, validated full-test results."""
from pathlib import Path
import json,hashlib,csv
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
for f in ['full/QA.json','AGGREGATION_QA.json','ARCHIVE_CONTRACT_QA.json','CONTROLLED_COMPARISON_AUDIT.json']:
    assert readj(P/f)['status']=='PASS',f
scores=pd.read_csv(P/'stratified_scores.csv');pairs=pd.read_csv(P/'paired_RMSE_intervals.csv')
groups=['Low relief','Medium relief','High relief']
methods=['TandemDA','Single15','Adapted OI']
pops=['GHCNh permanent holdouts','HRRR land']
cnpop=['永久留出站','HRRR陆地格点'];cngroup=['低起伏组','中起伏组','高起伏组']
def pair(pop,group,a,b):
    return pairs[(pairs.population==pop)&(pairs.group==group)&(pairs.comparison==a+' minus '+b)].iloc[0]
def fmt(r):return f'{r.delta_RMSE_K:+.4f} K，95%区间[{r.CI95_low_K:+.4f}, {r.CI95_high_K:+.4f}] K'
def state(r):return '区间低于0' if r.CI95_high_K<0 else '区间高于0' if r.CI95_low_K>0 else '区间跨0'
lines=['适配OI与两种尺度配置的地形分组精度比较','2026年10月21日','',
    '本次完成全部1460个测试时次的地形分组评价。五尺度TandemDA和Single15各使用2026、2027、2028三个种子的既有预测；适配OI为确定性配置，只评分一次。没有新增训练或神经网络推理，原结果保留。',
    '三个方法使用相同的100%覆盖度冻结GHCNh输入池、时次和评价记录，不包含SNOTEL输入。这里的100%指对应时次输入池的全部有效站，并非同时输入全部447个候选输入站。',
    '', '主要结果',
    '五尺度配置在三个起伏度组均未取得相对Single15的RMSE优势：留出站差为+0.0082至+0.0145 K，HRRR陆地差为+0.0035至+0.0037 K，六个配对时间区间均高于0。这支持Single15在本次精度比较中的小幅优势，不能据此声称五尺度在更复杂地形上精度更高。',
    '相对适配OI，TandemDA在低起伏留出站组误差较低，中、高起伏组误差较高，三个对应配对区间均不跨0；Single15在低起伏站组较低、中起伏站组较高，高起伏组虽数值较高，但配对区间跨0，其下界非常接近0，不能将四舍五入后的下界当作显著性证据。',
    '两种神经网络配置在三个起伏度组的HRRR陆地RMSE均低于适配OI，配对区间均低于0。TandemDA相对适配OI的格点降幅依次为0.0474、0.0630、0.0881 K；这描述对HRRR参考场的重建表现，与独立留出站的组间排序不同。',
    '本结果不改变已有受控扰动诊断所描述的地形相关响应，但不支持把五尺度的响应差异直接解释为精度优势。模型选择、空间响应和参考场一致性应分别论述。',
    '']
for pop,cp in zip(pops,cnpop):
    lines.append(cp+'：')
    for group,cg in zip(groups,cngroup):
        sub=scores[(scores.population==pop)&(scores.group==group)].set_index('method')
        lines.append(f'  {cg}：TandemDA {sub.loc[methods[0],"RMSE_K"]:.4f} K，Single15 {sub.loc[methods[1],"RMSE_K"]:.4f} K，适配OI {sub.loc[methods[2],"RMSE_K"]:.4f} K。')
        a=pair(pop,group,'TandemDA','Adapted OI');b=pair(pop,group,'TandemDA','Single15')
        lines.append(f'    TandemDA减适配OI为{fmt(a)}（{state(a)}）；减Single15为{fmt(b)}（{state(b)}）。')
    lines.append('')
lines += [
    '完整的三组、三对方法配对结果见 primary_relief_paired_intervals.csv；逐种子值、MAE和Bias也已保存，不以总体排名替代分组结果。',
    '', '分组与样本依据',
    '局地起伏度来自重置版实际使用的GLO-30地形通道，定义为局地邻域最高与最低高程之差。邻域名义半径为15 km，代码使用半径5个网格索引、81格点的圆盘；实际物理覆盖随纬度变化。',
    '阈值取全部346174个HRRR陆地格点的起伏度三分位数，在读取分组误差之前固定，未经性能筛选。它们是本研究区域的统计分界，不是通用气象或地貌阈值。',
    '低起伏组≤463.5572509765625 m；中起伏组>463.5572509765625且≤945.9473876953125 m；高起伏组>945.9473876953125 m。展示时可四舍五入为463.6、945.9 m，分类仍使用完整精度。站点先在实际坐标双线性采样地形量，再用相同阈值分类。',
    '', 'Group | Land cells | Fixed holdouts | Effective holdouts | Station-time records',
    'Low relief | 115392 | 57 | 57 | 67848',
    'Medium relief | 115404 | 32 | 32 | 39462',
    'High relief | 115378 | 23 | 22 | 28980',
    'Total | 346174 | 112 | 111 | 136290',
    '',
    '各起伏度组均覆盖365个日期、1460个时次。HRRR陆地总计505414040条格点—时次记录，每种配置使用相同记录。高起伏组中的GRANITE PEAK FILLMORE AP在本测试集无有效记录，故固定站23个、有效站22个。',
    'TPI为辅助诊断：使用实际地形通道的原始TPI，并以全域陆地格点均值0.4103861373 m和总体标准差164.9098789210 m标准化，按−0.5、+0.5分为低、中、高相对位置。三组有效留出站为37、72、2个。高位组仅有EVERETT SNOHOMISH CO AP和SAN NICOLAS IS两个沿海或海岛站，海拔约161—167 m；不能将其结果推广为山脊精度。',
    'TPI受邻域范围影响，不能单凭符号把所有样本命名为谷底或山脊；本任务采用的全域标准化也不同于某些工具的局地高程标准差归一化。定义与分类背景可参阅Jenness原作者说明：https://www.jennessent.com/topographic-analysis/slope-position-classification.html 。原始值、分组与全部辅助结果均保留。',
    '', '评分与配对区间',
    '测试时间为2025年7月1日00 UTC至2026年6月30日18 UTC，每6小时一次。各组先逐种子汇总共同记录的平方误差与样本量，计算全年RMSE，再对三个种子的RMSE等权平均；没有先平均预测场。适配OI沿用水平尺度100 km、高程尺度500 m、有效观测误差参数1.5 K及背景误差幅度1.3118487202247353 K。',
    '配对区间沿用原分析的2000次、7日循环时间块重采样，随机种子2026101409；所有方法、种子、组别共享日期权重，每次重新计算RMSE及其方法差。负差表示名称中前一种方法误差较低。区间是逐点95%百分位区间，未作多重比较调整，也不表示跨站点空间推广的不确定性。三个训练种子保持固定，种子间标准差与时间配对区间分别保存。',
    '高起伏组距实际输入站的中位距离约52.2 km，低、中起伏组约40.5、37.9 km。分组比较描述既定站网和天气样本中的条件表现，没有独立隔离地形、观测距离、地理位置及天气组成的作用。HRRR仅是格点参考与训练监督资料，格点误差降低不能替代独立站点验证。',
    '', '现有一阶段与两阶段对照核查',
    'Direct-DL与TandemDA使用相同外部气象资料、候选观测、地形及时空信息，并控制观测划分、分析网络骨干与分支宽度、损失形式及权重、优化和选模规则。两者使用相同HRRR和站点监督资料，但分别相对GFS与订正背景构建新息、残差目标和背景保持约束。Direct-DL的气象分支直接接收25个GFS通道，第二阶段接收第一阶段产生的订正背景。',
    'Direct-DL与第二阶段分析网络分别有18178689、18171009个参数，差约0.042%。完整两阶段系统有36347138个参数，因此完整系统容量并不相等。Direct-DL三个种子实际训练12、11、10轮，第二阶段均为10轮；两阶段还包含正式及四折第一阶段训练。相同优化/早停规则不等于相同总训练量。',
    '因此，正文采用“受控的一阶段—两阶段比较”，具体说明已控制条件；不能写成输入表征、完整系统容量、所有监督目标和总训练预算完全相同，也不能把全部收益单独归因于任务划分。已据此更新主文3.2和5.1，保留备份；原图、字号、表格和公式不变。',
    '', '核查与文件',
    '全部8760个神经网络场文件核对原归档哈希；1460个适配OI场与原归档数组哈希逐一一致。分组加总可还原原来的逐时总体平方误差和样本量，全年总体RMSE及此前归档的总体配对区间也一致。',
    '初次全量运行在CSV观测值的浮点解析检查处停止，差异仅2.84×10⁻¹⁴ K。重跑同时要求原始float32观测完全一致、float64解析差异小于10⁻¹⁰ K；评分仍使用原始观测，未改变误差值、场文件或分组。初次运行记录另行保留。',
    'primary_relief_scores.csv：主分组RMSE、MAE、Bias与种子间标准差。',
    'primary_relief_paired_intervals.csv：主分组的三对方法RMSE差及时间配对区间。',
    'stratified_scores.csv / paired_RMSE_intervals.csv：含TPI辅助组及总体的全部结果。',
    'scores_by_seed.csv：各种子分组结果。',
    'holdout_terrain_metadata.csv / candidate_group_support.csv / station_group_context.csv：站点地形、有效样本与背景信息。',
    'controlled_comparison_audit.csv / actual_training_runs.csv：对照条件和实际训练记录。',
    'PROTOCOL_LOCKED.json：事先固定并经用户确认的统计方案。',
    'full目录保存逐时充分统计量和OI站点预测；脚本、输入哈希与各项QA记录位于同一工作目录。新分组结果先单独保存，尚未加入主文或补充材料表格。',
]
writeback=readj(P.parents[1]/'.review_tmp/terrain_accuracy_20261021/writeback_receipt.json')
lines.extend(['','已修改主文：'+writeback['delivered'],'主文备份：'+writeback['backup'],'完整计算目录：'+str(P)])
report=P/'地形分组精度比较_结果与核查说明.txt'
report.write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
receipt=dict(status='PASS',report=str(report),report_sha256=sha(report),main_writeback=writeback,
             full_QA=readj(P/'full/QA.json'),aggregation_QA=readj(P/'AGGREGATION_QA.json'))
(P/'DELIVERY_RECEIPT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(report)
