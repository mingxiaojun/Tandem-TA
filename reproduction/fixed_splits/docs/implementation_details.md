# Implementation details accompanying the manuscript

This file retains the exact scientific implementation details moved out of the Chinese manuscript and supplement on 2026-10-25. It is a local staging package, not a claim of a public GitHub release. The compact methods, assumptions, selection criteria, losses, uncertainty definitions and results remain in the manuscript/supplement.

No training, inference, resampling estimate or model comparison was rerun for this editorial migration. The original paragraphs below are retained as a precise record; overlapping scientific definitions are intentionally kept here so that removing implementation details from Word does not lose information. Corrected loss and observation-error definitions in the revised supplement take precedence over the pre-revision text where relevant.

The fixed station roles and sampling algorithms are indexed in README.md. Exact diagnostic geometry and numerical execution options are also available as JSON under `config/`.

## Main manuscript source paragraph 76

Exact Figure 7 path coordinates, bearings and Earth radius

z为GLO-30高程，zs为源站双线性插值高程，zr为接收点高程。低、高阻隔的路径阻隔高度分别≤100、≥500 m。两路径端点源距约60 km，源距差≤2 km、相对源高差之差≤100 m，从合格对中选平均源距最接近60 km者。最终低、高阻隔路径由源站（44.8942°N，116.0997°W）出发，初始方位角为173.910696°、189.894109°，沿半径6371.0088 km的大圆每1 km取样至60 km，显示剖面采用双线性插值。

## Supplement source paragraph 3

Architecture implementation options

分支通道为32、64、128、256，融合后为64、128、256、512。残差块含两层3×3卷积、32组归一化及SiLU，dropout=0；瓶颈为8头、8×8窗口注意力及单组归一化。逐通道门控融合后，解码器双线性上采样并连接同层特征（align_corners=False）。FiLM时间向量6维，隐藏宽度max(32,C/2)，C为层通道数，输出层零初始化。

## Supplement source paragraph 5

Filter implementation, numerical thresholds, product filename and mask implementation

格距按111.32 km/°换算，经度方向乘平均纬度余弦。高斯滤波采用归一化核，截断于4倍标准差、域外填0；平滑计数>10⁻⁶时计算平均新息。将平滑计数分别乘以两个方向的离散核权重和，恢复峰值为1的高斯权重和作为支持度，再按主文式（7）衰减。Single15的观测表征含稀疏新息、掩码、距离和15 km场四通道。地形模板为索引半径5的圆形81节点，边界取最近值；梯度模长<10⁻⁸时坡向编码为0。年、日周期为365.2425 d、24 h，年内日序从1起算。RTMA源于noaa-rtma-pds公开档案，文件为rtma2p5.YYYYMMDD/rtma2p5.tHHz.2dvaranl_ndfd.grb2_wexp，读取2 m气温分析。将目标经纬度转换至原生Lambert坐标，以相邻四节点双线性加权；不外推或作高程订正。陆地掩膜由Natural Earth 1:5000万陆地多边形（ne_50m_land）生成，以目标格点中心位于多边形内部为判据，共346174个格点。

## Supplement source paragraph 10

Mixed precision and distributed normalization implementation

AdamW的betas=(0.9,0.95)，梯度范数上限1；余弦调度周期50轮，最低学习率为初值的0.1倍。两阶段有效批量16、12，采用BF16。下游训练至少10轮，连续5轮验证RMSE未改善超过0.001 K则早停，任意严格降低均更新检查点。第二阶段损失按有效记录数跨批次、进程归一化；缺项及无输入处理同主文第3.1—3.2节。

## Supplement source paragraph 24

Move the fixed diagnostic station identifiers to a machine-readable manifest

低起伏源站：USW00023258, USW00023061, USW00023110, USW00000174, USW00023129, USW00023232, USW00023206, USW00023208。

## Supplement source paragraph 25

Move the fixed diagnostic station identifiers to a machine-readable manifest

中起伏源站：USW00000446, USI0000K74V, USW00024029, USW00023050, USW00023183, USW00000119, USW00023162, USW00023169。

## Supplement source paragraph 26

Move the fixed diagnostic station identifiers to a machine-readable manifest

高起伏源站：USW00024021, USI0000KJTC, USW00024119, USW00000160, USW00000452, USW00023066, USW00003195, USW00004135。

## Supplement source paragraph 29

Numeric precision execution flags

扰动及源站等权汇总同主文第3.3节，神经网络采用FP32并关闭TF32，OI相关函数无直接阻隔项。USW00023208无合格配对，均值包含23站，但重采样总体保留原24站。各方法及预设对照结果见表S3。

## Supplement source paragraph 28

Deterministic matching tie order

固定几何时，Fσ对源站新息的导数J为该站高斯权重除以（1＋支持度），核外及支持不足时为0；其他站贡献为Fσ减去源站新息与J之积。五尺度J的最大相对差须≤10%（分母取两值绝对值与0.001的最大值），其他站贡献差须≤0.5 K；剔除两接收点各尺度|J|均<0.001者。J相对差、背景温差、最近输入距离差及其他站贡献差分别除以0.1、0.5 K、5 km、0.5 K后求和，按得分升序一对一贪心匹配；并列按低、高阻隔接收点的网格展平索引排序。

## Supplement source paragraph 30

Bootstrap seed and random-number generation order

时间重采样每次在365 d中抽53个7 d循环块并截至365 d，按抽中次数加权配对、对有支持源站等权平均；源站重采样另从原24站有放回抽24次，在有支持抽样中归一化。两者各5000次，种子20261014先生成时间块再生成源站计数。其余区间口径同主文第3.3节；两类区间不是联合时空区间。

## Supplement source paragraph 43

Exact Figure 8 path endpoints

以下坐标按（°N，°W）记。BISHOP起点为（37.371100，118.358900），路径1、2终点为（37.039093，118.179510）、（37.644668，118.054811）；BAKER起点为（39.011700，114.208900），终点为（38.798026，113.831812）、（38.714241，114.472021）。各路径沿起终点经纬度线性取201点，使用0—40 km的名义距离坐标。

