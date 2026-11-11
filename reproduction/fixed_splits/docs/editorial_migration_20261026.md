# Execution details retained after the 2026-10-26 concision revision

This locally staged companion has not been published. No training, inference, OI search, bootstrap estimate, or model comparison was rerun for this editorial update.

The scientific diagnostic definitions, month/UTC coverage, perturbation amplitude, sample counts, matching criteria and uncertainty methods remain in the manuscript and supplement. Exact day anchors, tie rules, path step and random seed are indexed below.

- `config/diagnostic_geometry.json`: prespecified day-8/day-23 selection, earlier-on-tie rule, seven-day separation, Figure 7 great-circle sampling every 1 km to 60 km, fixed bearings and coordinates.
- `config/resampling.json`: the existing primary-comparison seed 2026101409, 2000 paired replicates, seven-day circular blocks and scoring order; multisource diagnostics remain separately identified.

## Exact source passages retained for traceability

### main source paragraph 70

上标正、负表示两次推理，g的单位为K/K。各月、UTC时次先选距8日最近记录，再在至少间隔7 d的记录中选距23日最近者，并列取较早值，共72个合格时次（2025年7月至2026年3月）。源站、时次和路径均预先确定。

Retained information destination: Companion config/diagnostic_geometry.json and docs/editorial_migration_20261026.md retain exact day-8/day-23 selection and earlier-on-tie rules.

### main source paragraph 73

z为GLO-30高程，zs为源站双线性插值高程，zr为接收点高程。低、高阻隔的路径阻隔高度分别≤100、≥500 m。两路径端点源距约60 km，源距差≤2 km、相对源高差之差≤100 m，从合格对中选平均源距最接近60 km者。路径沿大圆每1 km取样至60 km，显示剖面采用双线性插值；固定坐标与方位角见配套复现材料。

Retained information destination: Companion config/diagnostic_geometry.json retains the great-circle 1 km sampling to 60 km, fixed bearings, coordinates, and bilinear display.

### main source paragraph 80

主要方法、覆盖度及新增来源比较重采样2000次（种子2026101409）；总体与覆盖度配对区间见补充表S1，起伏度分组见表S2，新增来源见表S4。方向差在共同合格时次上配对比较，图6、图7次数见图注。多源站另作5000次时间块及源站重采样。区间均以冻结模型及既定输入为条件，未作多重比较调整。

Retained information destination: Companion config/resampling.json retains seed 2026101409 for the primary 2000-replicate comparisons; 5000-replicate terrain diagnostics remain distinct.

### supp source paragraph 60

响应计算前，按局地起伏度[0,100)、[100,600)、≥600 m各预选8站，兼顾地理覆盖、输入可用性及几何支撑；与精度分组阈值不同。候选须具备全部96个时次及至少100个接收点。每月、各UTC时次（00、06、12、18）按主文第3.3节距8日、23日最近且相隔至少7 d的规则选时。固定源站名单见配套复现材料。

Retained information destination: Companion time-selection configuration now owns exact anchor dates; sample count, UTC strata, source selection and separation remain here.

### supp source paragraph 70

Note: Single15 minus comparator; point estimate [paired 95% confidence interval (CI)]. All comparisons use the same times and records. Each neural seed and input subset is scored separately, then averaged; OI is deterministic. CIs use 2,000 paired 7-day circular date-block replicates (seed 2026101409), conditional on frozen models and subsets; no multiple-comparison adjustment.

Retained information destination: Main 3.3 retains scientific uncertainty settings; companion config/resampling.json owns exact random seed.

