"""Write a short result note only after full computation and verification pass."""
from common import *
from datetime import datetime


def main():
    result = read(ROOT / 'RESULTS.json')
    verification = read(ROOT / 'FINAL_VERIFICATION.json')
    assert result['status'] == 'complete' and verification['status'] == 'PASS'
    rows = result['metrics']
    paired = result['paired_RMSE']
    names = ['Single15', 'FiveScale', 'Direct-DL', 'Stage1+OI']
    index = {(r['coverage_percent'], r['model']): r for r in rows}
    single_pairs = [p for p in paired if p['left'] == 'Single15']
    assert len(single_pairs) == 12 and all(p['CI95_high_K'] < 0 for p in single_pairs)
    scale_gains = [-p['difference_K'] for p in single_pairs if p['right'] == 'FiveScale']
    oi_gains = [-p['difference_K'] for p in single_pairs if p['right'] == 'Stage1+OI']
    references = {r['reference']: r for r in result['reference_context']}
    lines = [
        'RTMA格点比较结果与计算说明',
        '生成时间：' + datetime.now().isoformat(timespec='seconds'),
        '',
        '一、比较范围',
        '沿用重置版模型及原有GHCNh输入池，比较25%、50%、75%、100%四档覆盖度。'
        '覆盖度相对于原固定输入池定义，不等于全部候选输入站的直接百分比。'
        '前三档各复用原5组嵌套输入子集，100%覆盖度仅有1组。',
        'Single15、五尺度配置（表中FiveScale）和Direct-DL各使用2026、2027、2028三个种子的原预测；'
        'Stage1+OI为确定性方法，每个输入子集计算一次。'
        'OI沿用验证集选定的水平尺度100 km、高程尺度500 m、有效观测误差参数1.5 K及原背景误差幅度，未针对RTMA重新调参。',
        '测试范围为2025年7月1日00 UTC至2026年6月30日18 UTC，共1460个时次、346174个固定陆地格点。'
        f"每个实际配置使用相同的{result['grid_time_pairs_per_configuration']}个格点—时次配对。",
        '',
        '二、RMSE汇总（K）',
        'Coverage (%)\tSingle15\tFiveScale\tDirect-DL\tStage1+OI',
    ]
    assert result['grid_time_pairs_per_configuration'] == 346174 * 1460
    for cov in [25, 50, 75, 100]:
        lines.append(str(cov) + '\t' + '\t'.join(f"{index[(cov, n)]['RMSE_K']:.4f}" for n in names))
    lines += ['', '表中的数值为每个种子/子集先计算全年总体RMSE，再等权平均。'
              '未对多个模型输出先求平均再评价；格点未作面积加权。'
              'MAE、偏差、各方法区间及种子和子集离散度见RTMA_grid_scores.csv。',
              f"Single15在四档覆盖度下的RMSE和MAE均最低。相对五尺度，RMSE降低{min(scale_gains):.4f}—{max(scale_gains):.4f} K；"
              f"相对Stage1+OI，降低{min(oi_gains):.4f}—{max(oi_gains):.4f} K。"
              'Single15相对另外三种方法的12项RMSE配对区间均未跨0，但与五尺度的实际差别很小。'
              'Single15的绝对偏差并非各覆盖度均最小，不宜将RMSE结果概括为所有指标均最优。',
              '', '三、主要配对差值（K）',
              'Coverage (%)\tComparison\tRMSE difference\t95% interval']
    for cov in [25, 50, 75, 100]:
        for right in ['FiveScale', 'Direct-DL', 'Stage1+OI']:
            p = next(p for p in paired if p['coverage_percent'] == cov
                     and p['left'] == 'Single15' and p['right'] == right)
            lines.append(f"{cov}\tSingle15 - {right}\t{p['difference_K']:.4f}\t"
                         f"[{p['CI95_low_K']:.4f}, {p['CI95_high_K']:.4f}]")
    lines += ['', '差值为左侧方法减右侧方法，负值表示左侧RMSE较低。'
              '采用共同的7日循环时间块，重采样2000次，分别报告各项比较的95%百分位区间；'
              '未作多重比较校正。区间反映固定模型和固定输入子集条件下的时间抽样不确定性，'
              '不把三个种子视为独立观测，也不把格点当成空间独立样本。',
              '', '四、数据处理与核查',
              'RTMA的2 m气温在其原生Lambert正形圆锥投影坐标中作四点双线性插值，'
              '转到原534×701目标网格；未进行外推填值或额外高程订正。'
              '原陆地掩膜上的所有1460个时次均有效，因此共同陆地格点数保持346174。',
              '先通过跨季节12个时次的小批量核查，再计算完整测试集；小批量与完整计算对应记录逐位一致。'
              '共复用210240幅神经网络预测，按冻结参数复算23360幅OI分析场。'
              '逐幅核对了原HRRR误差统计，原文件哈希或既有哈希样本也已核对。'
              '配对区间另用显式日期重复抽样和标量求和核查。',
              '', '五、解释范围',
              f"同样样本下，HRRR相对RTMA的RMSE为{references['HRRR']['RMSE_K']:.4f} K，"
              f"Stage1相对RTMA的RMSE为{references['Stage1']['RMSE_K']:.4f} K。"
              'HRRR的这一数值低于本轮四种方法的相应结果。因此，本轮结果支持Single15相对所列比较方法更接近RTMA，'
              '不能写成模型精度超过HRRR。',
              '此处衡量各方法与RTMA分析场的一致程度。RTMA未用于这些模型的训练监督或选模，'
              '但它仍是同化分析产品，不能视为无误差真值。'
              'NCEP对CONUS RTMA的说明列出HRRR和NAM来源的背景，因此也不能宣称它与HRRR完全独立。'
              'RTMA与本研究站点的具体观测重叠尚未逐条核对；留出站检验仍须单独保留。',
              '官方说明：https://emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/rtma.php',
              '现有OI参数在原候选范围内选定，其中水平尺度与有效观测误差参数位于搜索上边界；'
              '本轮冻结这些参数，结果不等于与所有可能OI配置的比较。',
              '', '六、15 km平滑新息场消融',
              '若最终以Single15作为主配置，建议将这一消融作为后续有针对性的验证：'
              '保留稀疏新息、站点掩膜、距离信息和原第一阶段，仅去掉15 km平滑新息场并重新训练第二阶段。'
              '该试验检验同一批观测的空间表示作用；仅在推理阶段置零不能替代训练消融。'
              '本轮未启动此试验，完整设计建议单列于15km平滑新息场消融_建议.md。',
              '', '七、输出与保留',
              'RTMA_grid_scores.csv：四档覆盖度、四种方法的RMSE/MAE/偏差及区间。',
              'RTMA_grid_scores_by_seed_and_subset.csv：160个实际配置的逐种子/子集结果。',
              'RTMA_paired_RMSE_intervals.csv：每档覆盖度全部6组方法配对，合计24项。',
              'RTMA_paired_all_metrics_intervals.csv：RMSE、MAE、偏差的全部配对。',
              'RTMA_reference_context.csv：同样样本下HRRR和Stage1与RTMA的差异，仅作参考背景。',
              'PROTOCOL_LOCKED.json、INTERPOLATION_QA.json、full/QA.json、FINAL_VERIFICATION.json：协议与核查记录。',
              '原模型、原结果和论文均未修改。', '']
    path = ROOT / 'RTMA格点比较_结果说明.txt'
    path.write_text('\n'.join(lines), encoding='utf-8-sig')
    dump(ROOT / 'REPORT_RECEIPT.json', dict(status='complete', path=str(path), sha256=sha(path),
                                         result_sha256=sha(ROOT/'RESULTS.json'),
                                         verification_sha256=sha(ROOT/'FINAL_VERIFICATION.json')))
    print(json.dumps(dict(path=str(path)), ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
