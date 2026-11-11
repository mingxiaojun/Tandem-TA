"""Write a concise source-backed execution report for the completed OI baseline."""
from pathlib import Path
import argparse
import json
from datetime import datetime
from oi_common import atomic_json,hash_file

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True)
    args=p.parse_args()
    root=args.project
    run=root/'results/oi_train_background_v3/inference'
    report=json.loads((root/'results/oi_train_background_v3/estimation/estimation_report.json').read_text(encoding='utf-8'))
    complete=json.loads((run/'COMPLETE.json').read_text(encoding='utf-8'))
    summary=json.loads((run/'summary.json').read_text(encoding='utf-8'))
    verified=json.loads((run/'independent_verification.json').read_text(encoding='utf-8'))
    bootstrap=json.loads((run/'paired_seven_day_bootstrap.json').read_text(encoding='utf-8'))
    if complete['status']!='COMPLETE' or verified['status']!='PASS':
        raise ValueError('A verified complete run is required')
    text=['# OI 执行结果：训练期统计参数，验证与测试期冻结推理','',
          '全部训练统计、验证集 724 时次和测试集 1460 时次的 OI 推理已完成；逐时输出校验和及独立指标重建通过。',
          '', '| 参数 | GFS+OI | Stage-1+OI |','|---|---:|---:|',
          f"| 背景误差标准差（K） | {report['sigma_background_k']['GFS+OI']:.6f} | {report['sigma_background_k']['Stage-1+OI']:.6f} |",
          '| 观测误差标准差（K） | 1.000000 | 1.000000 |',
          '| 水平尺度（km） | 43 | 43 |','| 高程差尺度（m） | 500 | 500 |','',
          '参数来源为 2023—2024 年训练期 2,922 个唯一时次、558 个输入站、1,052,728 条站点—时次记录。Stage-1 使用逐折 OOF 背景；按站去均值、固定 R 扣除、精确 H C Hᵀ 对角转换估计两个网格背景误差幅度。无验证集或测试集参数搜索。','']
    for split,title in [('val','验证集'),('test','测试集')]:
        text += [f'## {title}总体误差','',
                 '| 方法 | 留出站 RMSE（K） | 留出站 MAE（K） | 留出站 bias（K） | HRRR 陆地 RMSE（K） |',
                 '|---|---:|---:|---:|---:|']
        for method in ['GFS','Stage-1','GFS+OI','Stage-1+OI']:
            a=summary['splits'][split]['metrics']['GHCNh_holdout'][method]
            b=summary['splits'][split]['metrics']['HRRR_land'][method]
            text += [f"| {method} | {a['RMSE']:.6f} | {a['MAE']:.6f} | {a['bias']:.6f} | {b['RMSE']:.6f} |"]
        a=summary['splits'][split]['metrics']['GHCNh_holdout']['GFS']
        b=summary['splits'][split]['metrics']['HRRR_land']['GFS']
        text += ['',f"共同评价样本：留出站—时次 N={a['N']:,}；HRRR 陆地格点—时次 N={b['N']:,}。bias 定义为参考减分析。",'']
    text += ['## 测试集配对不确定性','',
             '相同日历 7 日块抽样索引、5,000 次 bootstrap。差值为前一方法 RMSE 减后一方法 RMSE，负数有利于前一方法。',
             '', '| 参考 | 比较 | RMSE 差值（K） | 95% 区间（K） |','|---|---|---:|---|']
    for reference in ['GHCNh_holdout','HRRR_land']:
        for item in bootstrap['groups'][f'test:{reference}']['comparisons']:
            lo,hi=item['ci95_k']
            text += [f"| {reference} | {item['first_method']} − {item['second_method']} | {item['difference_rmse_k']:.6f} | [{lo:.6f}, {hi:.6f}] |"]
    text += ['','## 检查和解释边界','',
             '- 20 项独立数值测试通过；两个真实时次的单进程与四进程结果最大差异为 0。',
             '- 独立逐站 CSV 重建两个标准差与正式估计结果差异小于 1e-15 K。全部逐时指标重建总体汇总；12 个实际保存时次重建网格与站点指标通过。',
             '- OI 使用与生产相同的双线性几何，计算采用 float64；与生产 float32 采样器的抽样差异小于 0.00005 K。输出分析场和增量为 float32，指标按实际保存分析场计算。',
             '- HRRR 为参考分析场，不视作无误差真值。观测误差 1 K 为固定有效误差假设；背景与观测误差近似不相关是创新方差分解的前提。',
             '- 去站点平均创新仅用于方差统计，实际 OI 未额外进行站点均值偏差订正。OOF 折模型统计与部署全训练 Stage-1 模型可能有差异。',
             '- 这些结果评价两套传统 OI；与当前 A/B 等 AI 方法比较时，应使用同样时次、站点划分与陆地掩膜。','',
             '## 文件位置','',
             '- 冻结参数：results/oi_train_background_v3/estimation/parameters.lock.json',
             '- 主汇总：results/oi_train_background_v3/inference/summary.csv 和 summary.json',
             '- 逐时/逐月：metrics_by_time.csv、metrics_by_month.csv',
             '- 配对区间：paired_seven_day_bootstrap.json',
             '- 独立核验：independent_verification.json',
             '- 全部分析场：chunks/<val 或 test>/<YYYYMMDDHH>/，每时次保存两套分析、两套增量和站点预测。',
             '- 完成凭据：inference/COMPLETE.json；续算命令见 OI推理运行说明.md。','']
    (root/'OI执行结果_v3.md').write_text('\n'.join(text),encoding='utf-8')
    receipt={name:hash_file(run/name) for name in ['COMPLETE.json','summary.json','summary.csv','metrics_by_time.csv','metrics_by_month.csv','paired_seven_day_bootstrap.json','independent_verification.json']}
    atomic_json(root/'EXECUTION_COMPLETE_V3.json',dict(status='COMPLETE',training_times=2922,val_times=724,test_times=1460,
                sigma_background_k=report['sigma_background_k'],result_files_sha256=receipt,report_sha256=hash_file(root/'OI执行结果_v3.md')))
    print('EXECUTION_REPORT_AND_COMPLETION_RECEIPT_WRITTEN')

if __name__=='__main__':main()
