from pathlib import Path
import json,csv,hashlib
p=Path(__file__).resolve().parent
r=json.loads((p/'RESULTS.json').read_text(encoding='utf-8'))
assert r['status']=='original_and_adapted_complete'
lines=['OI原配置来源闭合与参数适配测试（2026-10-20）','',
'原配置与验证选定配置均已完成1460个测试时次。原模型、原OI结果、原图和Word未修改。',
'原配置严格使用43 km、500 m、观测误差标准差1 K及背景标准差1.7266971575975143 K。',
'适配配置在100个预先确定组合中仅按724个验证时次的候选输入站query RMSE选定：100 km、500 m、观测误差标准差1.5 K、训练OOF重估背景标准差1.3118487202247353 K。',
'选定参数与seal先封存，之后才开始本次测试；未根据测试结果改变参数或搜索网格。Lh和观测误差参数位于搜索上边界，不能称为全局最优或仪器误差估计。','',
'全年测试RMSE（K）：','Population | Original OI | Adapted OI']
for pop in ('GHCNh_holdout','HRRR_full_grid','HRRR_land'):
 lines.append(f"{pop} | {r['original_summary'][pop]['RMSE_K']:.9f} | {r['tuned_summary'][pop]['RMSE_K']:.9f}")
lines+=['','原表3全网格Bias=0.05255061671188164 K（0.053），MAE=0.8522346813648658 K（0.852），RMSE=1.168097540646168 K（1.168），均与论文相符。',
'原540字节metrics.json仍未找回。数值来源通过原bank逐bit哈希匹配及全部原测试SSE重放闭合，不能把此过程称为“原文件恢复”。',
'原bank整个npy的SHA256=68c13ce47fd2b3dfef8620e62ebc2ce43d08d435b966c129cfbc7a7d7305c47f。',
'全部2190项原日/逐时次RMSE核验PASS，最大差2.22e-16 K。',
'共同136290个time|stationID键SHA=80fa5566ce5f18644e66ce3b570a15f836022511804601f08c3e398d5993f2fd，与原Fig09契约一致；1460个时次的留出记录数逐值一致。',
'完整格点374334（含海洋），全年546527640记录；陆地346174，全年505414040记录。永久留出站固定112个、有效111个，共136290记录。',
'误差方向统一为分析值减站点观测/HRRR参考。HRRR是格点参考，不视为真值。','',
'主要数据：RESULTS.json包含original_summary、tuned_summary、原/新参数和充分统计路径；每套original_full、adapted_full的per_time_sufficient_statistics.csv各4380行，字段time,configuration,population,records,signed_error_sum_K,absolute_error_sum_K,sse_K2。日汇总在per_day_sufficient_statistics.csv。',
'每时次来源文件及哈希、输入ID清单和输入集合哈希见对应source_manifest.json；不保存全格点预测场。',
'数值实现：原球面弦长/网格高程高斯协方差，原四角双线性H，精确全局CH^T与HCH^T，全体实际输入观测Cholesky解，不截断邻域、不加jitter、不作递减率订正。最终输出先float32(BG_float64+delta_float64)，再按原float32站点双线性采样。',
'资源：两套完整测试均为CPU，数值库环境限2线程。原配置345.3秒，适配175.3秒；各自观察到工作集约1.65 GB，Private约0.29 GB（原配置首次跨H盘读取较慢，不用此运行时间对算法做速度比较）。',
'统计解释：适配OI的站点RMSE点估计略低于TandemDA三种子均值，格点RMSE仍较高；配对区间由主代理用同一2000次7日循环块权重计算后再定结论。']
(p/'结果与复现说明.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
files={}
for folder in ('original_full','adapted_full'):
 for name in ('RESULTS.json','per_time_sufficient_statistics.csv','per_day_sufficient_statistics.csv','source_manifest.json','analysis_field_hashes.json'):
  fp=p/folder/name;h=hashlib.sha256(fp.read_bytes()).hexdigest();files[f'{folder}/{name}']={'sha256':h,'bytes':fp.stat().st_size}
for name in ('RESULTS.json','selected_parameters.json','selection_seal.json','COMMON_STATION_KEY_CHECK.json','run_frozen_oi_test.py','build_exact_bank.py'):
 fp=p/name;files[name]={'sha256':hashlib.sha256(fp.read_bytes()).hexdigest(),'bytes':fp.stat().st_size}
(p/'FINAL_RESULT.json').write_text(json.dumps({'status':'COMPLETE','both_configurations_full_test_complete':True,'results_path':str(p/'RESULTS.json'),'common_station_key_sha256':r['common_station_sample']['common_station_key_sha256'],'original_metrics_file_recovered':False,'original_numeric_provenance_closed':True,'selection_locked_before_adapted_test':True,'source_outputs_modified':False,'artifacts':files},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':'COMPLETE','final_result':str(p/'FINAL_RESULT.json')},ensure_ascii=False))
