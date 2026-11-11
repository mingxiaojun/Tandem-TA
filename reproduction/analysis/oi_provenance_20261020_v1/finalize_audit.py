from pathlib import Path
import json, hashlib, shutil, csv, datetime
import numpy as np
out=Path(__file__).resolve().parent
src=Path(r'H:\TandemDA_ThreeBranch_4Fold\workbench\paper_figures_20261015_v16')
refs={
 'fig04_accuracy/annual_metrics_current.csv':'2f6e2475ae3455e061ed20a39830c070a417baa0b2facbcd1971ff2a7d26a085',
 'fig04_accuracy/daily_bootstrap_statistics.npz':'8888c012eeec490fc0e380b0d7ff1d7630a65f53acb11461e5503bcb367fd5b6',
 'figure04_oi_source_manifest.json':None,
 'fig04_accuracy/figure_metadata.json':None,
 'provenance_figure09/oi/RUN_CONTRACT.json':None,
 'provenance_figure09/oi/OI_COMPLETE.json':None,
}
manifest=[]
for name,expected in refs.items():
 p=src/name; data=p.read_bytes(); actual=hashlib.sha256(data).hexdigest()
 if expected: assert actual==expected,(name,actual)
 target=out/'sources'/name; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(data)
 manifest.append({'source_path':str(p),'archived_path':str(target),'bytes':len(data),'sha256':actual,'expected_sha256':expected,'expected_hash_match':None if expected is None else actual==expected})
a=np.load(src/'fig04_accuracy/daily_bootstrap_statistics.npz',allow_pickle=False)
rows=[]; annual={}
for di,domain in enumerate(['GHCNh_permanent_holdout','HRRR_full_grid']):
 s=a['daily_oi_sse_k2'][di].sum(0); n=a['daily_oi_count'][di].sum(0)
 annual[domain]={'SSE_K2':float(s.sum()),'records':int(n.sum()),'RMSE_K':float(np.sqrt(s.sum()/n.sum()))}
 for ti,date in enumerate(a['dates']): rows.append({'date':str(date),'domain':domain,'SSE_K2':float(s[ti]),'records':int(n[ti]),'RMSE_K':float(np.sqrt(s[ti]/n[ti]))})
with (out/'OI_daily_full_domain_sufficient_statistics.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
assert annual['HRRR_full_grid']['records']==374334*1460
assert abs(annual['HRRR_full_grid']['RMSE_K']-1.168097540646168)<1e-12
assert abs(annual['GHCNh_permanent_holdout']['RMSE_K']-1.840124946504235)<1e-12
inventory=json.loads((out/'candidate_inventory.json').read_text(encoding='utf-8'))
result={
 'schema':'OI_table3_provenance_audit_v1','created_local_date':'2026-10-20','read_only_source_audit':True,
 'scope':'Stage1+OI c100_r00, full 374334-cell grid including ocean, 1460 test times',
 'parameter_identity':{'sigma_background_K':1.7266971575975143,'sigma_observation_K':1.0,'Lh_km':43,'Lz_m':500,'parameter_lock_sha256':'b17efd5b118ae0c5176810c303a546478e3d83caf111ce67c5925cb2bf4461c1','old_sigma_background_K_not_usable':1.7183888},
 'table3_fullgrid':{'RMSE_K':{'reported_3dp':1.168,'status':'closed_from_original_hash_matched_daily_SSE_and_counts','recomputed_full_precision':annual['HRRR_full_grid']['RMSE_K']},'Bias_K':{'reported_3dp':0.053,'status':'not_closed_original_signed_errors_absent'},'MAE_K':{'reported_3dp':0.852,'status':'not_closed_original_absolute_errors_absent'}},
 'whole_issue_closed':False,
 'annual_reconstructed':annual,
 'reconstructed_daily_statistics':'OI_daily_full_domain_sufficient_statistics.csv',
 'source_files':manifest,
 'original_missing':{'metrics_path':r'C:\Users\admin\Documents\ChatGPT\AI地面站点资料同化\oi_reset_c100_20261013_stage1\Stage-1+OI\real_c100_r00\metrics.json','metrics_bytes':540,'metrics_sha256':'19fbd577a96e59cd9607f7d7d7db9c470c102a07faeae9ebd8e9aeed81c6e0f2','field_manifest_sha256':'6c65c4c9b90777faa9ef9c774fa513653a2e41d080d5f697672924abcce78cfc','user_admin_directory_exists':False,'standalone_file_inventory_H_project_count':561511,'standalone_metrics_with_expected_size_found':False,'matching_field_manifest_found':False},
 'available_sufficient_statistics':['daily SSE per elevation bin','daily counts per elevation bin','monthly RMSE and counts','annual RMSE per grid cell or paired RMSE maps'],
 'unrecoverable_from_existing_sufficient_statistics':['sum of signed errors','sum of absolute errors'],
 'minimal_closure_paths':[
  {'preferred':True,'action':'Recover original 540-byte metrics.json from source machine or its verified backup; confirm exact SHA256; archive JSON plus contract and lock.','new_model_or_OI_run':False},
  {'preferred':False,'action':'Recover all 1460 original c100 analysis fields plus original manifest; verify original field hashes, target fields and order; recompute signed/absolute/squared error sums over each complete grid.','new_model_or_OI_run':False},
  {'preferred':False,'action':'If original fields cannot be recovered, replay only c100 Stage1+OI with frozen production H, exact input memberships, corrected background and lock; compute metrics and compare station/full-grid RMSE and any retained field hashes. Clearly label reproduced result rather than recovered original.','new_model_or_OI_run':True,'not_executed_in_this_audit':True}
 ],
 'recompute_formulas':{'per_time':'e = original_analysis - HRRR; n_t = finite paired cell count; S_t=sum(e); A_t=sum(abs(e)); Q_t=sum(e**2)','annual':'Bias=sum(S_t)/sum(n_t); MAE=sum(A_t)/sum(n_t); RMSE=sqrt(sum(Q_t)/sum(n_t))','daily':'Sum all 4 UTC cycles within date; preserve per-time and per-day Q,n for paired bootstrap','guards':['1460 exact test valid_times','534x701 full grid','546527640 total records','no land-only substitution','fixed parameter lock and geometry/input identities','do not use test samples for tuning']},
 'not_run':['No neural inference or training','No new OI solve','No manuscript mutation','No source result overwrite'],
 'memory_used':['C:/Users/mingx/.codex/memories/MEMORY.md lines 259 and 274 for provenance and test-tuning constraints']
}
(out/'RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
report=f'''OI表3数值来源核查（2026-10-20）\n\n结论：未完全闭合。RMSE已由当前图4原始充分统计独立复算闭合；Bias与MAE仍缺原始带符号/绝对误差统计。不能把保留的三位小数改记为“已核实”。\n\n已核实范围：Stage1+OI，c100_r00，1460测试时次，534×701完整格点（含海洋），共546527640记录；sigma_b=1.7266971575975143 K，sigma_o=1 K，43 km与500 m。不得用sigma_b=1.7183888 K的旧OI运行替代。\n\nRMSE：图4daily_bootstrap_statistics.npz的SHA256=8888c012eeec490fc0e380b0d7ff1d7630a65f53acb11461e5503bcb367fd5b6，annual_metrics_current.csv的SHA256=2f6e2475ae3455e061ed20a39830c070a417baa0b2facbcd1971ff2a7d26a085，均与图4源元数据完全匹配。汇总逐日、六高程组SSE与记录数得到全网格RMSE={annual['HRRR_full_grid']['RMSE_K']:.15f} K；永久留出站RMSE={annual['GHCNh_permanent_holdout']['RMSE_K']:.15f} K（136290记录），与归档年指标一致。已导出365日×2对象的SSE与n供配对区间使用。\n\n未闭合：原metrics.json（540字节，期望SHA256=19fbd577a96e59cd9607f7d7d7db9c470c102a07faeae9ebd8e9aeed81c6e0f2）指向旧机器C:/Users/admin目录，本机该目录不存在。对H项目561511个独立文件路径定向核查，未找到该大小metrics.json或原c100场清单哈希；现有input_coverage/OI目录只有15个低覆盖输出。图4当前npz只存SSE/count、月RMSE和空间RMSE，不存sum(e)或sum(abs(e))；因此不能从RMSE数学恢复Bias=0.053 K和MAE=0.852 K。\n\n优先补齐方式：找回原metrics.json并核哈希。其次找回原c100预测场，核原场清单与哈希后重统计。若均不能恢复，只能以原冻结背景、输入、H算子、协方差与锁定参数复现c100 OI，重新统计全网格S、A、Q和n，并明确这是复算结果而非找回原文件。本次按分工未执行新增OI。\n\n原始结果、论文和交接总文件均未修改。完整机器可读证据见RESULTS.json，来源小文件归档在sources。\n'''
(out/'核查报告.txt').write_text(report,encoding='utf-8')
print(json.dumps({'status':'partial_source_closure','annual':annual,'result_file':str(out/'RESULTS.json')},ensure_ascii=False,indent=2))
