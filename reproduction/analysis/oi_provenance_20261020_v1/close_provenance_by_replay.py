from pathlib import Path
import json,hashlib,shutil
base=Path(__file__).resolve().parent;ws=base.parents[1];rundir=ws/'analysis_outputs/oi_full_test_replay_20261020_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
original=base/'RESULTS.json';snapshot=base/'RESULTS_initial_partial_audit.json'
if not snapshot.exists():snapshot.write_bytes(original.read_bytes())
initial=json.loads(snapshot.read_text(encoding='utf-8'));assert initial['whole_issue_closed'] is False
replay=json.loads((rundir/'RESULTS.json').read_text(encoding='utf-8'));assert replay['original_archive_check']['status']=='PASS'
assert all(x['matches_reported_3dp'] for x in replay['table3_fullgrid_reproduction'].values())
closure={'status':'NUMERIC_PROVENANCE_CLOSED_BY_EXACT_REPLAY','original_metrics_file_recovered':False,'original_metrics_expected_sha256':initial['original_missing']['metrics_sha256'],'original_bank_sha256':'68c13ce47fd2b3dfef8620e62ebc2ce43d08d435b966c129cfbc7a7d7305c47f','bank_matches_original_byte_for_byte':True,'whole_test_times':1460,'full_grid_records':546527640,'common_station_records':136290,'common_station_key_sha256':replay['common_station_sample']['common_station_key_sha256'],'archive_agreement':replay['original_archive_check'],'fullgrid_values':replay['original_summary']['HRRR_full_grid'],'reported_3dp_check':replay['table3_fullgrid_reproduction'],'method':'Replayed all 1460 cases with frozen original amplitude, byte-identical original correlation bank, original reset70percent r00 input pool, full float32 production rounding, exact permanent-holdout records; retained per-time signed/absolute/squared errors.','interpretation':'The missing Bias and MAE are independently reproducible and match the manuscript. The original 540-byte metrics.json was not recovered.','replay_results_path':str(rundir/'original_full/RESULTS.json'),'replay_results_sha256':sha(rundir/'original_full/RESULTS.json'),'full_replay_summary_path':str(rundir/'RESULTS.json'),'per_time_statistics_path':replay['original_per_time_file'],'per_time_statistics_sha256':sha(replay['original_per_time_file']),'initial_partial_audit_path':str(snapshot),'initial_partial_audit_sha256':sha(snapshot),'new_training':False,'original_outputs_modified':False}
(base/'PROVENANCE_CLOSURE_REPLAY.json').write_text(json.dumps(closure,ensure_ascii=False,indent=2),encoding='utf-8')
current=json.loads(original.read_text(encoding='utf-8'))
current['initial_audit_status']={'whole_issue_closed':False,'snapshot_path':str(snapshot),'snapshot_sha256':sha(snapshot),'interpretation':'Historical read-only inventory before exact replay was authorized; superseded by closure below.'}
current['latest_status']=closure['status'];current['closure']=closure;current['whole_issue_closed']=True;current['original_metrics_file_recovered']=False
for key in ('Bias_K','MAE_K'):
 current['table3_fullgrid'][key]['initial_status']=initial['table3_fullgrid'][key]['status']
 current['table3_fullgrid'][key]['status']='closed_by_exact_original_configuration_full_test_replay'
 current['table3_fullgrid'][key]['recomputed_full_precision']=closure['fullgrid_values']['bias_K' if key=='Bias_K' else key]
current['table3_fullgrid']['RMSE_K']['status']='closed_by_hash_matched_SSE_and_exact_full_test_replay'
original.write_text(json.dumps(current,ensure_ascii=False,indent=2),encoding='utf-8')
report=base/'核查报告.txt';initial_report=base/'核查报告_initial_partial.txt'
if not initial_report.exists():initial_report.write_bytes(report.read_bytes())
text='OI表3来源最新结论（2026-10-20）\n\n数值来源已通过原配置全测试集精确重放闭合。原540字节metrics.json本身仍未找回，不能称为“原文件恢复”。\n\n全网格（含海洋，374334×1460记录）：Bias=0.05255061671188164 K（0.053），MAE=0.8522346813648658 K（0.852），RMSE=1.168097540646168 K（1.168），均与表3吻合。\n\n证据：1.34GB协方差bank的整个npy哈希逐bit匹配原68c13ce...；训练幅度严格锁定1.7266971575975143 K；全部1460时次的原输入/背景/共同留出记录复用；2190项原归档日/逐时次RMSE核验PASS，最大差2.22e-16 K；共同136290个time|stationID键的哈希80fa5566...和逐时次记录数均匹配原Fig09契约。\n\n初始partial核查原样保留在RESULTS_initial_partial_audit.json和核查报告_initial_partial.txt。最新机器可读结论见RESULTS.json的latest_status、closure，以及PROVENANCE_CLOSURE_REPLAY.json。每时次记录数、带符号误差和、绝对误差和、SSE已独立保存。\n'
report.write_text(text,encoding='utf-8')
print(json.dumps({'latest_status':current['latest_status'],'whole_issue_closed':True,'original_file_recovered':False,'closure_file':str(base/'PROVENANCE_CLOSURE_REPLAY.json')},ensure_ascii=False))
