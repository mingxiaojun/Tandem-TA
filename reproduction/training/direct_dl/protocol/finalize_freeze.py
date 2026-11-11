from pathlib import Path
import json,csv,hashlib

ROOT=Path(__file__).resolve().parent
s=json.loads((ROOT/'stations/selection_summary.json').read_text(encoding='utf-8'))
protocol={
 'protocol_id':'grs_holdout20_v1','status':'FROZEN_DESIGN','frozen_date_local':'2026-10-07','timezone':'Asia/Shanghai',
 'training_implementation_status':'PENDING_INTEGRATION_DO_NOT_LAUNCH_LEGACY_MATRIX',
 'user_confirmed':['fixed_station_all_time_holdout','20pct_with_spatial_balance_and_proportional_elevation','physical_K_loss_and_development_station_RMSE_selection','single_seed_then_three_seeds','server_only_training'],
 'station_roles_sha256':s['station_roles_sha256'],'station_selection':s,
 'time_split':{'train':['2023-01-01','2024-12-31'],'validation':['2025-01-01','2025-06-30'],'historical_test':['2025-07-01','2026-06-30'],'counts':{'train':2922,'validation':724,'historical_test':1460}},
 'stage1':{'loss':'original_E1_unchanged','reuse_current_full_and_fourfold_if_provenance_passes':True,'weights_transferred_to_stage2':False,'grid_reference':'HRRR_not_independent_truth'},
 'models':['A_eq','B','D','S','F'],'training_seeds':[2026,2027,2028],'data_seed':20260819,
 'single_scale_candidates_km':[5,15,30,50,100],'single_scale_selection':'seed2026_development_validation_RMSE; ascending_scale_tiebreak; shared_by_S_F_all_seeds',
 'loss_C':{'coordinate_system':'physical_K_after_inverse_normalization','type':'smooth_l1','beta_K':1.0,
           'weights':{'grid':.5,'development_query':.25,'input_grid':.1,'first_grid_difference':.1,'background':.05},
           'gradient_operator':'same_adjacent_grid_first_difference_in_K_not_K_per_km','weight_denominator':'sum_of_configured_weights','empty_term':'finite_zero_without_data_dependent_weight_renormalization',
           'background_sensitivity':{'models':['A_eq','B'],'seeds':[2026],'background_weight':0.,'weight_denominator':.95}},
 'optimizer':{'name':'AdamW','betas':[.9,.95],'lr':.0001,'weight_decay':.00001,'clip_grad_norm':1.,'effective_batch_size':12,'backbone_lr_ratio':1.,'freeze_backbone_epochs':0,
              'scheduler':'0.1+0.9*(1+cos(pi*min(epoch,50)/50))/2'},
 'checkpoint_selection':{'metric':'pooled_development_query_RMSE_K','validation_realization':'r00','validation_coverage_fraction_of_P':1.,'max_epochs':50,'min_epochs':10,'patience':5,'min_delta_K':.001,'automatic_final_test':False},
 'coverage':{'training_realizations_per_time':4,'candidate_pool_fraction_of_development':.70,'training_zero_fraction':.10,'nonzero_training_fractions_of_P':[.25,.5,.75,1.],
             'evaluation_fractions_of_P':[0,.25,.5,.75,1.],'nested_subsets':5,'evaluation_records_fixed':True},
 'uncertainty':{'time_block_days':7,'paired_bootstrap_replicates':5000,'training_seed_results_reported_separately':True,'station_guard_group_resampling':'sensitivity','frozen_stage1_seed_limit_disclosed':True},
 'training_fit_budget':{'main_matrix':15,'additional_single_scale_fits':4,'background_sensitivity':2,'base_total':21,'stage1_refits_if_required':5},
 'required_server_gates':['role_zero_overlap','all_source_alias_screen','common_time_and_input_hashes','train_only_statistics','A_eq_capacity_and_FLOPs_record','physical_loss_check','finite_empty_observation_loss','background_provenance_hash','epoch_end_DDP_aggregation','explicit_final_test_gate'],
 'change_policy':'New protocol version required; never replace frozen station roles in place; disclose any changes after final-test inspection.'}
(ROOT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
readme='''# 重置实验冻结入口

固定112个GHCNh站点ID永久留出，447个开发ID；40个空间分区均覆盖，海拔层配额43、36、30、3。全部时次按固定身份隔离。

- 科学协议：FROZEN_PROTOCOL.md。
- 机器协议：protocol.json。
- 完整角色：stations/station_roles.csv；永久名单：stations/permanent_holdout_20pct.csv。
- 同址和近邻防泄漏目录：stations/regional_catalog_role_guard.csv。
- 分布核查：stations/balance_by_elevation_and_space.csv及station_distribution.pdf。
- 来源、抽样代码、校验和：inputs、freeze_stations.py、FROZEN_MANIFEST.json。

在项目根目录执行 `python reset/grs_holdout20_v1/verify_freeze.py` 检查冻结文件及身份隔离。此检查不训练模型，不验证CUDA或NCCL。

当前状态是名单与设计冻结，训练代码仍待接入新角色限制、A_eq输入、物理尺度C、RMSE选模和最终测试开关。不要使用旧六模型单种子提交脚本启动本轮实验。全部重训及重型推理在服务器完成。

原始观测未拆除或删减。训练入口必须使用开发允许名单；存放在源目录不代表允许进入训练。旧站点合同只作为来源审计保留，旧的逐时次输入/留出身份不适用于本轮。
'''
(ROOT/'README.md').write_text(readme,encoding='utf-8')
# The notebook is a transparent companion to the existing Python workflow.
cells=[{'cell_type':'markdown','metadata':{},'source':['# 冻结站点审计\n','仅复查冻结名单及空间海拔配额，不读取温度或运行模型。']},
 {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':['from pathlib import Path\n','import pandas as pd\n','root = Path.cwd()\n','roles = pd.read_csv(root / "stations/station_roles.csv")\n','assert roles.station_id.is_unique\n','assert roles.role.value_counts().to_dict() == {"development": 447, "permanent_holdout": 112}\n','assert roles.groupby("identity_guard_group").role.nunique().max() == 1\n']},
 {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':['pd.crosstab(roles.elevation_band, roles.role)\n']},
 {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':['space = pd.crosstab(roles.spatial_cell, roles.role)\n','assert len(space) == 40\n','assert (space.permanent_holdout >= 1).all()\n','space\n']}]
(ROOT/'station_audit.ipynb').write_text(json.dumps({'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'nbformat':4,'nbformat_minor':5},ensure_ascii=False,indent=2),encoding='utf-8')
exclude={'FROZEN_MANIFEST.json','verification_report.json'}
files=[]
for p in sorted(ROOT.rglob('*')):
    if p.is_file() and p.name not in exclude and '__pycache__' not in p.parts:
        files.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(ROOT/'FROZEN_MANIFEST.json').write_text(json.dumps({'protocol_id':protocol['protocol_id'],'frozen_date_local':'2026-10-07','files':files},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'protocol':protocol['protocol_id'],'files_hashed':len(files),'station_roles_sha256':s['station_roles_sha256']},ensure_ascii=False))
