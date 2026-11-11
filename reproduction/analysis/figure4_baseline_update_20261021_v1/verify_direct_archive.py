from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
A=Path('H:/TandemDA_ThreeBranch_4Fold/reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1')
role='e427d77fbd98071c86655aac67dd9ab7ad5d3a36b2770a17a25ff9a50cb611e4'
out=[]
for seed in [2026,2027,2028]:
 p=A/f'A_std_seed{seed}/real_c100_r00';rec=json.loads((p/'inference_receipt.json').read_text())
 assert rec['experiment']=='A_std' and rec['seed']==seed and rec['role_sha256']==role
 assert rec['coverage']==1 and rec['replicate']==0 and rec['condition']=='real'
 assert rec['maximum_times'] is None and rec['evaluation_roles']=='permanent_holdout'
 assert not rec['synthetic_fixture'] and rec['training_normalization_reused']
 comp=json.loads((p/'execution_complete.json').read_text())
 assert comp['status']=='complete' and comp['analysis_fields']==1460 and comp['station_records']==136290
 for f in ['station_predictions','field_manifest']:
  assert comp[f+'_sha256']==hashlib.sha256((p/(f+'.csv')).read_bytes()).hexdigest()
 out.append({'folder':str(p),'receipt':rec,'completion':comp,'receipt_sha256':hashlib.sha256((p/'inference_receipt.json').read_bytes()).hexdigest()})
result={'status':'PASS','same_role_file_as_TandemDA_and_Single15':True,'same_full_coverage_condition':True,'rows':out}
(R/'DIRECT_ARCHIVE_CONTRACT_QA.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('Direct-DL three-seed archive roles and conditions: PASS')
