from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
ws=base.parents[1]
peer=ws/'analysis_outputs/oi_adaptation_20261020_v1'
bank=ws/'analysis_outputs/oi_full_test_replay_20261020_v1/bank_Lh43_Lz500/BANK_RECEIPT.json'
r=json.loads(bank.read_text(encoding='utf-8'));assert r['original_bank_hash_matches']
checks=json.loads((peer/'real_query_acceleration_checks.json').read_text(encoding='utf-8'));assert checks['status']=='PASS' and checks['corner_covariance_max_difference']==0
train=json.loads((peer/'training_calibration_receipt.json').read_text(encoding='utf-8'));assert train['sigma_background_K']==1.7266971575975143
files=[bank,peer/'real_query_acceleration_checks.json',peer/'training_calibration_receipt.json',peer/'exact_query_operator.py']
res={'status':'PASS_ORIGINAL_FLOAT32_EMBEDDING_IDENTITY_AND_REAL_QUERY_CHECKS','prior_report_scope':'Earlier small synthetic review used float64 terrain and established mathematics, not original float32 terrain division identity. Preserve that historical report without interpreting it as original-source byte verification.','dtype_correction':'Original float32 elevation is divided by Lz before column_stack promotes values. New reference_embedding and projected_corner_bank_scaled retain this.','full_374334_by_447_bank_original_sha256':r['bank_sha256'],'full_bank_matches_original_byte_for_byte':True,'training_sigma_reproduced_exactly_K':train['sigma_background_K'],'real_validation_corner_bank_vs_full_bank_max_difference':0.0,'real_validation_query_residual_max_difference_K':max(c['query_error_max_K'] for c in checks['query_checks']),'real_network_vs_production_rounding_max_K':max(c['network_vs_production_rounding_max_K'] for c in checks['query_checks']),'source_receipts':[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files],'interpretation':'Real full-bank source identity and query acceleration verified; floating-point scoring conventions remain separately named.'}
(base/'OI_OPERATOR_REVIEW_F32_ADDENDUM.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(res,ensure_ascii=False,indent=2))
