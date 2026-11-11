from pathlib import Path
import json,hashlib
P=Path(__file__).resolve().parent
root=Path('H:/TandemDA_ThreeBranch_4Fold/reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1')
folders=['B_seed2026','B_seed2027','B_seed2028','S_scale15_seed2026','S_seed2027','S_seed2028']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[]
for folder in folders:
    d=root/folder/'real_c100_r00'
    receipt=json.loads((d/'inference_receipt.json').read_text(encoding='utf-8'))
    complete=json.loads((d/'execution_complete.json').read_text(encoding='utf-8'))
    assert receipt['condition']=='real' and receipt['coverage']==1.0 and receipt['replicate']==0
    assert receipt['maximum_times'] is None and receipt['fields_saved']
    assert receipt['evaluation_roles']=='permanent_holdout' and not receipt['synthetic_fixture']
    assert receipt['training_normalization_reused']
    assert receipt['seed']==int(folder[-4:])
    assert complete['status']=='complete' and complete['analysis_fields']==1460 and complete['station_records']==136290
    assert receipt['role_sha256']==complete['role_sha256']=='e427d77fbd98071c86655aac67dd9ab7ad5d3a36b2770a17a25ff9a50cb611e4'
    assert receipt['checkpoint_sha256']==complete['checkpoint_sha256']
    for file,key in [('station_predictions.csv','station_predictions_sha256'),('field_manifest.csv','field_manifest_sha256'),('metrics.json','metrics_sha256')]:
        assert sha(d/file)==complete[key]
    rows.append(dict(folder=str(d),inference_receipt_sha256=sha(d/'inference_receipt.json'),completion_sha256=sha(d/'execution_complete.json'),receipt=receipt))
out=dict(status='PASS',six_archived_configurations_verified=True,archives_unmodified_since_original_completion=True,rows=rows)
(P/'ARCHIVE_CONTRACT_QA.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: six archived inference contracts and original completion hashes match')
