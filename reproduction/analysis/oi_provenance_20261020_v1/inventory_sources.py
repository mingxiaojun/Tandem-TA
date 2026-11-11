from pathlib import Path
import subprocess, json, hashlib, collections
root=Path(r'H:\TandemDA_ThreeBranch_4Fold')
out=Path(r'C:\Users\mingx\Documents\ChatGPT\AI资料同化\analysis_outputs\oi_provenance_20261020_v1')
want={'metrics.json','parameters.lock.json','original_oi_config.json','test_coefficients.npz','test_input_membership.csv','oi_plot_statistics.npz','INDEPENDENT_VERIFICATION.json','covariance_receipt.json','field_manifest.csv'}
paths=subprocess.check_output(['rg','--files','--hidden',str(root)], text=True,encoding='utf-8',errors='replace').splitlines()
records=[]; target='19fbd577a96e59cd9607f7d7d7db9c470c102a07faeae9ebd8e9aeed81c6e0f2'
for ss in paths:
 p=Path(ss)
 if p.name not in want: continue
 size=p.stat().st_size
 if p.name=='metrics.json' and size!=540: continue
 if p.name=='field_manifest.csv' and 'legacy_figures' in ss: continue
 rec={'path':ss,'bytes':size}
 if size<15000000:
  rec['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
 records.append(rec)
(out/'candidate_inventory.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'file_count':len(paths),'candidates':len(records),'exact_matches':[r for r in records if r.get('sha256')==target],'other_special':[r for r in records if Path(r['path']).name not in {'metrics.json','field_manifest.csv'}]},ensure_ascii=False,indent=2))
