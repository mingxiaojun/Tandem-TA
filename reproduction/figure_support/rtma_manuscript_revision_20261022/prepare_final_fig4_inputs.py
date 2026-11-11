from pathlib import Path
import json,shutil,hashlib
R=Path(__file__).resolve().parent
D=R.parents[1]/'analysis_outputs/rtma_paper_diagnostics_20261022_v1'
q=json.loads((D/'FINAL_VERIFICATION.json').read_text());assert q['status']=='PASS'
O=R/'fig4_inputs';O.mkdir(exist_ok=True)
for name in ['figure04_data.npz','boxplot_data.npz']:
    shutil.copy2(R/'figures/fig04'/name,O/name)
for a,b in [('relief_scores.csv','relief_four_methods.csv'),('relief_paired.csv','relief_paired_intervals.csv')]:
    shutil.copy2(D/a,O/b)
(O/'AGGREGATION_QA.json').write_text(json.dumps(q,indent=2),encoding='utf-8')
v=json.loads((D/'PAPER_RESULTS.json').read_text(encoding='utf-8'))
(O/'figure04_numeric_summary.json').write_text(json.dumps({k:v[k] for k in ['spatial','monthly_differences','relief_pairs']},ensure_ascii=False,indent=2),encoding='utf-8')
print('Prepared verified Figure 4 inputs.')
