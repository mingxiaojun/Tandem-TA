import importlib.util, sys, json, io
from pathlib import Path
import numpy as np
ROOT=Path(r'H:\Single15_SNOTEL_20261025\全年评价_20261025_v1')
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'运行记录'))
from verify_and_summarize import moment,sha
from common import Assets
assets=Assets(); cases=0; largest=0.0
for t in ['2025070100','2025080100']:
    data=assets.prepare(t)
    rec=json.loads((ROOT/'full/chunks'/f'{t}.json').read_text(encoding='utf-8'))
    with np.load(ROOT/'full/chunks'/f'{t}.npz') as f: z={k:f[k] for k in f.files}
    for row in rec['fields']:
        p=Path(row['path']);assert sha(p)==row['sha256'];a=np.load(p,allow_pickle=False)
        gp=assets.m['features'].sample_numpy(a,data['gcoords']);sp=assets.m['features'].sample_numpy(a,assets.scoords)
        k=[2026,2027,2028].index(row['seed']);s=['GHCNh-only','SNOTEL-only','Joint','SNOTEL-zero'].index(row['scheme'])
        np.testing.assert_array_equal(gp,z['ghcnh_prediction_k'][k,s]);np.testing.assert_array_equal(sp,z['snotel_prediction_k'][k,s])
        calc=np.stack([moment(gp,z['ghcnh_observed_k']),moment(sp[data['svalid']],data['sobs'][data['svalid']]),moment(a[assets.land],data['rtma'][assets.land])])
        np.testing.assert_allclose(calc,z['moments'][k,s],rtol=1e-12,atol=1e-6)
        largest=max(largest,float(abs(calc-z['moments'][k,s]).max()));cases+=1
report=dict(status='PASS',scope='Audit implementation precheck on two completed real times; no new model inference',times_UTC=['2025070100','2025080100'],field_cases=cases,max_moment_gap=largest)
(ROOT/'运行记录/POSTRUN_AUDIT_PRECHECK.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))