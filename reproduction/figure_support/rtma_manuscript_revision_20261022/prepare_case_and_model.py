from pathlib import Path
import sys,json,hashlib
import numpy as np
W=Path(__file__).resolve().parent;WS=W.parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(WS/'analysis_outputs/rtma_grid_comparison_20261022_v1'))
import common as c
reader=c.RTMAReader();feat=c.module('case_sample_feature',c.OIPREV/'source_code/reset_features.py')
reports=[]
for kind,t in [('cold','2026021818'),('warm','2025070100')]:
    p=W/f'figures/fig08/inputs/{kind}_plot_data.npz'
    with np.load(p) as z:d={k:z[k] for k in z.files}
    ref,meta=reader.load(t)
    co=feat.coordinates(d['latitude'],d['longitude'],d['path_latitude'].ravel(),d['path_longitude'].ravel())
    d['profile_RTMA_C']=(feat.sample_numpy(ref,co)-273.15).reshape(2,201)
    d['RTMA_full_K']=ref
    np.savez_compressed(p,**d)
    reports.append(dict(case=kind,time=t,reference=meta,profile_RMSE_C={m:np.sqrt(np.mean((d[f'profile_{m}_C']-d['profile_RTMA_C'])**2,axis=1)).tolist() for m in ['Stage1','A','B']}))
c.dump(W/'case_RTMA_audit.json',reports)
sys.path.insert(0,str(c.PROJECT/'reset_local_inference_c100_20261012'))
import frozen_runtime as rt
items=c.read(c.PROJECT/'workbench/paper_figures_20261015_v16/fig06_network_distance/RUN_CONTRACT.json')['models']
import torch
counts={}
for i in [0,3,9]:
    item=items[i];assert rt.sha256(item['checkpoint'])==item['checkpoint_sha256']
    ck=torch.load(item['checkpoint'],map_location='cpu',weights_only=True)
    modules=rt.import_release(item['release']);model=modules['model'].AnalysisModel(**ck['model_spec'])
    model.load_state_dict(ck['model'],strict=True)
    counts[item['name']]=dict(parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),spec=ck['model_spec'],checkpoint_sha256=item['checkpoint_sha256'])
    del model,ck
c.dump(W/'parameter_counts.json',counts)
print(json.dumps(dict(cases=reports,counts=counts),ensure_ascii=False),flush=True)
