"""Check sealed selected OI query acceleration on validation times only."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
import hashlib,json
from pathlib import Path
import numpy as np
from exact_query_operator import reference_embedding,projected_corner_bank_scaled,global_coefficients,query_scores,reset_sample_four

r=Path(__file__).resolve().parent
s=json.loads((r/'selected_parameters.json').read_text(encoding='utf-8'))
seal=json.loads((r/'selection_seal.json').read_text(encoding='utf-8'))
assert hashlib.sha256((r/'selected_parameters.json').read_bytes()).hexdigest()==seal['selected_parameters_sha256']
assert s['test_used_for_selection'] is False
with np.load(r/'geometry_compact.npz') as z:idx=z['stencil_indices'];w=z['stencil_weights']
with np.load(r/'original_grid.npz') as z:yy,xx=np.meshgrid(z['latitude'],z['longitude'],indexing='ij');h=z['elevation_m']
grid=reference_embedding(yy.ravel(),xx.ravel(),h.ravel(),s['horizontal_scale_km'],s['vertical_scale_m'])
bank,corr,corners,corner_rows=projected_corner_bank_scaled(grid,idx,w)
p=r.parent/'oi_full_test_replay_20261020_v1/bank_Lh100_Lz500/grid_station_correlation.npy'
full=np.load(p,mmap_mode='r');assert full.shape==(374334,447)
covdiff=float(abs(bank-full[corners]).max());assert covdiff==0.
cases=[];coeff=[]
for t in ('2025011500','2025031512','2025061500'):
    with np.load(r/'compact_val'/f'{t}.npz') as z:c={k:z[k] for k in z.files}
    cf,res=global_coefficients(corr,c['active'],c['input_innovation_K'],s['background_variance_K2'],s['sigma_observation_K'])
    cases.append((t,c,res));coeff.append(cf)
native=(full@np.stack(coeff,axis=1)).astype(np.float32);checks=[]
for j,(t,c,res) in enumerate(cases):
    ne,pe=query_scores(bank,coeff[j],corner_rows,c['query'],c['query_wx'],c['query_wy'],c['query_bg_corners_K'],c['query_observations_K'])
    target=(c['query_observations_K']-reset_sample_four(c['query_bg_corners_K'],c['query_wx'],c['query_wy'])).astype(np.float32)
    expected=(reset_sample_four(native[idx[c['query']],j],c['query_wx'],c['query_wy'])-target).astype(np.float64)
    difference=float(abs(ne-expected).max());assert difference==0.
    checks.append({'validation_time':t,'query_residual_max_abs_difference_K':difference,'solver_residual_K':res})
result={'status':'PASS','source':'real validation times; no new test read','selected_parameters_sha256':seal['selected_parameters_sha256'],
        'covariance_query_corner_max_difference':covdiff,'query_checks':checks,'parameters_unchanged':True,
        'complete_bank_path':str(p),'operator_sha256':hashlib.sha256((r/'exact_query_operator.py').read_bytes()).hexdigest()}
(r/'selected_operator_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
