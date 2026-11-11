"""Validation-only original-full-bank versus compact-query numerical check."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from exact_query_operator import (reference_embedding,projected_corner_bank_scaled,global_coefficients,
                                  query_scores,reset_sample_four,gaussian)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--full-bank',type=Path)
    a=p.parse_args();r=a.root;start=time.monotonic()
    with np.load(r/'geometry_compact.npz') as z:idx=z['stencil_indices'];w=z['stencil_weights']
    with np.load(r/'original_grid.npz') as z:yy,xx=np.meshgrid(z['latitude'],z['longitude'],indexing='ij');h=z['elevation_m']
    grid=reference_embedding(yy.ravel(),xx.ravel(),h.ravel(),43.,500.)
    bank,corr,corners,crows=projected_corner_bank_scaled(grid,idx,w)
    full=None
    if a.full_bank is not None:
        full=np.load(a.full_bank,mmap_mode='r');assert full.shape==(374334,447) and full.dtype==np.float64
        bankdiff=float(abs(bank-full[corners]).max());assert bankdiff<5e-10
    else:bankdiff=None
    cases=[];coefs=[]
    for t in ('2025011500','2025031512','2025061500'):
        with np.load(r/'compact_val'/f'{t}.npz') as z:c={k:z[k] for k in z.files}
        coef,res=global_coefficients(corr,c['active'],c['input_innovation_K'],1.7266971575975143**2,1.)
        cases.append((t,c,res));coefs.append(coef)
    coefficients=np.stack(coefs,axis=1)
    if full is not None:natives=np.asarray(full@coefficients).astype(np.float32)
    else:
        natives=np.empty((len(grid),len(cases)),np.float32)
        for start0 in range(0,len(grid),4096):
            stop=min(start0+4096,len(grid));block=np.zeros((stop-start0,len(idx)),np.float64)
            for k in range(4):block+=gaussian(grid[start0:stop],grid[idx[:,k]])*w[None,:,k]
            natives[start0:stop]=(block@coefficients).astype(np.float32)
        print(json.dumps({'phase':'three_validation_full_fields_built','seconds':time.monotonic()-start}),flush=True)
    checks=[]
    for j,(t,c,res) in enumerate(cases):
        coef=coefs[j]
        ne,pe=query_scores(bank,coef,crows,c['query'],c['query_wx'],c['query_wy'],c['query_bg_corners_K'],c['query_observations_K'])
        native=natives[:,j]
        target=(c['query_observations_K']-reset_sample_four(c['query_bg_corners_K'],c['query_wx'],c['query_wy'])).astype(np.float32)
        fullq=reset_sample_four(native[idx[c['query']]],c['query_wx'],c['query_wy'])
        expected=(fullq-target).astype(np.float64)
        error=float(abs(ne-expected).max());assert error<=1e-6
        checks.append({'time':t,'inputs':len(c['active']),'queries':len(c['query']),
                       'query_error_max_K':error,'global_solver_residual_K':res,
                       'network_vs_production_rounding_max_K':float(abs(ne-pe).max())})
    result={'status':'PASS','validation_only':True,'test_used':False,'full_bank_path':str(a.full_bank) if a.full_bank is not None else None,
            'full_field_reference':'original grid embedding, four-corner CH^T, all447 columns; full domain block evaluation',
            'corner_covariance_max_difference':bankdiff,'query_checks':checks,'native_query_tolerance_K':1e-6,
            'seconds':time.monotonic()-start,'operator_sha256':hashlib.sha256((r/'exact_query_operator.py').read_bytes()).hexdigest()}
    (r/'real_query_acceleration_checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
