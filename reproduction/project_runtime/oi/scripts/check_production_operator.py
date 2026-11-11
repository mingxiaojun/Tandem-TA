"""Quantify float64 OI sampling against actual production precompute source."""
import ast
import json
from pathlib import Path
import numpy as np
from oi_common import load_config,load_geometry,load_records,load_case,bilinear_stencil,sample_stencil,atomic_json,hash_file

def main():
    base=Path(__file__).resolve().parents[1]
    cfg,root=load_config('H:/TandemDA_ThreeBranch_4Fold/oi/configs/oi_train_background_v3.json')
    production=root/'make_stage2_precomputed_dataset.py'
    tree=ast.parse(production.read_text(encoding='utf-8-sig'))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['bracketing_indices','bilinear_sample']]
    namespace={'np':np}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(production),'exec'),namespace)
    geo=load_geometry(cfg,root)
    checks=[]
    for split in ['train','val','test']:
        records=load_records(cfg,root,split)
        for j in np.linspace(0,len(records)-1,6,dtype=int):
            case=load_case(records[j],geo,include_hrrr=False)
            idx,w=bilinear_stencil(geo['latitude'],geo['longitude'],case['lat'],case['lon'])
            for field in ['gfs','s1']:
                actual=namespace['bilinear_sample'](case[field],geo['latitude'],geo['longitude'],case['lat'],case['lon'])
                double=sample_stencil(case[field],idx,w)
                delta=float(np.max(np.abs(actual.astype(np.float64)-double)))
                if delta>5e-5:
                    raise ValueError(f'Unexpected operator difference {split}/{records[j]["valid_time"]}: {delta}')
                checks.append(dict(split=split,valid_time=records[j]['valid_time'],field=field,N=len(actual),max_abs_difference_k=delta))
    result=dict(status='PASS',production_source_sha256=hash_file(production),scope='18 actual times, two backgrounds, all present stations',
                oi_operator='same bilinear geometry and mathematical H, float64 arithmetic',
                production_operator='original source including final float32 rounding',max_abs_difference_k=max(r['max_abs_difference_k'] for r in checks),checks=checks)
    atomic_json(base/'audit/production_operator_precision.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='checks'}))

if __name__=='__main__': main()
