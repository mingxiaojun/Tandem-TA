"""Add explicit sealed transport fields for the independently run test replay.

No score or selected candidate is changed. The original nested selection and seal
are preserved before augmenting the selected JSON; the new hash is sealed before
the independently invoked adapted-parameter test can read this file.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from exact_query_operator import reference_embedding,projected_corner_bank_scaled,calibrated_background_variance


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);r=p.parse_args().root
    sp=r/'selected_parameters.json';sealpath=r/'selection_seal.json'
    selected=json.loads(sp.read_text(encoding='utf-8'));seal=json.loads(sealpath.read_text(encoding='utf-8'))
    assert seal['selected_parameters_sha256']==sha(sp)
    if selected.get('selection_split')=='val':
        print(json.dumps({'status':'ALREADY_FINALIZED','selected_parameters_sha256':sha(sp)}));return
    original_hash=sha(sp);original_seal_hash=sha(sealpath)
    shutil.copy2(sp,r/'selected_parameters_initial_nested.json');shutil.copy2(sealpath,r/'selection_seal_initial_nested.json')
    b=selected['best'];lh=b['horizontal_scale_km'];lz=b['vertical_scale_m'];so=b['sigma_observation_K']
    with np.load(r/'original_grid.npz') as z:yy,xx=np.meshgrid(z['latitude'],z['longitude'],indexing='ij');height=z['elevation_m']
    with np.load(r/'geometry_compact.npz') as z:idx=z['stencil_indices'];weights=z['stencil_weights']
    with np.load(r/'training_moments.npz') as z:n=z['n'];m2=z['centered_m2_K2']
    grid=reference_embedding(yy.ravel(),xx.ravel(),height.ravel(),lh,lz)
    _,corr,_,_=projected_corner_bank_scaled(grid,idx,weights)
    vb=calibrated_background_variance(n,m2,np.diag(corr),so)
    assert float(np.sqrt(vb))==b['sigma_background_K']
    selected.update(selection_split='val',test_used_for_selection=False,
                    horizontal_scale_km=lh,vertical_scale_m=lz,sigma_observation_K=so,
                    sigma_background_K=b['sigma_background_K'],background_variance_K2=vb,
                    validation_query_RMSE_K=b['validation_query_RMSE_K'],
                    execution_sources_sha256=sha(r/'search_execution_sources.json'),
                    first_nested_selection_sha256=original_hash,
                    finalized_before_selected_parameter_test_utc=datetime.now(timezone.utc).isoformat())
    sp.write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    seal={'status':'SEALED_BEFORE_ADAPTED_TEST','selected_parameters_sha256':sha(sp),'selection_split':'val',
          'sealed_before_selected_parameter_test':True,'test_used_for_selection':False,
          'first_nested_selection_sha256':original_hash,'first_nested_seal_sha256':original_seal_hash,
          'selection_transport_fields_added_without_changing_candidate_or_scores':True}
    sealpath.write_text(json.dumps(seal,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'FINALIZED_AND_SEALED','selected_parameters_sha256':sha(sp),
                     'selection_seal_sha256':sha(sealpath),'best':b,'background_variance_K2':vb},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
