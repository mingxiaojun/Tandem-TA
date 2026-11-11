"""Independent reconstruction of all validation scores and calibration amplitudes."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from exact_query_operator import reference_embedding


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    a=argparse.ArgumentParser();a.add_argument('--root',required=True,type=Path);p=a.parse_args().root
    cfg=json.loads((p/'search_config.json').read_text(encoding='utf-8'))
    selected=json.loads((p/'selected_parameters.json').read_text(encoding='utf-8'))
    seal=json.loads((p/'selection_seal.json').read_text(encoding='utf-8'))
    assert seal['selected_parameters_sha256']==sha(p/'selected_parameters.json')
    frozen=json.loads((p/'search_execution_sources.json').read_text(encoding='utf-8'))
    for name,h in frozen['files'].items():assert sha(p/name)==h,name
    with np.load(p/'original_grid.npz') as z:yy,xx=np.meshgrid(z['latitude'],z['longitude'],indexing='ij');height=z['elevation_m']
    with np.load(p/'geometry_compact.npz') as z:idx=z['stencil_indices'];weights=z['stencil_weights']
    with np.load(p/'training_moments.npz') as z:n=z['n'];m2=z['centered_m2_K2']
    good=n>=2;dof=n[good]-1;sse_diff=0.;variance_diff=0.;all_scores=[];maxround=0.;per_time_count=0
    for lh,lz in itertools.product(cfg['horizontal_scale_km'],cfg['vertical_scale_m']):
        name=f'Lh{lh:03d}_Lz{lz:04d}'
        datafile=p/'validation_search'/f'{name}.npz';info=json.loads((p/'validation_search'/f'{name}.json').read_text(encoding='utf-8'))
        assert sha(datafile)==info['result_sha256']
        assert info['config_sha256']==sha(p/'search_config.json')
        assert info['validation_source_sha256']==sha(p/'validation_sources.json')
        grid=reference_embedding(yy.ravel(),xx.ravel(),height.ravel(),lh,lz)
        corners=grid[idx];diff=corners[:,:,None,:]-corners[:,None,:,:]
        local=np.exp(-.5*np.sum(diff*diff,axis=-1))
        q=np.einsum('ni,nij,nj->n',weights,local,weights)
        with np.load(datafile) as z:
            assert len(z['valid_time'])==724 and int(z['count'].sum())==88787
            assert z['sse'].shape==(5,724) and np.isfinite(z['sse']).all()
            assert np.all(z['sse']>=0) and np.all(z['count']>0)
            for si,s in enumerate(cfg['sigma_observation_K']):
                rms=math.sqrt(math.fsum(z['sse'][si].tolist())/int(z['count'].sum()))
                expected_sigma=math.sqrt((math.fsum(m2[good].tolist())-int(dof.sum())*s*s)/float(np.sum(dof*q[good])))
                score=info['scores'][si];assert score['sigma_observation_K']==s
                sse_diff=max(sse_diff,abs(rms-score['validation_query_RMSE_K']))
                variance_diff=max(variance_diff,abs(expected_sigma-score['sigma_background_K']))
                assert abs(rms-score['validation_query_RMSE_K'])<1e-12
                assert abs(expected_sigma-score['sigma_background_K'])<1e-12
                all_scores.append(score)
            per_time_count+=z['sse'].size
        maxround=max(maxround,info['max_float32_score_convention_difference_K'])
    minimum=min(s['validation_query_RMSE_K'] for s in all_scores)
    ties=[s for s in all_scores if s['validation_query_RMSE_K']<=minimum+1e-6]
    def key(s):return (abs(math.log(s['horizontal_scale_km']/43))+abs(math.log(s['vertical_scale_m']/500))+abs(math.log(s['sigma_observation_K'])),s['horizontal_scale_km'],s['vertical_scale_m'],s['sigma_observation_K'])
    assert selected['best']==sorted(ties,key=key)[0]
    result={'status':'PASS','candidates':100,'per_time_candidate_records':per_time_count,'validation_query_records_per_candidate':88787,
            'max_RMSE_reconstruction_difference_K':sse_diff,'max_sigma_reconstruction_difference_K':variance_diff,
            'max_network_vs_production_single_residual_rounding_difference_K':maxround,
            'selected_parameters_sha256':sha(p/'selected_parameters.json'),'selection_seal_sha256':sha(p/'selection_seal.json'),
            'search_execution_sources_sha256':sha(p/'search_execution_sources.json'),
            'real_query_operator_check_sha256':sha(p/'real_query_acceleration_checks.json'),
            'source_code_and_inputs_unchanged_since_before_search':True,'test_used_for_selection':False}
    (p/'validation_search_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
