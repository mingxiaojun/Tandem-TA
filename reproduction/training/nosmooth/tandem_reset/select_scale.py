"""Choose one scale exclusively from five seed-2026 development validations."""
import argparse
from pathlib import Path
from .common import ROLE_HASH, read_json, sha256, write_json
from .features import SCALES


def select(runs,cache,output):
    results=[];codes=set();precisions=set();cache_sha=sha256(Path(cache)/'dataset_contract.json')
    for scale in SCALES:
        root=Path(runs)/f'S_scale{scale}_seed2026'
        config=read_json(root/'run_config.json');done=read_json(root/'training_complete.json')
        if (config['seed']!=2026 or config['experiment']!='S' or config['single_scale']!=scale or config['no_background']
            or config['role_sha256']!=ROLE_HASH or config['cache_contract_sha256']!=cache_sha
            or config['synthetic_fixture'] or done['status']!='complete'):
            raise ValueError(f'Invalid candidate: {root}')
        if sha256(root/'best.pt')!=done['best_sha256']:raise ValueError('Candidate checkpoint changed')
        codes.add(config['code_sha256'])
        precisions.add(config['precision'])
        results.append({'scale_km':scale,'development_query_rmse_K':done['best_rmse_K'],
                        'best_sha256':done['best_sha256'],'run_directory':root.name})
    if len(codes)!=1 or len(precisions)!=1:raise ValueError('Candidates used different code or precision')
    best=min(results,key=lambda r:(r['development_query_rmse_K'],r['scale_km']))
    result={'scale_km':best['scale_km'],'selected_seed2026_run':best['run_directory'],'role_sha256':ROLE_HASH,
            'cache_contract_sha256':cache_sha,'candidates':results,'selection':'development_query_RMSE_K_only'}
    if Path(output).exists() and read_json(output)!=result:raise ValueError('Selection is frozen; cannot overwrite')
    write_json(output,result);print(result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('runs','cache','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();select(a.runs,a.cache,a.output)
