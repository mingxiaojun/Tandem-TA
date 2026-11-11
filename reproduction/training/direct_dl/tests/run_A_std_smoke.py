"""Synthetic legacy-cache reuse, six-worker resume, two-rank Gloo and raw-GFS inference."""
import argparse
import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import numpy as np
import torch
from tandem_reset.common import CODE_ROOT, csv_rows, load_config, read_json, resolve_source, roles, sha256, write_json
from tandem_reset.data import AnalysisDataset
from tandem_reset.features import coordinates, sample_numpy
from tandem_reset.supplement import BASE_CODE_SHA256, directory_code_hash
from tests.make_fixture import open_synthetic_test


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True);parser.add_argument('--base-code',default=str(CODE_ROOT.parent/'reset_training_v1'))
    parser.add_argument('--continue-after-single',action='store_true',help='Retry a failed local Gloo check after completed loading/resume checks')
    args=parser.parse_args();output=Path(args.output).resolve();base_code=Path(args.base_code).resolve()
    if output.exists() and not args.continue_after_single:raise FileExistsError('Use a fresh QA output')
    if directory_code_hash(base_code)!=BASE_CODE_SHA256:raise ValueError('Supply the intact original v1.0.3 package')
    output.mkdir(parents=True,exist_ok=args.continue_after_single);source=output/'source';cache=output/'cache';config=source/'config.json'
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    if os.name=='nt':env['USE_LIBUV']='0'
    records=[]
    build='from pathlib import Path; import sys; from tests.make_fixture import make_fixture; from tandem_reset.common import load_config; from tandem_reset.prepare import prepare; from tandem_reset.audit import audit; config=make_fixture(Path(sys.argv[1])); prepare(load_config(config),Path(sys.argv[2]),True); audit(Path(sys.argv[2]),True)'
    if not args.continue_after_single:
        with (output/'legacy_prepare.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-B','-X','utf8','-c',build,str(source),str(cache)],cwd=base_code,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    assert read_json(cache/'dataset_contract.json')['builder_code_sha256']==BASE_CODE_SHA256
    hashes={str(p.relative_to(cache)):sha256(p) for p in cache.rglob('*') if p.is_file()}
    data=AnalysisDataset(cache,'train',load_config(config),'A_std')
    assert data.kind=='raw' and len(data)==12 and data[0]['meteor'].shape[0]==25
    records.append('actual_v103_synthetic_cache_reused_without_rebuild')
    def run(label,arguments):
        with (output/(label+'.log')).open('w',encoding='utf-8') as log:
            process=subprocess.run([sys.executable,'-B','-X','utf8',*arguments],cwd=CODE_ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if process.returncode:raise RuntimeError(f'{label} failed: {output/(label+".log")}')
        records.append(label);print(label+': PASS',flush=True)
    arguments=['-m','tandem_reset.train','--config',str(config),'--cache',str(cache),'--device','cpu',
               '--precision','fp32','--smoke','--seed','2026','--experiment','A_std']
    if args.continue_after_single:
        for name in ('single','resume'):
            assert read_json(output/name/'training_complete.json')['status']=='complete'
            run_config=read_json(output/name/'run_config.json')
            assert run_config['experiment']=='A_std' and run_config['arguments']['workers']==6
            assert run_config['code_sha256']==directory_code_hash(CODE_ROOT)
        records+=['A_std_six_workers_2epochs','A_std_resume_epoch1','A_std_resume_epoch2']
    else:
        run('A_std_six_workers_2epochs',arguments+['--workers','6','--output',str(output/'single')])
        run('A_std_resume_epoch1',arguments+['--workers','6','--smoke-epochs','1','--output',str(output/'resume')])
        run('A_std_resume_epoch2',arguments+['--workers','6','--resume',str(output/'resume/last.pt'),'--output',str(output/'resume')])
    single=torch.load(output/'single/last.pt',map_location='cpu',weights_only=True)
    resumed=torch.load(output/'resume/last.pt',map_location='cpu',weights_only=True)
    for key in single['model']:torch.testing.assert_close(single['model'][key],resumed['model'][key],rtol=0,atol=0)
    assert single['global_step']==resumed['global_step']==2
    if os.name=='nt':
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        processes=[];logs=[]
        try:
            for rank in range(2):
                child_env=dict(env,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),WORLD_SIZE='2',RANK=str(rank),LOCAL_RANK=str(rank))
                log=(output/f'Gloo_rank{rank}.log').open('w',encoding='utf-8');logs.append(log)
                processes.append(subprocess.Popen([sys.executable,'-B','-X','utf8',*arguments,'--workers','0','--output',str(output/'ddp')],cwd=CODE_ROOT,env=child_env,stdout=log,stderr=subprocess.STDOUT))
            for child in processes:
                if child.wait(timeout=120):raise RuntimeError('A_std Gloo worker failed')
        finally:
            for child in processes:
                if child.poll() is None:child.terminate();child.wait()
            for log in logs:log.close()
    else:
        run('A_std_Gloo_2ranks',['-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2',*arguments,'--workers','0','--output',str(output/'ddp')])
    parallel=torch.load(output/'ddp/last.pt',map_location='cpu',weights_only=True)
    for key in single['model']:torch.testing.assert_close(single['model'][key],parallel['model'][key],rtol=2e-4,atol=2e-5)
    assert single['validation']['development_query_records']==parallel['validation']['development_query_records']
    records.append('two_rank_Gloo_matches_single_and_uneven_validation_records')
    for name in ('single','resume','ddp'):
        complete=read_json(output/name/'training_complete.json')
        assert complete['test_opened'] is False and complete['inference_fields_saved'] is False
    assert (source/'backgrounds/manifest_test.csv').read_text().startswith('SEALED_TEST')
    assert hashes=={str(p.relative_to(cache)):sha256(p) for p in cache.rglob('*') if p.is_file()}
    run('A_std_profile',['-m','tandem_reset.profile_model','--config',str(config),'--cache',str(cache),
        '--experiments','A_std','--device','cpu','--output',str(output/'model_profile.json')])
    assert read_json(output/'model_profile.json')['pipelines']['A_std']['parameters']==18178689
    # Only synthetic final records are opened for the portable inference check.
    open_synthetic_test(source)
    zero=torch.load(output/'single/best.pt',map_location='cpu',weights_only=True)
    for value in zero['model'].values():value.zero_()
    torch.save(zero,output/'zero.pt')
    run('A_std_raw_background_inference',['-m','tandem_reset.infer_local','--config',str(config),
        '--checkpoint',str(output/'zero.pt'),'--output',str(output/'predictions'),
        '--device','cpu','--final-evaluation','--smoke'])
    cfg=load_config(config)
    with (output/'predictions/station_predictions.csv').open(encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    table=roles();sources={r['valid_time']:r for r in csv_rows(source/'backgrounds/manifest_test.csv')}
    lat=np.load(source/'grid/target_lat_1d.npy');lon=np.load(source/'grid/target_lon_west_1d.npy')
    for row in rows:
        station=table[row['station_id']]
        bg=np.load(resolve_source(sources[row['valid_time']]['gfs_npy'],cfg))[0]
        point=coordinates(lat,lon,[float(station['lat'])],[float(station['lon'])])
        expected=float(sample_numpy(bg,point)[0])+float(zero['stats']['delta']['mean'][0])
        assert abs(float(row['analysis_K'])-expected)<5e-5
        assert abs(float(row['background_K'])-float(sample_numpy(bg,point)[0]))<5e-5
    write_json(output/'A_std_validation.json',{'status':'PASS','checks':records,'legacy_builder_code_sha256':BASE_CODE_SHA256,
        'legacy_cache_byte_unchanged':True,'six_worker_resume_exact':True,'two_rank_Gloo_matches':True,
        'final_raw_GFS_plus_physical_increment_verified':True,'real_final_holdout_opened':False,
        'real_data_training_performed':False,'CUDA_NCCL_Inductor_tested':False,'fixture_grid':[17,19]})
    print('A_std synthetic execution: PASS',flush=True)


if __name__=='__main__':main()
