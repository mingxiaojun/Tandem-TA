"""Tiny CPU execution checks, including a real two-process Gloo run."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import socket
import sys
import torch
from tandem_reset.common import CODE_ROOT, read_json, write_json
from tandem_reset.prepare import prepare
from tandem_reset.audit import audit
from tandem_reset.common import load_config
from tests.make_fixture import make_fixture,open_synthetic_test


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    output=Path(a.output).resolve()
    if output.exists():raise FileExistsError('Choose a fresh QA output directory')
    output.mkdir(parents=True);fixture=output/'source';cfg=make_fixture(fixture);cache=output/'cache'
    prepare(load_config(cfg),cache,True);audit(cache,True)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    if os.name=='nt':env['USE_LIBUV']='0'
    records=[]
    def run(label,args):
        with (output/f'{label}.log').open('w',encoding='utf-8') as log:
            proc=subprocess.run([sys.executable,'-B','-X','utf8',*args],cwd=CODE_ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:raise RuntimeError(f'{label} failed; inspect {output/str(label+".log")}')
        records.append(label);print(label+': PASS',flush=True)
    base=['-m','tandem_reset.train','--config',str(cfg),'--cache',str(cache),'--device','cpu',
          '--precision','fp32','--workers','0','--smoke','--seed','2026']
    run('B_single_2epochs',base+['--experiment','B','--output',str(output/'single')])
    run('B_resume_epoch1',base+['--experiment','B','--smoke-epochs','1','--output',str(output/'resume')])
    run('B_resume_epoch2',base+['--experiment','B','--resume',str(output/'resume/last.pt'),'--output',str(output/'resume')])
    single=torch.load(output/'single/last.pt',map_location='cpu',weights_only=True)
    resumed=torch.load(output/'resume/last.pt',map_location='cpu',weights_only=True)
    for key in single['model']:torch.testing.assert_close(single['model'][key],resumed['model'][key],rtol=0,atol=0)
    assert single['global_step']==resumed['global_step']==2
    if os.name=='nt':
        # The local PyTorch 2.5 Windows elastic launcher forces an unavailable libuv store.
        # Launch the identical production worker entry with explicit rank variables instead.
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        processes=[];logs=[]
        try:
            for rank in range(2):
                child_env=dict(env,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),WORLD_SIZE='2',
                               RANK=str(rank),LOCAL_RANK=str(rank))
                log=(output/f'B_gloo_rank{rank}.log').open('w',encoding='utf-8');logs.append(log)
                processes.append(subprocess.Popen([sys.executable,'-B','-X','utf8',*base,
                    '--experiment','B','--output',str(output/'ddp')],cwd=CODE_ROOT,env=child_env,stdout=log,stderr=subprocess.STDOUT))
            for child in processes:
                if child.wait(timeout=120):raise RuntimeError('Gloo worker failed; inspect rank logs')
        finally:
            for child in processes:
                if child.poll() is None:child.terminate();child.wait()
            for log in logs:log.close()
        records.append('B_gloo_2ranks');print('B_gloo_2ranks: PASS',flush=True)
    else:
        ddp=['-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2',*base]
        run('B_gloo_2ranks',ddp+['--experiment','B','--output',str(output/'ddp')])
    parallel=torch.load(output/'ddp/last.pt',map_location='cpu',weights_only=True)
    for key in single['model']:torch.testing.assert_close(single['model'][key],parallel['model'][key],rtol=2e-4,atol=2e-5)
    assert parallel['validation']['development_query_records']==single['validation']['development_query_records']
    for experiment in ('A_eq','D','S','F'):
        extra=['--single-scale','15'] if experiment in ('S','F') else []
        run(experiment+'_1epoch',base+['--experiment',experiment,'--smoke-epochs','1','--output',str(output/experiment),*extra])
    run('B_noBG_1epoch',base+['--experiment','B','--no-background','--smoke-epochs','1','--output',str(output/'noBG')])
    run('model_profile',['-m','tandem_reset.profile_model','--config',str(cfg),'--cache',str(cache),
        '--device','cpu','--output',str(output/'model_profile.json')])
    profile=read_json(output/'model_profile.json')
    assert profile['pipelines']['B_pipeline']['parameters']==36347138
    assert profile['pipelines']['A_eq']['parameters']==34371481
    # Training must leave the poisoned final-test manifests unopened and unchanged.
    assert (fixture/'backgrounds/manifest_test.csv').read_text().startswith('SEALED_TEST')
    for name in ('single','resume','ddp','A_eq','D','S','F','noBG'):
        complete=read_json(output/name/'training_complete.json')
        assert complete['test_opened'] is False and complete['inference_fields_saved'] is False
        assert not (output/name/'test_metrics.json').exists()
    open_synthetic_test(fixture)
    infer=['-m','tandem_reset.infer_local','--config',str(cfg),'--checkpoint',str(output/'single/best.pt'),
           '--device','cpu','--final-evaluation','--smoke']
    run('local_real',infer+['--output',str(output/'real')])
    run('local_empty',infer+['--coverage','0','--condition','empty','--output',str(output/'empty')])
    run('local_paired_analysis',['-m','tandem_reset.analyze_local','--baseline',str(output/'empty/station_predictions.csv'),
         '--candidate',str(output/'real/station_predictions.csv'),'--output',str(output/'analysis'),'--station-group-sensitivity'])
    write_json(output/'validation_report.json',{'status':'PASS','checks':records,'resume_exact_model_state':True,
               'DDP_model_matches_single_within_tolerance':True,'uneven_validation_records_match':True,
               'real_data_training_performed':False,'CUDA_NCCL_Inductor_tested':False,
               'torch_version':str(torch.__version__),'fixture_grid':[17,19]})
    print('All synthetic execution checks passed.',flush=True)


if __name__=='__main__':main()
