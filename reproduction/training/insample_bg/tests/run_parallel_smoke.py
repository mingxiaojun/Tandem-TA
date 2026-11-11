"""Synthetic-only 6-worker loading/resume and optional previous-release cache comparison."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import torch
from tandem_reset.common import CODE_ROOT, code_hash, load_config, read_json, sha256, write_json
from tandem_reset.prepare import prepare
from tandem_reset.audit import audit
from tests.make_fixture import make_fixture


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True);p.add_argument('--legacy-code-root')
    a=p.parse_args();out=Path(a.output).resolve()
    if out.exists():raise FileExistsError('Choose a fresh QA output directory')
    out.mkdir(parents=True);config=make_fixture(out/'source');cache=out/'cache'
    prepare(load_config(config),cache,True,workers=3);audit(cache,True,workers=3)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def run(label,args,cwd=CODE_ROOT):
        with (out/f'{label}.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-B','-X','utf8',*args],cwd=cwd,env=env,
                           stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
        print(label+': PASS',flush=True)
    previous={}
    if a.legacy_code_root:
        legacy=Path(a.legacy_code_root).resolve()
        run('legacy_prepare',['-m','tandem_reset.prepare','--config',str(config),
            '--output',str(out/'legacy_cache'),'--smoke'],legacy)
        compared=0
        for path in (out/'legacy_cache').rglob('*'):
            if not path.is_file() or path.name=='dataset_contract.json':continue
            assert sha256(path)==sha256(cache/path.relative_to(out/'legacy_cache')),path
            compared+=1
        old=read_json(out/'legacy_cache/dataset_contract.json');new=read_json(cache/'dataset_contract.json')
        old_code=old.pop('builder_code_sha256');new.pop('builder_code_sha256')
        assert old==new
        previous={'legacy_code_sha256':old_code,'identical_data_files':compared,
                  'legacy_cache_unchanged_except_builder_code_hash':True}
    base=['-m','tandem_reset.train','--config',str(config),'--cache',str(cache),
          '--device','cpu','--precision','fp32','--smoke','--experiment','B','--seed','2026']
    run('workers0',base+['--workers','0','--output',str(out/'workers0')])
    # Omit --workers: exercise the actual default of six.
    run('workers6',base+['--output',str(out/'workers6')])
    run('resume_epoch1',base+['--smoke-epochs','1','--output',str(out/'resume')])
    run('resume_epoch2',base+['--resume',str(out/'resume/last.pt'),'--output',str(out/'resume')])
    states={name:torch.load(out/name/'last.pt',map_location='cpu',weights_only=True)
            for name in ('workers0','workers6','resume')}
    for name in ('workers6','resume'):
        for key in states['workers0']['model']:
            torch.testing.assert_close(states['workers0']['model'][key],states[name]['model'][key],rtol=0,atol=0)
        assert states['workers0']['validation']==states[name]['validation']
        assert states[name]['global_step']==2
        assert read_json(out/name/'run_config.json')['arguments']['workers']==6
    for name in ('workers0','workers6','resume'):
        report=read_json(out/name/'training_complete.json')
        assert report['test_opened'] is False and report['inference_fields_saved'] is False
    assert (out/'source/stations/manifest_stage2_station_contract_test.csv').read_text().startswith('SEALED_TEST')
    report={'status':'PASS','code_sha256':code_hash(),'torch_version':str(torch.__version__),
            'fixture_grid':[17,19],'default_loader_workers':6,'loader_start_method':'spawn',
            'workers0_vs_workers6_exact_model_and_validation':True,
            'workers6_continuous_vs_resume_exact_model_and_validation':True,
            'real_data_training_performed':False,'CUDA_NCCL_Inductor_tested':False,**previous}
    write_json(out/'parallel_training_validation.json',report);print(report,flush=True)


if __name__=='__main__':main()
