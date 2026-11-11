"""Synthetic-only six-worker fit, exact B mapping, and portable final inference."""
import argparse
from argparse import Namespace
from pathlib import Path
import numpy as np
import torch
from tandem_reset.common import read_json, sha256, write_json
from tandem_reset.insample import STRATEGY
from tandem_reset.prepare import prepare
from tandem_reset.audit import audit
from tandem_reset.train import train
from tandem_reset.infer_local import infer
from tests.make_fixture import make_fixture, open_synthetic_test


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    args=parser.parse_args();root=Path(args.output).resolve()
    if root.exists():raise FileExistsError('Use a fresh synthetic fixture directory')
    config=make_fixture(root/'sources');cfg=read_json(config)
    write_json(root/'synthetic_receipt.json',{'synthetic_fixture':True})
    cfg.update({'background_strategy':STRATEGY,'source_receipt':str(root/'synthetic_receipt.json')})
    write_json(config,cfg);prepare(cfg,root/'cache',smoke=True,workers=2);audit(root/'cache',deep=True,workers=2)
    common=dict(config=str(config),cache=str(root/'cache'),seed=2026,single_scale=None,
        scale_selection=None,single_scale_candidate=False,no_background=False,resume=None,
        device='cpu',precision='fp32',compile=False,compile_mode='default',microbatch=12,
        workers=6,dry_run=False,smoke=True,smoke_epochs=2)
    for name in ('B','B_inSample'):
        train(Namespace(**common,experiment=name,output=str(root/'models'/name)))
    old=torch.load(root/'models/B/best.pt',map_location='cpu',weights_only=True)
    new=torch.load(root/'models/B_inSample/best.pt',map_location='cpu',weights_only=True)
    assert old['model_spec']==new['model_spec']
    assert old['validation']==new['validation']
    assert old['model'].keys()==new['model'].keys()
    assert all(torch.equal(old['model'][key],new['model'][key]) for key in old['model'])
    assert (root/'models/B_inSample/last.pt').is_file()
    # This opens only the deliberately created fake test with frozen identity IDs.
    open_synthetic_test(root/'sources')
    infer(Namespace(config=str(config),checkpoint=str(root/'models/B_inSample/best.pt'),
        output=str(root/'inference'),device='cpu',coverage=1.,replicate=0,condition='real',
        save_fields=False,max_times=None,final_evaluation=True,smoke=True))
    result={'status':'PASS','synthetic_only':True,'loader_workers_per_loader':6,'fit_epochs':2,
            'B_and_B_inSample_same_cache_weights_bit_identical':True,
            'B_and_B_inSample_validation_bit_identical':True,'best_and_last_saved':True,
            'portable_local_inference_passed':True,'parallel_cache_workers':2,
            'real_final_holdout_opened':False,'actual_stage1_or_stage2_training':False,
            'device':'CPU','CUDA_DDP_compile_verified_locally':False}
    write_json(root/'smoke_result.json',result);print(result)


if __name__=='__main__':main()
