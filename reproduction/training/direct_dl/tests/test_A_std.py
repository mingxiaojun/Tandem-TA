import argparse
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from tandem_reset.common import code_hash, load_config, protocol, read_json, ROLE_HASH, sha256, write_json
from tandem_reset.data import AnalysisDataset, collate
from tandem_reset.prepare import prepare
from tandem_reset.audit import audit
from tandem_reset.model import experiment_spec
from tandem_reset.supplement import BASE_CODE_SHA256, a_std_protocol, require_source_receipt, verify_source
from tandem_reset.train import physical
from tests.make_fixture import make_fixture

torch.set_num_threads(1)


class AStdContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.cfg=load_config(make_fixture(cls.root/'source'))
        cls.cache=cls.root/'cache';prepare(cls.cfg,cls.cache,True);audit(cls.cache,True)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_same_stage2_backbone_and_production_capacity(self):
        spec,capacity=experiment_spec('A_std');b,_=experiment_spec('B')
        for key in b:
            if key!='meteor_channels':self.assertEqual(spec[key],b[key])
        self.assertEqual(spec['meteor_channels'],25)
        self.assertEqual(capacity['A_std_parameters'],18178689)
        self.assertLess(capacity['A_std_relative_difference_to_stage2'],.001)

    def test_A_std_and_A_eq_receive_identical_samples(self):
        for split in ('train','val'):
            standard=AnalysisDataset(self.cache,split,self.cfg,'A_std')
            expanded=AnalysisDataset(self.cache,split,self.cfg,'A_eq')
            self.assertEqual(standard.kind,'raw');self.assertEqual(len(standard),len(expanded))
            for i in range(len(standard)):
                a,b=standard[i],expanded[i]
                self.assertEqual(a['meta'],b['meta'])
                for key in a:
                    if key!='meta':torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)

    def test_only_A_std_accepts_reviewed_legacy_builder(self):
        path=self.cache/'dataset_contract.json';original=path.read_bytes();contract=read_json(path)
        try:
            contract['builder_code_sha256']=BASE_CODE_SHA256;write_json(path,contract)
            self.assertEqual(AnalysisDataset(self.cache,'val',self.cfg,'A_std').kind,'raw')
            for name in ('A_eq','B'):
                with self.assertRaises(ValueError):AnalysisDataset(self.cache,'val',self.cfg,name)
            contract['builder_code_sha256']='unreviewed_builder';write_json(path,contract)
            with self.assertRaises(ValueError):AnalysisDataset(self.cache,'val',self.cfg,'A_std')
        finally:path.write_bytes(original)

    def test_residual_reconstructs_physical_reference(self):
        data=AnalysisDataset(self.cache,'val',self.cfg,'A_std');batch=collate([data[0]])
        mean=float(data.stats['delta']['mean'][0]);std=float(data.stats['delta']['std'][0])
        standardized=(batch['target']-mean)/std
        result=batch['background']+physical(standardized,data.stats)
        target=np.load(Path(self.cfg['dataset_root'])/'hrrr-2025010100.npy')
        np.testing.assert_allclose(result[0,0].numpy(),target,rtol=0,atol=3e-5)
        self.assertTrue(set(data[0]['meta']['input_ids']).isdisjoint(data[0]['meta']['query_ids']))

    def test_addendum_preserves_original_protocol(self):
        base=protocol();snapshot=copy.deepcopy(base);new=a_std_protocol(base)
        self.assertEqual(base,snapshot);self.assertEqual(new['station_roles_sha256'],ROLE_HASH)
        for key in ('station_selection','time_split','loss_C','optimizer','checkpoint_selection','coverage','training_seeds'):
            self.assertEqual(new[key],base[key])
        self.assertEqual(new['comparison_addendum']['primary_comparison'],['A_std','B'])
        self.assertFalse(new['comparison_addendum']['real_final_holdout_inspected_before_addition'])

    def source_gate_fixture(self):
        contract=read_json(self.cache/'dataset_contract.json')
        contract['builder_code_sha256']=BASE_CODE_SHA256;contract['synthetic_fixture']=False
        write_json(self.cache/'dataset_contract.json',contract)
        write_json(self.cache/'cache_audit.json',{'status':'PASS','cache_contract_sha256':sha256(self.cache/'dataset_contract.json')})
        for name in ('A_eq','B'):
            run={'world_size':2,'precision':'bf16','compile':True,'compile_mode':'default',
                 'arguments':{'workers':6,'microbatch':1}}
            write_json(self.root/'models'/f'{name}_seed2026'/'run_config.json',run)
        frozen=protocol();frozen['time_split']['counts']={'train':3,'validation':3}
        return frozen

    def test_source_gate_policy_and_training_receipt(self):
        saved={name:(self.cache/name).read_bytes() for name in ('dataset_contract.json','cache_audit.json')}
        try:
            frozen=self.source_gate_fixture()
            with patch('tandem_reset.supplement.directory_code_hash',return_value=BASE_CODE_SHA256), \
                 patch('tandem_reset.supplement.subprocess.run') as runner, \
                 patch('tandem_reset.supplement.protocol',return_value=frozen),patch.dict(os.environ,{'GPUS':'2','WORKERS':'6','MICROBATCH':'1','PRECISION':'bf16','COMPILE':'1','COMPILE_MODE':'default'}):
                receipt=verify_source(self.cfg['_config_file'],self.root)
                self.assertEqual(receipt['sample_counts'],{'train':12,'val':3})
                self.assertTrue(runner.call_args.kwargs['check'])
                args=argparse.Namespace(cache=str(self.cache),workers=6,microbatch=1,precision='bf16',compile=True,compile_mode='default',dry_run=True)
                require_source_receipt(args,2)
                args.workers=7
                with self.assertRaises(ValueError):require_source_receipt(args,2)
                with patch.dict(os.environ,{'PRECISION':'fp32'}):
                    with self.assertRaises(ValueError):verify_source(self.cfg['_config_file'],self.root)
        finally:
            for name,data in saved.items():(self.cache/name).write_bytes(data)

    def test_preflight_required_and_resume_finds_matching_check(self):
        saved={name:(self.cache/name).read_bytes() for name in ('dataset_contract.json','cache_audit.json')}
        try:
            self.source_gate_fixture()
            policy={'world_size':2,'workers':6,'microbatch':1,'precision':'bf16','compile':True,'compile_mode':'default'}
            receipt={'status':'PASS','base_code_sha256':BASE_CODE_SHA256,'addition_code_sha256':code_hash(),
                'role_sha256':ROLE_HASH,'cache_contract_sha256':sha256(self.cache/'dataset_contract.json'),
                'baseline_B_config_sha256':sha256(self.root/'models/B_seed2026/run_config.json'),'policy':policy}
            write_json(self.root/'A_std_source_verification.json',receipt)
            args=argparse.Namespace(cache=str(self.cache),workers=6,microbatch=1,precision='bf16',compile=True,compile_mode='default',dry_run=False)
            with patch.dict(os.environ,{},clear=True):
                with self.assertRaises(ValueError):require_source_receipt(args,2)
                check=self.root/'preflight/A_std_2027_2028'
                run={'world_size':2,'precision':'bf16','compile':True,'compile_mode':'default','experiment':'A_std',
                     'code_sha256':code_hash(),'cache_contract_sha256':receipt['cache_contract_sha256'],'arguments':{'workers':6,'microbatch':1}}
                write_json(check/'run_config.json',run);write_json(check/'dry_run.json',{'status':'PASS'})
                require_source_receipt(args,2)
                run['code_sha256']='different';write_json(check/'run_config.json',run)
                with self.assertRaises(ValueError):require_source_receipt(args,2)
        finally:
            for name,data in saved.items():(self.cache/name).write_bytes(data)


if __name__=='__main__':unittest.main()
