import argparse
import ast
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from tandem_reset.common import CODE_ROOT, ROLE_HASH, check_development, load_config, read_json, roles
from tandem_reset.features import bracket, sample_numpy, coordinates, observation_fields, station_partition, nested_inputs
from tandem_reset.prepare import prepare
from tandem_reset.audit import audit
from tandem_reset.data import AnalysisDataset, GlobalBatchSampler, ValidationSampler, collate
from tandem_reset.model import AnalysisModel, capacity_specs, experiment_spec
from tandem_reset.loss import physical_loss, counts
from tests.make_fixture import make_fixture

torch.set_num_threads(1)


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.cfg=load_config(make_fixture(cls.root/'source'))
        cls.cache=cls.root/'cache';prepare(cls.cfg,cls.cache,True);audit(cls.cache,True)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_roles_and_unknowns_rejected(self):
        table=roles();held=next(s for s,r in table.items() if r['role']=='permanent_holdout')
        for ids in ([held],['unknown']):
            with self.assertRaises(ValueError):check_development(ids)

    def test_descending_bilinear_affine_exactness(self):
        lat=np.array([5.,2.,0.]);lon=np.array([9.,4.,1.]);yy,xx=np.meshgrid(lat,lon,indexing='ij')
        field=2*yy+3*xx;la=np.array([1.,3.]);lo=np.array([3.,7.])
        np.testing.assert_allclose(sample_numpy(field,coordinates(lat,lon,la,lo)),2*la+3*lo,atol=1e-6)
        with self.assertRaises(ValueError):bracket(lat,np.array([10.]))

    def test_nested_selection_stable_under_row_order(self):
        ids=['a','b','c','d','e','f','g','h']
        p,q=station_partition(ids,'2023010100',0)
        self.assertEqual((p,q),station_partition(ids[::-1],'2023010100',0))
        smaller=set()
        for f in (0,.25,.5,.75,1):
            larger=set(nested_inputs(p,'2023010100',0,f));self.assertTrue(smaller<=larger);smaller=larger

    def test_empty_and_zero_innovation_are_distinct(self):
        bg=np.full((5,5),280,np.float32);axis=np.linspace(0,4,5)
        empty,low=observation_fields(bg,axis,axis,[],[],[])
        self.assertTrue(np.all(empty[2]==1));self.assertTrue(np.all(low==1))
        zero,_=observation_fields(bg,axis,axis,np.array([2]),np.array([2]),np.array([300]),True)
        self.assertEqual(zero[1].sum(),1);self.assertTrue(np.all(zero[[0,3,4,5,6,7]]==0))
        self.assertFalse(np.array_equal(empty,zero))

    def test_held_temperatures_never_enter_normalization(self):
        for k in ('raw','hybrid'):
            st=read_json(self.cache/f'{k}_stats.json')
            self.assertLess(max(abs(x) for x in st['obs']['mean']),20)
        self.assertFalse((self.cache/'raw_test.csv').exists())
        with self.assertRaises(ValueError):AnalysisDataset(self.cache,'test',self.cfg,'B')

    def test_global_batch_any_gpu_count(self):
        for world in (1,2,3,4,5,8,12):
            ranks=[list(GlobalBatchSampler(24,r,world,microbatch=2)) for r in range(world)]
            self.assertEqual(len({len(r) for r in ranks}),1)
            real=[x for rank in ranks for micro in rank for x in micro if x>=0]
            self.assertEqual(sorted(real),list(range(24)))
        shards=[list(ValidationSampler(3,r,2)) for r in range(2)]
        self.assertEqual(sorted(shards[0]+shards[1]),[0,1,2]);self.assertNotEqual(len(shards[0]),len(shards[1]))

    def test_physical_loss_accumulation_matches_combined_batch(self):
        data=AnalysisDataset(self.cache,'train',self.cfg,'B')
        b1,b2=collate([data[0]]),collate([data[1]])
        full=collate([data[0],data[1]])
        a=torch.tensor(.8,requires_grad=True)
        loss=physical_loss(a.expand_as(full['target']),full)[0];loss.backward();expected=a.grad.clone()
        a2=torch.tensor(.8,requires_grad=True);den=counts(b1)+counts(b2)
        for b in (b1,b2):physical_loss(a2.expand_as(b['target']),b,den)[0].backward()
        torch.testing.assert_close(a2.grad,expected,atol=1e-6,rtol=1e-5)
        zero=collate([data[-1]])
        loss=physical_loss(a2.expand_as(zero['target']),zero)[0]
        self.assertEqual(loss.item(),0.)

    def test_a_information_and_ablation_dimensions(self):
        for name in ('A_eq','B','D','S','F'):
            ds=AnalysisDataset(self.cache,'val',self.cfg,name,15 if name in ('S','F') else None)
            b=collate([ds[0]]);spec,_=experiment_spec(name,15 if name in ('S','F') else None,True)
            m=AnalysisModel(**spec)
            with torch.no_grad():out=m(b['meteor'],b['observations'],b['terrain'],b['latlon'],b['time'])
            self.assertEqual(tuple(out.shape),(1,1,17,19))
            self.assertEqual(b['meteor'].shape[1],25 if name=='A_eq' else 1)
            self.assertEqual(b['observations'].shape[1],4 if name in ('S','F') else 8)
            self.assertEqual(b['terrain'].shape[1],0 if name in ('D','F') else 8)

    def test_capacity_match(self):
        _,_,r=capacity_specs();self.assertLessEqual(r['relative_difference'],.10)

    def test_server_job_chain_has_no_inference_task(self):
        files=list((CODE_ROOT/'job').glob('*.sh'))
        self.assertTrue(files)
        for p in files:
            text=p.read_text(encoding='utf-8')
            self.assertNotIn('infer_local',text);self.assertNotIn('infer_stage2',text)
        stage1=(CODE_ROOT/'stage1_reference/train_stage1.py').read_text(encoding='utf-8')
        tree=ast.parse(stage1)
        build=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build_loaders')
        self.assertNotIn('make_dataloader(\'test\'',ast.unparse(build))


if __name__=='__main__':unittest.main()
