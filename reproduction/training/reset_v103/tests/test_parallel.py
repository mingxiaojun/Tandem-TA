"""Execute real spawned workers and compare full deterministic cache products."""
import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
from tandem_reset.audit import audit
from tandem_reset.common import csv_rows, load_config, read_json, roles, sha256
from tandem_reset.parallel import ordered_map, worker_count
from tandem_reset.prepare import prepare
from tests.make_fixture import make_fixture


def slow_identity(value):
    time.sleep(.05 if value % 2 else .02)
    return value,os.getpid(),os.environ['OPENBLAS_NUM_THREADS']


def fail_on_two(value):
    if value==2:raise ValueError('worker failure reached parent')
    return value


class ParallelCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.cfg=load_config(make_fixture(cls.root/'source'))
        cls.serial=cls.root/'serial';cls.parallel=cls.root/'parallel'
        prepare(cls.cfg,cls.serial,True,workers=1)
        prepare(cls.cfg,cls.parallel,True,workers=3)
        cls.serial_audit=audit(cls.serial,True,workers=1)
        cls.parallel_audit=audit(cls.parallel,True,workers=3)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_entire_scientific_cache_is_byte_identical(self):
        excluded={'preparation_runtime.json','cache_audit_runtime.json'}
        serial={p.relative_to(self.serial).as_posix():sha256(p)
                for p in self.serial.rglob('*') if p.is_file() and p.name not in excluded}
        parallel={p.relative_to(self.parallel).as_posix():sha256(p)
                  for p in self.parallel.rglob('*') if p.is_file() and p.name not in excluded}
        self.assertEqual(serial,parallel)
        self.assertEqual(self.serial_audit,self.parallel_audit)
        self.assertEqual(self.parallel_audit['samples_checked'],30)

    def test_spawned_preparation_and_audit_workers_really_execute(self):
        for name in ('preparation_runtime.json','cache_audit_runtime.json'):
            report=read_json(self.parallel/name)
            self.assertEqual(report['workers'],3)
            self.assertTrue(report['worker_pids'])
            self.assertNotIn(os.getpid(),report['worker_pids'])

    def test_parallel_keeps_holdout_and_final_test_sealed(self):
        allowed={s for s,r in roles().items() if r['role']=='development'}
        for row in read_json(self.parallel/'partitions.json'):
            self.assertTrue(set(row['input_ids']+row['query_ids'])<=allowed)
            self.assertFalse(set(row['input_ids'])&set(row['query_ids']))
        for kind in ('raw','hybrid'):
            self.assertLess(max(abs(v) for v in read_json(self.parallel/f'{kind}_stats.json')['obs']['mean']),20)
            self.assertFalse((self.parallel/f'{kind}_test.csv').exists())
        self.assertTrue((Path(self.cfg['station_root'])/'manifest_stage2_station_contract_test.csv').read_text().startswith('SEALED_TEST'))

    def test_corrupted_sample_fails_parallel_audit_and_removes_old_pass(self):
        destination=self.root/'corrupt_cache';shutil.copytree(self.parallel,destination)
        row=csv_rows(destination/'raw_train.csv')[0]
        with (destination/row['sample']).open('ab') as f:f.write(b'corrupted trailing bytes')
        with self.assertRaisesRegex(ValueError,'Cache bytes changed'):
            audit(destination,True,workers=2)
        self.assertFalse((destination/'cache_audit.json').exists())

    def test_bad_source_propagates_without_publishing_contract(self):
        cfg=load_config(make_fixture(self.root/'bad_source'))
        row=csv_rows(Path(cfg['background_root'])/'manifest_train.csv')[0]
        np.save(row['gfs_npy'],np.zeros((24,17,19),np.float32))
        with self.assertRaisesRegex(ValueError,'25 GFS predictors'):
            prepare(cfg,self.root/'failed_cache',True,workers=2)
        self.assertFalse((self.root/'failed_cache/dataset_contract.json').exists())


class ParallelExecution(unittest.TestCase):
    def test_order_bound_and_native_threads(self):
        consumed=[]
        def items():
            for i in range(20):consumed.append(i);yield i
        with patch.dict(os.environ,{'OPENBLAS_NUM_THREADS':'5'}):
            iterator=ordered_map(slow_identity,items(),3)
            first=next(iterator)
            self.assertLessEqual(len(consumed),7)
            results=[first,*iterator]
            self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'],'5')
        self.assertEqual([r[0] for r in results],list(range(20)))
        self.assertGreaterEqual(len({r[1] for r in results}),2)
        self.assertTrue(all(r[2]=='1' for r in results))

    def test_process_exceptions_reach_parent(self):
        with self.assertRaisesRegex(ValueError,'worker failure reached parent'):
            list(ordered_map(fail_on_two,range(6),2))

    def test_thread_hash_map_preserves_order_and_exceptions(self):
        self.assertEqual(list(ordered_map(abs,[-3,2,-1],3,threads=True)),[3,2,1])
        with self.assertRaisesRegex(ValueError,'worker failure reached parent'):
            list(ordered_map(fail_on_two,range(6),3,threads=True))

    def test_allocation_limits_and_safe_login_default(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(worker_count(),1)
            self.assertEqual(worker_count(3),3)
        with patch.dict(os.environ,{'SLURM_CPUS_PER_TASK':'12'}):
            self.assertEqual(worker_count(),12)
            self.assertEqual(worker_count(7),7)
            with self.assertRaises(ValueError):worker_count(13)
        with self.assertRaises(ValueError):worker_count(-1)


if __name__=='__main__':unittest.main()
