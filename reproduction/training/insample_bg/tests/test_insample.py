import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from tandem_reset.common import code_hash, csv_rows, read_json, roles, sha256, write_csv, write_json
from tandem_reset.data import AnalysisDataset
from tandem_reset.insample import STRATEGY, canonical_rows, sensitivity_protocol, verify_paired_cache
from tandem_reset.model import experiment_spec
from tandem_reset.prepare import prepare, load_grid, _init_prepare_worker, _prepare_time
from tandem_reset.audit import audit
from tests.make_fixture import make_fixture
from inspect_insample_submission import describe, LABELS


class InSampleTests(unittest.TestCase):
    def test_architecture_exactly_matches_B(self):
        self.assertEqual(experiment_spec('B_inSample')[0], experiment_spec('B')[0])

    def test_protocol_only_adds_reviewed_one_seed_sensitivity(self):
        original={'protocol_id':'base','models':['B'],'training_seeds':[2026,2027,2028]}
        out=sensitivity_protocol(original)
        self.assertEqual(out['training_seeds'],[2026])
        self.assertEqual(out['background_sensitivity_addendum']['total_fits_including_A_std'],25)
        self.assertEqual(original['training_seeds'],[2026,2027,2028])

    def test_submission_partial_duplicate_and_repeat_guards(self):
        with tempfile.TemporaryDirectory() as value:
            root=Path(value);(root/'models').mkdir()
            records=root/'submissions.tsv';records.write_text('step\tjob_id\tdepends_on\n',encoding='utf-8')
            self.assertEqual(describe(root),'new')
            with records.open('a') as stream:stream.write(f'{LABELS[0]}\t123\t-\n')
            with self.assertRaisesRegex(ValueError,'partially'):describe(root)
            with records.open('a') as stream:
                stream.write(f'{LABELS[1]}\t124\t123\n{LABELS[2]}\t125\t124\n')
            self.assertEqual(describe(root),'submitted')
            (root/'B_inSample.submitted').write_text('999',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'disagree'):describe(root)

    def test_unrecorded_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as value:
            root=Path(value);(root/'submissions.tsv').write_text('step\tjob_id\tdepends_on\n')
            (root/'sensitivities/B_inSample').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'unrecorded'):describe(root)

    def test_canonical_source_paths_preserve_relative_identity(self):
        with tempfile.TemporaryDirectory() as value:
            root=Path(value);(root/'data').mkdir();p=root/'data/sample.npy';p.write_bytes(b'metadata-only')
            cfg={'project_root':str(root),'dataset_root':str(root/'data')}
            row={'valid_time':'2023010100','gfs_npy':str(p),'split':'train'}
            canon=canonical_rows([row],cfg)
            self.assertEqual(canon[0]['gfs_npy'],'dataset:/sample.npy')
            self.assertEqual(canon[0]['valid_time'],row['valid_time'])

    def test_changed_full_training_field_is_rejected_before_cache_write(self):
        with tempfile.TemporaryDirectory() as value:
            root=Path(value);config=make_fixture(root/'sources');cfg=read_json(config)
            cfg.update({'background_strategy':STRATEGY,'_insample_field_sha256':{}})
            source=csv_rows(Path(cfg['station_root'])/'manifest_stage2_station_contract_train.csv')[0]
            bg=csv_rows(Path(cfg['background_root'])/'manifest_train.csv')[0];bg['source_model']='formal'
            time=bg['valid_time'];lat,lon,_,_=load_grid(cfg)
            permitted={sid for sid,row in roles().items() if row['role']=='development'}
            frozen={Path(source['sample_npz']).name:sha256(source['sample_npz'])}
            _init_prepare_worker(cfg,str(root/'cache'),permitted,lat,lon,frozen,False)
            task=('train',time,source,bg,[.25,.5,.75,1.])
            with self.assertRaisesRegex(ValueError,'Full Stage-1 training field differs'):_prepare_time(task)
            self.assertFalse((root/'cache').exists())
            cfg['_insample_field_sha256'][time]=sha256(bg['corrected_t2m_npy'])
            result=_prepare_time(task)
            self.assertEqual(len(result['manifests']['hybrid_train']),4)

    def test_paired_cache_training_change_and_exact_validation(self):
        with tempfile.TemporaryDirectory() as value:
            root=Path(value);config=make_fixture(root/'sources');cfg=read_json(config)
            main=root/'main';prepare(cfg,main/'cache',smoke=True);audit(main/'cache',deep=True)
            (main/'models/B_seed2026').mkdir(parents=True)
            write_json(main/'models/B_seed2026/run_config.json',{'synthetic_fixture':True})
            baseline=read_json(main/'cache/dataset_contract.json')
            receipt={'main_run_root':str(main),'addition_code_sha256':code_hash(),
                     'role_sha256':baseline['role_sha256'],
                     'baseline_cache_contract_sha256':sha256(main/'cache/dataset_contract.json'),
                     'baseline_B_config_sha256':sha256(main/'models/B_seed2026/run_config.json')}
            sensitivity=main/'sensitivities/B_inSample';write_json(sensitivity/'source.json',receipt)
            changed=copy.deepcopy(cfg)
            bgroot=Path(cfg['background_root'])
            for row in csv_rows(bgroot/'manifest_train.csv'):
                path=Path(row['corrected_t2m_npy']);np.save(path,np.load(path)+np.float32(.3))
            changed.update({'background_strategy':STRATEGY,'source_receipt':str(sensitivity/'source.json')})
            prepare(changed,sensitivity/'cache',smoke=True);audit(sensitivity/'cache',deep=True)
            comparison=verify_paired_cache(sensitivity/'cache')
            self.assertTrue(comparison['validation_physical_samples_identical'])
            self.assertFalse((sensitivity/'cache/raw_stats.json').exists())
            self.assertEqual(AnalysisDataset(sensitivity/'cache','train',changed,'B_inSample').kind,'hybrid')
            before=read_json(main/'cache/hybrid_stats.json');after=read_json(sensitivity/'cache/hybrid_stats.json')
            self.assertAlmostEqual(after['background']['mean'][0]-before['background']['mean'][0],.3,places=4)
            self.assertAlmostEqual(after['delta']['mean'][0]-before['delta']['mean'][0],-.3,places=4)
            self.assertLess(abs(after['obs']['mean'][0]),10)  # Held-out 9999 K must never fit statistics.
            rows=csv_rows(sensitivity/'cache/hybrid_val.csv');rows[0]['sha256']='0'*64
            write_csv(sensitivity/'cache/hybrid_val.csv',rows)
            with self.assertRaisesRegex(ValueError,'Validation physical'):verify_paired_cache(sensitivity/'cache')


if __name__=='__main__':unittest.main()
