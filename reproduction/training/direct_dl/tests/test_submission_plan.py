import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from inspect_submissions import describe, legacy_labels
from tandem_reset.common import ROLE_HASH, code_hash


class SubmissionPlan(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        (self.root/'cache').mkdir();(self.root/'models').mkdir()
    def tearDown(self):self.temp.cleanup()
    def record_matrix(self):
        (self.root/'remaining_submission.started').touch()
        text='step\tjob_id\tdepends_on\n'
        text+=''.join(f'{name}\t{100+i}\t-\n' for i,name in enumerate(legacy_labels()))
        (self.root/'submissions.tsv').write_text(text,encoding='utf-8')

    def test_fresh_run_has_22_fits_and_two_auxiliary_jobs(self):
        result=describe(self.root)
        self.assertEqual(result['legacy_matrix'],'new')
        self.assertEqual(result['pending_A_std_seeds'],[2026,2027,2028])
        self.assertEqual(result['legacy_training_fits']+len(result['pending_A_std_seeds']),22)
        self.assertEqual(result['legacy_auxiliary_jobs']+1,2)

    def test_complete_legacy_records_are_skipped(self):
        self.record_matrix();self.assertEqual(describe(self.root)['legacy_matrix'],'submitted')

    def test_partial_legacy_submission_is_rejected(self):
        self.record_matrix()
        path=self.root/'submissions.tsv';path.write_text(path.read_text().split('F_seed2028')[0],encoding='utf-8')
        with self.assertRaises(ValueError):describe(self.root)

    def test_pending_first_seed_becomes_dependency(self):
        (self.root/'A_std_seed2026.submitted').write_text('12345\n',encoding='utf-8')
        result=describe(self.root)
        self.assertEqual(result['pending_A_std_seeds'],[2027,2028])
        self.assertEqual(result['A_std_first_dependency'],'12345')
        self.assertFalse(result['A_std_first_completed'])

    def test_completed_first_seed_requires_valid_weight_hash(self):
        model=self.root/'models/A_std_seed2026';model.mkdir();(model/'best.pt').write_bytes(b'private test checkpoint')
        config={'experiment':'A_std','seed':2026,'code_sha256':code_hash(),'role_sha256':ROLE_HASH,
                'synthetic_fixture':False,'no_background':False}
        (model/'run_config.json').write_text(json.dumps(config),encoding='utf-8')
        done={'status':'complete','best_sha256':hashlib.sha256((model/'best.pt').read_bytes()).hexdigest()}
        (model/'training_complete.json').write_text(json.dumps(done),encoding='utf-8')
        self.assertTrue(describe(self.root)['A_std_first_completed'])
        (model/'best.pt').write_bytes(b'corrupted')
        with self.assertRaises(ValueError):describe(self.root)

    def test_unrecorded_incomplete_output_requires_resume(self):
        (self.root/'models/A_std_seed2026').mkdir()
        with self.assertRaises(ValueError):describe(self.root)

    def test_marker_and_record_must_agree(self):
        (self.root/'A_std_seed2026.submitted').write_text('12345\n',encoding='utf-8')
        (self.root/'submissions.tsv').write_text('A_std_seed2026\t99999\t-\n',encoding='utf-8')
        with self.assertRaises(ValueError):describe(self.root)


if __name__=='__main__':unittest.main()
