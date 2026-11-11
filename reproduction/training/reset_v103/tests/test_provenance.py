"""Portable metadata may differ; scientific values and checkpoints may not."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tandem_reset.common import read_json,sha256
from tandem_reset import prepare


class Provenance(unittest.TestCase):
    def test_parallel_verification_matches_serial(self):
        self.assertEqual(prepare.verify_upstream(self.cfg),prepare.verify_upstream(self.cfg,workers=3))

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.project=self.root/'project';self.project.mkdir()
        self.stats=self.project/'biasnet_normalization_stats.json'
        self.reference=prepare.NORMALIZATION_REFERENCE.read_bytes()
        self.stats.write_bytes(self.reference)
        self.data=json.loads(self.reference.decode('utf-8-sig'))
        self.weights=self.project/'best.pt';self.weights.write_bytes(b'frozen-checkpoint-bytes')
        self.source=self.project/'model.py';self.source.write_bytes(b'FROZEN_MODEL = 1\n')
        self.protocol=self.root/'protocol';(self.protocol/'inputs').mkdir(parents=True)
        inventory={'files':[{'path':p.name,'sha256':sha256(p)} for p in (self.stats,self.weights,self.source)]}
        (self.protocol/'inputs/upstream_stage1_and_code_sha256.json').write_text(json.dumps(inventory),encoding='utf-8')
        self.cfg={'project_root':str(self.project),'stage1_stats':str(self.stats),'stage1_best':str(self.weights)}
        self.stub=patch.object(prepare,'PROTOCOL_ROOT',self.protocol);self.stub.start();self.addCleanup(self.stub.stop)

    def save(self,data,path=None):
        (path or self.stats).write_text(json.dumps(data,indent=4,sort_keys=True)+'\n',encoding='utf-8')

    def test_exact_bytes_remain_preferred(self):
        result=prepare.verify_upstream(self.cfg)
        self.assertTrue(all(r['verification']=='exact_file_sha256' for r in result['files']))

    def test_server_paths_and_serialization_pass(self):
        data=copy.deepcopy(self.data)
        data['dataset_root']='/online1/example/data'
        data['terrain_index_npy']='/online1/example/terrain.npy'
        self.save(data)
        result=prepare.verify_upstream(self.cfg);stats=result['files'][0]
        self.assertEqual(stats['verification'],'exact_json_content_except_path_metadata')
        self.assertEqual(set(stats['changed_path_fields']),set(prepare.NORMALIZATION_PATH_FIELDS))
        self.assertNotEqual(stats['sha256'],stats['frozen_sha256'])
        self.assertEqual(stats['content_sha256'],'4c5a4d9aa20ba7279c225190b5fee83b7a588190b8b83d5f1bb571537a2391be')

    def test_format_only_passes(self):
        self.save(self.data)
        result=prepare.verify_upstream(self.cfg)
        self.assertEqual(result['files'][0]['changed_path_fields'],[])

    def test_each_scientific_section_remains_strict(self):
        for section in ('gfs','terrain','target'):
            with self.subTest(section=section):
                data=copy.deepcopy(self.data);data[section]['mean'][0]+=.01;self.save(data)
                with self.assertRaisesRegex(ValueError,'content differs in: '+section):prepare.verify_upstream(self.cfg)
        for field,value in (('split_for_stats','val'),('target_sign','gfs_minus_hrrr')):
            with self.subTest(field=field):
                data=copy.deepcopy(self.data);data[field]=value;self.save(data)
                with self.assertRaisesRegex(ValueError,'content differs in: '+field):prepare.verify_upstream(self.cfg)

    def test_extra_nonpath_field_rejected(self):
        data=copy.deepcopy(self.data);data['unreviewed_change']=True;self.save(data)
        with self.assertRaisesRegex(ValueError,'unreviewed_change'):prepare.verify_upstream(self.cfg)

    def test_actual_configured_statistics_are_verified(self):
        alternate=self.project/'different_stats.json'
        data=copy.deepcopy(self.data);data['gfs']['std'][0]+=1;self.save(data,alternate)
        self.cfg['stage1_stats']=str(alternate)
        with self.assertRaisesRegex(ValueError,'content differs in: gfs'):prepare.verify_upstream(self.cfg)

    def test_changed_reference_cannot_authorize_changed_stats(self):
        alternate=self.root/'altered_reference.json';alternate.write_bytes(b'{}')
        self.save(self.data)
        with patch.object(prepare,'NORMALIZATION_REFERENCE',alternate):
            with self.assertRaisesRegex(ValueError,'original frozen hash'):prepare.verify_upstream(self.cfg)

    def test_all_nonstats_mismatches_reported_and_rejected(self):
        self.weights.write_bytes(b'new-weights');self.source.write_bytes(b'FROZEN_MODEL = 2\n')
        with self.assertRaises(ValueError) as raised:prepare.verify_upstream(self.cfg)
        self.assertIn('best.pt',str(raised.exception));self.assertIn('model.py',str(raised.exception))

    def test_missing_source_is_not_bypassed(self):
        self.source.unlink()
        with self.assertRaisesRegex(ValueError,'Missing upstream file'):prepare.verify_upstream(self.cfg)


if __name__=='__main__':unittest.main()
