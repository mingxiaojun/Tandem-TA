"""Require frozen fold membership and source identity when CSV paths move."""
import copy
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tandem_reset.common import PROTOCOL_ROOT,read_json,sha256
from tandem_reset import fold_provenance as fp
from tandem_reset import prepare


class FoldProvenance(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.records=[r for r in read_json(PROTOCOL_ROOT/'inputs/upstream_stage1_and_code_sha256.json')['files']
                      if r['path'] in fp.FOLD_MANIFESTS]
        self.record=next(r for r in self.records if r['path'].endswith('F1/manifest_train.csv'))
        self.reference=fp.FOLD_REFERENCE_ROOT/'F1/manifest_train.csv'
        self.columns,self.rows=fp.read_manifest(self.reference)
        self.cfg={'dataset_root':fp.SERVER_DATA_ROOT+'/'+fp.DATASET_NAME}
        self.candidate=self.root/'candidate.csv'

    def write(self,rows,columns=None,quote=csv.QUOTE_MINIMAL,ending='\n',bom=False):
        with self.candidate.open('w',encoding='utf-8-sig' if bom else 'utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=columns or self.columns,quoting=quote,lineterminator=ending)
            writer.writeheader();writer.writerows(rows)
        return fp.fold_manifest_content_evidence(self.candidate,self.record,self.cfg)

    def legacy_rows(self,rows):
        result=copy.deepcopy(rows)
        for row in result:
            for field in fp.PATH_FIELDS:
                value=row[field].replace('\\','/')
                self.assertTrue(value.startswith(fp.LOCAL_DATA_ROOT+'/'))
                row[field]=(fp.LEGACY_DATA_ROOT+value[len(fp.LOCAL_DATA_ROOT):]).replace('/','\\')
        return result

    def test_all_twelve_legacy_e_drive_manifests_pass(self):
        for record in self.records:
            with self.subTest(manifest=record['path']):
                ref=fp.FOLD_REFERENCE_ROOT/Path(record['path']).parent.name/Path(record['path']).name
                self.assertEqual(sha256(ref),record['sha256'])
                columns,rows=fp.read_manifest(ref)
                with self.candidate.open('w',encoding='utf-8',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=columns,lineterminator='\n')
                    writer.writeheader();writer.writerows(self.legacy_rows(rows))
                evidence=fp.fold_manifest_content_evidence(self.candidate,record,self.cfg)
                self.assertEqual(evidence['row_count'],len(rows));self.assertEqual(evidence['ignored_columns'],[])
        self.assertEqual(len(self.records),12)

    def test_csv_serialization_only_passes(self):
        result=self.write(self.rows,list(reversed(self.columns)),csv.QUOTE_ALL,'\r\n',True)
        self.assertTrue(result['row_order_preserved']);self.assertEqual(result['changed_path_fields'],[])

    def test_declared_linux_roots_pass(self):
        rows=copy.deepcopy(self.rows)
        for row in rows:
            for field in fp.PATH_FIELDS:
                row[field]=row[field].replace('\\','/').replace(fp.LOCAL_DATA_ROOT,fp.SERVER_DATA_ROOT,1)
        self.write(rows)

    def test_nonpath_values_all_remain_strict(self):
        for field in set(self.columns)-set(fp.PATH_FIELDS):
            with self.subTest(column=field):
                rows=copy.deepcopy(self.rows);rows[0][field]+='_CHANGED'
                with self.assertRaisesRegex(ValueError,'column '+field):self.write(rows)

    def test_relative_paths_are_not_reduced_to_basenames(self):
        for field in fp.PATH_FIELDS:
            with self.subTest(column=field):
                rows=copy.deepcopy(self.rows)
                value=rows[0][field].replace('\\','/');directory,name=value.rsplit('/',1)
                rows[0][field]=directory+'/different/'+name
                with self.assertRaisesRegex(ValueError,'column '+field):self.write(rows)

    def test_unknown_roots_and_traversal_are_rejected(self):
        for value in ('Z:/unreviewed/gfs/gfs-2023070112-f012.npy',
                      fp.LEGACY_DATA_ROOT+'/'+fp.DATASET_NAME+'/gfs/../gfs/gfs-2023070112-f012.npy'):
            with self.subTest(value=value):
                rows=copy.deepcopy(self.rows);rows[0]['gfs_npy']=value
                with self.assertRaisesRegex(ValueError,'unrecognized|traversal'):self.write(rows)

    def test_row_add_remove_swap_and_duplicate_are_rejected(self):
        variants=[self.rows[:-1],self.rows+[self.rows[0]],
                  [self.rows[1],self.rows[0],*self.rows[2:]],
                  [self.rows[1],*self.rows[1:]]]
        for rows in variants:
            with self.subTest(length=len(rows)):
                with self.assertRaisesRegex(ValueError,'row count|content differs'):self.write(rows)

    def test_fold_membership_cannot_be_swapped(self):
        _,rows=fp.read_manifest(fp.FOLD_REFERENCE_ROOT/'F2/manifest_train.csv')
        with self.assertRaisesRegex(ValueError,'row count|content differs'):self.write(rows)

    def test_reference_bytes_must_match_original_freeze(self):
        altered=copy.deepcopy(self.record);altered['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'original frozen hash'):
            fp.fold_manifest_content_evidence(self.reference,altered,self.cfg)

    def test_arbitrary_csv_cannot_use_fold_exception(self):
        altered={**self.record,'path':'unrelated/manifest_train.csv'}
        with self.assertRaisesRegex(ValueError,'Only the twelve'):
            fp.fold_manifest_content_evidence(self.reference,altered,self.cfg)

    def test_duplicate_header_and_ragged_row_are_rejected(self):
        for text in ('gfs_nc,gfs_nc\na,b\n',','.join(self.columns)+'\nwrong_width\n'):
            self.candidate.write_text(text,encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'duplicate|width'):
                fp.fold_manifest_content_evidence(self.candidate,self.record,self.cfg)

    def test_upstream_entry_records_csv_equivalence(self):
        self.write(self.legacy_rows(self.rows))
        relative=Path(self.record['path']);target=self.root/relative
        target.parent.mkdir(parents=True);target.write_bytes(self.candidate.read_bytes())
        weights=self.root/'best.pt';weights.write_bytes(b'fixed')
        inventory={'files':[self.record]}
        with patch.object(prepare,'read_json',return_value=inventory):
            evidence=prepare.verify_upstream({**self.cfg,'project_root':str(self.root),'stage1_best':str(weights)})
        self.assertEqual(evidence['files'][0]['verification'],'exact_csv_rows_with_declared_path_roots')


if __name__=='__main__':unittest.main()
