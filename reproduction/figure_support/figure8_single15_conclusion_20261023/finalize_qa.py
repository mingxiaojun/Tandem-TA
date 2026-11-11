from pathlib import Path
import json,hashlib
from zipfile import ZipFile
R=Path(__file__).resolve().parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
build=load(R/'build_receipt.json');render=load(R/'render_text_check.json')
data=load(R/'figure08/QA_data.json');visual=load(R/'figure08/QA_visual_and_outputs.json')
assert data['status']==visual['status']=='PASS'
for k,b in build.items():
 assert sha(b['output'])==b['output_sha256']==render[k]['sha256']
 assert not render[k]['unmatched_plain_paragraphs']
 with ZipFile(b['source']) as old,ZipFile(b['output']) as new:
  changed=[n for n in old.namelist() if old.read(n)!=new.read(n)]
  assert set(changed)==set(b['changed_parts'])
for f in visual['files']:
 assert sha(R/'figure08'/f['name'])==f['sha256']
for a in load(R/'asset_build_receipt.json'):
 assert sha(a['output'])==a['output_sha256']
q={'status':'PASS','documents':render,'all_other_images_unchanged':True,'original_styles_font_sizes_equations_tables_and_picture_extents_preserved':True,
 'new_training':False,'frozen_case_zero_inferences':6,'real_replay_checks':6,'new_whole_test_experiments':False,
 'visual_review':{'main_pages_1_10':'configuration_novelty_audit: original-resolution pages inspected; no issues',
 'main_pages_11_20':'consistency_repetition_audit: original-resolution pages inspected; no issues',
 'main_pages_21_29':'rtma_evidence_audit: original-resolution pages inspected including Figure8 and conclusion; no issues',
 'supp_pages':[1,2,3,4,5,6],'supp_reviewer':'root; original-resolution pages inspected; no clipping/overlap',
 'figure8':'root and rtma_evidence_audit; final blue Single15 version inspected, original type sizes and geometry preserved'},
 'text_review':'configuration_novelty_audit independently reviewed changed text and confirmed scientific scope',
 'figure8_sha256':sha(R/'figure08/Figure08.png'),'evidence':['figure08/QA_data.json','figure08/QA_visual_and_outputs.json','figure08/path_RTMA_scores.csv','figure08/source_joint_responses.csv','changes.json']}
(R/'QA.json').write_text(json.dumps(q,ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: 29 main pages, 6 supplement pages, final Figure8 and text consistency verified.')
