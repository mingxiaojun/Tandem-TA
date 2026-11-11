"""Attach the completed visual review to the exact validated deliverables."""
from pathlib import Path
import hashlib,json
from datetime import datetime

r=Path(__file__).resolve().parent
load=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
qa=load(r/'QA.json');build=load(r/'build_receipt.json')
previous=load(r/'pre_repair_QA.json')
for key,d in qa['documents'].items():
    assert not d['unmatched_rendered_paragraphs']
    assert d['sha256']==sha(Path(build[key]['output']))
    assert d['pdf_sha256']==sha(r/f'render_{key}/{key}_revised.pdf')
    for name,h in d['page_png_sha256'].items():
        assert h==sha(r/f'render_{key}'/name)
changed=[name for name,h in qa['documents']['main']['page_png_sha256'].items()
         if h!=previous['documents']['main']['page_png_sha256'][name]]
assert changed==['page-2.png','page-16.png','page-26.png'],changed
qa['visual_review']={
    'completed_at_local':datetime.now().isoformat(timespec='seconds'),
    'main':{'reviewed_pages':list(range(1,31)),
      'method':'All 30 pages inspected; 27 unchanged page images verified by SHA256 after final repair; pages 2, 16 and 26 reinspected at full size.',
      'final_changed_pages':changed},
    'supp':{'reviewed_pages':list(range(1,7)),
      'method':'All six final rendered pages inspected at full size after typography and table-note repairs.'},
    'resolved_issues':[
      'Table 3 mean and seed SD deliberately separated onto two lines; no broken numeric digits.',
      'Framework name TandemDA protected from inline Ta subscript conversion.',
      'Near-zero terrain interval endpoint shown as -0.000002, preserving its actual crossing of zero.',
      'Supplement inline parameter and loss symbols formatted with subscripts.',
      'Supplement table-note leading compacted without reducing font size, removing the orphan-note page.'
    ],
    'figures':'All ten figures and captions inspected; updated figures embedded at original Word extents and original plotting font sizes.',
    'unresolved_layout_defects':[]
}
qa['status']='PASS'
(r/'QA.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':qa['status'],'main_pages':30,'supp_pages':6}))
