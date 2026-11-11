from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
rec=json.loads((R/'build_receipt.json').read_text(encoding='utf-8'))['main']
qa=json.loads((R/'structural_qa.json').read_text(encoding='utf-8'))
assert qa['main_docx_sha256']==rec['output_sha256']
assert qa['changed_pages']==[16]
assert hashlib.sha256(Path(rec['output']).read_bytes()).hexdigest()==rec['output_sha256']
qa.update(status='PASS',reviewed_exact_docx_sha256=rec['output_sha256'],visual_review={
    'figure4':'Whole exported figure inspected: panel a legend retained; e/f taller, internal upper-right legends matching b, smaller nonoverlapping numbers, centered titles, no error bars.',
    'word_page_16':'Exact deliverable rendered and inspected: figure and complete caption on one page, no overlap or clipping. Other 28 pages pixel-identical to prior accepted version.'})
(R/'visual_qa.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
manifest=json.loads((R/'fig04/figure_manifest.json').read_text(encoding='utf-8'))
manifest['status']='PASS'
manifest['exact_docx_sha256']=rec['output_sha256']
manifest['visual_qa']='Figure and rendered Word page 16 inspected; all labels visible.'
(R/'fig04/figure_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(R/'更新说明.txt').write_text('图4版式调整（2026-10-21）\n\n1. 按最后确认保留（a）图例。\n2. （e、f）绘图区高度由33.5 mm增加至41 mm，各自使用内部右上角图例，字号与（b）一致。\n3. （e、f）不绘制95%区间误差棒，缩小柱顶数值；标题居中、字号与其他子图标题一致。\n4. 图注删除误差棒说明。原始统计结果及区间文件保留，数值未改。\n5. 其他子图及其他页面不变；确切交付Word共29页，仅第16页视觉变化。\n',encoding='utf-8-sig')
print(json.dumps({'status':'PASS','reviewed_sha256':rec['output_sha256']},ensure_ascii=False))
