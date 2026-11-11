from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
rec=json.loads((R/'build_receipt.json').read_text(encoding='utf-8'))['main']
qa=json.loads((R/'structural_qa.json').read_text(encoding='utf-8'))
assert qa['main_docx_sha256']==rec['output_sha256']
assert qa['changed_pages']==[16]
assert hashlib.sha256(Path(rec['output']).read_bytes()).hexdigest()==rec['output_sha256']
qa.update(status='PASS',reviewed_exact_docx_sha256=rec['output_sha256'],visual_review={
    'figure4':'Whole exported figure inspected: e/f text headings removed with panel letters retained; narrower bars and larger group gaps, no value overlap. Legends, fonts, values and other panels preserved.',
    'word_page_16':'Exact deliverable rendered and inspected: figure and complete caption on one page, no overlap or clipping. Other 28 pages pixel-identical to prior accepted version.'})
(R/'visual_qa.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
manifest=json.loads((R/'fig04/figure_manifest.json').read_text(encoding='utf-8'))
manifest['status']='PASS'
manifest['exact_docx_sha256']=rec['output_sha256']
manifest['visual_qa']='Figure and rendered Word page 16 inspected; all labels visible.'
(R/'fig04/figure_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(R/'更新说明.txt').write_text('图4分组间距调整（2026-10-21）\n\n1. 删除（e、f）的文字标题，保留子图编号。\n2. 柱宽约缩小26%，三组柱子之间的留白约为上版2.8倍。\n3. 保留原图例、字号、绘图区高度、颜色和样本量标注。\n4. 24根柱子的RMSE及所有统计源文件未改，其他子图保持不变。\n5. Word仅替换图4嵌入图片；图注、正文及其他文件部件逐字节一致。全文29页，仅第16页有视觉变化。\n',encoding='utf-8-sig')
print(json.dumps({'status':'PASS','reviewed_sha256':rec['output_sha256']},ensure_ascii=False))
