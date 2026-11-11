from pathlib import Path
from datetime import datetime
import json,hashlib

ROOT=Path(__file__).resolve().parent
qa=json.loads((ROOT/'automated_qa.json').read_text(encoding='utf-8'))
numeric=json.loads((ROOT/'figure_numeric_qa.json').read_text(encoding='utf-8'))
assert qa['status']=='automated_checks_passed' and numeric['status']=='pass'
assert qa['changed_render_pages']==[24,25,28]
assert len(qa['pixel_identical_pages_previously_visually_inspected'])==30
assert sorted(qa['changed_render_pages']+qa['pixel_identical_pages_previously_visually_inspected'])==list(range(1,34))
assert hashlib.sha256(Path(qa['output']).read_bytes()).hexdigest()==qa['output_sha256']
assert hashlib.sha256(Path(qa['pdf']).read_bytes()).hexdigest()==qa['pdf_sha256']
qa.update({'status':'pass','visual_qa_complete':True,'completed_at':datetime.now().astimezone().isoformat(),
           'newly_visually_inspected_pages':[24,25,28],
           'figure_previews_inspected':['figure/Figure10_preview.png','Figure10_pdf_preview.png','render_main/page-25.png'],
           'page_review_coverage':'3 changed pages visually inspected in this final render; other 30 pages pixel-identical to the already inspected source render',
           'visual_findings':'All four panels and the three-line caption fit on page 25. Original map size and all original font sizes preserved. No observed clipping, numerical-label overlap, missing glyphs or misplaced legends.',
           'science_checks':{'background_retained':True,'same_geometry_zero_innovation_control_retained':True,
                             'three_real_input_schemes_retained':True,'three_evaluation_populations_retained':True,
                             'analysis_seed_sd_not_time_ci':True,'background_has_no_seed_sd':True,
                             'figure_references_match_current_panels':True}})
(ROOT/'final_qa.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
fp=ROOT/'figure/figure_manifest.json'
fm=json.loads(fp.read_text(encoding='utf-8'))
fm['status']='agent_visual_QA_passed'
fm['visual_qa']={'evaluator':'Codex agent','inspected':qa['figure_previews_inspected'],
                 'final_word_width_cm':16.199555555555555,'manuscript_page':25,
                 'findings':qa['visual_findings']}
fp.write_text(json.dumps(fm,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
note='''图10完整对照更新记录（2026-10-20）

本次更新保留图10原有的科学问题：冻结模型能否利用SNOTEL新息改善留出站分析；同时纳入已完成的双站网联合输入结果。

最终为2×2四面板：（a）原SNOTEL输入站与留出站分布；（b）SNOTEL留出站；（c）GHCNh留出站；（d）HRRR陆地格点。
三个结果面板均展示订正背景、SNOTEL-only同几何零新息、GHCNh-only、SNOTEL-only真实新息和Joint。
15个柱值均来自已有结果；12个分析状态误差棒为三个种子的样本标准差。订正背景固定，不添加种子间误差棒。零新息对照仅对应SNOTEL-only的输入位置。

原站点与地形数据、地图实际宽高、Times New Roman字体及原字号保留。为容纳完整对照，整体图片由一行两列调整为两行两列，正文宽度16.1996 cm不变，高度约14.7996 cm。颜色与纹理同时区分状态。

正文仅替换图10图片、精简图注，并在4.5与5.3中补充图10（b—d）引用。原4.5中背景和零新息论述仍由图10（b）支持。图1—9、公式、表格、参考文献和补充材料未改。
最终正文仍33页；图10及图注完整位于第25页。第24、25、28页已检查，其余30页与上轮已逐页检查版本的渲染像素完全一致。原Word在写回时另存备份。

后续修改本图时，先核对四项：原科学问题与必要对照是否保留；新增对照是否覆盖全部评价对象；统计定义是否一致；正文引用是否仍指向正确面板。不能用新的输入方案比较替代同几何真实/零新息对照。

数据来源和复现脚本见新图目录的source_manifest.json、figure_manifest.json、plot_figure10.py及README.txt。本次未新增训练或推理。
'''
(ROOT/'图10完整对照更新记录_20261020.txt').write_text(note,encoding='utf-8-sig')
print(json.dumps({'status':'pass','pages':33,'figure_page':25,'panels':4,'states_per_target':5,'science_checks':qa['science_checks']},ensure_ascii=False))
