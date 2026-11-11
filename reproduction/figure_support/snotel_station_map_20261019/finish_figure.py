from pathlib import Path
import json,hashlib
from pypdf import PdfReader
from PIL import Image
r=Path(__file__).resolve().parent
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=json.loads((r/'figure_manifest.json').read_text(encoding='utf-8'))
assert m['plotted_counts']==[528,226]
for name,sha in m['outputs'].items():assert h(r/name)==sha
pdf=PdfReader(r/'SNOTEL_station_distribution.pdf')
assert len(pdf.pages)==1
for word in ['Input stations (528)','Holdout stations (226)','Elevation (m)']:assert word in pdf.pages[0].extract_text()
assert Image.open(r/'SNOTEL_station_distribution.png').size==(4020,3630)
m.update(status='agent_visual_QA_passed',visual_qa={'evaluator':'Codex agent','inspected':['SNOTEL_station_distribution_preview.png','PDF_export_QA.png'],'placement_width_cm':17.018,'findings':'Both station groups are distinguished by color and shape; geographic ticks, external legend and elevation colorbar are readable and unclipped. Northernmost symbols remain inside the padded map. Dense station clusters retain their original coordinates without jitter or thinning.','new_figure_not_yet_inserted_into_manuscript':True})
(r/'figure_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(r/'README.txt').write_text('SNOTEL站点空间分布图\n\n单幅地形底图，叠加528个输入站和226个留出站。分组与图10冻结试验一致，地形为现有图1采用的目标网格GLO-30高程。地图显示固定站点身份；各时次只使用其中有有效观测的输入站。\n\n图片尚未并入论文，未分配正式图号。建议展示宽度约17 cm。PNG和TIFF为600 dpi，PDF和SVG保留站点、线条及文字的矢量元素，地形底图为栅格。\n\n图注见图注.txt。绘图脚本为plot_snotel_map.py，输入数据在source_data文件夹；source_audit.json保留原始来源与哈希，figure_manifest.json保留样式、导出文件与版面检查记录。可使用已有qh_weather_lab环境执行run_plot.ps1；需要numpy、matplotlib、cartopy及Times New Roman字体，以及Natural Earth 50m边界缓存。\n',encoding='utf-8-sig')
print('Figure checks passed; ready for standalone delivery.')
