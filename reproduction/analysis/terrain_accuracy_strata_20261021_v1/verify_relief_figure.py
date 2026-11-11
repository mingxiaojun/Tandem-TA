from pathlib import Path
import json
from pypdf import PdfReader
from lxml import etree
P=Path(__file__).resolve().parent/'figure_relief_comparison_v1'
pdf=PdfReader(P/'Terrain_relief_RMSE_comparison.pdf');assert len(pdf.pages)==1
page=pdf.pages[0];w=float(page.mediabox.width)/72*25.4;h=float(page.mediabox.height)/72*25.4
assert abs(w-169.16)<1e-4 and abs(h-76)<1e-4
fonts=[]
for k,obj in page['/Resources']['/Font'].items():
    f=obj.get_object()
    descendants=f.get('/DescendantFonts',[f])
    for child in descendants:
        child=child.get_object();descriptor=child['/FontDescriptor'].get_object()
        assert '/FontFile2' in descriptor or '/FontFile' in descriptor or '/FontFile3' in descriptor
        fonts.append(str(child['/BaseFont']))
text=page.extract_text()
assert 'TandemDA' in text and 'Single15' in text and 'Adapted OI' in text
assert '1.617' in text and '2.168' in text and '1.040' in text
svg=etree.parse(str(P/'Terrain_relief_RMSE_comparison.svg'))
labels=svg.xpath('//*[local-name()="text"]')
assert len(labels)>25 and not svg.xpath('//*[local-name()="image"]')
result=dict(status='PASS',pages=1,width_mm=w,height_mm=h,all_PDF_fonts_embedded=True,
            fonts=fonts,SVG_text_objects=len(labels),SVG_has_no_embedded_raster=True)
(P/'vector_qa.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result))
