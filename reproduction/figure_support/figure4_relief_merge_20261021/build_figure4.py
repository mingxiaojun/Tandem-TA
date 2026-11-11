"""Append verified relief panels to Figure 4 without resampling original pixels."""
from pathlib import Path
import json, hashlib, subprocess
from copy import deepcopy
import numpy as np
from PIL import Image
from lxml import etree as E
from pypdf import PdfReader, PdfWriter, Transformation

HERE=Path(__file__).resolve().parent
WORK=HERE.parent.parent
OLD=WORK/'.review_tmp/naming_shortnames_20261016/figures/fig04_accuracy'
DATA=WORK/'analysis_outputs/terrain_accuracy_strata_20261021_v1'
OUT=HERE/'figure4'
OUT.mkdir(exist_ok=True)
CX=6089730; CY=5676900
WIDTH_MM=CX/36000; OLD_HEIGHT_MM=CY/36000
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
dump=lambda p,v: Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')

# Reuse the approved source-backed chart. Only labels and vertical layout change.
source=(DATA/'plot_relief_bars.py').read_text(encoding='utf-8')
source=source.replace("HERE=Path(__file__).resolve().parent",f"HERE=Path({str(DATA)!r})")
source=source.replace("OUT=HERE/'figure_relief_comparison_v1'",f"OUT=Path({str(OUT/'new_panels')!r})")
source=source.replace('figsize=(169.16/25.4,76/25.4)',f'figsize=({WIDTH_MM}/25.4,52/25.4)')
source=source.replace('[left,.260,.400,.545]','[left,.280,.400,.450]')
source=source.replace('{"ab"[pi]}','{"gh"[pi]}')
source=source.replace('width_mm=169.16,height_mm=76',f'width_mm={WIDTH_MM},height_mm=52')
source=source.replace('（a）永久留出站；（b）HRRR陆地格点','（g）永久留出站；（h）HRRR陆地格点')
effective_dpi=6225/(WIDTH_MM/25.4)
source=source.replace('dpi=600)',f'dpi={effective_dpi!r})')
row_script=HERE/'plot_new_row.py';row_script.write_text(source,encoding='utf-8')
subprocess.run([r'D:\Miniconda3\envs\biasnet\python.exe',str(row_script)],check=True)

old_file=OLD/'Figure04.png'
assert sha(old_file)=='011131c1b9cb98013b9177b159e7c9e19175f8bd588fab87671fc3e14883733d'
old=Image.open(old_file).convert('RGBA')
row_file=OUT/'new_panels/Terrain_relief_RMSE_comparison.png'
row=Image.open(row_file).convert('RGBA')
assert row.width==old.width,(row.size,old.size)
gap=round(1/25.4*effective_dpi)
canvas=Image.new('RGBA',(old.width,old.height+gap+row.height),'white')
canvas.paste(old,(0,0));canvas.paste(row,(0,old.height+gap))
assert np.array_equal(np.asarray(old),np.asarray(canvas)[:old.height]),'Original panel pixels altered'
combined_cy=round(CY*canvas.height/old.height)
combined_mm=combined_cy/36000
canvas.save(OUT/'Figure04.png',dpi=(effective_dpi,effective_dpi))
preview=canvas.copy();preview.thumbnail((1500,2000),Image.Resampling.LANCZOS)
preview.save(OUT/'Figure04_preview.png')

# Vector PDF: retain original vector artwork at its current Word physical size.
wpt=WIDTH_MM/25.4*72;hpt=combined_mm/25.4*72
old_hpt=OLD_HEIGHT_MM/25.4*72
row_hpt=row.height/old.height*old_hpt
writer=PdfWriter();page=writer.add_blank_page(wpt,hpt)
old_page=PdfReader(OLD/'Figure04.pdf').pages[0]
old_matrix=Transformation().scale(wpt/float(old_page.mediabox.width),old_hpt/float(old_page.mediabox.height)).translate(0,hpt-old_hpt)
page.merge_transformed_page(old_page,old_matrix)
row_page=PdfReader(OUT/'new_panels/Terrain_relief_RMSE_comparison.pdf').pages[0]
page.merge_transformed_page(row_page,Transformation().scale(wpt/float(row_page.mediabox.width),row_hpt/float(row_page.mediabox.height)))
writer.add_metadata({'/Title':'Figure 4: time, space, and local relief comparisons','/Creator':'Source-backed append; original panels preserved'})
with (OUT/'Figure04.pdf').open('wb') as f:writer.write(f)

# Editable SVG composition. Keep the existing panel elements and fonts intact.
svg_ns='http://www.w3.org/2000/svg'
svg=E.Element('{'+svg_ns+'}svg',nsmap={None:svg_ns,'xlink':'http://www.w3.org/1999/xlink'})
svg.set('width',f'{wpt}pt');svg.set('height',f'{hpt}pt');svg.set('viewBox',f'0 0 {wpt} {hpt}')
for svg_file,y,height,prefix in [(OLD/'Figure04.svg',0,old_hpt,'original_'),(OUT/'new_panels/Terrain_relief_RMSE_comparison.svg',hpt-row_hpt,row_hpt,'relief_')]:
    inner=E.parse(str(svg_file)).getroot()
    id_map={x.get('id'):prefix+x.get('id') for x in inner.iter() if x.get('id')}
    for x in inner.iter():
        for k,v in list(x.attrib.items()):
            if k=='id':x.set(k,id_map[v]);continue
            if v.startswith('#') and v[1:] in id_map:v='#'+id_map[v[1:]]
            for old_id,new_id in id_map.items():v=v.replace('url(#'+old_id+')','url(#'+new_id+')')
            x.set(k,v)
    inner.set('x','0');inner.set('y',str(y));inner.set('width',str(wpt));inner.set('height',str(height));inner.set('preserveAspectRatio','none')
    svg.append(inner)
E.ElementTree(svg).write(OUT/'Figure04.svg',encoding='utf-8',xml_declaration=True)
for filename in ['primary_relief_scores.csv','primary_relief_paired_intervals.csv']:
    (OUT/filename).write_bytes((DATA/filename).read_bytes())
dump(OUT/'figure_manifest.json',{
    'status':'pending_visual_QA','source_main_sha256':'d73346506bead86bd878f92afc224436bc8f6308d57dc21d4aba68bb6a6e830d',
    'original_figure':{'file':str(old_file),'sha256':sha(old_file),'pixel_size':list(old.size),'word_extent_emu':[CX,CY]},
    'original_panels_pixel_identical':True,'original_panel_physical_size_preserved':True,
    'new_panels':'g and h; labels, compact vertical layout; all approved font sizes preserved',
    'word_extent_emu':[CX,combined_cy],'size_mm':[WIDTH_MM,combined_mm],'pixel_size':list(canvas.size),
    'uncertainty':'a,b: seed minimum to maximum; g,h: 2000 shared seven-day block-bootstrap pointwise 95% RMSE intervals',
    'new_data':{n:sha(DATA/n) for n in ['primary_relief_scores.csv','primary_relief_paired_intervals.csv']},
    'output_hashes':{p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.png','.pdf','.svg','.csv']},
    'generator':str(Path(__file__)), 'generator_sha256':sha(__file__)
})
print(json.dumps({'figure_size_mm':[WIDTH_MM,combined_mm],'original_pixels_unchanged':True,'output':str(OUT)},ensure_ascii=False))
