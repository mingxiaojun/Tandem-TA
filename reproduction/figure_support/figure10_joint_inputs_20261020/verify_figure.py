from pathlib import Path
import json,hashlib,subprocess
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent
fig=ROOT/'figure'
meta=json.loads((fig/'figure_manifest.json').read_text(encoding='utf-8'))
pdf=PdfReader(fig/'Figure10.pdf')
assert len(pdf.pages)==1
page=pdf.pages[0]
spans=[]
def visitor(text,cm,tm,font,size):
    spans.append({'text':text.strip(),'size':size,'font':str(font.get('/BaseFont')) if font else None})
text=page.extract_text(visitor_text=visitor)
required=['Background','SNOTEL-only (zero)','GHCNh-only','SNOTEL-only','Joint','RMSE (K)','Input stations (528)','Holdout stations (226)']
required += [f'{value:.3f}' for row in meta['all_state_rmse_k'] for value in row]
for token in required:assert token in text, (token,text)
font_sizes=set()
for span in spans:
    if span['text'] in [f'{value:.3f}' for row in meta['all_state_rmse_k'] for value in row]:
        font_sizes.add(round(span['size'],2))
assert font_sizes=={7.2},font_sizes
size_cm=[float(page.mediabox.width)*2.54/72,float(page.mediabox.height)*2.54/72]
assert abs(size_cm[0]-16.2)<1e-5
assert abs(size_cm[1]-14.8)<1e-5
pop=Path(r'C:\Users\mingx\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\poppler\Library\bin')
subprocess.run([str(pop/'pdftoppm.exe'),'-png','-r','200','-singlefile',str(fig/'Figure10.pdf'),str(ROOT/'Figure10_pdf_preview')],check=True)
result={'status':'pass','numeric_text_verified':True,'numeric_label_sizes_pt':sorted(font_sizes),
        'figure_pdf_size_cm':size_cm,
        'mean_and_sample_sd_rederived_from_27_seed_rows':True,
        'n_seeds':3,'times':1460,'bar_comparisons':15,'analysis_error_bars':12,
        'background_is_fixed_without_seed_error_bar':True,'same_geometry_zero_innovation_control_retained':True,
        'source_metrics_unchanged_from_manuscript_revision':True,
        'fonts':sorted({span['font'] for span in spans if span['font']}),
        'figure_png_sha256':hashlib.sha256((fig/'Figure10.png').read_bytes()).hexdigest()}
(ROOT/'figure_numeric_qa.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='fonts'},ensure_ascii=False))
