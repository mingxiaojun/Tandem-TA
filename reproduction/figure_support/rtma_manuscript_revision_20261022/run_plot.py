from pathlib import Path
import sys,os,importlib.util,json,xml.etree.ElementTree as ET
W=Path(__file__).resolve().parent;WS=W.parents[1];F=W/'figures'
os.environ['MPLCONFIGDIR']=str(W/'mplconfig')
os.environ['GDAL_DATA']=r'D:\Miniconda3\envs\qh_weather_lab\Library\share\gdal'
os.environ['PROJ_LIB']=r'D:\Miniconda3\envs\qh_weather_lab\Library\share\proj'
sys.dont_write_bytecode=True
import matplotlib
matplotlib.use('Agg')
from matplotlib.transforms import Bbox
import matplotlib.pyplot as plt
n=int(sys.argv[1]);folder=F/f'fig{n:02d}'
print('Rendering figure',n,flush=True)
files={2:'plot_figure02.py',3:'plot_figure03.py',5:'plot_figure05.py',6:'plot.py',7:'plot_figure07.py',8:'plot.py',9:'plot_figure09.py',10:'plot_figure10.py'}
originals={2:WS/'.review_tmp/chapter3_section31_20261016/figure2_arrow_revision/fig02_two_stage_framework/Figure02.svg',3:Path('H:/TandemDA_ThreeBranch_4Fold/workbench/paper_figures_20261015_v16/fig03_background_bias/Figure03.svg'),5:WS/'.review_tmp/naming_shortnames_20261016/figures/fig05_observation/Figure05.svg',6:WS/'.review_tmp/naming_shortnames_20261016/figures/fig06_network_distance/Figure06.svg',7:WS/'.review_tmp/oi_unified_figure4_20261021/fig07/Figure07.svg',8:WS/'.review_tmp/naming_shortnames_20261016/figures/fig08_cold_warm_cases/Figure08.svg',9:WS/'.review_tmp/oi_unified_figure4_20261021/fig09/Figure09.svg'}
p=folder/files[n]
if n==10:
    import runpy
    runpy.run_path(str(p),run_name='__main__');sys.exit(0)
svg=ET.parse(originals[n]).getroot();ow=float(svg.get('width').replace('pt',''))/72;oh=float(svg.get('height').replace('pt',''))/72
spec=importlib.util.spec_from_file_location(f'render_figure_{n}',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
print('Source imported',flush=True)
def export(fig,out,name):
    print('Exporting',name,flush=True)
    fig.canvas.draw();ren=fig.canvas.get_renderer();bb=fig.get_tightbbox(ren).padded(.07)
    crop=Bbox.from_bounds(bb.x0+(bb.width-ow)/2,bb.y0+(bb.height-oh)/2,ow,oh)
    for ext in ['png','pdf','svg']:
        print('Saving',ext,flush=True)
        fig.savefig(out/f'{name}.{ext}',dpi=500,bbox_inches=crop,pad_inches=0,facecolor='white')
    fig.savefig(out/f'{name}_preview.png',dpi=150,bbox_inches=crop,pad_inches=0,facecolor='white')
    texts=[dict(text=t.get_text(),fontsize=t.get_fontsize()) for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
    (out/'final_export_audit.json').write_text(json.dumps(dict(size_inches=[ow,oh],crop_inches=list(crop.bounds),texts=texts,old_export_size_preserved=True),ensure_ascii=False,indent=2),encoding='utf-8')
mod.exports=export
sys.argv=[str(p)]+(['--final'] if n==2 else [])
if n==2:
    for fn in ['stage1','stage2','five_scale']:
        original_fn=getattr(mod,fn)
        def traced(fn=fn,original_fn=original_fn):
            print('Building',fn,flush=True);original_fn();print('Built',fn,flush=True)
        setattr(mod,fn,traced)
mod.main()
print(f'Figure {n} exported')
