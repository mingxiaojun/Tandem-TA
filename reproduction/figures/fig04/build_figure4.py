"""Figure 4: correct the difference-map colorbar label; preserve all geometry, fonts and data."""
from pathlib import Path
import sys,json,shutil,importlib.util,xml.etree.ElementTree as ET,hashlib,os
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'mplconfig')
os.environ['GDAL_DATA']=r'D:\Miniconda3\envs\qh_weather_lab\Library\share\gdal'
os.environ['PROJ_LIB']=r'D:\Miniconda3\envs\qh_weather_lab\Library\share\proj'
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator,FormatStrFormatter

ROOT=Path(__file__).resolve().parent;WORK=Path('C:\\Users\\mingx\\Documents\\ChatGPT\\AI资料同化')
OLD=WORK/'.review_tmp/naming_shortnames_20261016/figures/fig04_accuracy'
DATA=ROOT/'fig4_inputs'
OUT=ROOT/'figures/fig04';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(OLD.parent/'_support_fig456'))
CX=6089730;OLD_CY=5676900;WIDTH_MM=CX/36000
svg=ET.parse(OLD/'Figure04.svg').getroot()
OLD_W=float(svg.get('width').replace('pt',''))/72
OLD_H=float(svg.get('height').replace('pt',''))/72
SCALE=WIDTH_MM/25.4/OLD_W
ROW_MM=54.0;ROW_IN=ROW_MM/25.4/SCALE
METHODS=['Direct-DL','FiveScale','Single15','Stage1+OI']
COLORS=['#414141','#2166AC','#D95F02','#B3132B']
HATCHES=['','','///','\\\\']
POPS=['GHCNh permanent holdouts','RTMA land']
GROUPS=['Low relief','Medium relief','High relief']
GROUP_CENTERS=np.arange(3)*1.13
BAR_STEP=.24
BAR_WIDTH=.14
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dump=lambda p,v:Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')

def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 assert json.loads((DATA/'AGGREGATION_QA.json').read_text())['status']=='PASS'
 frame=pd.read_csv(DATA/'relief_four_methods.csv');assert len(frame)==24
 # Regenerate the accepted source once without writing to its directory.
 for n in ['figure04_data.npz','boxplot_data.npz','figure_metadata.json']:
  shutil.copy2(OLD/n,OUT/n)
 oldcode=(OLD/'plot_figure04.py').read_text(encoding='utf-8')
 oldcode=oldcode.replace("fig.savefig(HERE/'Figure04_preview.png',dpi=160,bbox_inches='tight',pad_inches=.07)","pass # Exports controlled by reproducible wrapper")
 (OUT/'plot_source.py').write_text(oldcode,encoding='utf-8')
 mod=load(OUT/'plot_source.py','fig4_source')
 base={}
 def capture(fig,out,name):
  fig.canvas.draw();b=fig.get_tightbbox(fig.canvas.get_renderer()).padded(.07)
  base['crop']=[float(b.x0),float(b.y0),OLD_W,OLD_H]
  base['size']=fig.get_size_inches().tolist()
  base['rects']=[[x*base['size'][0],y*base['size'][1],w*base['size'][0],h*base['size'][1]] for a in fig.axes for x,y,w,h in [a.get_position().bounds]]
  base['ylims']=[list(a.get_ylim()) for a in fig.axes[:2]]
  base['fonts']=[[t.get_fontsize() for t in a.texts] for a in fig.axes]
 mod.exports=capture;mod.finalize_figure_record=lambda *a,**k:None
 mod.main()
 shutil.copy2(DATA/'figure04_data.npz',OUT/'figure04_data.npz')
 shutil.copy2(DATA/'boxplot_data.npz',OUT/'boxplot_data.npz')
 code=oldcode.replace("letter(ax,'ef'[j])","letter(ax,'gh'[j])")
 code=code.replace('HRRR reference analysis','RTMA reference analysis').replace('TandemDA − Direct-DL | HRRR','Single15 − Direct-DL | RTMA').replace('TandemDA − Stage1+OI | HRRR','Single15 − Stage1+OI | RTMA')
 code=code.replace("COLORS=['#414141','#2166AC','#B3132B']","COLORS=['#414141','#D95F02','#B3132B']")
 code=code.replace("cb.set_label('RMSE (K)'","cb.set_label('ΔRMSE (K)'")
 code=code.replace('bounds=np.array([-1,-.7,-.5,-.3,-.2,-.1,-.05,-.02,.02,.05,.1,.2,.3,.5,.7,1])','bounds=np.round(np.linspace(-1,1,11),1)')
 code=code.replace('ticks=[-1,-.3,-.05,0,.05,.3,1]','ticks=np.round(np.linspace(-1,1,11),1)')
 (OUT/'plot_source.py').write_text(code,encoding='utf-8')
 mod=load(OUT/'plot_source.py','fig4_updated')
 from uniform_colors import diverging_uniform
 mod.diverging=diverging_uniform
 mod.display_name=lambda v:{'A':'Direct-DL','S':'Single15','B':'FiveScale'}.get(v,v)
 def export(fig,out,name):
  fig.canvas.draw();renderer=fig.canvas.get_renderer()
  fw,fh=fig.get_size_inches();axes=list(fig.axes);assert len(axes)==7
  rects=[[x*fw,y*fh,w*fw,h*fh] for a in axes for x,y,w,h in [a.get_position().bounds]]
  assert np.allclose(np.array(rects)[:,[0,2,3]],np.array(base['rects'])[:,[0,2,3]],atol=1e-8)
  # Letter g has a descender: restore the original exact row coordinates after automatic compaction.
  fw,fh=base['size'];fig.set_size_inches(fw,fh);rects=base['rects']
  axes[-1].set_axes_locator(None)
  for a,(x,y,w,h) in zip(axes,rects):a.set_position([x/fw,y/fh,w/fw,h/fh])
  legend_fs=float(axes[1].get_legend().get_texts()[0].get_fontsize())
  title_fs=float(axes[1].title.get_fontsize())
  assert axes[0].get_legend() is not None  # Retain panel a's legend per latest user request.
  fig.canvas.draw();renderer=fig.canvas.get_renderer()
  box_bottom=min(a.get_tightbbox(renderer).y0/fig.dpi for a in axes[2:4])
  map_top=max(a.get_tightbbox(renderer).y1/fig.dpi for a in axes[4:6])
  assert box_bottom>map_top
  split=(box_bottom+map_top)/2
  fig.set_size_inches(fw,fh+ROW_IN)
  for ai,(a,(x,y,w,h)) in enumerate(zip(axes,rects)):
   a.set_position([x/fw,(y+(ROW_IN if ai<4 else 0))/(fh+ROW_IN),w/fw,h/(fh+ROW_IN)])
  # Reuse the former external legend space: physical plot height rises from 33.5 to 41 mm.
  mm=lambda v:v/25.4/SCALE
  row_axes=[];value_labels=[];audit=[]
  for pi,pop in enumerate(POPS):
   x,_,w,_=rects[pi];x+=mm(3);w-=mm(3)
   ax=fig.add_axes([x/fw,(split+mm(8))/(fh+ROW_IN),w/fw,mm(41)/(fh+ROW_IN)])
   row_axes.append(ax)
   ax.spines[['top','right']].set_visible(False)
   for side in ['left','bottom']:ax.spines[side].set_linewidth(.65/SCALE)
   ax.grid(axis='y',color='#DFE5EB',lw=.45/SCALE,zorder=0);ax.set_axisbelow(True)
   ax.tick_params(direction='out',length=2.8/SCALE,width=.6/SCALE,pad=3/SCALE,labelsize=8/SCALE)
   ax.set_xlim(-.49,2.75);ax.set_ylim(0,2.72 if pi==0 else 2.10)
   ax.yaxis.set_major_locator(MultipleLocator(.5 if pi==0 else .4))
   ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
   ax.set_ylabel('RMSE (K)',fontsize=9/SCALE,labelpad=5/SCALE)
   # The caption identifies the evaluation populations; retain only panel letters.
   ax.text(-.10,1.035,f'({"ef"[pi]})',transform=ax.transAxes,ha='left',va='bottom',fontsize=15)
   ns=[int(frame[(frame.population==pop)&(frame.group==g)].iloc[0].spatial_units) for g in GROUPS]
   unit='stations' if pi==0 else 'cells'
   ax.set_xticks(GROUP_CENTERS,[f'{l}\n{n:,} {unit}' for l,n in zip(['Low','Medium','High'],ns)])
   # No redundant x-axis title; only mean RMSE values are plotted, as requested.
   for gi,g in enumerate(GROUPS):
    subset=frame[(frame.population==pop)&(frame.group==g)].set_index('method').loc[METHODS]
    assert (subset.configurations.values==[3,3,3,1]).all()
    for mi,m in enumerate(METHODS):
     r=subset.loc[m];xbar=GROUP_CENTERS[gi]+(mi-1.5)*BAR_STEP
     v,lo,hi=map(float,[r.RMSE_K,r.RMSE_CI95_low_K,r.RMSE_CI95_high_K])
     ax.bar(xbar,v,width=BAR_WIDTH,color=COLORS[mi],edgecolor='white',linewidth=.45/SCALE,hatch=HATCHES[mi],zorder=3)
     offset=1.05/41*ax.get_ylim()[1]
     t=ax.text(xbar,v+offset,f'{v:.3f}',ha='center',va='bottom',fontsize=legend_fs,color='#1A1A1A')
     value_labels.append(t)
     audit.append(dict(panel='ef'[pi],population=pop,group=g,method=m,RMSE=v,CI95=[lo,hi],spatial_units=ns[gi]))
  handles=[Patch(facecolor=c,edgecolor='white',linewidth=.4/SCALE,hatch=h,label=m) for c,h,m in zip(COLORS,HATCHES,METHODS)]
  legends=[ax.legend(handles=handles,loc='upper right',ncol=4,frameon=False,fontsize=legend_fs,
   handlelength=1.4,handleheight=.9,columnspacing=.85,handletextpad=.5,borderaxespad=.35) for ax in row_axes]
  crop=Bbox.from_bounds(base['crop'][0],base['crop'][1],OLD_W,OLD_H+ROW_IN)
  fig.canvas.draw();renderer=fig.canvas.get_renderer()
  bb=[t.get_window_extent(renderer) for t in value_labels]
  assert not any(bb[i].overlaps(bb[j]) for i in range(len(bb)) for j in range(i+1,len(bb))), 'Numeric labels overlap'
  for ax,legend in zip(row_axes,legends):
   lb=legend.get_window_extent(renderer);ab=ax.get_window_extent(renderer)
   assert lb.x0>=ab.x0 and lb.x1<=ab.x1 and lb.y0>=ab.y0 and lb.y1<=ab.y1,'Legend outside plotting body'
   assert not lb.overlaps(ax.title.get_window_extent(renderer)),'Legend overlaps panel title'
   for t in value_labels:
    if t.axes==ax:assert not lb.overlaps(t.get_window_extent(renderer))
   for t in [ax.yaxis.label,ax.title,*ax.get_xticklabels(),*value_labels]:
    b=t.get_window_extent(renderer)
    assert b.x0>=crop.x0*fig.dpi and b.x1<=crop.x1*fig.dpi,('Label outside crop',t.get_text(),b.bounds)
  final_rects=[[a.get_position().width*fw,a.get_position().height*(fh+ROW_IN)] for a in axes]
  assert np.allclose(final_rects,[[r[2],r[3]] for r in rects],atol=1e-8),(final_rects,rects)
  # Original export dimensions and original final Word width are both fixed.
  for ext in ['png','pdf','svg']:fig.savefig(OUT/f'Figure04.{ext}',dpi=500,bbox_inches=crop,pad_inches=0,facecolor='white')
  fig.savefig(OUT/'Figure04_preview.png',dpi=160,bbox_inches=crop,pad_inches=0,facecolor='white')
  cy=round(CX*(OLD_H+ROW_IN)/OLD_W)
  dump(OUT/'figure_manifest.json',dict(status='pending_visual_QA',layout='four rows: monthly, elevation, relief, maps',
   word_extent_emu=[CX,cy],size_mm=[WIDTH_MM,cy/36000],source_figure=sha(OLD/'Figure04.png'),
   original_six_axis_physical_sizes_preserved=True,station_results_reused_for_each_configuration=True,main_configuration="Single15",grid_reference="RTMA",
   monthly_previous_y_limits=base['ylims'],monthly_current_y_limits=[list(a.get_ylim()) for a in axes[:2]],original_crop=base['crop'],inserted_row_mm=ROW_MM,
   row_plot_height_mm=41,previous_row_plot_height_mm=41,
   relief_fonts_pt=dict(axis_label=9,tick=8,value=legend_fs*SCALE,legend=legend_fs*SCALE,panel_title=title_fs*SCALE),
   matched_reference_native_font_sizes=dict(panel_b_legend=legend_fs,panel_b_title=title_fs),
   relief_titles_shown=False,panel_letters_retained=True,panel_a_legend_retained=True,relief_error_bars_shown=False,
   relief_geometry=dict(group_centers=GROUP_CENTERS.tolist(),bar_width=BAR_WIDTH,bar_step=BAR_STEP,
    between_group_clear_gap=1.13-3*BAR_STEP-BAR_WIDTH,within_group_clear_gap=BAR_STEP-BAR_WIDTH,
    bar_width_fraction_of_previous=(BAR_WIDTH/3.24)/(.185/3.16),
    between_group_clear_gap_factor=((1.13-3*BAR_STEP-BAR_WIDTH)/3.24)/((1-3*.24-.185)/3.16)),
   intervals_retained_in_data=True,legend='separate internal upper-right legends in e and f',redundant_x_title_removed=True,value_labels_nonoverlapping=True,
   input_hashes={n:sha(DATA/n) for n in ['figure04_data.npz','relief_four_methods.csv','relief_paired_intervals.csv']},
   bars=audit,all_displayed_OI='validation-adapted Stage1+OI',physical_word_scale=SCALE))
 mod.exports=export;mod.finalize_figure_record=lambda *a,**k:None
 mod.main()
 for n in ['relief_four_methods.csv','relief_paired_intervals.csv','figure04_numeric_summary.json']:
  shutil.copy2(DATA/n,OUT/n)
 print(json.dumps(json.loads((OUT/'figure_manifest.json').read_text())['size_mm']))

if __name__=='__main__':main()
