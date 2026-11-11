"""Reproduce the approved one-row, two-column SNOTEL Figure 10.

Use the existing qh_weather_lab environment and locally cached Natural Earth
boundaries. Input files are frozen copies, with hashes in source_manifest.json.
The two original standalone figures remain unchanged.
"""
from pathlib import Path
import csv,json,hashlib,warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap,Normalize,to_rgb
from matplotlib.ticker import FuncFormatter,MaxNLocator
import cartopy.crs as ccrs
import cartopy.feature as cf
import cartopy.io.shapereader as shpreader
from cartopy.io import DownloadWarning

ROOT=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources=json.loads((ROOT/'source_manifest.json').read_text(encoding='utf-8'))
for s in sources['sources']:assert sha(ROOT/s['local'])==s['sha256']
proof=json.loads((ROOT/'source_data/STATISTICS_VERIFIED.json').read_text(encoding='utf-8'))
assert proof['status']=='pass'
assert proof['plot_data_sha256']==sha(ROOT/'source_data/figure10_data.npz')
with np.load(ROOT/'source_data/figure10_data.npz',allow_pickle=False) as z:
    assert z['states'].tolist()==['stage1','zero','real']
    assert z['seeds'].tolist()==[2026,2027,2028]
    values=z['rmse_k'].copy();seed_values=z['seed_rmse_k'].copy()
    assert int(z['record_count'])==327884 and int(z['time_count'])==1460
np.testing.assert_allclose(values[1:],seed_values.mean(axis=0),rtol=0,atol=1e-12)
with (ROOT/'source_data/snotel_stations.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
lon=np.array([float(v['longitude']) for v in rows]);lat=np.array([float(v['latitude']) for v in rows]);roles=np.array([v['role'] for v in rows])
assert len(rows)==754 and (roles=='input').sum()==528 and (roles=='holdout').sum()==226
with np.load(ROOT/'source_data/terrain_plot_data.npz') as z:
    glat,glon,elevation=(z[k] for k in ('latitude','longitude','elevation_m'))

font_manager.findfont('Times New Roman',fallback_to_default=False)
plt.rcParams.update({'font.family':'Times New Roman','font.size':7.2,'mathtext.fontset':'stix',
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.linewidth':.5,'savefig.facecolor':'white'})
warnings.filterwarnings('error',category=DownloadWarning)
boundaries=[]
for category,name in [('physical','coastline'),('cultural','admin_0_boundary_lines_land'),('cultural','admin_1_states_provinces_lakes')]:
    p=Path(shpreader.natural_earth(resolution='50m',category=category,name=name))
    boundaries.append({'name':name,'path':str(p),'sha256':sha(p)})

width_cm,height_cm=16.2,8.4
fig=plt.figure(figsize=(width_cm/2.54,height_cm/2.54))
map_left,map_width,top=.055,.47,.935
map_height=(map_width*width_cm*16.1/21)/height_cm
bottom=top-map_height
ax=fig.add_axes([map_left,bottom,map_width,map_height],projection=ccrs.PlateCarree())
ax.set_extent([-124.,-103.,32.,48.10],crs=ccrs.PlateCarree())
gray=ListedColormap(plt.colormaps['Greys'](np.linspace(.02,.76,256)))
mesh=ax.pcolormesh(glon,glat,elevation,cmap=gray,norm=Normalize(-100,4500),
    shading='auto',transform=ccrs.PlateCarree(),rasterized=True,zorder=0)
for feature,width,color in [(cf.COASTLINE,.35,'#252525'),(cf.BORDERS,.35,'#252525'),(cf.STATES,.22,'#777777')]:
    ax.add_feature(feature.with_scale('50m'),edgecolor=color,facecolor='none',linewidth=width,zorder=2)
ax.set_xticks(np.arange(-124,-102,4),crs=ccrs.PlateCarree())
ax.set_yticks(np.arange(32,49,2),crs=ccrs.PlateCarree())
ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{abs(v):g}°W'))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}°N'))
ax.tick_params(which='major',length=2.4,width=.5,pad=2,labelsize=7.2)
ax.gridlines(xlocs=np.arange(-124,-102,4),ylocs=np.arange(32,49,2),color='#999999',linewidth=.2,alpha=.45,zorder=3)
stations=[]
for role,marker,color,size,label in [('input','o','#2166AC',3.1,'Input stations (528)'),('holdout','^','#D95F02',6.2,'Holdout stations (226)')]:
    mask=roles==role
    stations.append(ax.scatter(lon[mask],lat[mask],s=size,marker=marker,c=color,edgecolors='white',linewidths=.15,
      transform=ccrs.PlateCarree(),zorder=5 if role=='input' else 6,label=label))
legend=fig.legend(handles=stations,loc='center',bbox_to_anchor=(map_left+map_width/2,.157),ncol=2,
    frameon=False,fontsize=7.2,handletextpad=.3,columnspacing=1.1,borderpad=0,markerscale=1.6)
cax=fig.add_axes([map_left+.022,.075,map_width-.044,.017])
cbar=fig.colorbar(mesh,cax=cax,orientation='horizontal',ticks=[0,1000,2000,3000,4500])
cbar.set_label('Elevation (m)',fontsize=7.2,labelpad=2)
cbar.ax.tick_params(labelsize=6.5,length=2,pad=1.8);cbar.outline.set_linewidth(.4)

barax=fig.add_axes([.625,bottom,.362,map_height])
barax.spines[['top','right']].set_visible(False)
barax.grid(axis='y',color='#d4dce4',linewidth=.4,zorder=0)
barax.tick_params(labelsize=7.2,length=2,pad=2)
barax.set_axisbelow(True);barax.set_xlim(-.65,2.65);barax.set_ylim(0,float(values.max())*1.18)
barax.yaxis.set_major_locator(MaxNLocator(nbins=6,min_n_ticks=4))
barax.set_xticks(np.arange(3),['Stage1','TandemDA\nZero\ninnovation','TandemDA\nSNOTEL\ninnovation'])
barax.tick_params(axis='x',length=0,pad=4)
barax.set_ylabel('SNOTEL RMSE (K)',fontsize=7.85,labelpad=3.3)
blue='#2166AC';stage1='#667B8E';tint=tuple(.80+.20*c for c in to_rgb(blue))
labels=[]
for i,value in enumerate(values):
    barax.bar(i,float(value),width=.42,facecolor=[stage1,tint,blue][i],edgecolor=[stage1,blue,blue][i],
      linewidth=.55,hatch=[None,'//',None][i],zorder=3)
    labels.append(barax.annotate(f'{value:.3f}',(i,float(value)),xytext=(0,3.5),textcoords='offset points',
      ha='center',va='bottom',fontsize=7.2,color='#202020'))
panel_labels=[fig.text(map_left,.985,'(a)',fontsize=9,fontweight='bold',va='top'),
              fig.text(.625,.985,'(b)',fontsize=9,fontweight='bold',va='top')]
fig.canvas.draw();renderer=fig.canvas.get_renderer()
xt=[t.get_window_extent(renderer) for t in barax.get_xticklabels()]
assert not any(xt[i].overlaps(xt[j]) for i in range(len(xt)) for j in range(i+1,len(xt))), 'Bar tick labels overlap'
assert all(fig.bbox.contains(b.x0,b.y0) and fig.bbox.contains(b.x1,b.y1) for b in xt)
for label in labels:
    b=label.get_window_extent(renderer);box=barax.get_window_extent(renderer)
    assert box.contains(b.x0,b.y0) and box.contains(b.x1,b.y1)
np.testing.assert_allclose([p.get_height() for p in barax.patches],values,rtol=0,atol=0)
assert len(barax.patches)==3
assert [len(a.get_offsets()) for a in stations]==[528,226]
fig.savefig(ROOT/'Figure10_preview.png',dpi=200)
fig.savefig(ROOT/'Figure10.png',dpi=600)
fig.savefig(ROOT/'Figure10.pdf',dpi=450)
fig.savefig(ROOT/'Figure10.svg',dpi=450)
fig.savefig(ROOT/'Figure10.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
meta={'status':'rendered_pending_agent_visual_QA','layout':'1 row x 2 columns',
 'placement':'full text column of the current one-column A4 manuscript','panel_count':2,'canvas_cm':[width_cm,height_cm],
 'axes_rectangles':{'map':list(ax.get_position().bounds),'rmse':list(barax.get_position().bounds)},
 'source_manifest':'source_manifest.json','generator':'plot_figure10.py','generator_sha256':sha(Path(__file__)),
 'font':'Times New Roman','final_tick_label_font_pt':7.2,'final_rmse_axis_label_font_pt':7.85,'panel_label_font_pt':9,
 'original_in_document_bar_label_size_pt':sources['original_in_document_bar_label_size_pt'],
 'station_counts':[len(a.get_offsets()) for a in stations],'coordinates_thinned_or_jittered':False,
 'rmse_k':values.tolist(),'displayed_rmse':[f'{v:.3f}' for v in values],'bar_heights_unchanged':True,
 'statistical_definition_unchanged':True,'bar_axis_starts_at_zero':True,'error_bars':'Not displayed, consistent with original Figure 10.',
 'color_roles_and_hatching_preserved':True,'original_standalone_files_unchanged':True,
 'map_extent':[-124.,-103.,32.,48.10],'terrain_limits_m':[-100,4500],
 'cartographic_boundaries':boundaries,'new_training_or_inference':False,
 'outputs':{p.name:sha(p) for p in ROOT.glob('Figure10.*')}}
(ROOT/'figure_manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'status':meta['status'],'counts':meta['station_counts'],'rmse':meta['rmse_k'],'dimensions_cm':meta['canvas_cm']}))
plt.close(fig)
