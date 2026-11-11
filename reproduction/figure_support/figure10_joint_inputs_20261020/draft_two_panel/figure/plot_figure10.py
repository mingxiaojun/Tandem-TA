"""Figure 10: original SNOTEL map and frozen three-input comparison.

Run with run_plot.ps1 using the previously verified qh_weather_lab GIS runtime.
All experiment inputs are frozen copies with hashes in source_manifest.json.
"""
from pathlib import Path
import csv,json,hashlib,warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap,Normalize
from matplotlib.ticker import FuncFormatter,MaxNLocator
import cartopy.crs as ccrs
import cartopy.feature as cf
import cartopy.io.shapereader as shpreader
from cartopy.io import DownloadWarning

ROOT=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources=json.loads((ROOT/'source_manifest.json').read_text(encoding='utf-8'))
for s in sources['sources']:assert sha(ROOT/s['local'])==s['sha256']
def csv_rows(name):
    with (ROOT/'source_data'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
raw=csv_rows('metrics_by_seed.csv');summary=csv_rows('metrics_mean_sd.csv')
targets=['GHCNh holdouts','SNOTEL holdouts','HRRR land grid']
schemes=['GHCNh-only','SNOTEL-only','Joint']
expected_records=[136290,327884,505414040]
assert len(raw)==27 and len(summary)==9
means=np.zeros((3,3));stds=np.zeros((3,3));seed_values=np.zeros((3,3,3))
for i,target in enumerate(targets):
    for j,scheme in enumerate(schemes):
        selected=sorted([r for r in raw if r['Target']==target and r['InputScheme']==scheme],key=lambda r:int(r['Seed']))
        assert [int(r['Seed']) for r in selected]==[2026,2027,2028]
        assert all(int(r['TimeCount'])==1460 and int(r['Records'])==expected_records[i] for r in selected)
        v=np.array([float(r['RMSE_K']) for r in selected])
        seed_values[i,j]=v;means[i,j]=v.mean();stds[i,j]=v.std(ddof=1)
        stored=[r for r in summary if r['Target']==target and r['InputScheme']==scheme]
        assert len(stored)==1
        np.testing.assert_allclose([means[i,j],stds[i,j]],[float(stored[0]['RMSE_K_mean']),float(stored[0]['RMSE_K_seed_sd'])],rtol=0,atol=1e-12)
rows=csv_rows('snotel_stations.csv')
lon=np.array([float(v['longitude']) for v in rows]);lat=np.array([float(v['latitude']) for v in rows]);roles=np.array([v['role'] for v in rows])
assert len(rows)==754 and (roles=='input').sum()==528 and (roles=='holdout').sum()==226
with np.load(ROOT/'source_data/terrain_plot_data.npz') as z:
    glat,glon,elevation=(z[k] for k in ('latitude','longitude','elevation_m'))

font_manager.findfont('Times New Roman',fallback_to_default=False)
plt.rcParams.update({'font.family':'Times New Roman','font.size':7.2,'mathtext.fontset':'stix',
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.linewidth':.5,'hatch.linewidth':.3,'savefig.facecolor':'white'})
warnings.filterwarnings('error',category=DownloadWarning)
boundaries=[]
for category,name in [('physical','coastline'),('cultural','admin_0_boundary_lines_land'),('cultural','admin_1_states_provinces_lakes')]:
    p=Path(shpreader.natural_earth(resolution='50m',category=category,name=name))
    boundaries.append({'name':name,'path':str(p),'sha256':sha(p)})

# Retain the original canvas and every map layout/formatting parameter.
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

barax=fig.add_axes([.605,bottom,.382,map_height])
barax.spines[['top','right']].set_visible(False)
barax.grid(axis='y',color='#d4dce4',linewidth=.4,zorder=0)
barax.tick_params(labelsize=7.2,length=2,pad=2)
barax.set_axisbelow(True);barax.set_xlim(-.48,2.48);barax.set_ylim(0,2.65)
barax.yaxis.set_major_locator(MaxNLocator(nbins=6,min_n_ticks=4))
barax.set_xticks(np.arange(3),['GHCNh\nholdouts','SNOTEL\nholdouts','HRRR\nland grid'])
barax.tick_params(axis='x',length=0,pad=4)
barax.set_ylabel('RMSE (K)',fontsize=7.85,labelpad=3.3)
colors=['#2166AC','#D95F02','#009E73'];hatches=[None,'//','xx']
labels=[];bars=[];errorbars=[]
for j,scheme in enumerate(schemes):
    x=np.arange(3)+(j-1)*.30
    bar=barax.bar(x,means[:,j],width=.24,facecolor=colors[j],edgecolor='#404040',
                 linewidth=.3,hatch=hatches[j],label=scheme,zorder=3)
    # Black error bars show sample SD of separately scored seed metrics.
    err=barax.errorbar(x,means[:,j],yerr=stds[:,j],fmt='none',ecolor='#171717',
                      elinewidth=.5,capsize=1.8,capthick=.5,zorder=4)
    bars.append(bar);errorbars.append(err)
    for i,(xp,value,sd) in enumerate(zip(x,means[:,j],stds[:,j])):
        labels.append(barax.annotate(f'{value:.3f}',(xp,value+sd),xytext=(0,3.5),textcoords='offset points',
                                    ha='center',va='bottom',fontsize=7.2,color='#202020'))
method_legend=fig.legend(handles=[b[0] for b in bars],labels=schemes,loc='center',bbox_to_anchor=(.796,.090),
                       ncol=1,frameon=False,fontsize=7.2,handletextpad=.5,handlelength=1.5,borderpad=0,labelspacing=.35)
panel_labels=[fig.text(map_left,.985,'(a)',fontsize=9,fontweight='bold',va='top'),
              fig.text(.605,.985,'(b)',fontsize=9,fontweight='bold',va='top')]
fig.canvas.draw();renderer=fig.canvas.get_renderer()
xt=[t.get_window_extent(renderer) for t in barax.get_xticklabels()]
assert not any(xt[i].overlaps(xt[j]) for i in range(len(xt)) for j in range(i+1,len(xt))), 'Bar tick labels overlap'
assert all(fig.bbox.contains(b.x0,b.y0) and fig.bbox.contains(b.x1,b.y1) for b in xt)
label_boxes=[t.get_window_extent(renderer) for t in labels]
assert not any(label_boxes[i].overlaps(label_boxes[j]) for i in range(9) for j in range(i+1,9)), 'Numeric labels overlap'
for box in label_boxes:
    assert barax.get_window_extent(renderer).contains(box.x0,box.y0) and barax.get_window_extent(renderer).contains(box.x1,box.y1)
lb=method_legend.get_window_extent(renderer)
assert fig.bbox.contains(lb.x0,lb.y0) and fig.bbox.contains(lb.x1,lb.y1)
assert all(not lb.overlaps(box) for box in xt)
np.testing.assert_allclose([p.get_height() for p in barax.patches],means.T.ravel(),rtol=0,atol=0)
for j,err in enumerate(errorbars):
    segments=err[2][0].get_segments()
    for i,segment in enumerate(segments):
        np.testing.assert_allclose(segment[:,1],[means[i,j]-stds[i,j],means[i,j]+stds[i,j]],rtol=0,atol=1e-12)
assert len(barax.patches)==9
assert [len(a.get_offsets()) for a in stations]==[528,226]
fig.savefig(ROOT/'Figure10_preview.png',dpi=200)
fig.savefig(ROOT/'Figure10.png',dpi=600)
fig.savefig(ROOT/'Figure10.pdf',dpi=450)
fig.savefig(ROOT/'Figure10.svg',dpi=450)
fig.savefig(ROOT/'Figure10.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
caption='图10 冻结模型在不同观测输入下的分析表现。（a）SNOTEL输入站和留出站分布；（b）三种输入方案在两类留出站及HRRR陆地格点上的RMSE。柱高和误差棒分别表示三个种子的均值和标准差。'
(ROOT/'Figure10_caption.txt').write_text(caption+'\n',encoding='utf-8')
meta={'status':'rendered_pending_agent_visual_QA','layout':'1 row x 2 columns',
 'placement':'full text column of the current one-column A4 manuscript','panel_count':2,'canvas_cm':[width_cm,height_cm],
 'axes_rectangles':{'map':list(ax.get_position().bounds),'rmse':list(barax.get_position().bounds)},
 'source_manifest':'source_manifest.json','generator':'plot_figure10.py','generator_sha256':sha(Path(__file__)),
 'font':'Times New Roman','font_sizes_pt':sources['font_sizes_pt'],
 'station_counts':[len(a.get_offsets()) for a in stations],'coordinates_thinned_or_jittered':False,
 'targets':targets,'schemes':schemes,'seeds':[2026,2027,2028],
 'rmse_mean_k':means.tolist(),'rmse_seed_sd_k':stds.tolist(),'seed_rmse_k':seed_values.tolist(),
 'time_count':1460,'records_per_seed':dict(zip(targets,expected_records)),
 'statistic':'Mean and sample SD (ddof=1) of 3 separately scored seed RMSEs',
 'bar_axis_starts_at_zero':True,'error_bars':'Seed SD; not temporal confidence intervals',
 'all_source_points_included':True,'original_map_parameters_preserved':True,
 'map_extent':[-124.,-103.,32.,48.10],'terrain_limits_m':[-100,4500],
 'cartographic_boundaries':boundaries,'new_training_or_inference':False,
 'outputs':{p.name:sha(p) for p in ROOT.glob('Figure10.*')}}
(ROOT/'figure_manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'status':meta['status'],'counts':meta['station_counts'],'rmse_mean_k':means.tolist(),'dimensions_cm':meta['canvas_cm']}))
plt.close(fig)
