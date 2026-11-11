"""Figure 10: SNOTEL map and three-target five-state comparison.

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
proof=json.loads((ROOT/'source_data/original_snotel_statistics_verified.json').read_text(encoding='utf-8'))
assert proof['status']=='pass'
assert proof['plot_data_sha256']==sha(ROOT/'source_data/original_snotel_controls.npz')
background_rows=csv_rows('background_metrics.csv')
with np.load(ROOT/'source_data/original_snotel_controls.npz',allow_pickle=False) as z:
    assert z['states'].tolist()==['stage1','zero','real']
    assert z['seeds'].tolist()==[2026,2027,2028]
    assert z['population_names'].tolist()==['SNOTEL_permanent_V','GHCNh_permanent_112','HRRR_land']
    moments=z['annual_moments'].copy();bg_moments=z['background_moments'].copy()
    control_rmse=np.sqrt(moments[...,3]/moments[...,0])
    np.testing.assert_array_equal(control_rmse,z['population_rmse_k'])
    assert int(z['time_count'])==1460
state_labels=['Background','SNOTEL-only (zero)','GHCNh-only','SNOTEL-only','Joint']
all_means=np.zeros((3,5));all_sd=np.full((3,5),np.nan)
for i,population in enumerate([1,0,2]):
    assert np.all(moments[:,:,population,0]==expected_records[i])
    assert bg_moments[population,0]==expected_records[i]
    np.testing.assert_allclose(control_rmse[:,1,population],seed_values[i,1],rtol=0,atol=1e-12)
    background=np.sqrt(bg_moments[population,3]/bg_moments[population,0])
    stored_bg=[row for row in background_rows if row['Target']==targets[i]]
    assert len(stored_bg)==1
    np.testing.assert_allclose(background,float(stored_bg[0]['RMSE_K']),rtol=0,atol=1e-12)
    zero=control_rmse[:,0,population]
    all_means[i]=[background,zero.mean(),*means[i]]
    all_sd[i,1:]=[zero.std(ddof=1),*stds[i]]
rtma=json.loads((ROOT/'RTMA_values.json').read_text(encoding='utf-8'))
for j,key in enumerate(['Stage1','SNOTEL-only (zero)','GHCNh-only','SNOTEL-only','Joint']):
    all_means[2,j]=rtma[key]['RMSE']['mean']
    all_sd[2,j]=np.nan if j==0 else rtma[key]['RMSE']['SD']
for j,key in enumerate(schemes):
    means[2,j]=rtma[key]['RMSE']['mean'];stds[2,j]=rtma[key]['RMSE']['SD']
    seed_values[2,j]=rtma[key]['per_seed_RMSE']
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

# Keep the original map's physical size and typography, adding a lower row.
width_cm,height_cm=16.2,14.8
fig=plt.figure(figsize=(width_cm/2.54,height_cm/2.54))
map_left,map_width=.055,.47
top=(6.4+.935*8.4)/height_cm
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
legend=fig.legend(handles=stations,loc='center',bbox_to_anchor=(map_left+map_width/2,(6.4+.157*8.4)/height_cm),ncol=2,
    frameon=False,fontsize=7.2,handletextpad=.3,columnspacing=1.1,borderpad=0,markerscale=1.6)
cax=fig.add_axes([map_left+.022,(6.4+.075*8.4)/height_cm,map_width-.044,.017*8.4/height_cm])
cbar=fig.colorbar(mesh,cax=cax,orientation='horizontal',ticks=[0,1000,2000,3000,4500])
cbar.set_label('Elevation (m)',fontsize=7.2,labelpad=2)
cbar.ax.tick_params(labelsize=6.5,length=2,pad=1.8);cbar.outline.set_linewidth(.4)

axes=[fig.add_axes([.605,bottom,.382,map_height]),
      fig.add_axes([.075,1.1/height_cm,.45,4.6/height_cm]),
      fig.add_axes([.605,1.1/height_cm,.382,4.6/height_cm])]
panel_targets=[1,0,2]
colors=['#8896A3','#F5CFAD','#2166AC','#D95F02','#009E73']
hatches=[None,'//','..','\\\\','xx']
labels=[];bars_by_target={};error_checks=[]
for axis,target_index in zip(axes,panel_targets):
    axis.spines[['top','right']].set_visible(False)
    axis.grid(axis='y',color='#d4dce4',linewidth=.4,zorder=0)
    axis.tick_params(labelsize=7.2,length=2,pad=2)
    axis.set_axisbelow(True);axis.set_xlim(-.6,4.6);axis.set_ylim(0,2.65)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6,min_n_ticks=4))
    axis.set_xticks([])
    axis.set_ylabel('RMSE (K)',fontsize=7.85,labelpad=3.3)
    state_bars=[]
    for j,label in enumerate(state_labels):
        value=all_means[target_index,j];sd=all_sd[target_index,j]
        bar=axis.bar(j,value,width=.64,facecolor=colors[j],edgecolor='#404040',
                     linewidth=.3,hatch=hatches[j],label=label,zorder=3)
        state_bars.append(bar[0])
        if np.isfinite(sd):
            err=axis.errorbar(j,value,yerr=sd,fmt='none',ecolor='#171717',
                             elinewidth=.5,capsize=1.8,capthick=.5,zorder=4)
            error_checks.append((err,value,sd))
        labels.append((axis,axis.annotate(f'{value:.3f}',(j,value+(sd if np.isfinite(sd) else 0)),xytext=(0,3.5),
                          textcoords='offset points',ha='center',va='bottom',fontsize=7.2,color='#202020')))
    bars_by_target[target_index]=state_bars
method_legend=fig.legend(handles=bars_by_target[1],labels=state_labels,loc='center',bbox_to_anchor=(.52,.35/height_cm),
                       ncol=5,frameon=False,fontsize=7.2,handletextpad=.5,handlelength=1.5,columnspacing=1.4,borderpad=0)
panel_labels=[fig.text(map_left,(6.4+.985*8.4)/height_cm,'(a)',fontsize=9,fontweight='bold',va='top'),
              fig.text(.605,(6.4+.985*8.4)/height_cm,'(b) SNOTEL holdouts',fontsize=9,fontweight='bold',va='top'),
              fig.text(.055,6.15/height_cm,'(c) GHCNh holdouts',fontsize=9,fontweight='bold',va='top'),
              fig.text(.605,6.15/height_cm,'(d) RTMA land grid',fontsize=9,fontweight='bold',va='top')]
fig.canvas.draw();renderer=fig.canvas.get_renderer()
label_boxes=[t.get_window_extent(renderer) for axis,t in labels]
assert not any(label_boxes[i].overlaps(label_boxes[j]) for i in range(15) for j in range(i+1,15)), 'Numeric labels overlap'
for axis,label in labels:
    box=label.get_window_extent(renderer)
    assert axis.get_window_extent(renderer).contains(box.x0,box.y0) and axis.get_window_extent(renderer).contains(box.x1,box.y1)
lb=method_legend.get_window_extent(renderer)
assert fig.bbox.contains(lb.x0,lb.y0) and fig.bbox.contains(lb.x1,lb.y1)
for axis,index in zip(axes,panel_targets):
    np.testing.assert_allclose([p.get_height() for p in axis.patches],all_means[index],rtol=0,atol=0)
    assert len(axis.patches)==5
    assert not lb.overlaps(axis.get_window_extent(renderer))
for err,value,sd in error_checks:
    segment=err[2][0].get_segments()[0]
    np.testing.assert_allclose(segment[:,1],[value-sd,value+sd],rtol=0,atol=1e-12)
assert len(error_checks)==12
assert [len(a.get_offsets()) for a in stations]==[528,226]
fig.savefig(ROOT/'Figure10_preview.png',dpi=200)
fig.savefig(ROOT/'Figure10.png',dpi=600)
fig.savefig(ROOT/'Figure10.pdf',dpi=450)
fig.savefig(ROOT/'Figure10.svg',dpi=450)
fig.savefig(ROOT/'Figure10.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
caption='图10 SNOTEL站点分布及冻结FiveScale的分析表现。（a）输入站与留出站；（b—d）SNOTEL留出站、GHCNh留出站及相对RTMA的陆地格点RMSE。SNOTEL-only (zero)为同几何零新息对照；分析结果为三种子均值±标准差，订正背景为固定场。'
(ROOT/'Figure10_caption.txt').write_text(caption+'\n',encoding='utf-8')
meta={'status':'rendered_pending_agent_visual_QA','layout':'2 rows x 2 columns',
 'placement':'full text column of the current one-column A4 manuscript','panel_count':4,'canvas_cm':[width_cm,height_cm],
 'axes_rectangles':{'map':list(ax.get_position().bounds),**{targets[i].replace('HRRR land grid','RTMA land grid'):list(axis.get_position().bounds) for axis,i in zip(axes,panel_targets)}},
 'source_manifest':'source_manifest.json','generator':'plot_figure10.py','generator_sha256':sha(Path(__file__)),
 'font':'Times New Roman','font_sizes_pt':sources['font_sizes_pt'],
 'station_counts':[len(a.get_offsets()) for a in stations],'coordinates_thinned_or_jittered':False,
 'targets':[t.replace('HRRR land grid','RTMA land grid') for t in targets], 'RTMA_data_sha256':sha(ROOT/'RTMA_values.json'),'schemes':schemes,'seeds':[2026,2027,2028],
 'rmse_mean_k':means.tolist(),'rmse_seed_sd_k':stds.tolist(),'seed_rmse_k':seed_values.tolist(),
 'all_state_labels':state_labels,'all_state_rmse_k':all_means.tolist(),
 'all_state_seed_sd_k':[[float(v) if np.isfinite(v) else None for v in row] for row in all_sd],
 'panel_target_order':panel_targets,'background_has_seed_error_bar':False,
 'same_geometry_zero_control':'SNOTEL-only positions retained, innovations set to zero',
 'map_physical_dimensions_cm':[map_width*width_cm,map_height*height_cm],
 'time_count':1460,'records_per_seed':dict(zip([t.replace('HRRR land grid','RTMA land grid') for t in targets],expected_records)),
 'statistic':'Mean and sample SD (ddof=1) of 3 separately scored seed RMSEs',
 'bar_axis_starts_at_zero':True,'error_bars':'Seed SD; not temporal confidence intervals',
 'all_source_points_included':True,'original_map_parameters_preserved':True,
 'map_extent':[-124.,-103.,32.,48.10],'terrain_limits_m':[-100,4500],
 'cartographic_boundaries':boundaries,'new_training_or_inference':False,
 'outputs':{p.name:sha(p) for p in ROOT.glob('Figure10.*')}}
(ROOT/'figure_manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'status':meta['status'],'counts':meta['station_counts'],'all_state_rmse_k':all_means.tolist(),'dimensions_cm':meta['canvas_cm']}))
plt.close(fig)
