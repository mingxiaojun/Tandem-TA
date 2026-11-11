"""Reproduce the standalone frozen SNOTEL station map from verified data.

Run with the existing qh_weather_lab plotting environment. The two data files
are relative to this script; cartographic linework uses cached Natural Earth
1:50m coastlines and borders, as in the accepted manuscript Figure 1.
"""
from pathlib import Path
import csv,json,hashlib,warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap,Normalize
from matplotlib.ticker import FuncFormatter
import cartopy.crs as ccrs
import cartopy.feature as cf
import cartopy.io.shapereader as shpreader
from cartopy.io import DownloadWarning

ROOT=Path(__file__).resolve().parent
NAME='SNOTEL_station_distribution'
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
audit=json.loads((ROOT/'source_audit.json').read_text(encoding='utf-8'))
for name,expected in audit['exported_data'].items():assert h(ROOT/name)==expected
font_manager.findfont('Times New Roman',fallback_to_default=False)
plt.rcParams.update({'font.family':'Times New Roman','font.size':10.5,'mathtext.fontset':'stix',
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.linewidth':.65,'savefig.facecolor':'white'})
warnings.filterwarnings('error',category=DownloadWarning)
# Any uncached boundary would stop here instead of causing an unrecorded download.
boundaries=[]
for category,name in [('physical','coastline'),('cultural','admin_0_boundary_lines_land'),('cultural','admin_1_states_provinces_lakes')]:
    path=Path(shpreader.natural_earth(resolution='50m',category=category,name=name))
    boundaries.append({'name':name,'path':str(path),'sha256':h(path)})
with (ROOT/'source_data/snotel_stations.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
lon=np.array([float(v['longitude']) for v in rows]);lat=np.array([float(v['latitude']) for v in rows]);roles=np.array([v['role'] for v in rows])
assert len(rows)==754 and (roles=='input').sum()==528 and (roles=='holdout').sum()==226
with np.load(ROOT/'source_data/terrain_plot_data.npz') as z:
    glat,glon,elevation=(z[k] for k in ('latitude','longitude','elevation_m'))
fig=plt.figure(figsize=(6.70,6.05))
ax=fig.add_axes([.10,.205,.865,.755],projection=ccrs.PlateCarree())
# Small north margin keeps the northernmost station symbols wholly visible.
extent=[-124.,-103.,32.,48.10]
ax.set_extent(extent,crs=ccrs.PlateCarree());ax.set_anchor('N')
gray=ListedColormap(plt.colormaps['Greys'](np.linspace(.02,.76,256)))
mesh=ax.pcolormesh(glon,glat,elevation,cmap=gray,norm=Normalize(-100,4500),
    shading='auto',transform=ccrs.PlateCarree(),rasterized=True,zorder=0)
for feature,width,color in [(cf.COASTLINE,.55,'#252525'),(cf.BORDERS,.55,'#252525'),(cf.STATES,.35,'#777777')]:
    ax.add_feature(feature.with_scale('50m'),edgecolor=color,facecolor='none',linewidth=width,zorder=2)
ax.set_xticks(np.arange(-124,-102,4),crs=ccrs.PlateCarree())
ax.set_yticks(np.arange(32,49,2),crs=ccrs.PlateCarree())
ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{abs(v):g}°W'))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}°N'))
ax.tick_params(which='major',length=3.5,width=.65,pad=3,labelsize=10.5)
ax.gridlines(xlocs=np.arange(-124,-102,4),ylocs=np.arange(32,49,2),color='#999999',linewidth=.3,alpha=.45,zorder=3)
artists=[]
for role,marker,color,size,label in [('input','o','#2166AC',11,'Input stations (528)'),('holdout','^','#D95F02',22,'Holdout stations (226)')]:
    mask=roles==role
    artists.append(ax.scatter(lon[mask],lat[mask],s=size,marker=marker,c=color,edgecolors='white',linewidths=.28,
        transform=ccrs.PlateCarree(),zorder=5 if role=='input' else 6,label=label))
fig.canvas.draw();pos=ax.get_position()
legend=fig.legend(handles=artists,loc='center',bbox_to_anchor=(pos.x0+pos.width/2,pos.y0-.078),ncol=2,frameon=False,
    fontsize=10.5,handletextpad=.45,columnspacing=2.0,borderpad=0,markerscale=1.3)
cax=fig.add_axes([pos.x0+.045,.082,pos.width-.09,.020])
bar=fig.colorbar(mesh,cax=cax,orientation='horizontal',ticks=[0,1000,2000,3000,4500])
bar.set_label('Elevation (m)',fontsize=10.5,labelpad=3)
bar.ax.tick_params(labelsize=9.5,length=3,pad=2);bar.outline.set_linewidth(.55)
fig.canvas.draw()
fig.savefig(ROOT/f'{NAME}_preview.png',dpi=180)
fig.savefig(ROOT/f'{NAME}.png',dpi=600)
fig.savefig(ROOT/f'{NAME}.pdf',dpi=400)
fig.savefig(ROOT/f'{NAME}.svg',dpi=400)
fig.savefig(ROOT/f'{NAME}.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
metadata={'status':'rendered_pending_visual_QA','type':'source-data geographic map','panel_count':1,
    'intended_display_width_cm':17.018,'canvas_inches':[6.70,6.05],'font':'Times New Roman','axis_and_legend_font_pt':10.5,
    'elevation_tick_font_pt':9.5,'png_dpi':600,'map_extent':extent,'terrain_values_extrapolated':False,
    'markers':{'input':'blue circles','holdout':'orange triangles'},'plotted_counts':[len(a.get_offsets()) for a in artists],
    'cartographic_boundaries':boundaries,'source_audit':'source_audit.json','generator_sha256':h(Path(__file__)),
    'outputs':{p.name:h(p) for p in ROOT.glob(NAME+'.*')},'original_manuscript_images_modified':False}
(ROOT/'figure_manifest.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
plt.close(fig)
print(json.dumps({'status':metadata['status'],'counts':metadata['plotted_counts'],'outputs':list(metadata['outputs'])}))
