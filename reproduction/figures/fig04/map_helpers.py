"""Consistent regional maps and physical colorbar spacing; no field smoothing."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter

cartopy.config['data_dir']=Path('C:/Users/mingx/.local/share/cartopy')

def compact_rows_like_figure01(fig,upper_axes,lower_axes):
    """Match whitespace between decorated rows, including titles and colorbars."""
    source=Path(__file__).resolve().parent/'row_spacing_reference.json'
    ref=json.loads(source.read_text(encoding='utf-8'))
    target=ref['clear_content_gap_inches']
    fig.canvas.draw();renderer=fig.canvas.get_renderer();height=fig.get_size_inches()[1]
    upper_bottom=min(ax.get_tightbbox(renderer).y0 for ax in upper_axes)/fig.dpi
    lower_top=max(ax.get_tightbbox(renderer).y1 for ax in lower_axes)/fig.dpi
    before=upper_bottom-lower_top
    shift=before-target
    for ax in lower_axes:
        x,y,w,h=ax.get_position().bounds
        ax.set_position([x,y+shift/height,w,h])
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    actual=(min(ax.get_tightbbox(renderer).y0 for ax in upper_axes)
            -max(ax.get_tightbbox(renderer).y1 for ax in lower_axes))/fig.dpi
    assert abs(actual-target)<1e-8,(actual,target)
    return dict(reference=ref['reference'],reference_clear_gap_inches=target,
                actual_clear_gap_inches=actual,previous_clear_gap_inches=before,
                lower_row_shift_inches=shift)

def trim_empty_bottom(fig):
    """Remove empty canvas while preserving every panel's physical dimensions."""
    fig.canvas.draw();renderer=fig.canvas.get_renderer();width,height=fig.get_size_inches()
    shift=min(ax.get_tightbbox(renderer).y0 for ax in fig.axes)/fig.dpi-.10
    rects=[ax.get_position().bounds for ax in fig.axes]
    new_height=height-shift
    fig.set_size_inches(width,new_height)
    for ax,(x,y,w,h) in zip(fig.axes,rects):
        ax.set_position([x,(y*height-shift)/new_height,w,h*height/new_height])
    fig.canvas.draw()
    return dict(previous_canvas_height_inches=height,canvas_height_inches=new_height,
                removed_empty_height_inches=shift,panel_physical_sizes_preserved=True)

def colorbar_axes_like_figure01(fig,above_axes,left,width,height_inches=.14):
    """Match Fig. 1 c/d map-body-to-colorbar-top gap, after aspect adjustment."""
    source=Path(__file__).resolve().parent/'fig01_domain_fixed_holdout/figure_metadata.json'
    ref=json.loads(source.read_text(encoding='utf-8'))
    map_bottom=ref['map_bodies_inches'][1][1]
    colorbar_top=(.043+.012)*10.6  # Actual unchanged Fig. 1 shared regional bar.
    gap=map_bottom-colorbar_top
    assert abs(gap-.530)<1e-9
    fig.canvas.draw();height=fig.get_size_inches()[1]
    bottom=min(ax.get_position().y0*height for ax in above_axes)
    axes=fig.add_axes([left,(bottom-gap-height_inches)/height,width,height_inches/height])
    actual=bottom-(axes.get_position().y1*height)
    assert abs(actual-gap)<1e-10
    return axes,dict(reference='Figure01 regional shared colorbar',reference_gap_inches=gap,
                     actual_gap_inches=actual,actual_gap_points=actual*72)

def diverging(bounds):
    colors=plt.colormaps['RdBu_r'](np.linspace(.03,.97,len(bounds)-1))
    colors[len(colors)//2]=[1,1,1,1]
    cmap=ListedColormap(colors);cmap.set_under('#053061');cmap.set_over('#67001f')
    return cmap,BoundaryNorm(bounds,cmap.N)

def geo(ax,lat,lon):
    ax.set_extent([lon.min(),lon.max(),lat.min(),lat.max()],crs=ccrs.PlateCarree())
    ax.set_anchor('N')
    for f,w,c in [(cfeature.STATES,.35,'#777'),(cfeature.BORDERS,.55,'#333'),(cfeature.COASTLINE,.55,'#333')]:
        ax.add_feature(f.with_scale('50m'),facecolor='none',edgecolor=c,linewidth=w,zorder=5)
    ax.set_xticks(np.arange(-124,-102,4),crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(32,48,2),crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(number_format='.0f'))
    ax.yaxis.set_major_formatter(LatitudeFormatter(number_format='.0f'))
    ax.tick_params(labelsize=11,pad=3,length=3)
    ax.gridlines(xlocs=np.arange(-124,-102,4),ylocs=np.arange(32,49,2),color='#888',linewidth=.25,alpha=.35,zorder=4)

def letter(ax,label):
    ax.text(-.10,1.035,f'({label})',transform=ax.transAxes,ha='left',va='bottom',fontsize=15)

def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#d4dce4',lw=.6,zorder=0)
    ax.tick_params(labelsize=11,length=3,pad=3)
