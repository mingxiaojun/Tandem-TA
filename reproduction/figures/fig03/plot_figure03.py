"""Manuscript Fig. 3: signed RTMA-minus-background maps and heatmaps."""
from pathlib import Path
import sys, json
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from figure_style import apply_style, exports
from map_helpers import diverging, geo, letter,colorbar_axes_like_figure01,compact_rows_like_figure01,trim_empty_bottom
HERE=Path(__file__).resolve().parent

def main():
    apply_style();plt.rcParams['font.size']=12
    data=np.load(HERE/'figure03_data.npz')
    lat=data['latitude'];lon=data['longitude']
    fig=plt.figure(figsize=(13,10));xs=[.066,.565];width=.413
    bounds=np.arange(-4,5,1)
    cmap,norm=diverging(bounds);maps=[];heat_axes=[]
    for j,name in enumerate(['GFS','Stage1']):
        ax=fig.add_axes([xs[j],.550,width,.412],projection=ccrs.PlateCarree())
        maps.append(ax)
        artist=ax.pcolormesh(lon,lat,np.ma.masked_where(~data['land'],data['annual_bias_k'][j]),shading='auto',cmap=cmap,norm=norm,rasterized=True)
        geo(ax,lat,lon);letter(ax,'ab'[j]);ax.set_title(name,fontsize=15,pad=9)
    cax,top_gap=colorbar_axes_like_figure01(fig,maps,.292,.465)
    cb=fig.colorbar(artist,cax=cax,orientation='horizontal',extend='both',
                    ticks=bounds,spacing='uniform')
    cb.set_label('Bias (K)',fontsize=10,labelpad=2);cb.ax.tick_params(labelsize=10,length=3,pad=2);cb.outline.set_linewidth(.65)
    upper_cax=cax
    for j,name in enumerate(['GFS','Stage1']):
        ax=fig.add_axes([xs[j],.175,width,.188]);letter(ax,'cd'[j])
        heat_axes.append(ax)
        values=data['month_utc_signed_bias_k'][j].T
        heat_bounds=np.round(np.linspace(-1.6,1.6,9),1)
        heat_cmap,heat_norm=diverging(heat_bounds)
        image=ax.imshow(values,origin='lower',aspect='auto',cmap=heat_cmap,norm=heat_norm,interpolation='nearest')
        for h in range(4):
            for m in range(12):
                v=values[h,m]
                rgba=plt.colormaps['RdBu_r']((v+1.6)/3.2)
                lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                ax.text(m,h,f'{v:.2f}',ha='center',va='center',color='white' if lum<.50 else '#171717',fontsize=11)
        ax.set_title(name,fontsize=15,pad=9)
        ax.set_xticks(range(12),['Jul','Aug','Sep','Oct','Nov','Dec','Jan','Feb','Mar','Apr','May','Jun'])
        ax.set_yticks(range(4),['00','06','12','18']);ax.set_ylabel('UTC',labelpad=4)
        ax.tick_params(length=0,labelsize=11,pad=5)
        ax.set_xticks(np.arange(-.5,12,1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True)
        ax.grid(which='minor',color='#aaa',lw=.3);ax.tick_params(which='minor',length=0)
    row_spacing=compact_rows_like_figure01(fig,maps+[upper_cax],heat_axes)
    cax,bottom_gap=colorbar_axes_like_figure01(fig,heat_axes,.292,.465)
    cb=fig.colorbar(image,cax=cax,orientation='horizontal',extend='both',
                    ticks=heat_bounds,spacing='uniform')
    cb.set_label('Bias (K)',fontsize=10,labelpad=2);cb.ax.tick_params(labelsize=10,length=3,pad=2);cb.outline.set_linewidth(.65)
    canvas=trim_empty_bottom(fig)
    fig.savefig(HERE/'Figure03_preview.png',dpi=160,bbox_inches='tight',pad_inches=.07)
    if '--preview-only' not in sys.argv:exports(fig,HERE,'Figure03')
    fig.canvas.draw()
    meta=json.loads((HERE/'figure_metadata.json').read_text(encoding='utf-8'))
    meta.update(status='rendered_pending_visual_QA',layout='2 × 2; annual maps over signed month × UTC spatial-mean heatmaps',
                map_bounds_K=bounds.tolist(),heatmap_bounds_K=[-1.6,1.6],
                map_scale_saturation_counts=[{'below':int((v[data['land']]<bounds[0]).sum()),'above':int((v[data['land']]>bounds[-1]).sum())} for v in data['annual_bias_k']],
                colorbar_spacing={'upper':top_gap,'lower':bottom_gap},
                row_spacing=[row_spacing],canvas_compaction=canvas,
                display_land_cells=int(data['land'].sum()),
                font='Times New Roman',export_dpi=500,style_reference='../reference_sources/image3.png')
    meta['revision']='2026-10-14 short Bias colorbar labels matching Figure01 typography'
    meta['colorbar_labels']=['Bias (K)','Bias (K)']
    meta['colorbar_label_style']=dict(fontsize=10,labelpad=2,tick_fontsize=10,outline_linewidth=.65,reference='Figure01')
    (HERE/'figure_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    plt.close(fig)
if __name__=='__main__':main()
