"""Fig. 4: A/B/OI, frozen elevation strata, spatial boxplots and land maps."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'_support_fig456'))
from figure_style import apply_style,exports
from map_helpers import diverging,geo,letter,clean,colorbar_axes_like_figure01,compact_rows_like_figure01,trim_empty_bottom
from label_audit import display_name, finalize_figure_record
HERE=Path(__file__).resolve().parent
COLORS=['#414141','#2166AC','#B3132B']
MARKERS=['o','s','D']

def main():
    apply_style();plt.rcParams['font.size']=12
    d=np.load(HERE/'figure04_data.npz');lat=d['latitude'];lon=d['longitude']
    fig=plt.figure(figsize=(13,14));xs=[.075,.568];width=.405
    models=d['models'].tolist();domains=['Permanent holdout stations','HRRR reference analysis']
    months=['Jul','Aug','Sep','Oct','Nov','Dec','Jan','Feb','Mar','Apr','May','Jun']
    monthly=d['monthly_ai_rmse_k'];monthly_oi=d['monthly_oi_rmse_k']
    monthly_axes=[];box_axes=[]
    for j in range(2):
        ax=fig.add_axes([xs[j],.805,width,.153]);letter(ax,'ab'[j]);clean(ax)
        monthly_axes.append(ax)
        for k,model in enumerate(models[:2]):
            vals=monthly[j,k];color=COLORS[k]
            ax.fill_between(range(12),vals.min(0),vals.max(0),color=color,alpha=.15,lw=0)
            ax.plot(range(12),vals.mean(0),color=color,marker=MARKERS[k],ms=4.5,
                    lw=1.6,ls='--' if k==0 else '-',label=display_name(model),mfc='white' if k==0 else color,zorder=3)
        ax.plot(range(12),monthly_oi[j],color=COLORS[2],marker=MARKERS[2],ms=4.5,lw=1.6,label='Stage1+OI',zorder=3)
        ax.set_xlim(-.3,11.3);ax.set_xticks(range(12),months,rotation=45,ha='right')
        ax.set_ylabel('RMSE (K)',labelpad=5);ax.set_title(domains[j],fontsize=14,pad=10)
        ax.legend(frameon=False,loc='upper left',ncol=3,fontsize=11,handlelength=1.8,columnspacing=1.0)
        lo=min(monthly[j].min(),monthly_oi[j].min());hi=max(monthly[j].max(),monthly_oi[j].max())
        ax.set_ylim([[np.float64(1.5673399294756185), np.float64(2.214177604651726)], [np.float64(0.8786914315949047), np.float64(1.4503137217480797)]][j])
    boxes=np.load(HERE/'boxplot_data.npz');labels=boxes['band_labels'].tolist()
    box_audits=[]
    for j in range(2):
        ax=fig.add_axes([xs[j],.538,width,.177]);letter(ax,'cd'[j]);clean(ax)
        box_axes.append(ax)
        prefix='station' if j==0 else 'grid';values=boxes[prefix+'_values_k'];groups=boxes[prefix+'_groups']
        samples=[values[groups==g] for g in range(4)]
        # User-requested modified boxplot: Q1/Q3, Tukey whiskers, black mean line; no points or median line.
        means=np.array([sample.mean() for sample in samples]);mean_labels=[]
        bp=ax.boxplot(samples,positions=np.arange(4),widths=.30,whis=1.5,showfliers=False,patch_artist=True,
                      boxprops=dict(facecolor='#CADFEA',edgecolor='#366981',linewidth=1.15),
                      whiskerprops=dict(color='#366981',linewidth=1.05),capprops=dict(color='#366981',linewidth=1.05),
                      medianprops=dict(visible=False),showmeans=True,meanline=True,
                      meanprops=dict(color='#161616',linewidth=1.7,linestyle='-'),zorder=3)
        for g,mean in enumerate(means):
            text=f'{mean:+.3f}'.replace('-','−')
            ax.annotate(text,(g+.15,mean),xytext=(6,0),textcoords='offset points',ha='left',va='center',
                        fontsize=11,color='#161616',bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=.6),zorder=5)
            mean_labels.append(text)
        lim_values=np.r_[np.concatenate([line.get_ydata() for line in bp['whiskers']]),means]
        low=min(0,float(lim_values.min()));high=max(0,float(lim_values.max()));span=high-low
        ax.set_ylim(low-.10*span,high+.14*span)
        ax.axhline(0,color='#6B7780',lw=.9,ls='--',zorder=2)
        ax.set_xlim(-.5,3.5);ax.set_xticks(range(4),labels)
        ax.set_xlabel('Elevation (m)',labelpad=4);ax.set_ylabel('ΔRMSE (K)',labelpad=5)
        box_audits.append(dict(panel='cd'[j],domain=prefix,spatial_units=[len(s) for s in samples],
                               medians_k=[float(np.median(s)) for s in samples],
                               means_k=means.tolist(),mean_labels_k=mean_labels,
                               rendered_mean_lines_k=[float(line.get_ydata()[0]) for line in bp['means']],
                               box_width=.30,median_lines_shown=False,
                               all_station_points_shown=False,grid_outliers_shown=False,
                               point_artists_count=len(ax.collections),y_limits_k=list(ax.get_ylim())))
    row_spacing=[compact_rows_like_figure01(fig,monthly_axes,box_axes)]
    bounds=np.array([-1,-.7,-.5,-.3,-.2,-.1,-.05,-.02,.02,.05,.1,.2,.3,.5,.7,1])
    cmap,norm=diverging(bounds);map_axes=[]
    for j in range(2):
        ax=fig.add_axes([xs[j],.135,width,.289],projection=ccrs.PlateCarree())
        map_axes.append(ax)
        artist=ax.pcolormesh(lon,lat,np.ma.masked_where(~d['land'],d['map_delta_rmse_k'][j]),cmap=cmap,norm=norm,shading='auto',rasterized=True)
        geo(ax,lat,lon);letter(ax,'gh'[j]);ax.set_title(['TandemDA − Direct-DL | HRRR','TandemDA − Stage1+OI | HRRR'][j],fontsize=14,pad=10)
    row_spacing.append(compact_rows_like_figure01(fig,box_axes,map_axes))
    cax,gap=colorbar_axes_like_figure01(fig,map_axes,.29,.47,height_inches=.168)
    cb=fig.colorbar(artist,cax=cax,orientation='horizontal',extend='both',
                    ticks=[-1,-.3,-.05,0,.05,.3,1],spacing='uniform')
    cb.set_label('RMSE (K)',fontsize=10,labelpad=2);cb.ax.tick_params(labelsize=10,length=3,pad=2);cb.outline.set_linewidth(.65)
    canvas=trim_empty_bottom(fig)
    pass # Exports controlled by reproducible wrapper
    if '--preview-only' not in sys.argv:exports(fig,HERE,'Figure04')
    meta=json.loads((HERE/'figure_metadata.json').read_text(encoding='utf-8'))
    meta.update(status='rendered_pending_visual_QA',layout='3 × 2: monthly RMSE, four frozen-elevation spatial boxplots, land maps',
                displayed_models=models,contrasts=['B − A','B − Stage-1+OI'],map_bounds_K=bounds.tolist(),
                map_scale_saturation_counts=[{'below':int((v[d['land']]<bounds[0]).sum()),'above':int((v[d['land']]>bounds[-1]).sum())} for v in d['map_delta_rmse_k']],
                colorbar_spacing=gap,boxplot_render_audit=box_audits,display_land_cells=int(d['land'].sum()),
                row_spacing=row_spacing,canvas_compaction=canvas,
                font='Times New Roman',export_dpi=500,style_reference='../reference_sources/image4.png')
    meta['uncertainty']['elevation_points']='spatial-unit annual B−A distributions; box=Q1/Q3, black line=arithmetic mean including undrawn outliers, 1.5 IQR whiskers; not confidence intervals'
    meta['uncertainty']['elevation_box']=meta['uncertainty']['elevation_points']
    meta['revision']='2026-10-14 short RMSE colorbar label matching Figure01 typography'
    meta['colorbar_labels']=['RMSE (K)']
    meta['colorbar_label_style']=dict(fontsize=10,labelpad=2,tick_fontsize=10,outline_linewidth=.65,reference='Figure01')
    meta['elevation_display']='boxplots in four exact permanent-holdout elevation strata; no subtitles or explanatory sentence below c/d'
    (HERE/'figure_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    finalize_figure_record(fig,HERE,'Figure04')
    plt.close(fig)
if __name__=='__main__':main()
