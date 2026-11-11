"""Render the approved 2 x 2 Figure06 using the established v8 paper style."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
HERE=Path(__file__).resolve().parent;WORKSPACE=HERE.parents[1]
STYLE=HERE.parent if (HERE.parent/'figure_style.py').exists() else WORKSPACE/'paper_figures_20261014_v8'
sys.path.insert(0,str(STYLE))
from figure_style import apply_style,exports,MODEL_COLORS,MODEL_MARKERS,MODEL_LINESTYLES
from map_helpers import clean,letter,compact_rows_like_figure01,trim_empty_bottom

def whiskers(ax,x,y,ci,color,zorder=3):
    valid=np.isfinite(y)&np.isfinite(ci).all(axis=0)
    ax.vlines(x[valid],ci[0,valid],ci[1,valid],color=color,lw=.85,zorder=zorder,alpha=.95)
    for edge in ci:
        ax.hlines(edge[valid],x[valid]-.035,x[valid]+.035,color=color,lw=.85,zorder=zorder,alpha=.95)

def limits(ax,values,zero=False):
    finite=np.concatenate([np.asarray(v).ravel() for v in values]);finite=finite[np.isfinite(finite)]
    if not len(finite):return
    low,high=float(finite.min()),float(finite.max())
    if zero:low=min(0,low);high=max(0,high)
    span=max(.1,high-low)
    ax.set_ylim(low-.09*span,high+.12*span)

def main():
    audit=json.loads((HERE/'STATISTICS_VERIFIED.json').read_text(encoding='utf-8'));assert audit['status']=='pass'
    apply_style();plt.rcParams.update({'font.size':12,'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11})
    d=np.load(HERE/'figure06_plot_data.npz');models=d['models'].tolist();x=np.arange(7,dtype=float)
    labels=['0–5','5–15','15–30','30–50','50–\n100','100–\n200','≥200']
    fig=plt.figure(figsize=(13,8.9));axes=[]
    for row in range(2):
        for col in range(2):
            ax=fig.add_axes([.075 if col==0 else .568,.585 if row==0 else .115,.405,.303]);axes.append(ax)
            clean(ax);letter(ax,'abcd'[row*2+col]);ax.set_xlim(-.5,6.5);ax.set_xticks(x,labels)
            ax.set_xlabel('Distance to input network (km)',labelpad=5)
            limited=d['station_coverage_limited'] if row==1 and col==0 else d['grid_coverage_limited']
            for group in np.flatnonzero(limited):ax.axvspan(group-.5,group+.5,color='#F0F0F0',zorder=.2)
    legend=[Line2D([],[],color=MODEL_COLORS[m],marker=MODEL_MARKERS[m],ls=MODEL_LINESTYLES[m],ms=4.5,lw=1.6,label=m,
        markerfacecolor='white' if m in ['A','D'] else MODEL_COLORS[m]) for m in models]
    for panel,key,cikey in [(0,'response_mean_k','response_ci95_k'),(1,'grid_delta_mae_k','grid_delta_mae_ci95_k')]:
        ax=axes[panel];values=d[key];intervals=d[cikey]
        for k,m in enumerate(models):
            xx=x+(k-2)*.04;whiskers(ax,xx,values[k],intervals[:,k],MODEL_COLORS[m])
            ax.plot(xx,values[k],color=MODEL_COLORS[m],marker=MODEL_MARKERS[m],ls=MODEL_LINESTYLES[m],lw=1.6,ms=4.4,
                markerfacecolor='white' if m in ['A','D'] else MODEL_COLORS[m],mew=.9,zorder=4)
        ax.legend(handles=legend,frameon=False,loc='lower left',bbox_to_anchor=(0,1.035),ncol=5,fontsize=11,
            handlelength=1.4,columnspacing=.95,handletextpad=.45,borderaxespad=0)
        limits(ax,[values,intervals],zero=True)
        if panel:ax.axhline(0,color='#747D84',lw=.9,zorder=2)
    axes[0].set_ylabel('Mean |response| (K)',labelpad=5)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylabel('HRRR ΔMAE (K)',labelpad=5)
    ax=axes[2];values=d['station_delta_rmse_k']
    for k,m in enumerate(models):
        ax.bar(x+(k-2)*.15,values[k],width=.135,facecolor=MODEL_COLORS[m],edgecolor=MODEL_COLORS[m],linewidth=.6,zorder=3)
    ax.axhline(0,color='#747D84',lw=.9,zorder=2);ax.set_ylabel('Held-out station ΔRMSE (K)',labelpad=5);limits(ax,[values],zero=True)
    ax.legend(handles=[Patch(facecolor=MODEL_COLORS[m],edgecolor=MODEL_COLORS[m],label=m) for m in models],
        frameon=False,loc='lower left',bbox_to_anchor=(0,1.035),ncol=5,fontsize=11,handlelength=1.4,columnspacing=.95,handletextpad=.45,borderaxespad=0)
    ax=axes[3];legend_d=[]
    for im,m in enumerate(['B','D']):
        ix=models.index(m)
        for iz,state in enumerate(['Zero innovation','Observed innovation']):
            zero=iz==0;key='grid_zero_mae_k' if zero else 'grid_real_mae_k';cikey='grid_zero_mae_ci95_k' if zero else 'grid_real_mae_ci95_k'
            vals=d[key][ix];ci=d[cikey][:,ix];color=MODEL_COLORS[m];xx=x+(im-.5)*.055+(iz-.5)*.015
            whiskers(ax,xx,vals,ci,color)
            ax.plot(xx,vals,color=color,marker=MODEL_MARKERS[m],ls='--' if zero else '-',ms=4.6,lw=1.6,
                mfc='white' if zero else color,mew=1.0,zorder=4)
            legend_d.append(Line2D([],[],color=color,marker=MODEL_MARKERS[m],ls='--' if zero else '-',ms=4.6,lw=1.6,
                markerfacecolor='white' if zero else color,label=f'{m}: {state}'))
    # Column order: B states in left column, D states in right column.
    ax.legend(handles=legend_d,frameon=False,loc='lower left',bbox_to_anchor=(0,1.018),ncol=2,fontsize=10.8,
        handlelength=1.75,columnspacing=.85,handletextpad=.4,borderaxespad=0,labelspacing=.45)
    ax.set_ylabel('HRRR MAE (K)',labelpad=5)
    indices=[models.index(m) for m in ['B','D']]
    limits(ax,[d['grid_zero_mae_k'][indices],d['grid_real_mae_k'][indices],d['grid_zero_mae_ci95_k'][:,indices],d['grid_real_mae_ci95_k'][:,indices]],zero=True)
    ax.set_ylim(bottom=0)
    spacing=compact_rows_like_figure01(fig,axes[:2],axes[2:]);canvas=trim_empty_bottom(fig)
    fig.savefig(HERE/'Figure06_preview.png',dpi=160,bbox_inches='tight',pad_inches=.07)
    if '--preview-only' not in sys.argv:exports(fig,HERE,'Figure06')
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    meta=dict(status='rendered_pending_visual_QA',layout='2 x 2 original-draft network-distance diagnostic',font='Times New Roman',export_dpi=500,
        displayed_models=models,seeds=d['seeds'].tolist(),model_colors={m:MODEL_COLORS[m] for m in models},
        model_markers={m:MODEL_MARKERS[m] for m in models},model_linestyles={m:MODEL_LINESTYLES[m] for m in models},
        original_draft_numbers_reused=False,station_count_annotations=False,statistical_content_changed_from_legacy='current model identities, fixed permanent holdout, three seeds and recomputed land diagnostics',
        panel_definitions={'a':'mean absolute real-minus-physical-zero joint response on native land cells, K',
            'b':'HRRR-reference land MAE real minus zero, K','c':'permanent-holdout RMSE real minus zero, K','d':'final HRRR-reference land MAE of B and D, real and zero states, K'},
        confidence_intervals='pointwise paired seven-calendar-day circular bootstrap; a/b/d displayed, c omitted',
        uncertainty_display='vertical whiskers and caps, no model-seed-as-independent-sample multiplication',
        row_spacing=spacing,canvas_compaction=canvas,figure_size_inches=fig.get_size_inches().tolist(),
        panel_rectangles=[list(ax.get_position().bounds) for ax in axes],panel_y_limits_k=[list(ax.get_ylim()) for ax in axes],
        gray_grid_groups=np.flatnonzero(d['grid_coverage_limited']).tolist(),gray_station_groups=np.flatnonzero(d['station_coverage_limited']).tolist(),
        plotted_input_sha256=hashlib.sha256((HERE/'figure06_plot_data.npz').read_bytes()).hexdigest(),
        style_source='../figure_style.py' if STYLE==HERE.parent else str(STYLE/'figure_style.py'),
        style_source_sha256=hashlib.sha256((STYLE/'figure_style.py').read_bytes()).hexdigest())
    (HERE/'figure_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    plt.close(fig)

if __name__=='__main__':main()
