"""Restore the draft Figure05 content using current, verified A/B statistics."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
SCRIPT_DIR=Path(__file__).resolve().parent
PACKAGE=SCRIPT_DIR.parent/'_support_fig456'
HERE=SCRIPT_DIR
sys.path.insert(0,str(PACKAGE))
from figure_style import apply_style,exports,MODEL_COLORS
from map_helpers import clean,letter
from label_audit import display_name, finalize_figure_record

def main():
    assert json.loads((HERE/'STATISTICS_VERIFIED.json').read_text(encoding='utf-8'))['status']=='pass'
    apply_style();plt.rcParams.update({'font.size':12,'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11})
    d=np.load(HERE/'figure05_data.npz')
    colors=json.loads((PACKAGE/'paper_style_contract.json').read_text(encoding='utf-8'))
    fig=plt.figure(figsize=(13,4.5));axes=[]
    for j in range(2):
        ax=fig.add_axes([.075 if j==0 else .568,.18,.405,.6333333333333333]);axes.append(ax);clean(ax);letter(ax,'ab'[j])
    ax=axes[0];values=d['left_mse_k2'];ci=d['left_time_ci95_k2']
    for k,model in enumerate(['A','S']):
        color=MODEL_COLORS[model]
        for state in range(3):
            x=state+(k-.5)*.32;value=values[k,state]
            face=tuple(.80+.20*v for v in to_rgb(color)) if state<2 else color
            ax.bar(x,value,width=.28,facecolor=face,edgecolor=color,linewidth=.8,hatch='//' if state==1 else None,zorder=3)
            ax.annotate(f'{value:.3f}',(x,value),xytext=(0,5),textcoords='offset points',
                ha='center',va='bottom',fontsize=11,color='#202020',zorder=5)
    ax.set_xticks(range(3),['Background','Zero\ninnovation','Observed\ninnovation']);ax.set_xlim(-.5,2.5)
    ax.set_ylabel('Held-out station MSE (K$^2$)',labelpad=5)
    ax.set_ylim(0,float(values.max())*1.18)
    ax.legend(handles=[Patch(facecolor=MODEL_COLORS[m],edgecolor=MODEL_COLORS[m],label=display_name(m)) for m in ['A','S']],
        frameon=False,loc='lower left',bbox_to_anchor=(0,1.045),ncol=2,fontsize=11,handlelength=1.5,columnspacing=1.3)
    ax=axes[1];values=d['right_rmse_k'];ci=d['right_time_ci95_k']
    palette={**colors['reference_product_colors'],'S':MODEL_COLORS['S'],'HRRR':'#4D9221'}
    for k,product in enumerate(['GFS','S1','S','HRRR']):
        color=palette[product]
        for role in range(2):
            x=role+(k-1.5)*.185;value=values[k,role]
            ax.bar(x,value,width=.16,facecolor=color,edgecolor=color,linewidth=.8,zorder=3)
            ax.annotate(f'{value:.3f}',(x,value),xytext=(0,5),textcoords='offset points',
                ha='center',va='bottom',fontsize=11,color='#202020',zorder=5)
    ax.set_xticks(range(2),['Input','Holdout']);ax.set_xlim(-.45,1.45)
    ax.set_ylabel('Station RMSE (K)',labelpad=5);ax.set_ylim(0,float(values.max())*1.18)
    ax.legend(handles=[Patch(facecolor=palette[p],edgecolor=palette[p],label='Stage1' if p=='S1' else display_name(p)) for p in ['GFS','S1','S','HRRR']],
        frameon=False,loc='lower left',bbox_to_anchor=(0,1.045),ncol=4,fontsize=11,handlelength=1.4,columnspacing=1.)
    fig.savefig(HERE/'Figure05_preview.png',dpi=160,bbox_inches='tight',pad_inches=.07)
    if '--preview-only' not in sys.argv:exports(fig,HERE,'Figure05')
    meta=json.loads((HERE/'figure_metadata.json').read_text(encoding='utf-8'))
    meta.update(status='rendered_pending_visual_QA',layout='one row, two grouped bar panels; original draft content',
        font='Times New Roman',export_dpi=500,style_contract='../paper_style_contract.json',
        model_colors={m:MODEL_COLORS[m] for m in ['A','S']},reference_colors=palette,
        states=d['states'].tolist(),products=d['products'].tolist(),display_products=['GFS','Stage1','Single15','HRRR'],roles=d['roles'].tolist(),
        left_quantity='mean of three separately scored permanent-holdout MSE values',right_quantity='mean of three separately scored role-specific RMSE values',
        whiskers='not displayed by user request',confidence_intervals_displayed=False,
        error_bar_artist_count=sum(len(ax.collections) for ax in axes),
        backgrounds={'A':'original GFS 2m','B':'Stage-1 corrected 2m'},
        original_draft_numbers_reused=False,count_annotations=False,
        displayed_left_mse_k2=d['left_mse_k2'].tolist(),displayed_right_rmse_k=d['right_rmse_k'].tolist(),
        records={'input':int(d['count'][0]),'permanent_holdout':int(d['count'][1])},
        time_count=1460,seeds=[2026,2027,2028],figure_size_inches=[13,4.5],axes_height_inches=2.85,
        note='Current 112 permanent identities replace historical time-specific withheld records; input role remains time-specific')
    (HERE/'figure_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    finalize_figure_record(fig,HERE,'Figure05')
    plt.close(fig)

if __name__=='__main__':main()
