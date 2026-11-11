"""Figure9: two panels of original pooled annual RMSE, bars and values only."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parent
STYLE=ROOT/'style'
sys.path.insert(0,str(STYLE))
from figure_style import apply_style,exports,MODEL_COLORS
from map_helpers import clean,compact_rows_like_figure01,trim_empty_bottom
MODELS=['A','B','D','S','F','Stage-1+OI']
DISPLAY={'A': 'Direct-DL', 'B': 'TandemDA', 'D': 'NoTerrain', 'S': 'Single15', 'F': 'Single15-NoTerrain', 'B_noBG': 'NoBGReg', 'B_inSample': 'InSampleBG', 'Stage-1+OI': 'Stage1+OI', 'Stage1+OI': 'Stage1+OI'}
COVERAGE=[.25,.5,.75,1.]
CENTERS=np.array([0.,1.6,3.2,4.8])
OFFSETS=np.array([-.45,-.27,-.09,.09,.27,.45])

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    audit=json.loads((ROOT/'DATA_SOURCE_AUDIT.json').read_text(encoding='utf-8'))
    assert audit['status']=='pass'
    proof=json.loads((ROOT/'source/STATISTICS_VERIFIED.json').read_text(encoding='utf-8'))
    assert proof['status']=='pass' and proof['plot_data_sha256']==sha(ROOT/'figure09_data.npz')
    with np.load(ROOT/'figure09_data.npz',allow_pickle=False) as d:
        assert d['models'].tolist()==MODELS and np.array_equal(d['coverage'],COVERAGE)
        values=d['rmse_k'].copy()
    assert values.shape==(2,6,4) and np.isfinite(values).all() and (values>0).all()
    apply_style()
    plt.rcParams.update({'font.size':12,'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11})
    fig=plt.figure(figsize=(13,8.2));axes=[];artists=[];rows=[];render=[]
    for domain,(panel,y) in enumerate(zip('ab',[.55,.105])):
        ax=fig.add_axes([.075,y,.88,.30]);axes.append(ax);clean(ax)
        ax.text(-.055,1.035,f'({panel})',transform=ax.transAxes,fontsize=15,ha='left',va='bottom')
        ax.set_xlim(-.75,5.55);ax.set_xticks(CENTERS,['25','50','75','100'])
        ax.set_xlabel('Input coverage (%)',labelpad=5)
        ax.set_ylabel('Held-out station RMSE (K)' if domain==0 else 'HRRR RMSE (K)',labelpad=5)
        ax.set_ylim((1.70,2.05) if domain==0 else (1.04,1.35))
        # Explicit break marks disclose the nonzero display baseline.
        for edge in (0.,1.):
            for offset in (-.010,.010):
                ax.plot([edge-.004,edge+.004],[offset-.007,offset+.007],transform=ax.transAxes,clip_on=False,color='#202020',lw=.9,zorder=6)
        panel_artists=[];panel_rows=[]
        for ic,coverage in enumerate(COVERAGE):
            for im,model in enumerate(MODELS):
                x=float(CENTERS[ic]+OFFSETS[im]);value=float(values[domain,im,ic]);color=MODEL_COLORS[model]
                bar=ax.bar(x,value,width=.135,facecolor=color,edgecolor=color,linewidth=.8,zorder=3)[0]
                label=f'{value:.3f}'
                artist=ax.annotate(label,(x,value),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',fontsize=9.5,color='#202020',zorder=5)
                panel_artists.append(artist)
                row=dict(domain='permanent_holdout' if domain==0 else 'HRRR_land',model=model,coverage=coverage,
                    rmse_k=value,displayed_value=label,rendered_bar_height_k=float(bar.get_height()),
                    actual_configuration_count=(1 if model=='Stage-1+OI' else 3)*(1 if coverage==1 else 5))
                rows.append(row);panel_rows.append(row)
        assert len(ax.patches)==24 and len(ax.collections)==0
        render.append(dict(panel=panel,bars=panel_rows,bar_count=24,axis_break_marker_count=4,error_bar_artist_count=len(ax.collections),y_limits_k=list(ax.get_ylim())))
        artists.append(panel_artists)
    legend=axes[0].legend(handles=[Patch(facecolor=MODEL_COLORS[m],edgecolor=MODEL_COLORS[m],label=DISPLAY[m]) for m in MODELS],
        frameon=False,loc='upper right',bbox_to_anchor=(.995,.990),ncol=6,fontsize=11,handlelength=1.35,
        handleheight=.85,columnspacing=1.3,handletextpad=.5,borderaxespad=.1)
    spacing=compact_rows_like_figure01(fig,axes[:1],axes[1:]);canvas=trim_empty_bottom(fig)
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    legend_bounds=legend.get_window_extent(renderer)
    axes_bounds=axes[0].get_window_extent(renderer)
    legend_norm=legend_bounds.transformed(axes[0].transAxes.inverted())
    label_bounds=[t.get_window_extent(renderer) for t in artists[0]]
    bar_bounds=[bar.get_window_extent(renderer) for bar in axes[0].patches]
    assert axes_bounds.contains(legend_bounds.x0,legend_bounds.y0) and axes_bounds.contains(legend_bounds.x1,legend_bounds.y1)
    assert not any(legend_bounds.overlaps(b) for b in label_bounds+bar_bounds),'Legend overlaps values or bars'
    legend_audit=dict(panel='a',location='inside upper right',ncol=6,normalized_axes_bounds=list(legend_norm.bounds),
        bounds_pixels=list(legend_bounds.bounds),label_bounds_pixels=[list(b.bounds) for b in label_bounds],
        bar_bounds_pixels=[list(b.bounds) for b in bar_bounds],inside_axes=True,overlaps_value_labels=False,overlaps_bars=False)
    for panel,labels in zip(render,artists):
        bounds=[t.get_window_extent(renderer) for t in labels]
        # Check rectangle intersections, not merely differences in label heights.
        assert not any(bounds[i].overlaps(bounds[j]) for i in range(24) for j in range(i+1,24)),'Bar value labels overlap'
        panel['labels_nonoverlapping']=True
        panel['minimum_horizontal_label_gap_pixels']=float(min(bounds[i+1].x0-bounds[i].x1 for i in range(23)))
    with (ROOT/'displayed_bar_statistics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    exports(fig,ROOT,'Figure09')
    meta=dict(status='rendered_pending_visual_QA',figure='Figure09',layout='2 x 1 grouped bars',panels=['a','b'],
        models=MODELS,display_models=[DISPLAY[m] for m in MODELS],display_name_mapping=DISPLAY,coverage=COVERAGE,font='Times New Roman',model_colors={m:MODEL_COLORS[m] for m in MODELS},
        displayed_rmse_k=values.tolist(),definition='Each actual configuration separately scores annual pooled station-time/land-grid-time RMSE; equal mean over actual configurations.',
        spatial_unit_mean_RMSE=False,source_data_sha256=sha(ROOT/'figure09_data.npz'),data_source_audit_sha256=sha(ROOT/'DATA_SOURCE_AUDIT.json'),
        plot_script_sha256=sha(Path(__file__)),style_hashes={p.name:sha(p) for p in STYLE.iterdir() if p.is_file()},
        confidence_intervals_displayed=False,panels_c_d_displayed=False,label_decimal_places=3,y_axis_starts_at_zero=False,axis_baseline_truncated_and_marked=True,axis_ranges_user_requested=True,
        legend=legend_audit,rendered_panels=render,row_spacing=spacing,canvas_compaction=canvas,panel_rectangles=[list(ax.get_position().bounds) for ax in axes],
        export_dpi=500,full_test_times=1460,protected_permanent_stations=112,valid_permanent_stations=111,
        permanent_station_records=136290,land_cells=346174,actual_configurations=256,
        source_original_four_panel_figure='paper_figures_20261014_v11/fig09_input_coverage',Figures1_8_modified=False,new_inference=False)
    dump(ROOT/'figure_metadata.json',meta);plt.close(fig)
    print(json.dumps(dict(status='rendered_pending_visual_QA',panels=2,bars_per_panel=24,labels=48)))

if __name__=='__main__':main()
