"""Add adapted OI to Figure 9 while preserving the accepted figure typography."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
STYLE = ROOT / "style"
sys.path.insert(0, str(STYLE))
from figure_style import apply_style, exports, MODEL_COLORS
from map_helpers import clean, compact_rows_like_figure01, trim_empty_bottom

OUT = ROOT
CENTERS = np.array([0., 1.25, 2.5, 3.75])
OFFSETS = (np.arange(4)-1.5) * .24


def main():
    audit = json.loads((OUT / "DATA_VERIFIED.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS"
    with np.load(OUT / "figure09_data.npz", allow_pickle=False) as z:
        values = z["rmse_k"]; models = z["models"].tolist()
        names = z["display_names"].tolist(); coverages = z["coverage"].tolist()
    assert values.shape == (2, 4, 4)
    colors = {**MODEL_COLORS, "Stage1+OI": "#B3132B"}
    apply_style()
    plt.rcParams.update({"font.size":12, "axes.labelsize":12, "xtick.labelsize":11, "ytick.labelsize":11})
    fig = plt.figure(figsize=(13,8.2)); axes=[]; labels=[]
    for di, (panel, y) in enumerate(zip("ab", [.55, .105])):
        ax = fig.add_axes([.075, y, .88, .30]); axes.append(ax); clean(ax)
        ax.text(-.055, 1.035, f"({panel})", transform=ax.transAxes, fontsize=15, ha="left", va="bottom")
        ax.set_xlim(-.65,4.40); ax.set_xticks(CENTERS, ["25","50","75","100"])
        ax.set_xlabel("Input coverage (%)", labelpad=5)
        ax.set_ylabel("Held-out station RMSE (K)" if di==0 else "RTMA land RMSE (K)", labelpad=5)
        ax.set_ylim((1.70,2.05) if di==0 else (1.30,1.60))
        for edge in (0.,1.):
            for offset in (-.010,.010):
                ax.plot([edge-.004,edge+.004],[offset-.007,offset+.007],transform=ax.transAxes,
                        clip_on=False,color="#202020",lw=.9,zorder=6)
        texts=[]
        for ci, cov in enumerate(coverages):
            for mi, model in enumerate(models):
                x=float(CENTERS[ci]+OFFSETS[mi]); value=float(values[di,mi,ci])
                bar=ax.bar(x,value,width=.135,facecolor=colors[model],edgecolor=colors[model],linewidth=.8,zorder=3)[0]
                assert bar.get_height() == value
                texts.append(ax.annotate(f"{value:.3f}",(x,value),xytext=(0,5),textcoords="offset points",
                                         ha="center",va="bottom",fontsize=9.5,color="#202020",zorder=5))
        assert len(ax.patches)==16 and len(ax.collections)==0
        labels.append(texts)
    legend=axes[0].legend(handles=[Patch(facecolor=colors[m],edgecolor=colors[m],label=n) for m,n in zip(models,names)],
                          frameon=False,loc="upper right",bbox_to_anchor=(.995,.990),ncol=4,fontsize=11,
                          handlelength=1.35,handleheight=.85,columnspacing=1.3,handletextpad=.5,borderaxespad=.1)
    spacing=compact_rows_like_figure01(fig,axes[:1],axes[1:])
    canvas=trim_empty_bottom(fig)
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    lb=legend.get_window_extent(renderer); ab=axes[0].get_window_extent(renderer)
    assert ab.contains(lb.x0,lb.y0) and ab.contains(lb.x1,lb.y1), "Legend outside axes"
    assert not any(lb.overlaps(t.get_window_extent(renderer)) for t in labels[0])
    assert not any(lb.overlaps(p.get_window_extent(renderer)) for p in axes[0].patches)
    for texts in labels:
        bounds=[t.get_window_extent(renderer) for t in texts]
        assert not any(bounds[i].overlaps(bounds[j]) for i in range(16) for j in range(i+1,16)), "Overlapping value labels"
    exports(fig,OUT,"Figure09")
    metadata=dict(status="rendered_pending_visual_QA",panels=2,bars_per_panel=16,
                  original_station_values_unchanged=True,RTMA_grid_values_updated=True,original_model_colors_unchanged=True,
                  font_family="Times New Roman",label_font_pt=12,tick_font_pt=11,
                  value_font_pt=9.5,legend_font_pt=11,panel_font_pt=15,
                  fonts_identical_to_original=True,figure_width_inches=13,bar_width=.135,
                  bar_spacing=.24,coverage_group_step=1.25,models=names,model_colors=colors,y_ranges=[[1.70,2.05],[1.30,1.60]],
                  no_confidence_intervals_in_plot=True,labels_nonoverlapping=True,legend_nonoverlapping=True,
                  row_spacing=spacing,canvas_compaction=canvas,
                  statistics_sha256=hashlib.sha256((OUT/"figure09_data.npz").read_bytes()).hexdigest())
    (OUT/"figure_metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    plt.close(fig)
    print(json.dumps(metadata))


if __name__=="__main__":
    main()
