"""Source-backed paired-panel bar chart for the existing Figure 4 style."""
from pathlib import Path
import json,hashlib,shutil,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator,FormatStrFormatter

HERE=Path('C:\\Users\\mingx\\Documents\\ChatGPT\\AI资料同化\\analysis_outputs\\terrain_accuracy_strata_20261021_v1')
OUT=Path('C:\\Users\\mingx\\Documents\\ChatGPT\\AI资料同化\\.review_tmp\\figure4_relief_merge_20261021\\figure4\\new_panels')
METHODS=['TandemDA','Single15','Adapted OI']
COLORS=['#2166AC','#D95F02','#276B58']
HATCHES=['','///','\\\\']
GROUPS=['Low relief','Medium relief','High relief']
POPS=['GHCNh permanent holdouts','HRRR land']
TITLES=['Permanent holdout stations','HRRR land grid']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    assert json.loads((HERE/'AGGREGATION_QA.json').read_text(encoding='utf-8'))['status']=='PASS'
    source=HERE/'primary_relief_scores.csv'
    assert sha(source)=='f9c3824925e4ada9e62df88f7c00e2b991239954e46a5231ef1e6c0c55fb37e8'
    frame=pd.read_csv(source)
    assert len(frame)==18 and not frame.duplicated(['population','group','method']).any()
    OUT.mkdir(exist_ok=False)
    shutil.copy2(source,OUT/'source_data.csv')
    shutil.copy2(HERE/'primary_relief_paired_intervals.csv',OUT/'paired_RMSE_intervals.csv')
    font_path=font_manager.findfont('Times New Roman',fallback_to_default=False)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':8.5,'axes.labelsize':9,
        'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.65,
        'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'hatch.linewidth':.45,'savefig.facecolor':'white'})
    # Actual Figure 4 in the current one-column Word manuscript is 169.16 mm wide.
    fig=plt.figure(figsize=(169.15916666666666/25.4,52/25.4))
    axes=[];annotations=[];audit=[]
    for pi,(pop,title,left) in enumerate(zip(POPS,TITLES,[.070,.572])):
        ax=fig.add_axes([left,.280,.400,.450]);axes.append(ax)
        for spine in ['top','right']:ax.spines[spine].set_visible(False)
        ax.spines['left'].set_color('#333333');ax.spines['bottom'].set_color('#333333')
        ax.set_axisbelow(True);ax.grid(axis='y',color='#DFE5EB',lw=.45)
        ax.tick_params(direction='out',length=2.8,width=.6,pad=3)
        ax.set_xlim(-.55,2.55);ax.set_ylim(0,2.5 if pi==0 else 1.4)
        ax.yaxis.set_major_locator(MultipleLocator(.5 if pi==0 else .2))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.set_ylabel('RMSE (K)',labelpad=5)
        ax.set_title(f'({"gh"[pi]})  {title}',loc='left',fontsize=9.2,pad=9)
        ns=[int(frame[(frame.population==pop)&(frame.group==g)].iloc[0].spatial_units) for g in GROUPS]
        unit='stations' if pi==0 else 'cells'
        ax.set_xticks(range(3),[f'{label}\n{n:,} {unit}' for label,n in zip(['Low','Medium','High'],ns)])
        ax.set_xlabel('Local relief group',labelpad=6)
        labels=[]
        for gi,g in enumerate(GROUPS):
            subset=frame[(frame.population==pop)&(frame.group==g)].set_index('method').loc[METHODS]
            assert (subset.configurations.to_numpy()==[3,3,1]).all()
            label_y=subset.RMSE_CI95_high_K.max()+(.055 if pi==0 else .030)
            for mi,m in enumerate(METHODS):
                row=subset.loc[m];x=gi+(mi-1)*.30
                value=float(row.RMSE_K);lo=float(row.RMSE_CI95_low_K);hi=float(row.RMSE_CI95_high_K)
                assert 0<lo<value<hi
                bar=ax.bar(x,value,width=.255,color=COLORS[mi],edgecolor='white',linewidth=.45,hatch=HATCHES[mi],zorder=3)[0]
                ax.errorbar(x,value,yerr=[[value-lo],[hi-value]],fmt='none',ecolor='#232323',
                            elinewidth=.7,capsize=2.0,capthick=.7,zorder=4)
                label=ax.text(x,label_y,f'{value:.3f}',fontsize=7.5,ha='center',va='bottom',color='#1A1A1A')
                labels.append(label)
                assert bar.get_height()==value and bar.get_y()==0
                audit.append(dict(population=pop,group=g,method=m,value_K=value,CI95_low_K=lo,CI95_high_K=hi,spatial_units=ns[gi]))
        annotations.append(labels)
    handles=[Patch(facecolor=c,edgecolor='white',linewidth=.4,hatch=h,label=m) for c,h,m in zip(COLORS,HATCHES,METHODS)]
    legend=fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.987),ncol=3,
        frameon=False,fontsize=9,handlelength=1.7,handleheight=.9,columnspacing=2.3,handletextpad=.6)
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for labels in annotations:
        boxes=[t.get_window_extent(renderer) for t in labels]
        assert not any(boxes[i].overlaps(boxes[j]) for i in range(len(boxes)) for j in range(i+1,len(boxes))), 'Value labels overlap'
    relevant=[legend]+[t for ax in axes for t in [ax.title,ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()]]
    for artist in relevant+[t for ls in annotations for t in ls]:
        box=artist.get_window_extent(renderer)
        if not artist.get_visible():continue
        assert box.x0>=-1 and box.y0>=-1 and box.x1<=fig.bbox.width+1 and box.y1<=fig.bbox.height+1,(artist,box.bounds)
    stem='Terrain_relief_RMSE_comparison'
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/f'{stem}.{ext}',dpi=934.7113911454202)
    fig.savefig(OUT/f'{stem}_preview.png',dpi=200)
    # Individual panels include all axes labels; the shared legend is supplied separately.
    # The combined vector export is the authoritative integration source.
    caption=('不同局地起伏度下的地面气温分析RMSE。（g）永久留出站；（h）HRRR陆地格点。'
        '采用100%输入覆盖度；神经网络为三个种子的RMSE均值，适配OI评分一次。'
        '误差棒为2000次、7日时间块重采样的逐点95%区间。低、中、高起伏组以陆地格点三分位数463.6、945.9 m划分，横轴标注各组有效站点数或格点数。')
    (OUT/'图注.txt').write_text(caption+'\n',encoding='utf-8-sig')
    (OUT/'说明.txt').write_text('单独保存的双面板图，便于拼入图4；未改动现有图4或Word。\n'
        '误差棒表示各方法RMSE的时间区间，不是种子间标准差，也不是两种方法RMSE差的配对区间。方法差异应参考随附paired_RMSE_intervals.csv。\n'
        '纵轴从0开始。数字保留三位小数，原始精度见source_data.csv。现有Word中的图4宽169.16 mm，本图按相同总宽度绘制；字体为Times New Roman，颜色沿用论文图。\n'
        '可编辑SVG中两个坐标系及图例均为矢量对象。\n',encoding='utf-8-sig')
    dump(OUT/'figure_manifest.json',dict(status='rendered_pending_visual_QA',data_status='ACTUAL_RUN',
        experiment='terrain_accuracy_strata_20261021_v1',layout='one row, two panels',target='single-column Word manuscript, same width as current Figure 4',
        width_mm=169.15916666666666,height_mm=52,font_family='Times New Roman',font_path=font_path,
        fonts_pt=dict(axis_label=9,tick=8,value=7.5,legend=9,panel_title=9.2),
        y_axes_start_at_zero=True,bar_values_and_CI_checked=True,value_labels_nonoverlapping=True,
        uncertainty='2000 seven-day circular block resamples, pointwise 95 percent RMSE intervals; paired contrasts stored separately',
        source={'path':str(source),'sha256':sha(source)},generator={'path':str(Path(__file__)),'sha256':sha(__file__)},
        output_hashes={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.svg','.pdf','.png','.csv','.txt']},bars=audit))
    plt.close(fig)
    print(str(OUT))

if __name__=='__main__':main()
