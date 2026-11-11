"""Current Figure7: native response maps, directional sections and descriptive temporal boxes."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,to_rgba
from uniform_colors import diverging_uniform
HERE=Path(__file__).resolve().parent;WS=HERE.parent
STYLE=HERE/'style'
sys.path.insert(0,str(STYLE))
from figure_style import apply_style,exports,MODEL_COLORS,MODEL_LINESTYLES
MODELS=('B','D','S','F','OI')
MODEL_COLORS['OI']='#B3132B'
MODEL_LINESTYLES['OI']=(0,(5,1.5,1,1.5))
DISPLAY={'A': 'Direct-DL', 'B': 'FiveScale', 'D': 'NoTerrain', 'S': 'Single15', 'F': 'Single15-NoTerrain', 'B_noBG': 'NoBGReg', 'B_inSample': 'InSampleBG', 'Stage-1+OI': 'Stage1+OI', 'Stage1+OI': 'Stage1+OI', 'OI':'Stage1+OI'}

def audit_name_layout(fig, map_labels, legends, tick_labels, out):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    all_texts=[a.get_text() for a in fig.findobj(matplotlib.text.Text) if a.get_visible() and a.get_text()]
    (out/'visible_texts.json').write_text(json.dumps(all_texts,ensure_ascii=False,indent=2),encoding='utf-8')
    def entry(artist):
        b=artist.get_window_extent(renderer)
        return dict(text=artist.get_text(),bounds_pixels=list(b.bounds))
    collisions=[]
    for i,a in enumerate(tick_labels):
        for b in tick_labels[i+1:]:
            if a.get_window_extent(renderer).overlaps(b.get_window_extent(renderer)):
                collisions.append([a.get_text(),b.get_text()])
    legend_rows=[]
    for legend in legends:
        labels=legend.get_texts()
        for i,a in enumerate(labels):
            for b in labels[i+1:]:
                if a.get_window_extent(renderer).overlaps(b.get_window_extent(renderer)):
                    collisions.append([a.get_text(),b.get_text()])
        lb=legend.get_window_extent(renderer)
        container=legend.axes.get_window_extent(renderer) if legend.axes is not None else fig.bbox
        inside=bool(container.contains(lb.x0,lb.y0) and container.contains(lb.x1,lb.y1))
        legend_rows.append(dict(bounds_pixels=list(lb.bounds),inside_container=inside,labels=[entry(x) for x in labels]))
    maps=[]
    for a in map_labels:
        b=a.get_window_extent(renderer); ab=a.axes.get_window_extent(renderer)
        maps.append(dict(**entry(a),inside_axes=bool(ab.contains(b.x0,b.y0) and ab.contains(b.x1,b.y1))))
    assert not collisions, collisions
    assert all(x['inside_axes'] for x in maps), maps
    assert all(x['inside_container'] for x in legend_rows), legend_rows
    (out/'layout_label_audit.json').write_text(json.dumps(dict(status='pass',map_labels=maps,legends=legend_rows,tick_labels=[entry(x) for x in tick_labels],label_collisions=collisions,display_names=DISPLAY),ensure_ascii=False,indent=2),encoding='utf-8')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(ax):
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#D5DEE5',lw=.55,zorder=0)
def letter(ax,value,x=-.07,y=1.06):ax.text(x,y,f'({value})',transform=ax.transAxes,fontsize=15,ha='left',va='bottom')
def main():
    d=np.load(HERE/'figure07_plot_data.npz');c=json.loads((HERE/'REQUEST_FROZEN.json').read_text(encoding='utf-8'))
    a=json.loads((HERE/'RESULTS_AGGREGATED.json').read_text(encoding='utf-8'));assert a['request_sha256']==sha(HERE/'REQUEST_FROZEN.json')
    slat,slon=float(d['source_lat']),float(d['source_lon']);lat,lon=d['map_latitude'],d['map_longitude'];z=d['map_elevation_m'];land=d['map_land']
    kmx=(lon-slon)*111.195*np.cos(np.deg2rad(slat));kmy=(lat-slat)*111.195
    pathsx=(d['profile_lon']-slon)*111.195*np.cos(np.deg2rad(slat));pathsy=(d['profile_lat']-slat)*111.195
    recx=(d['receiver_lon']-slon)*111.195*np.cos(np.deg2rad(slat));recy=(d['receiver_lat']-slat)*111.195
    apply_style();plt.rcParams.update({'font.size':12,'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11})
    fig=plt.figure(figsize=(13,8.5));maps=[];fields=d['G_crop_mean'];color_audit=[];name_texts=[];name_legends=[]
    color_bounds=np.round(np.linspace(-1,1,11),1);response_cmap,response_norm=diverging_uniform(color_bounds)
    for mi,m in enumerate(MODELS[:4]):
        ax=fig.add_axes([.059+mi*.235,.575,.209,.320]);maps.append(ax)
        field=np.where(land,fields[mi],np.nan)
        im=ax.pcolormesh(kmx,kmy,field,cmap=response_cmap,norm=response_norm,shading='auto',rasterized=True)
        cs=ax.contour(kmx,kmy,np.where(land,z,np.nan),levels=np.arange(0,4501,500),colors='#767676',linewidths=.43)
        ax.clabel(cs,fmt='%d',fontsize=6.6,inline_spacing=2)
        for pi in range(2):
            ax.plot(pathsx[pi],pathsy[pi],color='#202020',lw=1.2,ls='-' if pi==0 else '--',zorder=6)
            ax.scatter(recx[pi],recy[pi],s=17,facecolor='white',edgecolor='#202020',lw=.65,zorder=7)
            ax.text(pathsx[pi,-1]+(3 if pi==0 else -5),pathsy[pi,-1]-3,str(pi+1),fontsize=10,bbox=dict(fc='white',ec='none',alpha=.9,pad=.3),zorder=8)
        ax.scatter([0],[0],marker='*',s=105,facecolor='white',edgecolor='#111111',lw=1,zorder=9)
        ax.set_xlim(-70,70);ax.set_ylim(-70,70);ax.set_aspect('equal');ax.set_xticks([-60,0,60]);ax.set_yticks([-60,0,60]);ax.tick_params(length=4,width=.7,pad=3,labelsize=10)
        ax.set_xlabel('East–west (km)',fontsize=11,labelpad=3)
        if mi==0:ax.set_ylabel('North–south (km)',fontsize=11,labelpad=3)
        else:ax.tick_params(labelleft=False)
        name_texts.append(ax.text(.035,.975,DISPLAY[m],transform=ax.transAxes,ha='left',va='top',fontsize=14,bbox=dict(fc='white',ec='none',alpha=.9,pad=1.5)));letter(ax,'abcd'[mi])
        color_audit.append(dict(model=m,minimum=float(np.nanmin(field)),maximum=float(np.nanmax(field)),below_scale=int(np.sum(field<-1)),above_scale=int(np.sum(field>1))))
    fig.canvas.draw();reference=json.loads((STYLE/'row_spacing_reference.json').read_text(encoding='utf-8'))
    bottom=min(ax.get_position().y0 for ax in maps);gap=reference['reference_colorbar_gap_inches'];bar_height=.016
    # Reference gap measures the native map body bottom to colorbar TOP.
    cbax=fig.add_axes([.282,bottom-gap/fig.get_figheight()-bar_height,.46,bar_height])
    cb=fig.colorbar(im,cax=cbax,orientation='horizontal',ticks=color_bounds,spacing='uniform',extend='both');cb.set_label('Response (K/K)',fontsize=10,labelpad=2);cb.ax.tick_params(labelsize=10,length=3,pad=2)
    fig.canvas.draw();actual_bar_gap=(min(ax.get_window_extent().y0 for ax in maps)-cbax.get_window_extent().y1)/fig.dpi
    assert abs(actual_bar_gap-gap)<1e-8,(actual_bar_gap,gap)
    lower=[];r=d['profile_distance_km'];means=d['display_mean'];ci=d['display_ci'];profile_ceiling=max(1.05,float(ci.max())+.015)
    for pi in range(2):
        xx=.070+pi*.320;resp=fig.add_axes([xx,.222,.270,.190]);dem=fig.add_axes([xx,.102,.270,.102],sharex=resp);lower.extend([resp,dem])
        letter(resp,'ef'[pi],x=-.14,y=1.1);resp.set_title(c['path_labels'][pi],loc='left',fontsize=12,pad=10)
        for mi,m in enumerate(MODELS):
            resp.fill_between(r,ci[0,mi,pi],ci[1,mi,pi],color=MODEL_COLORS[m],alpha=.12,lw=0)
            resp.plot(r,means[mi,pi],color=MODEL_COLORS[m],ls=MODEL_LINESTYLES[m],lw=1.65,label=DISPLAY[m])
        resp.axhline(0,color='#828C94',lw=.7);resp.set_ylim(min(-.035,float(ci.min())-.01),profile_ceiling);resp.set_yticks([0,.25,.5,.75,1]);resp.set_ylabel('Response (K/K)',labelpad=4);resp.tick_params(labelbottom=False)
        name_legends.append(resp.legend(frameon=False,ncol=2,loc='upper right',fontsize=10,handlelength=1.9,columnspacing=1))
        zz=d['profile_elevation_m'][pi];dem.fill_between(r,0,zz,color='#D3D3D3');dem.plot(r,zz,color='#555555',lw=.95)
        zmin=max(0,np.floor(d['profile_elevation_m'].min()/200)*200-100);zmax=np.ceil(d['profile_elevation_m'].max()/200)*200+100;dem.set_ylim(zmin,zmax);dem.set_yticks(np.arange(np.ceil(zmin/500)*500,zmax,500));dem.set_ylabel('Elevation (m)',fontsize=11,labelpad=4);dem.set_xlabel('Distance (km)',labelpad=4);dem.set_xlim(0,60);dem.set_xticks([0,20,40,60])
        for ax in (resp,dem):
            clean(ax)
            for rr in d['receiver_distances_km']:ax.axvline(rr,color='#B3BDC5',ls=':',lw=.55,zorder=0)
    box=fig.add_axes([.720,.102,.260,.310]);lower.append(box);clean(box);letter(box,'g',x=-.13,y=1.06)
    values=d['contrast_per_time'];bp=box.boxplot([values[i] for i in range(5)],positions=np.arange(5),widths=.30,whis=1.5,showfliers=False,patch_artist=True,boxprops=dict(linewidth=1.1),whiskerprops=dict(color='#51616D',linewidth=1),capprops=dict(color='#51616D',linewidth=1),medianprops=dict(visible=False),showmeans=True,meanline=True,meanprops=dict(color='#161616',linewidth=1.7,linestyle='-'),zorder=3)
    for mi,m in enumerate(MODELS):bp['boxes'][mi].set_facecolor(to_rgba(MODEL_COLORS[m],.25));bp['boxes'][mi].set_edgecolor(MODEL_COLORS[m])
    meanlabels=[]
    for mi,value in enumerate(values.mean(axis=1)):
        label=f'{value:+.3f}'.replace('-','−');box.text(mi,.96,label,transform=box.get_xaxis_transform(),ha='center',va='top',fontsize=10.5,bbox=dict(fc='white',ec='none',alpha=.92,pad=.5));meanlabels.append(label)
    visible=np.r_[np.concatenate([v.get_ydata() for v in bp['whiskers']]),values.mean(axis=1),0];lo,hi=float(visible.min()),float(visible.max());span=max(hi-lo,.001);box.set_ylim(lo-.12*span,hi+.25*span);box.axhline(0,color='#6B7780',lw=.8,ls='--',zorder=2);box.set_xlim(-.5,4.5);box.set_xticks(range(5),[DISPLAY[m].replace('Single15-NoTerrain','Single15-\nNoTerrain').replace('Stage1+OI','Stage1+\nOI') for m in MODELS],fontsize=10.5);box.set_ylabel('Normalized directional contrast',labelpad=4)
    # Match the decorated row-clearance in accepted Figure1, using actual renderer extents.
    fig.canvas.draw();ren=fig.canvas.get_renderer();upper_bottom=min([ax.get_tightbbox(ren).y0 for ax in maps]+[cbax.get_tightbbox(ren).y0])/fig.dpi;lower_top=max(ax.get_tightbbox(ren).y1 for ax in lower)/fig.dpi;dy=(upper_bottom-reference['clear_content_gap_inches']-lower_top)/fig.get_figheight()
    for ax in lower:p=ax.get_position();ax.set_position([p.x0,p.y0+dy,p.width,p.height])
    fig.canvas.draw();ren=fig.canvas.get_renderer();actual_row_gap=(min([ax.get_tightbbox(ren).y0 for ax in maps]+[cbax.get_tightbbox(ren).y0])-max(ax.get_tightbbox(ren).y1 for ax in lower))/fig.dpi
    assert abs(actual_row_gap-reference['clear_content_gap_inches'])<1e-8
    audit_name_layout(fig,name_texts,name_legends,box.get_xticklabels(),HERE)
    exports(fig,HERE,'Figure07');plt.close(fig)
    meta=dict(status='rendered_visual_QA_pending',figure=7,source=c['source_id'],n_times=72,n_dates=c['n_dates'],n_months=9,seeds=[2026,2027,2028],models=list(MODELS),source_grid_offset_km=c['source_offset_km'],reference='review_20261005/media/image7.png original layout; current scientific contract',full_grid=(534,701),maps='unsmoothed native land cells; equal three seeds and72times',display_profiles='native bilinear interpolation, no fitted smoothing',native_statistics='original receiver cells; deposited source-node normalization; descriptive direction contrast',map_color_limits=[-1,1],color_scale_audit=color_audit,terrain_contour_interval_m=500,boxplot=dict(width=.30,no_points=True,median_visible=False,black_line='arithmetic mean',mean_values=values.mean(axis=1).tolist(),mean_labels=meanlabels,n_times=int(values.shape[1]),numeric_labels_aligned=True),colorbar_gap_inches=gap,row_content_gap_inches=reference['clear_content_gap_inches'],request_sha256=sha(HERE/'REQUEST_FROZEN.json'),data_sha256=sha(HERE/'figure07_plot_data.npz'),code_sha256=sha(Path(__file__)),old88time_data_used=False,new_training=False)
    meta['display_names']=DISPLAY
    meta['actual_map_to_colorbar_top_gap_inches']=float(actual_bar_gap)
    meta['colorbar_physical_height_inches']=bar_height*fig.get_figheight()
    meta['actual_row_clear_gap_inches']=float(actual_row_gap)
    (HERE/'figure_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    # Captions are written separately after independent numerical QA.
def write_captions(c,a):
    zh=f'''图7. Long Valley附近当前开发站MCCALL AP（{c['source_id']}）的单站受控温度响应。原初稿源站SNTL:1016属于SNOTEL，未进入当前GHCNh固定开发站/候选输入集合，因此改用距原源11.80 km的最近合格开发输入站；源站与72个时次均在查看当前响应前冻结。时次覆盖2025年7月至2026年3月的9个月、36个日期及00/06/12/18 UTC，4—6月不具该站当次输入资格，未补造样本。所有推理使用原生534×701完整全域、原权重及训练归一化；仅将此源站物理观测分别增加与减少1 K，保持每个时次其他观测、背景与站网几何相同，重建原生产新息输入。G=[Ta(di+1 K)−Ta(di−1 K)]/(2 K)，单位K/K。FiveScale、NoTerrain、Single15和Single15-NoTerrain各取2026/2027/2028三个种子的等权均值，旧初稿88时次及+2 K数值未复用。其中，NoTerrain和Single15-NoTerrain仅去除第二阶段的显式地形输入，第一阶段订正背景仍包含地形信息。\n\n(a—d)原生陆地格点的72时次和三种子平均响应，共用−1至1 K/K色标（超界明确用扩展），灰色地形等高线间隔500 m，星号为实际源站，两条线为仅按原生DEM选择的低阻隔路径1（实线）和高阻隔路径2（虚线），空心圆表示24/36/48/54 km附近的原生接收格点。源站到生产赋值格点偏移1.037 km，未平移模型网格。(e、f)沿相同物理路径的平均响应与海拔剖面；响应和海拔均以双线性插值提取显示剖面，每1 km取样，仅改变显示取样，不提高原生分辨率，也不作拟合平滑。色带为5000次配对7日历日循环块重采样的点态描述性95%区间，未作多重比较校正。\n\n(g)逐时归一化方向差分布：先在各个实际时次、各训练种子上计算四个原生接收格点的平均低阻隔响应减平均高阻隔响应，再除以该模型同一时次在源赋值节点的响应，随后对三个种子等权平均。全模型共同源节点响应绝对值≥0.05 K/K的时次参与，保留{a['n_direction_times']}个时次。箱体为Q1—Q3，须线为1.5IQR，隐藏散点和须线外点；黑线及上方整齐数字表示算术均值，非中位数。全部逐时数值和极端值另存CSV。\n\n两条路径在约60 km末端的距离与端点高差接近，但四个较近接收对并未全部满足端点高差与距离匹配；地形方向、背景温差、其他观测输入及五尺度支持仍可能共同参与。接收点地形平衡详见receiver_geometry_balance.csv。因此该图仅解释所选位置的描述性方向响应，不能将(g)称为纯山脊效应，也不能证明永久留出站误差改善；全域山脊、高差与背景温差匹配结果完整保留为独立补充证据。'''
    en=f'''Figure 7. Single-source temperature sensitivity near Long Valley at the current development input station MCCALL AP ({c['source_id']}). The original manuscript used SNOTEL source SNTL:1016, which is absent from the current frozen GHCNh development/input population. The nearest eligible development input station, 11.80 km from the original source, and all 72 times were locked before current responses were viewed. The times span 9 months (July 2025–March 2026), 36 calendar dates and four UTC hours; no input-qualified cases were available in April–June. Each model uses the unchanged native 534×701 full domain, frozen weights and original normalization. Only the source observation is perturbed by ±1 K at each time; other observations, background and network geometry are unchanged within the pair. G = [Ta(di + 1 K) − Ta(di − 1 K)] / (2 K), in K/K. FiveScale, NoTerrain, Single15 and Single15-NoTerrain use the equal mean of seeds 2026, 2027 and 2028; old 88-time results are not reused. NoTerrain and Single15-NoTerrain remove explicit Stage-2 terrain inputs but retain indirect terrain information through the Stage-1 background.

(a–d) Mean 72-time, three-seed sensitivity on native land cells, with a shared −1 to 1 K/K scale and explicit extensions. Grey elevation contours are spaced 500 m. The star marks the actual station, which is 1.037 km from its native deposition node. Solid and dashed paths are DEM-selected low-barrier and high-barrier directions, respectively; open circles show native receivers near 24, 36, 48 and 54 km. No grid translation is applied. (e, f) Mean response and physical-elevation sections on the same paths. Both are bilinearly sampled at 1 km spacing for display only; no smoothing is fitted and the native resolution is unchanged. Bands are pointwise descriptive 95% intervals from 5000 paired circular 7-calendar-day block resamples, without multiplicity correction. These intervals are conditional on the sparse input-qualified source cases in the 9 observed months; they do not supply an annual sample or independent-weather-event inference.

(g) Descriptive temporal distributions of the normalized directional contrast: for each time and seed, average the low-minus-high response across four native receiver pairs, divide by the response at the source deposition node, then average the three seeds. A common all-model source-response threshold |G_source| ≥ 0.05 retains {a['n_direction_times']} times. Boxes show Q1–Q3; whiskers use 1.5 IQR; points are hidden. Black lines and aligned numbers show arithmetic means, not medians. All raw values, including extremes, are preserved separately. Endpoint heights and distances are close near 60 km, but the four nearer receiver pairs do not all satisfy these controls. Only 144 of 288 pair-times satisfy the five-scale input-derivative relative-difference threshold of 10%; no post-response filtering is applied to the descriptive case. Background state, other observations and multiscale support can also influence the directional difference. This single-location figure is not an isolated ridge-effect estimate or evidence of withheld-station error improvement. The full-domain matched-factor statistics are retained as separate supporting evidence.'''
    (HERE/'Figure07_caption_zh.txt').write_text(zh+'\n',encoding='utf-8');(HERE/'Figure07_caption_en.txt').write_text(en+'\n',encoding='utf-8')
if __name__=='__main__':main()
