"""Figure08 2x4 case display: frozen Single15 replaces FiveScale only."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
HERE=Path(__file__).resolve().parent
STYLE=HERE/'style'
DISPLAY={'A': 'Direct-DL', 'B': 'FiveScale', 'D': 'NoTerrain', 'S': 'Single15', 'F': 'Single15-NoTerrain', 'B_noBG': 'NoBGReg', 'B_inSample': 'InSampleBG', 'Stage-1+OI': 'Stage1+OI', 'Stage1+OI': 'Stage1+OI'}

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


sys.path.insert(0,str(STYLE))
from figure_style import apply_style,exports
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def rect(x,y,w,h,fw,fh):return [x/fw,y/fh,w/fw,h/fh]
def main():
    audit=json.loads((HERE/'CASE_AUDIT.json').read_text(encoding='utf-8'))
    if audit['status']!='pass':raise RuntimeError('Reference cases must be qualified before drawing Reference input')
    cases=[];hashes={}
    for kind in ['cold','warm']:
        p=HERE/'inputs'/f'{kind}_plot_data.npz'
        with np.load(p) as z:cases.append({k:z[k] for k in z.files})
        hashes[str(p)]=sha(p)
    style_path=STYLE/'paper_style_contract.json' if (STYLE/'paper_style_contract.json').exists() else HERE/'paper_style_contract.json'
    style=json.loads(style_path.read_text(encoding='utf-8'))
    apply_style();plt.rcParams.update({'font.size':12,'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,'legend.fontsize':11})
    colors={**style['model_colors'],**style['reference_product_colors']};colors['Stage1']=colors['S1']
    colors['RTMA']=style['reference_product_colors']['HRRR']
    # User approved retaining the original model blue in this figure only.
    colors['S']=style['model_colors']['B']
    style['model_linestyles']={**style['model_linestyles'],'S':'-'}
    limit=json.loads((HERE/'PLOT_LIMITS.json').read_text(encoding='utf-8'))['response_limit_K']
    cmap=plt.get_cmap('RdBu_r');bounds=np.arange(-limit,limit+.25,.5);norm=BoundaryNorm(bounds,cmap.N)
    fw,fh=13.,8.4;fig=plt.figure(figsize=(fw,fh));mapw=2.48
    xmap=[.67,3.59];xprof=[7.02,10.23];pw=2.12;tops=[7.60,3.87];map_axes=[];profile_axes=[];terrain_axes=[];row_dates=[];name_texts=[];name_legends=[]
    for row,z in enumerate(cases):
        top=tops[row]
        date=str(z['valid_time']);dt=f'{date[:4]}-{date[4:6]}-{date[6:8]} {date[8:]} UTC'
        row_dates.append(fig.text(.67/fw,(top+.44)/fh,dt,ha='left',va='center',fontsize=13))
        for col,model in enumerate(['A','S']):
            ax=fig.add_axes(rect(xmap[col],top-mapw,mapw,mapw,fw,fh));map_axes.append(ax)
            value=np.where(z['land'],z[f'{model}_response_K'],np.nan)
            im=ax.pcolormesh(z['x_edges_km'],z['y_edges_km'],value,cmap=cmap,norm=norm,shading='flat',rasterized=True)
            cs=ax.contour(z['x_center_km'],z['y_center_km'],np.where(z['land'],z['elevation_m'],np.nan),levels=np.arange(500,4501,500),colors='#666666',linewidths=.35,alpha=.8)
            ax.clabel(cs,levels=[1000,2000,3000],fmt='%d',fontsize=8,inline_spacing=1)
            for p,ls in enumerate(['-','--']):
                ax.plot(z['path_x_km'][p],z['path_y_km'][p],color='#222222',lw=1.1,ls=ls,zorder=5,
                    path_effects=[pe.withStroke(linewidth=2.,foreground='white'),pe.Normal()])
                ax.text(z['path_x_km'][p,-1],z['path_y_km'][p,-1],str(p+1),fontsize=11,ha='center',va='center',path_effects=[pe.withStroke(linewidth=2.,foreground='white')],zorder=6)
            ref=str(z['reference_id'])
            for sid,x,y in zip(z['station_id'].astype(str),z['station_x_km'],z['station_y_km']):
                if sid!=ref:ax.scatter(x,y,s=15,marker='o',facecolor='#333333',edgecolor='white',lw=.4,zorder=7)
            d=float(z[f'innovation_{model}_K']);ax.scatter(0,0,s=93,marker='*',c='#B2182B' if d>=0 else '#2166AC',edgecolors='black',lw=.75,zorder=9)
            ax.annotate(f'{d:+.2f} K',(0,0),xytext=(5,9),textcoords='offset points',fontsize=11,
                   bbox=dict(facecolor='white',alpha=.88,edgecolor='none',pad=1),zorder=10)
            ax.set(xlim=(-50,50),ylim=(-50,50),aspect='equal',xlabel='East–west (km)')
            if col==0:ax.set_ylabel('North–south (km)')
            ax.set_xticks([-40,0,40]);ax.set_yticks([-40,0,40]);ax.tick_params(length=4,pad=3)
            name_texts.append(ax.text(.035,.965,DISPLAY[model],transform=ax.transAxes,ha='left',va='top',fontsize=13,bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=1)))
            ax.text(-.11,1.055,f"({'abef'[row*2+col]})",transform=ax.transAxes,fontsize=15,ha='left',va='bottom')
        for p in [0,1]:
            th=1.94;eh=.48;gap=.12
            ax=fig.add_axes(rect(xprof[p],top-th,pw,th,fw,fh));ta=fig.add_axes(rect(xprof[p],top-th-gap-eh,pw,eh,fw,fh),sharex=ax)
            profile_axes.append(ax);terrain_axes.append(ta)
            for model in ['Stage1','A','S','RTMA']:
                ax.plot(z['path_distance_km'][p],z[f'profile_{model}_C'][p],color=colors[model],
                      ls='--' if model=='Stage1' else style['model_linestyles'].get(model,'-'),lw=1.65 if model=='HRRR' else 1.5,label=DISPLAY.get(model,model))
            t=np.stack([z[f'profile_{v}_C'] for v in ['Stage1','A','S','RTMA']]);lo,hi=float(t.min()),float(t.max());pad=max(.6,.08*(hi-lo))
            ax.set(xlim=(0,40),ylim=(lo-pad,hi+pad),ylabel='Temperature (°C)')
            ax.tick_params(labelbottom=False,length=4,pad=3);ax.grid(axis='y',color='#d5dce5',lw=.6);ax.spines[['top','right']].set_visible(False)
            ax.text(-.17,1.065,f"({'cdgh'[row*2+p]})",transform=ax.transAxes,ha='left',va='bottom',fontsize=15)
            ax.text(.025,1.067,f'Path {p+1}',transform=ax.transAxes,ha='left',va='bottom',fontsize=12)
            d=z['path_distance_km'][p];h=z['profile_elevation_m'][p]
            ta.fill_between(d,0,h,color='#bcbcbc');ta.plot(d,h,color='#555555',lw=.7)
            ta.set(xlim=(0,40),ylim=(0,4000),xlabel='Distance (km)',ylabel='Elevation\n(m)')
            ta.set_xticks([0,20,40]);ta.set_yticks([0,4000]);ta.tick_params(labelsize=10,length=4,pad=3);ta.yaxis.label.set_fontsize(10);ta.xaxis.label.set_fontsize(12);ta.spines[['top','right']].set_visible(False)
    handles=[Line2D([],[],marker='*',color='none',markerfacecolor='#888888',markeredgecolor='black',markersize=10,label='Reference input')]
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(3.59/fw,(tops[0]+.44)/fh),frameon=False,fontsize=12,handlelength=1.2,borderaxespad=0)
    h,l=profile_axes[0].get_legend_handles_labels()
    name_legends.append(fig.legend(h,l,ncol=4,loc='center left',bbox_to_anchor=(6.93/fw,(tops[0]+.44)/fh),frameon=False,fontsize=12,handlelength=1.65,columnspacing=.85,borderaxespad=0))
    # Same physical panel-to-colorbar gap as Figure01; shared maps only.
    cbgap=.53;cbheight=.105;cbtop=tops[1]-mapw-cbgap
    cax=fig.add_axes(rect(xmap[0]+.15,cbtop-cbheight,(xmap[1]+mapw-xmap[0])-.3,cbheight,fw,fh))
    cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=np.arange(-limit,limit+1,2),extend='both')
    cb.set_label('Response (K)',fontsize=10,labelpad=2);cb.ax.tick_params(labelsize=10,length=3,pad=2);cb.outline.set_linewidth(.6)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    upper=map_axes[:2]+profile_axes[:2]+terrain_axes[:2]
    lower=map_axes[2:]+profile_axes[2:]+terrain_axes[2:]
    upper_bottom=min(a.get_tightbbox(renderer).y0 for a in upper)
    lower_top=max([a.get_tightbbox(renderer).y1 for a in lower]+[row_dates[1].get_window_extent(renderer).y1])
    gap_before=(upper_bottom-lower_top)/fig.dpi
    reference=json.loads((HERE/'row_spacing_reference.json').read_text(encoding='utf-8'))['clear_content_gap_inches']
    shift=max(0.,gap_before-reference)
    if shift>1e-6:
        for ax in lower+[cax]:
            p=ax.get_position();ax.set_position([p.x0,p.y0+shift/fh,p.width,p.height])
        x,y=row_dates[1].get_position();row_dates[1].set_position((x,y+shift/fh))
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    upper_bottom=min(a.get_tightbbox(renderer).y0 for a in upper)
    lower_top=max([a.get_tightbbox(renderer).y1 for a in lower]+[row_dates[1].get_window_extent(renderer).y1])
    gap_after=(upper_bottom-lower_top)/fig.dpi
    assert abs(gap_after-reference)<1e-9,(gap_before,gap_after,reference)
    actual_cb_gap=(map_axes[2].get_position().y0-cax.get_position().y1)*fh
    assert abs(actual_cb_gap-cbgap)<1e-9
    sizes=[[a.get_position().width*fw,a.get_position().height*fh] for a in map_axes]
    np.testing.assert_allclose(sizes,np.full((4,2),mapw),atol=1e-10)
    audit_name_layout(fig,name_texts,name_legends,[],HERE)
    exports(fig,HERE,'Figure08')
    dump(HERE/'figure_metadata.json',dict(status='rendered_pending_visual_QA',dates=[str(z['valid_time']) for z in cases],
       seeds=[2026,2027,2028],reference_ids=[str(z['reference_id']) for z in cases],real_minus_zero_joint_response=True,
       case_selection='original reference identities and physical geometry; actual P eligibility and sign audited before current responses',
       maps='native land grid values cropped and vertices projected into station-centred WGS84 AEQD; no field interpolation',
       profile_sampling='bilinear current native fields along exactly original paths; nominal 0..40km coordinate preserved; actual endpoint distances in case audit',
       illustrated_mean='three equally weighted current seed analysis fields; not a seed-mean accuracy metric',
       response_units='K',profile_units='degrees Celsius',model_colors=colors,display_names=DISPLAY,common_response_boundaries_K=bounds.tolist(),
       Single15_style_override='User approved Figure08-only original model blue #2166AC solid; RTMA retains orange solid',
       reference_colorbar_gap_inches=cbgap,actual_colorbar_gap_inches=actual_cb_gap,actual_map_bodies_inches=sizes,input_hashes=hashes,
       row_spacing=dict(reference_clear_content_gap_inches=reference,decorated_gap_before_inches=gap_before,decorated_gap_after_inches=gap_after,
                       lower_row_shift_up_inches=shift,date_text_included=True,axes_letters_titles_and_xlabels_included=True,
                       lower_maps_profiles_DEM_date_and_colorbar_moved_together=True,figure_canvas_inches=[fw,fh],tight_export_removes_new_bottom_whitespace=True)))
    plt.close(fig)
if __name__=='__main__':main()
