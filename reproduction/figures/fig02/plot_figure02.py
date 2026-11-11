"""Rebuild the manuscript's three-band framework from actual current B fields."""
from pathlib import Path
import sys,json,argparse,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Circle
from matplotlib.path import Path as MPath
from matplotlib.colors import Normalize,BoundaryNorm,ListedColormap
from cartopy.mpl.ticker import LongitudeFormatter,LatitudeFormatter
import cartopy.crs as ccrs
import cartopy.feature as cf
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from figure_style import apply_style,exports,BLUE,GREEN,INK
HERE=Path(__file__).resolve().parent
W,H=22.,20.6
TEXTS=[]

def text(x,y,s,size=16,color=INK,bold=False,ha='center'):
    a=CANVAS.text(x,y,s,fontsize=size,ha=ha,va='center',color=color,weight='bold' if bold else 'normal',zorder=10)
    TEXTS.append(a);return a

def box(x,y,w,h,edge,fill='white',lw=1.1,radius=.065):
    CANVAS.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={radius}',edgecolor=edge,facecolor=fill,linewidth=lw,zorder=2))

def arrow(points,color,lw=1.2,dashed=False):
    path=MPath(np.array(points),[MPath.MOVETO]+[MPath.LINETO]*(len(points)-1))
    CANVAS.add_patch(FancyArrowPatch(path=path,arrowstyle='-|>',mutation_scale=11,linewidth=lw,color=color,linestyle=(0,(3,2)) if dashed else '-',zorder=5))

def plus(x,y,color):
    CANVAS.add_patch(Circle((x,y),.25,edgecolor=color,facecolor='white',linewidth=1.4,zorder=6))
    text(x,y+.025,'+',27,color)

def map_(x,y,w,field,cmap,norm,station_kind=None,ticks=False,first=False):
    h=w*(EXT[3]-EXT[2])/(EXT[1]-EXT[0])
    ax=FIG.add_axes([x/W,y/H,w/W,h/H],projection=ccrs.PlateCarree())
    ax.set_extent(EXT,crs=ccrs.PlateCarree());ax.set_facecolor('#FAFBFD')
    if field is not None:
        ax.pcolormesh(D['longitude'],D['latitude'],field,cmap=cmap,norm=norm,shading='auto',transform=ccrs.PlateCarree(),rasterized=True,zorder=1)
    for feature,lw,color in [(cf.STATES,.35,'#777'),(cf.COASTLINE,.55,'#323232'),(cf.BORDERS,.55,'#323232')]:
        ax.add_feature(feature.with_scale('50m'),edgecolor=color,facecolor='none',linewidth=lw,zorder=4)
    if station_kind=='innovation':
        ax.scatter(D['input_longitude'],D['input_latitude'],c=D['input_innovation_k'],s=12,cmap=ICMAP,norm=INORM,edgecolors='#303030',linewidths=.25,transform=ccrs.PlateCarree(),zorder=6)
    elif station_kind=='dots':
        ax.scatter(D['input_longitude'],D['input_latitude'],s=3,c='#171717',alpha=.62,linewidths=0,transform=ccrs.PlateCarree(),zorder=6)
    if ticks:
        ax.set_xticks([-120,-108],crs=ccrs.PlateCarree());ax.set_yticks([34,40,46],crs=ccrs.PlateCarree())
        ax.set_xticks(np.arange(-124,-103,1),minor=True);ax.set_yticks(np.arange(32,48,1),minor=True)
        ax.xaxis.set_major_formatter(LongitudeFormatter(number_format='.0f'));ax.yaxis.set_major_formatter(LatitudeFormatter(number_format='.0f'))
        ax.tick_params(which='major',labelsize=12,length=3.5,width=.6,pad=2.8,labelleft=first)
        ax.tick_params(which='minor',length=2,width=.4)
        ax.gridlines(xlocs=np.arange(-124,-102,1),ylocs=np.arange(32,48,1),color='#8C8C8C',linewidth=.28,alpha=.4,zorder=3)
    else:ax.set_xticks([]);ax.set_yticks([])
    ax.spines['geo'].set_linewidth(.65);ax.spines['geo'].set_edgecolor('#607080')
    return ax

def card(x,y,w,h,title,field,cmap,norm,color):
    box(x,y,w,h,color)
    text(x+w/2,y+h-.26,title,18,color,True)
    return map_(x+.21,y+.20,w-.42,field,cmap,norm)

def bar(x,y,w,cmap,norm,label,ticks,extend='both'):
    cb=FIG.colorbar(plt.cm.ScalarMappable(cmap=cmap,norm=norm),cax=FIG.add_axes([x/W,y/H,w/W,.14/H]),orientation='horizontal',ticks=ticks,extend=extend)
    cb.set_label(label,size=14,labelpad=2)
    cb.ax.tick_params(labelsize=13,length=2.7,pad=2);cb.outline.set_linewidth(.65)

def pyramid(x,y,w,h,color):
    for j in range(4):
        ht=h*(1-.16*j)
        box(x+j*w/4,y+(h-ht)/2,w/4-.04,ht,color,color,lw=.5,radius=.015)

def u_shape(x,y,w,h,color):
    xs=np.linspace(x,x+w,7);ys=y+h*np.array([1,.67,.33,0,.33,.67,1])
    for k in range(6):arrow([(xs[k]+.065,ys[k]),(xs[k+1]-.065,ys[k+1])],color,.75)
    for k in range(3):arrow([(xs[k],ys[k]+.12),(xs[6-k],ys[6-k]+.12)],color,.65,True)
    for xx,yy in zip(xs,ys):box(xx-.10,yy-.14,.20,.28,color,color,.4,.015)

def stage1():
    box(.14,14.03,21.72,6.42,'#9DBADE','#F1F6FC',1.1,.15)
    text(.48,20.06,'Stage 1 | Background correction',22,BLUE,True,'left')
    card(.65,16.36,3.48,3.12,'GFS temperature',D['gfs_k'],TCMAP,TNORM,BLUE)
    for y,label in [(15.37,'Other GFS predictors'),(14.36,'Terrain + location')]:
        box(.65,y,3.48,.74,BLUE);text(2.39,y+.37,label,16,BLUE)
    box(5.2,14.67,7.,4.48,BLUE,'#E2ECF9',1.3)
    text(8.70,18.70,'Stage-1 network',21,BLUE,True)
    for y in [17.64,16.54,15.44]:
        pyramid(5.65,y,1.83,.64,BLUE);arrow([(7.53,y+.32),(7.99,y+.32)],BLUE)
    box(8.03,15.32,.43,2.98,BLUE,'#E2ECF9')
    arrow([(8.48,16.84),(8.68,16.84),(8.68,17.32),(8.80,17.32)],BLUE)
    u_shape(8.90,15.98,2.85,1.21,BLUE)
    arrow([(4.13,17.96),(5.60,17.96)],BLUE)
    arrow([(4.13,15.74),(4.40,15.74),(4.40,16.86),(5.60,16.86)],BLUE)
    arrow([(4.13,14.73),(4.85,14.73),(4.85,15.76),(5.60,15.76)],BLUE)
    card(13.03,16.27,3.52,3.12,r'Increment $\Delta T_1$',D['delta1_k'],DCMAP,DNORM,BLUE)
    card(17.92,16.27,3.52,3.12,'Background S1',D['background_k'],TCMAP,TNORM,BLUE)
    arrow([(12.2,17.28),(13.0,17.28)],BLUE);plus(17.27,17.28,BLUE)
    arrow([(16.55,17.28),(16.99,17.28)],BLUE);arrow([(17.55,17.28),(17.90,17.28)],BLUE)
    arrow([(2.39,19.48),(2.39,19.65),(17.27,19.65),(17.27,17.57)],BLUE)
    text(16.3,19.83,'+ GFS',15,BLUE)
    bar(13.30,15.67,3.00,DCMAP,DNORM,'Increment (K)',[-18,0,18])
    bar(18.20,15.67,3.00,TCMAP,TNORM,'Temperature (K)',[270,295,320])
    text(14.80,14.49,'Target: HRRR − GFS',16,BLUE)
    text(19.68,14.49,r'S1 = GFS + $\Delta T_1$',16,BLUE)

def stage2():
    box(.14,5.58,21.72,8.21,'#A1C8B7','#F1F8F4',1.1,.15)
    text(.48,13.41,'Stage 2 | Observation update (Single15)',22,GREEN,True,'left')
    card(.65,9.49,3.48,3.12,'S1 background',D['background_k'],TCMAP,TNORM,GREEN)
    box(.65,8.10,3.48,1.0,GREEN);text(2.39,8.60,'GHCNh',18,GREEN)
    box(.65,6.56,3.48,1.05,GREEN);text(2.39,7.085,r'$d=y-H(\mathrm{S1})$',19,GREEN)
    box(5.20,9.26,7.,3.36,GREEN)
    text(8.70,12.29,'Observation inputs',20,GREEN,True)
    sparse=np.ma.masked_where(D['obs_fields'][1]<.5,D['obs_fields'][0])
    map_(5.48,9.66,2.92,sparse,ICMAP,INORM,station_kind='innovation')
    for y,label,bold in [(11.46,'Sparse field',False),(10.69,'Mask + distance',False),(9.96,'15 km field',True)]:text(10.30,y,label,17,GREEN,bold)
    box(5.20,6.28,7.,2.54,GREEN,'#E1F0E8',1.2)
    text(8.70,8.36,'Stage-2 network',21,GREEN,True)
    for y in [7.54,7.08,6.62]:
        pyramid(5.65,y,1.83,.30,GREEN);arrow([(7.53,y+.15),(7.99,y+.15)],GREEN,.9)
    box(8.03,6.60,.43,1.21,GREEN,'#E1F0E8')
    arrow([(8.48,7.20),(8.71,7.20),(8.71,7.59),(8.85,7.59)],GREEN,.9)
    u_shape(8.93,6.91,2.82,.67,GREEN)
    arrow([(2.39,9.49),(2.39,9.26),(4.50,9.26),(4.50,7.09),(4.16,7.09)],GREEN)
    arrow([(2.39,8.10),(2.39,7.65)],GREEN)
    arrow([(4.13,6.83),(4.83,6.83),(4.83,11.29),(5.17,11.29)],GREEN)
    arrow([(8.70,9.26),(8.70,8.86)],GREEN)
    card(13.03,9.17,3.52,3.12,r'Increment $\Delta T_2$',D['delta2_k'],DCMAP,DNORM,GREEN)
    card(17.92,9.17,3.52,3.12,'Final analysis',D['analysis_k'],TCMAP,TNORM,GREEN)
    arrow([(12.20,7.55),(12.73,7.55),(12.73,10.51),(13.,10.51)],GREEN)
    plus(17.27,10.51,GREEN);arrow([(16.55,10.51),(16.99,10.51)],GREEN);arrow([(17.55,10.51),(17.90,10.51)],GREEN)
    arrow([(2.39,12.61),(2.39,12.82),(17.27,12.82),(17.27,10.80)],GREEN)
    arrow([(12.51,12.82),(12.51,8.99),(11.85,8.99),(11.85,8.86)],GREEN)
    text(16.73,12.55,'+ S1',15,GREEN)
    text(14.78,8.39,'Target: HRRR − S1',16,GREEN)
    text(19.68,8.39,r'$T_a=\mathrm{S1}+\Delta T_2$',18,GREEN)
    box(13.30,6.43,4.52,1.0,GREEN);text(15.56,6.93,'Terrain + location',17,GREEN)
    arrow([(13.30,6.93),(12.66,6.93),(12.66,6.03),(5.39,6.03),(5.39,6.77),(5.59,6.77)],GREEN)

def five_scale():
    box(.14,.03,21.72,5.24,'#E2CEAA','#FFFCF6',1.1,.15)
    text(.48,4.94,'Scale configurations: 15 km main; five scales diagnostic',18,INK,True,'left')
    for j,(scale,field) in enumerate(zip(D['scales_km'],D['obs_fields'][3:])):
        x=.98+j*4.16
        map_(x,1.50,3.80,field,ICMAP,INORM,station_kind='dots',ticks=True,first=j==0)
        text(x+1.90,4.59,f'{int(scale)} km'+(' (main)' if int(scale)==15 else ''),17,INK,True)
    bar(7.25,.87,7.50,ICMAP,INORM,'Weighted innovation (K)',list(range(-5,6)))

def main():
    global FIG,CANVAS,D,EXT,TCMAP,TNORM,DCMAP,DNORM,ICMAP,INORM
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true');args=ap.parse_args()
    apply_style()
    with np.load(HERE/'figure02_inputs.npz') as z:D={k:z[k] for k in z.files}
    assert len(D['input_station_id'])==291 and len(set(D['input_station_id']))==291
    assert D['obs_fields'].shape==(8,534,701) and np.array_equal(D['scales_km'],[5,15,30,50,100])
    for k in ['gfs_k','background_k','analysis_k','delta1_k','delta2_k','obs_fields']:assert np.isfinite(D[k]).all()
    assert np.max(np.abs(D['delta1_k']-(D['background_k']-D['gfs_k'])))<4e-5
    assert np.max(np.abs(D['delta2_k']-(D['analysis_k']-D['background_k'])))<4e-5
    roles=__import__('pandas').read_csv(HERE.parent/'fig01_domain_fixed_holdout/station_plot_data.csv')
    inputs=set(D['input_station_id'].tolist());assert inputs<=set(roles.loc[roles.role.eq('development'),'station_id'])
    assert not inputs&set(roles.loc[roles.role.eq('permanent_holdout'),'station_id'])
    EXT=[float(D['longitude'].min()),float(D['longitude'].max()),float(D['latitude'].min()),float(D['latitude'].max())]
    TCMAP=plt.colormaps['RdYlBu_r'];TNORM=Normalize(270,320)
    DCMAP=plt.colormaps['RdBu_r'];DNORM=Normalize(-18,18)
    ICMAP=ListedColormap(plt.colormaps['RdBu_r'](np.linspace(.04,.96,10)))
    ICMAP.set_under(plt.colormaps['RdBu_r'](0));ICMAP.set_over(plt.colormaps['RdBu_r'](1));INORM=BoundaryNorm(np.arange(-5,6),ICMAP.N)
    FIG=plt.figure(figsize=(14.,13.1));CANVAS=FIG.add_axes([0,0,1,1]);CANVAS.set(xlim=(0,W),ylim=(0,H));CANVAS.axis('off')
    stage1();stage2();five_scale();FIG.canvas.draw()
    FIG.savefig(HERE/'Figure02_preview.png',dpi=160,bbox_inches='tight',pad_inches=.07)
    if args.final:exports(FIG,HERE,'Figure02')
    def overflow(a,lo,hi):return {'below':int((a<lo).sum()),'above':int((a>hi).sum())}
    audit={'valid_time_UTC':str(D['valid_time'].item()),'analysis_model':'S_scale15_seed2026','analysis_condition':'real_c100_r00','available_development_observations':416,'input_stations':291,'coverage':'100 percent of approximately 70 percent candidate pool','all_input_stations_development':True,'input_permanent_holdout_overlap':0,'same_inputs_for_all_five_scales':True,'selection':'first chronological final-test time, no error-based selection','fields_reconstructed':'observation fields only, with production observation_fields; no model inference','delta1':'background minus GFS','delta2':'current real-innovation Single15 analysis minus background','input_cache_sha256':hashlib.sha256((HERE/'figure02_inputs.npz').read_bytes()).hexdigest(),'new_training_or_inference':False}
    meta={'figure':'Figure 2','status':'rendered_pending_visual_QA','layout':'manuscript Stage 1 / Stage 2 / five-scale maps','font':'Times New Roman','dpi':500,'figure_inches':[14.,13.1],'temperature_bounds_k':[270,320],'shared_increment_bounds_k':[-18,18],'innovation_bounds_k':list(range(-5,6)),'out_of_range':{k:overflow(D[k],270,320) for k in ['gfs_k','background_k','analysis_k']} | {k:overflow(D[k],-18,18) for k in ['delta1_k','delta2_k']} | {'five_scales':{str(int(s)):overflow(f,-5,5) for s,f in zip(D['scales_km'],D['obs_fields'][3:])}},'colorbar_extensions':'both','network_shapes':'schematic three branches, multiresolution fusion and encoder-decoder; exact channels, window attention and TimeFiLM in caption','OOF_background':'stage2 training only; validation/test full-fit Stage1','stage2_station_loss':'additional supervision described in caption','data_audit':'data_audit.json','text_boxes_inches':[]}
    renderer=FIG.canvas.get_renderer()
    for t in TEXTS:
        b=t.get_window_extent(renderer).transformed(FIG.dpi_scale_trans.inverted())
        meta['text_boxes_inches'].append({'text':t.get_text(),'bounds':list(b.bounds)})
    for name,content in [('data_audit.json',audit),('figure_metadata.json',meta)]:
        (HERE/name).write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf-8')
    plt.close(FIG);print('Figure02 rendered, final=',args.final,flush=True)

if __name__=='__main__':main()
