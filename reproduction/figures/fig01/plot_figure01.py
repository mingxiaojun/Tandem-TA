"""Manuscript Figure 1; only panel b changes its station-role definition."""
from pathlib import Path
import sys, json, argparse, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.ticker import FuncFormatter
import cartopy.crs as ccrs
import cartopy.feature as cf
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from figure_style import apply_style, exports
HERE=Path(__file__).resolve().parent
EXTENT=[-124.,-103.,32.,47.9900016784668]
FIGSIZE=(13.,10.6)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def boundaries(ax,states):
    for feature,lw,color in [(cf.COASTLINE,.65,'#171717'),(cf.BORDERS,.70,'#171717')]:
        ax.add_feature(feature.with_scale('50m'),edgecolor=color,linewidth=lw,zorder=5)
    if states:
        ax.add_feature(cf.STATES.with_scale('50m'),facecolor='none',edgecolor='#595959',linewidth=.42,zorder=5)

def ticks(ax):
    ax.set_xticks(np.arange(-124,-102,4),crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(32,48,2),crs=ccrs.PlateCarree())
    ax.set_xticks(np.arange(-124,-102,1),minor=True)
    ax.set_yticks(np.arange(32,48,1),minor=True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{abs(v):g}°W'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}°N'))
    ax.tick_params(which='major',length=5,width=.8,pad=3.5,labelsize=13)
    ax.tick_params(which='minor',length=2.5,width=.55)
    ax.gridlines(xlocs=np.arange(-124,-102,1),ylocs=np.arange(32,48,1),color='#8C8C8C',linewidth=.30,alpha=.45,zorder=4)

def bar(fig,artist,rect,label,marks,extend):
    cb=fig.colorbar(artist,cax=fig.add_axes(rect),orientation='horizontal',ticks=marks,extend=extend)
    cb.set_label(label,fontsize=11,labelpad=2)
    cb.ax.tick_params(labelsize=11,length=3,pad=2)
    cb.outline.set_linewidth(.65)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true');args=ap.parse_args()
    apply_style();plt.rcParams.update({'font.size':13})
    roster=pd.read_csv(HERE/'station_plot_data.csv')
    bias=pd.read_csv(HERE/'test_station_bias.csv')
    assert roster.station_id.is_unique and len(roster)==559
    assert roster.role.value_counts().to_dict()=={'development':447,'permanent_holdout':112}
    assert len(bias)==549 and bias.station_id.is_unique
    assert set(bias.station_id)<=set(roster.station_id)
    assert int(bias.n_test_records.sum())==660418
    assert sha(HERE/'test_station_bias.csv')=='7f33a696fe6737553c5eef64c5b9396c083966da00c44cc1b4b8f1f70d357621'
    with np.load(HERE/'terrain_plot_data.npz') as z:lat,lon,elev=(z[k] for k in ['latitude','longitude','elevation_m'])
    with np.load(HERE/'globe_etopo_6arcmin.npz') as z:globe=z['bed_elevation_m']
    assert elev.shape==(534,701) and np.all(np.diff(lat)>0) and np.all(np.diff(lon)>0)
    fig=plt.figure(figsize=FIGSIZE)
    width=.410;height=width*FIGSIZE[0]*(EXTENT[3]-EXTENT[2])/(EXTENT[1]-EXTENT[0])/FIGSIZE[1]
    rects=[(.065,.590,width,height),(.550,.590,width,height),(.065,.105,width,height),(.550,.105,width,height)]
    axes=[fig.add_axes(r,projection=ccrs.Orthographic(-105,40) if i==0 else ccrs.PlateCarree()) for i,r in enumerate(rects)]
    a,b,c,d=axes
    for ax in axes:ax.set_anchor('N')
    # The circular globe shrinks inside its rectangular slot; anchor its actual
    # map body to the same left edge as panel c rather than centering it.
    a.set_anchor('NW')
    a.set_global()
    bounds=np.array([-6000,-4000,-2500,-1500,-750,-250,0,200,500,1000,1500,2500,3500,4500])
    colors=np.vstack([plt.colormaps['Blues_r'](np.linspace(.10,.78,6)),plt.colormaps['terrain'](np.linspace(.24,.92,7))])
    cmap=ListedColormap(colors);cmap.set_under('#06264F');cmap.set_over('#F4F1EC')
    g=a.imshow(globe,origin='lower',extent=(-180,180,-90,90),cmap=cmap,norm=BoundaryNorm(bounds,cmap.N),transform=ccrs.PlateCarree(),regrid_shape=1600,interpolation='nearest',rasterized=True,zorder=0)
    boundaries(a,False)
    a.gridlines(xlocs=np.arange(-180,181,30),ylocs=np.arange(-80,81,20),color='#EEEEEE',linewidth=.35,alpha=.55)
    w,e,s,n=EXTENT
    bx=np.r_[np.linspace(w,e,100),np.full(100,e),np.linspace(e,w,100),np.full(100,w),w]
    by=np.r_[np.full(100,s),np.linspace(s,n,100),np.full(100,n),np.linspace(n,s,100),s]
    for color,lw in [('#141414',2.9),('#FFE24A',1.8)]:a.plot(bx,by,color=color,lw=lw,transform=ccrs.PlateCarree(),zorder=10)
    gray=ListedColormap(plt.colormaps['Greys'](np.linspace(.02,.78,256)))
    for ax in [b,c,d]:
        ax.set_extent(EXTENT,crs=ccrs.PlateCarree())
        terrain=ax.pcolormesh(lon,lat,elev,cmap=gray,norm=Normalize(0,4500),shading='auto',transform=ccrs.PlateCarree(),rasterized=True,zorder=0)
        boundaries(ax,True);ticks(ax)
    for role,marker,color,label,size in [('development','o','#2166AC','Candidate input (447)',14),('permanent_holdout','^','#D95F02','Permanent holdout (112)',23)]:
        sub=roster.loc[roster.role.eq(role)]
        b.scatter(sub.lon,sub.lat,s=size,marker=marker,c=color,edgecolors='white',linewidths=.30,transform=ccrs.PlateCarree(),zorder=10,label=label)
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.065),ncol=2,frameon=False,fontsize=11,borderpad=0,handletextpad=.5,columnspacing=1.3)
    bbounds=np.arange(-4,5,1);bcmap=plt.colormaps['RdBu_r'].resampled(len(bbounds)-1)
    bcmap.set_under('#053061');bcmap.set_over('#67001F');bnorm=BoundaryNorm(bbounds,bcmap.N)
    for ax,key in [(c,'obs_minus_gfs_k'),(d,'obs_minus_hrrr_k')]:
        points=ax.scatter(bias.longitude,bias.latitude,c=bias[key],s=22,cmap=bcmap,norm=bnorm,edgecolors='#363636',linewidths=.28,transform=ccrs.PlateCarree(),zorder=10)
    fig.canvas.draw();gp=a.get_position();cp=c.get_position()
    assert abs(gp.x0-cp.x0)<1e-10
    bar(fig,g,[gp.x0+.012,.531,gp.width-.024,.012],'Elevation (m)',[-6000,-2500,0,1500,4500],'both')
    bar(fig,terrain,[.574,.531,.362,.012],'Elevation (m)',[0,1000,2000,3000,4500],'max')
    bar(fig,points,[.288,.043,.424,.012],'Bias (K)',np.arange(-4,5,1),'both')
    fig.savefig(HERE/'Figure01_preview.png',dpi=160,bbox_inches='tight',pad_inches=.07)
    if args.final:exports(fig,HERE,'Figure01')
    audit={'station_role_source':'H:/TandemDA_ThreeBranch_4Fold/reset_training_v1/protocol/stations/station_roles.csv','station_role_source_sha256':'e427d77fbd98071c86655aac67dd9ab7ad5d3a36b2770a17a25ff9a50cb611e4','development':447,'permanent_holdout':112,'bias_stations':549,'bias_records':660418,'bias_times':1460,'all_bias_station_ids_in_current_roster':True,'original_bias_csv_unchanged':True,'original_bias_csv_sha256':sha(HERE/'test_station_bias.csv'),'grid_shape':[534,701],'extent':EXTENT,'bias_sign':'Observation minus bilinearly sampled product','bias_mask':'same finite Obs/GFS/HRRR triples at each station','bias_period_UTC':['2025070100','2026063018'],'new_training_or_inference':False}
    meta={'figure':'Figure 1','status':'rendered_pending_visual_QA','layout':'original manuscript 2 by 2','font':'Times New Roman','dpi':500,'panel_a':'orthographic North America and study domain','panel_b':'fixed 447 development and 112 permanent holdout station identities','panel_c':'original test-period station mean Obs minus GFS','panel_d':'original test-period station mean Obs minus HRRR','bias_bounds_k':bbounds.tolist(),'bias_overflow_counts':{k:{'below_minus4':int((bias[k]<-4).sum()),'above_plus4':int((bias[k]>4).sum())} for k in ['obs_minus_gfs_k','obs_minus_hrrr_k']},'map_bodies_inches':[list(ax.get_position().bounds*np.array([13,10.6,13,10.6])) for ax in [b,c,d]],'panel_letters':False,'data_audit':'data_audit.json'}
    meta['panel_a_c_alignment']={'mode':'actual map left edges and panel-letter x positions',
        'globe_anchor':'NW','a_left_inches':float(gp.x0*FIGSIZE[0]),
        'c_left_inches':float(cp.x0*FIGSIZE[0]),'left_edge_difference_inches':float((gp.x0-cp.x0)*FIGSIZE[0]),
        'globe_diameter_inches':float(gp.width*FIGSIZE[0]),'map_sizes_changed':False,
        'globe_colorbar':'follows the post-draw globe position'}
    for name,content in [('data_audit.json',audit),('figure_metadata.json',meta)]:
        (HERE/name).write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf-8')
    plt.close(fig);print('Figure01 rendered, final=',args.final,flush=True)

if __name__=='__main__':main()
