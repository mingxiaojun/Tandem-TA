"""Terrain-only grouping/support audit. No model predictions or errors are read."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=Path('H:/TandemDA_ThreeBranch_4Fold')
RUN=ROOT/'reset_runs/grs_reset_parallel_20261007_v103'
PRED=RUN/'local_inference/coverage_matrix_20261011_v1/B_seed2026/real_c100_r00/station_predictions.csv'
TERR=ROOT/'glo30_terrain_indices_common_grid.npy'
GEO=ROOT/'runs/threebranch4_run01/paper_analysis_v1/local_rtma_bridge_v1/paper_v12_recompute/server_package/inputs/geometry.npz'
ROLE=ROOT/'reset_training_v1/protocol/stations/station_roles.csv'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,j):Path(p).write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
with np.load(GEO) as z:
    print('GEOMETRY',[(k,z[k].shape,str(z[k].dtype)) for k in z.files],flush=True)
    lat=z['latitude'];lon=z['longitude'];land=z['land'].astype(bool);height=z['elevation_m']
if lat.ndim==2:lat=lat[:,0]
if lon.ndim==2:lon=lon[0,:]
assert np.all(np.diff(lat)>0) and np.all(np.diff(lon)>0)
terrain=np.load(TERR,allow_pickle=False)
assert terrain.shape==(8,534,701) and land.sum()==346174
tpi=terrain[4].astype(np.float64);slope=terrain[1].astype(np.float64);relief=terrain[5].astype(np.float64)
mu=float(tpi[land].mean());sd=float(tpi[land].std(ddof=0));cuts=np.quantile(relief[land],[1/3,2/3])
z=(tpi-mu)/sd
roles=pd.read_csv(ROLE)
held=roles[roles.role=='permanent_holdout'].copy().sort_values('station_id').reset_index(drop=True)
records=pd.read_csv(PRED,usecols=['valid_time','station_id','observed_K'],dtype={'valid_time':str})
assert len(records)==136290 and records.station_id.nunique()==111 and len(held)==112
assert np.isfinite(records.observed_K).all()
count=records.groupby('station_id').size()
held['valid_records']=held.station_id.map(count).fillna(0).astype(int)
held['valid_dates']=held.station_id.map(records.assign(date=records.valid_time.str[:8]).groupby('station_id').date.nunique()).fillna(0).astype(int)
fy=np.clip(np.interp(held.lat,lat,np.arange(len(lat))),0,len(lat)-1)
fx=np.clip(np.interp(held.lon,lon,np.arange(len(lon))),0,len(lon)-1)
y0=np.floor(fy).astype(int);x0=np.floor(fx).astype(int);y1=np.minimum(y0+1,len(lat)-1);x1=np.minimum(x0+1,len(lon)-1)
wy=fy-y0;wx=fx-x0
def sample(a):return a[y0,x0]*(1-wy)*(1-wx)+a[y1,x0]*wy*(1-wx)+a[y0,x1]*(1-wy)*wx+a[y1,x1]*wy*wx
held['TPI_m']=sample(tpi);held['TPI_z']=(held.TPI_m-mu)/sd
held['slope_deg']=sample(slope);held['relief_m']=sample(relief);held['grid_elevation_m']=sample(height)
held['grid_minus_station_elevation_m']=held.grid_elevation_m-held.elev_m
def pos3(a,c):return np.where(a<=-c,0,np.where(a>=c,2,1)).astype(np.int8)
def weiss6(a,b):
    r=np.full(np.shape(a),2,np.int8)
    r[(a>-.5)&(a<.5)&(b>5)]=3
    r[(a> -1)&(a<=-.5)]=1;r[a<=-1]=0
    r[(a>=.5)&(a<=1)]=4;r[a>1]=5
    return r
schemes={
    'TPI3_halfSD':(pos3(z,.5),pos3(held.TPI_z.to_numpy(),.5),['Low position','Middle position','High position']),
    'TPI3_oneSD':(pos3(z,1),pos3(held.TPI_z.to_numpy(),1),['Low position','Middle position','High position']),
    'Weiss6_global_z':(weiss6(z,slope),weiss6(held.TPI_z.to_numpy(),held.slope_deg.to_numpy()),['Valley','Lower slope','Flat','Middle slope','Upper slope','Ridge']),
    'Relief3_land_tertiles':(np.digitize(relief,cuts,right=True).astype(np.int8),np.digitize(held.relief_m,cuts,right=True).astype(np.int8),['Low relief','Medium relief','High relief'])}
rows=[];grids={}
for scheme,(grid,stations,names) in schemes.items():
    held[scheme]=stations
    grids[scheme]=np.where(land,grid,-1).astype(np.int8)
    for i,name in enumerate(names):
        h=held.loc[stations==i];active=h[h.valid_records>0]
        sid=set(h.station_id);r=records[records.station_id.isin(sid)]
        rows.append(dict(scheme=scheme,group=i,label=name,land_cells=int(((grid==i)&land).sum()),
                         fixed_holdouts=len(h),valid_holdouts=len(active),station_time_records=int(h.valid_records.sum()),
                         dates=int(r.valid_time.str[:8].nunique()),times=int(r.valid_time.nunique()),
                         median_station_elevation_m=float(active.elev_m.median()) if len(active) else None,
                         median_station_relief_m=float(active.relief_m.median()) if len(active) else None))
held.to_csv(OUT/'holdout_terrain_metadata.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(rows).to_csv(OUT/'candidate_group_support.csv',index=False,encoding='utf-8-sig')
np.savez_compressed(OUT/'terrain_group_maps.npz',land=land,latitude=lat,longitude=lon,**grids)
dump(OUT/'PREFLIGHT.json',dict(status='terrain_support_audit_only',source_files=[dict(path=str(p),sha256=sha(p)) for p in [TERR,GEO,ROLE,PRED]],
    model_error_columns_read=False,station_temperature_used_only_for_valid_record_support=True,
    tpi_normalization='whole HRRR land-domain spatial mean and population SD; not local elevation SD',
    tpi_land_mean_m=mu,tpi_land_sd_m=sd,halfSD_TPI_thresholds_m=[mu-.5*sd,mu+.5*sd],
    relief_tertiles_m=cuts.tolist(),station_sampling='bilinear physical terrain metrics, followed by classification',
    land_cells=int(land.sum()),fixed_holdouts=112,effective_holdouts=111,station_records=len(records),
    valid_times=1460,groups=rows))
print(json.dumps({'tpi_mean_m':mu,'tpi_SD_m':sd,'halfSD_thresholds_m':[mu-.5*sd,mu+.5*sd],'relief_tertiles_m':cuts.tolist(),'groups':rows},ensure_ascii=False),flush=True)
