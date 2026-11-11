"""Frozen RTMA evaluation utilities; no changes to any source data/model."""
import os,sys
sys.dont_write_bytecode=True
for _k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='2'
from pathlib import Path
import json,csv,hashlib,io,importlib.util
import numpy as np
from netCDF4 import Dataset

ROOT=Path(__file__).resolve().parent
WS=ROOT.parents[1]
PROJECT=Path('H:/TandemDA_ThreeBranch_4Fold')
RTMA=Path('H:/data/RTMA')
RUN=PROJECT/'reset_runs/grs_reset_parallel_20261007_v103'
HIGH=RUN/'local_inference/coverage_matrix_20261011_v1'
LOW=PROJECT/'reset_runs/input_coverage_validation_20261014_v1'
OLD=WS/'.review_tmp/chapter44_20261017/fig9_audit/verified_inputs'
OIPREV=ROOT.parent/'oi_full_test_replay_20261020_v1'
OICOV=ROOT.parent/'oi_coverage_adapted_20261020_v1'
BOOT=ROOT.parent/'major_paired_comparisons_20261020_v1/bootstrap_date_weights.npz'
GEO=PROJECT/'runs/threebranch4_run01/paper_analysis_v1/local_rtma_bridge_v1/paper_v12_recompute/server_package/inputs/geometry.npz'
MODELS=[('Single15','S',['S_scale15_seed2026','S_seed2027','S_seed2028']),
        ('FiveScale','B',['B_seed2026','B_seed2027','B_seed2028']),
        ('Direct-DL','A',['A_std_seed2026','A_std_seed2027','A_std_seed2028'])]
CONDITIONS=[dict(name=f'real_c{int(c*100):03d}_r{r:02d}',coverage=c,replicate=r)
            for r in range(5) for c in (.25,.5,.75)]+[dict(name='real_c100_r00',coverage=1.,replicate=0)]
PILOT_DATES=['20250701','20251231','20260630']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(p)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def csvwrite(p,rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def configurations():
    rows=[]
    for name,key,dirs in MODELS:
        for seed,d in zip((2026,2027,2028),dirs):
            for ci,co in enumerate(CONDITIONS):
                rows.append(dict(model=name,old_model=key,seed=seed,directory=d,condition_index=ci,**co))
    return rows+[dict(model='Stage1+OI',old_model='Stage1+OI-adapted',seed=None,directory=None,condition_index=i,**co)
                 for i,co in enumerate(CONDITIONS)]
def path_for(c,t):
    return (HIGH if c['coverage']==1. else LOW)/c['directory']/c['name']/'fields'/f'analysis-{t}.npy'
def load_array(p):
    raw=Path(p).read_bytes();a=np.load(io.BytesIO(raw),allow_pickle=False)
    return a,hashlib.sha256(raw).hexdigest(),len(raw)
def geometry():
    with np.load(GEO) as z:return {k:z[k] for k in ['latitude','longitude','land']}

def lcc_unit(lat,lon,lat1,lat2,lon0):
    """Spherical Lambert conformal projection. Radius and false origin cancel
    when recovering native row/column from native lat/lon centre coordinates."""
    p1,p2=np.deg2rad([lat1,lat2]);p=np.deg2rad(np.asarray(lat,dtype=np.float64))
    n=np.sin(p1) if abs(p1-p2)<1e-12 else np.log(np.cos(p1)/np.cos(p2))/np.log(np.tan(np.pi/4+p2/2)/np.tan(np.pi/4+p1/2))
    F=np.cos(p1)*np.tan(np.pi/4+p1/2)**n/n
    rho=F/np.tan(np.pi/4+p/2)**n
    th=n*np.deg2rad((np.asarray(lon,dtype=np.float64)-lon0+180)%360-180)
    return rho*np.sin(th),-rho*np.cos(th)

def build_stencil():
    from scipy.interpolate import RegularGridInterpolator
    g=geometry();land=g['land'].astype(bool)
    lat=g['latitude'];lon=g['longitude']
    if lat.ndim==1:lon,lat=np.meshgrid(lon,lat)
    with Dataset(RTMA/'20250701_00UTC_T2m.nc') as d:
        v=d.variables['t2m'];la=np.asarray(d.variables['latitude'][:],float);lo=np.asarray(d.variables['longitude'][:],float)
        assert v.GRIB_gridType=='lambert'
        proj=dict(lat1=float(v.GRIB_Latin1InDegrees),lat2=float(v.GRIB_Latin2InDegrees),lon0=float(v.GRIB_LoVInDegrees))
        x,y=lcc_unit(la,lo,**proj);ny,nx=x.shape
        col=np.arange(nx);row=np.arange(ny)
        dx=np.polyfit(col,x.mean(axis=0),1);dy=np.polyfit(row,y.mean(axis=1),1)
        # The stored 2-D coordinates are float32; native index fit must resolve
        # every centre within 0.001 grid cells before assuming a regular grid.
        rx=(x-dx[1])/dx[0]-col[None,:];ry=(y-dy[1])/dy[0]-row[:,None]
        residual=float(max(np.abs(rx).max(),np.abs(ry).max()))
        assert residual<0.001,residual
        tx,ty=lcc_unit(lat,lon,**proj);cx=(tx-dx[1])/dx[0];cy=(ty-dy[1])/dy[0]
        ix=np.floor(cx).astype(int);iy=np.floor(cy).astype(int)
        valid=(ix>=0)&(iy>=0)&(ix<nx-1)&(iy<ny-1)
        assert valid.all(),'Target not fully within native RTMA domain'
        fx=cx-ix;fy=cy-iy
        ids=np.stack([iy*nx+ix,iy*nx+ix+1,(iy+1)*nx+ix,(iy+1)*nx+ix+1],axis=-1)
        w=np.stack([(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy],axis=-1)
        assert np.max(np.abs(w.sum(axis=-1)-1))<1e-14 and w.min()>=0
        z=np.ma.filled(v[:].astype(float),np.nan)
        output=np.sum(z.ravel()[ids]*w,axis=-1)
        mask=land&np.isfinite(output)&valid
        assert np.array_equal(mask,land) and int(mask.sum())==346174
        interp=RegularGridInterpolator((dy[0]*row+dy[1],dx[0]*col+dx[1]),z,bounds_error=True)
        independent=interp(np.stack([ty.ravel(),tx.ravel()],axis=-1)).reshape(lat.shape)
        gap=float(np.nanmax(np.abs(output-independent)));assert gap<1e-10
        affine=2.+0.7*(dx[0]*col+dx[1])[None,:]+1.3*(dy[0]*row+dy[1])[:,None]
        aa=np.sum(affine.ravel()[ids]*w,axis=-1)
        affine_gap=float(np.max(np.abs(aa-(2.+0.7*tx+1.3*ty))));assert affine_gap<1e-10
        geo_hash=hashlib.sha256(la.tobytes()+lo.tobytes()).hexdigest()
    np.savez_compressed(ROOT/'rtma_bilinear_stencil.npz',indices=ids,weights=w,land=mask,
                        native_lat=la,native_lon=lo,target_lat=lat,target_lon=lon)
    q=dict(status='PASS',native_shape=[ny,nx],target_shape=list(mask.shape),land_cells=int(mask.sum()),
           projection=proj,native_index_fit_max_error_cells=residual,
           inferred_radius_from_dx_m=2539.703/dx[0],inferred_radius_from_dy_m=2539.703/dy[0],
           native_dx_unit=float(dx[0]),native_dy_unit=float(dy[0]),native_x0_unit=float(dx[1]),native_y0_unit=float(dy[1]),
           independent_scipy_max_difference_K=gap,affine_recovery_max_error=affine_gap,
           native_geometry_sha256=geo_hash,method='bilinear in native spherical Lambert conformal projected coordinates',
           coordinate_note='Projection scale and false origin recovered from native 2-D centre coordinates; sphere radius cancels in fractional indices. Full coordinate residual checked.',
           nearest_fill=False,elevation_adjustment=False,geometry_file_sha256=sha(GEO),stencil_sha256=sha(ROOT/'rtma_bilinear_stencil.npz'))
    dump(ROOT/'INTERPOLATION_QA.json',q);return q

class RTMAReader:
    def __init__(self):
        with np.load(ROOT/'rtma_bilinear_stencil.npz') as z:
            self.ids=z['indices'];self.w=z['weights'];self.land=z['land'];self.la=z['native_lat'];self.lo=z['native_lon']
    def load(self,t):
        p=RTMA/f'{t[:8]}_{t[8:]}UTC_T2m.nc';raw=p.read_bytes()
        with Dataset('rtma-memory',memory=raw) as d:
            v=d.variables['t2m'];assert v.units=='K' and v.GRIB_dataType=='an'
            assert float(d.variables['heightAboveGround'][:])==2 and float(d.variables['step'][:])==0
            from datetime import datetime,timezone
            stamp=datetime.fromtimestamp(float(d.variables['valid_time'][:]),timezone.utc).strftime('%Y%m%d%H');assert stamp==t
            la=np.asarray(d.variables['latitude'][:],float);lo=np.asarray(d.variables['longitude'][:],float)
            np.testing.assert_array_equal(la,self.la);np.testing.assert_array_equal(lo,self.lo)
            v=np.ma.filled(v[:].astype(float),np.nan);corners=v.ravel()[self.ids]
            a=np.sum(corners*self.w,axis=-1)
            assert np.isfinite(a[self.land]).all(),f'Missing RTMA on fixed land mask: {t}'
            assert float(a[self.land].min())>180 and float(a[self.land].max())<350
        return a,dict(time=t,path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                      common_land_cells=int(self.land.sum()),minimum_K=float(a[self.land].min()),maximum_K=float(a[self.land].max()))

def oi_replay():
    base=module('rtma_frozen_oi',OIPREV/'run_frozen_oi_test.py')
    cov=module('rtma_frozen_cov',OICOV/'run_coverage.py')
    for n in ['oi_common.py','reset_features.py']:assert (OIPREV/'source_code'/n).is_file()
    return base.Replay(cov.parameters())
