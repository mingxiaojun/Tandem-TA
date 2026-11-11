"""Original physical innovation and peak-one rational-support representation."""
import hashlib
import math
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

SCALES = (5, 15, 30, 50, 100)
DATA_SEED = 20260819
FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def seeded_order(ids, key):
    # ID ranking is independent of source-file row order and network implementation.
    return sorted(map(str, ids), key=lambda sid: hashlib.sha256(f'{DATA_SEED}|{key}|{sid}'.encode()).digest())


def station_partition(ids, valid_time, realization):
    ordered = seeded_order(ids, f'pool|{valid_time}|{realization}')
    if len(ordered) < 2:
        raise ValueError('At least two eligible development observations required')
    n = min(len(ordered)-1, max(1, round(len(ordered)*0.70)))
    return sorted(ordered[:n]), sorted(ordered[n:])


def nested_inputs(pool, valid_time, realization, fraction, replicate=0):
    if fraction not in (0, *FRACTIONS):
        raise ValueError('Coverage must be 0, .25, .5, .75 or 1')
    ranked = seeded_order(pool, f'coverage|{valid_time}|{realization}|{replicate}')
    n = 0 if fraction == 0 else max(1, round(len(ranked)*fraction))
    return sorted(ranked[:n])


def training_coverages(times):
    keys = [(t,r) for t in sorted(times) for r in range(4)]
    keys.sort(key=lambda x: hashlib.sha256(f'{DATA_SEED}|train_coverage|{x}'.encode()).digest())
    zeros = round(len(keys)*.10)
    return {key: (0.0 if i < zeros else FRACTIONS[(i-zeros)%4]) for i,key in enumerate(keys)}


def bracket(axis, points):
    axis = np.asarray(axis, dtype=np.float64); points = np.asarray(points, dtype=np.float64)
    if len(axis)<2 or not np.all(np.isfinite(axis)):
        raise ValueError('Invalid grid coordinate axis')
    if axis[0] > axis[-1]:
        lo,hi,w = bracket(axis[::-1],points)
        return len(axis)-1-hi, len(axis)-1-lo, 1-w
    if not np.all(np.diff(axis)>0):
        raise ValueError('Non-monotone grid axis')
    if np.any(points<axis[0]-1e-6) or np.any(points>axis[-1]+1e-6):
        raise ValueError('Station outside grid; extrapolation is prohibited')
    hi = np.clip(np.searchsorted(axis,points,side='right'),1,len(axis)-1); lo=hi-1
    return lo.astype(np.int64),hi.astype(np.int64),np.clip((points-axis[lo])/(axis[hi]-axis[lo]),0,1).astype(np.float32)


def coordinates(lat_axis, lon_axis, lat, lon):
    y0,y1,wy=bracket(lat_axis,lat); x0,x1,wx=bracket(lon_axis,lon)
    return {'y0':y0,'y1':y1,'x0':x0,'x1':x1,'wy':wy,'wx':wx}


def sample_numpy(field, c):
    y0,y1,x0,x1,wy,wx=(c[k] for k in ('y0','y1','x0','x1','wy','wx'))
    return (field[y0,x0]*(1-wy)*(1-wx)+field[y1,x0]*wy*(1-wx)
            +field[y0,x1]*(1-wy)*wx+field[y1,x1]*wy*wx).astype(np.float32)


def kernel_sum(sigma):
    r = int(4*sigma+.5)
    return np.exp(-.5*(np.arange(-r,r+1,dtype=np.float64)/sigma)**2).sum()


def observation_fields(bg, lat_axis, lon_axis, lat, lon, obs_k, zero_innovation=False):
    h,w = bg.shape
    if not len(lat):
        fields = np.zeros((8,h,w),np.float32); fields[2]=1
        return fields, np.ones((1,h,w),np.uint8)
    c=coordinates(lat_axis,lon_axis,lat,lon)
    innovations=np.asarray(obs_k,np.float32)-sample_numpy(bg,c)
    if zero_innovation:
        innovations = np.zeros_like(innovations)
    if not np.all(np.isfinite(innovations)):
        raise ValueError('Non-finite input innovation')
    y=np.abs(np.asarray(lat_axis)[:,None]-np.asarray(lat)[None,:]).argmin(0)
    x=np.abs(np.asarray(lon_axis)[:,None]-np.asarray(lon)[None,:]).argmin(0)
    count=np.zeros_like(bg,np.float32); sums=np.zeros_like(bg,np.float32)
    np.add.at(count,(y,x),1); np.add.at(sums,(y,x),innovations)
    sparse=np.divide(sums,count,out=np.zeros_like(sums),where=count>0)
    mask=(count>0).astype(np.float32)
    dy=abs(float(np.median(np.diff(lat_axis))))*111.32
    dx=abs(float(np.median(np.diff(lon_axis))))*111.32*math.cos(math.radians(float(np.mean(lat_axis))))
    distance=distance_transform_edt(mask<.5,sampling=(dy,dx)).astype(np.float32)
    low=(np.exp(-.5*(distance/100)**2)<.05).astype(np.uint8)[None]
    fields=[sparse,mask,np.minimum(distance/300,1)]
    for radius in SCALES:
        sigma=(radius/dy,radius/dx)
        num=gaussian_filter(sums,sigma,mode='constant',cval=0,truncate=4)
        den=gaussian_filter(count,sigma,mode='constant',cval=0,truncate=4)
        innovation=np.divide(num,den,out=np.zeros_like(num),where=den>1e-6)
        support=den*kernel_sum(sigma[0])*kernel_sum(sigma[1])
        fields.append(innovation*support/(1+support))
    return np.stack(fields).astype(np.float32),low
