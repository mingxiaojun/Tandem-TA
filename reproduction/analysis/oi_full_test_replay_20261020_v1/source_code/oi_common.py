"""Shared frozen data/operator contract for the training-statistics OI baseline."""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)

def load_config(path, project_root_override=None):
    cfg = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    root = Path(project_root_override or cfg['project_root']).resolve()
    if cfg['covariance']['sigma_observation_k'] != 1.0:
        raise ValueError('This approved experiment requires sigma_o=1.0 K')
    return cfg, root

def resolve_source(value, cfg, root):
    text = str(value).replace('\\', '/')
    prefix = cfg['source_server_project_root'].rstrip('/') + '/'
    if text.startswith(prefix):
        return root / text[len(prefix):]
    p = Path(text)
    return p if p.is_absolute() else root / p

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def load_records(cfg, root, split):
    rp = root / cfg['data']['raw_manifest_pattern'].format(split=split)
    hp = root / cfg['data']['hybrid_manifest_pattern'].format(split=split)
    raw, hybrid = read_csv(rp), read_csv(hp)
    realization = cfg['data']['required_realization']
    def indexed(rows):
        use = [r for r in rows if int(r['realization']) == realization]
        idx = {r['valid_time']: r for r in use}
        if len(use) != len(idx):
            raise ValueError('Duplicate valid time within required realization')
        return idx
    a, b = indexed(raw), indexed(hybrid)
    if set(a) != set(b) or len(a) != cfg['data']['expected_counts'][split]:
        raise ValueError(f'Unpaired or unexpected {split} times')
    result = []
    folds = {}
    if split == 'train':
        bgpath = root / 'runs/threebranch4_run01/backgrounds/hybrid/manifest_train.csv'
        bgrows = read_csv(bgpath)
        bg = {r['valid_time']: r for r in bgrows}
        if len(bg) != len(bgrows) or set(bg) != set(a):
            raise ValueError('Training background manifest does not match')
        for fold in ['F1', 'F2', 'F3', 'F4']:
            folds[fold] = {s: {r['valid_time'] for r in read_csv(root / f'runs/threebranch4_run01/fold_plan/{fold}/manifest_{s}.csv')}
                           for s in ['train', 'val', 'heldout']}
    for time in sorted(a):
        r, s = a[time], b[time]
        for key in ['split', 'n_total_stations', 'n_input_stations', 'n_holdout_stations', 'station_source_npz', 'split_source']:
            if r[key] != s[key]:
                raise ValueError(f'Unpaired {key} at {split}/{time}')
        if r['split_source'] != 'reference_fixed':
            raise ValueError('Unfrozen station realization')
        record = dict(valid_time=time, split=split,
                      raw_npz=str(resolve_source(r['sample_npz'], cfg, root)),
                      stage1_field=str(resolve_source(s['corrected_t2m_npy'], cfg, root)),
                      station_contract=str(resolve_source(r['station_source_npz'], cfg, root)),
                      n_input=int(r['n_input_stations']), n_holdout=int(r['n_holdout_stations']))
        if split == 'train':
            fold = bg[time]['source_model']
            if (fold not in folds or time not in folds[fold]['heldout']
                or time in folds[fold]['train'] or time in folds[fold]['val']
                or bg[time]['corrected_t2m_npy'] != s['corrected_t2m_npy']):
                raise ValueError(f'Invalid OOF background at {time}')
            record['fold'] = fold
        result.append(record)
    return result

def bilinear_stencil(lat_axis, lon_axis, points_lat, points_lon):
    lat_axis, lon_axis = np.asarray(lat_axis, np.float64), np.asarray(lon_axis, np.float64)
    la, lo = np.asarray(points_lat, np.float64), np.asarray(points_lon, np.float64)
    if not (np.all(np.diff(lat_axis) > 0) and np.all(np.diff(lon_axis) > 0)):
        raise ValueError('Production axes must ascend')
    if not (np.isfinite(la).all() and np.isfinite(lo).all()):
        raise ValueError('Invalid station coordinates')
    if np.any((la < lat_axis[0]) | (la > lat_axis[-1]) | (lo < lon_axis[0]) | (lo > lon_axis[-1])):
        raise ValueError('Station outside production grid')
    y1 = np.clip(np.searchsorted(lat_axis, la, side='right'), 1, len(lat_axis)-1)
    x1 = np.clip(np.searchsorted(lon_axis, lo, side='right'), 1, len(lon_axis)-1)
    y0, x0 = y1-1, x1-1
    wy = (la-lat_axis[y0])/(lat_axis[y1]-lat_axis[y0])
    wx = (lo-lon_axis[x0])/(lon_axis[x1]-lon_axis[x0])
    idx = np.stack([y0*len(lon_axis)+x0, y0*len(lon_axis)+x1,
                    y1*len(lon_axis)+x0, y1*len(lon_axis)+x1], axis=1)
    w = np.stack([(1-wy)*(1-wx), (1-wy)*wx, wy*(1-wx), wy*wx], axis=1)
    return idx, w

def sample_stencil(field, idx, weights):
    return np.sum(np.asarray(field).reshape(-1)[idx].astype(np.float64)*weights, axis=1)

def embedding(latitude, longitude, elevation, cfg):
    lat, lon = np.deg2rad(latitude), np.deg2rad(longitude)
    cov = cfg['covariance']
    radius = cov['earth_radius_km']/cov['horizontal_scale_km']
    return np.column_stack([radius*np.cos(lat)*np.cos(lon), radius*np.cos(lat)*np.sin(lon),
                            radius*np.sin(lat), np.asarray(elevation)/cov['vertical_scale_m']])

def load_geometry(cfg, root):
    path = root / cfg['data']['geometry_npz']
    with np.load(path, allow_pickle=False) as z:
        geo = {key: z[key] for key in ['latitude', 'longitude', 'elevation_m', 'land']}
    shape = tuple(cfg['data']['expected_shape'])
    if geo['elevation_m'].shape != shape or geo['land'].shape != shape:
        raise ValueError('Geometry shape mismatch')
    if int(geo['land'].sum()) != cfg['data']['expected_land_cells']:
        raise ValueError('Land mask mismatch')
    if not np.isfinite(geo['elevation_m']).all():
        raise ValueError('Nonfinite geometry elevation')
    la, lo = np.meshgrid(geo['latitude'], geo['longitude'], indexing='ij')
    geo.update(shape=shape, grid_xyz_scaled=embedding(la.ravel(), lo.ravel(), geo['elevation_m'].ravel(), cfg),
               sha256=hash_file(path))
    return geo

def kernel(a, b):
    distance_squared = cdist(np.asarray(a, np.float64), np.asarray(b, np.float64), metric='sqeuclidean')
    np.multiply(distance_squared, -0.5, out=distance_squared)
    return np.exp(distance_squared, out=distance_squared)

def station_q(geo, idx, weights):
    corner = geo['grid_xyz_scaled'][idx]
    difference = corner[:, :, None, :] - corner[:, None, :, :]
    cov = np.exp(-0.5*np.sum(difference*difference, axis=-1))
    return np.einsum('ni,nij,nj->n', weights, cov, weights)

def load_case(record, geo, include_hrrr=True):
    shape = geo['shape']
    with np.load(record['station_contract'], allow_pickle=False) as z:
        data = {out: z[key].copy() for out, key in [('ids','all_station_id'), ('input_ids','input_station_id'),
                 ('holdout_ids','holdout_station_id'), ('lat','all_lat'), ('lon','all_lon'), ('obs','all_obs_t2m_k')]}
    for key in ['ids', 'input_ids', 'holdout_ids']:
        data[key] = data[key].astype(str)
        if len(set(data[key])) != len(data[key]):
            raise ValueError('Duplicate station identity')
    if set(data['input_ids']) & set(data['holdout_ids']) or set(data['input_ids']) | set(data['holdout_ids']) != set(data['ids']):
        raise ValueError('Invalid input/holdout partition')
    if len(data['input_ids']) != record['n_input'] or len(data['holdout_ids']) != record['n_holdout']:
        raise ValueError('Station count disagreement')
    with np.load(record['raw_npz'], allow_pickle=False) as z:
        if str(z['valid_time'].item()) != record['valid_time']:
            raise ValueError('Raw valid time disagreement')
        for output, key in [('ids', 'all_station_ids'), ('input_ids','input_station_ids'), ('holdout_ids','holdout_station_ids')]:
            if not np.array_equal(data[output], z[key].astype(str)):
                raise ValueError('Raw station contract disagreement')
        data['gfs'] = z['background_t2m'].reshape(shape).copy()
        if include_hrrr:
            data['hrrr'] = z['hrrr_t2m'].reshape(shape).copy()
    data['s1'] = np.load(record['stage1_field'], allow_pickle=False).reshape(shape)
    for key in ['gfs','s1'] + (['hrrr'] if include_hrrr else []):
        field = data[key]
        if not np.isfinite(field).all() or not 150 < field.min() <= field.max() < 370:
            raise ValueError(f'Invalid Kelvin field {key}')
    return data
