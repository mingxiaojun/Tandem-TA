"""Describe station geography and input proximity without changing strata."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
root=Path('H:/TandemDA_ThreeBranch_4Fold')
h=pd.read_csv(P/'holdout_terrain_metadata.csv').set_index('station_id')
r=pd.read_csv(root/'reset_training_v1/protocol/stations/station_roles.csv').set_index('station_id')
dev=r[r.role=='development'];lookup={s:i for i,s in enumerate(dev.index)}
hi={s:i for i,s in enumerate(h.index)}
lat1=np.radians(h.lat.to_numpy())[:,None];lon1=np.radians(h.lon.to_numpy())[:,None]
lat2=np.radians(dev.lat.to_numpy())[None];lon2=np.radians(dev.lon.to_numpy())[None]
a=np.sin((lat1-lat2)/2)**2+np.cos(lat1)*np.cos(lat2)*np.sin((lon1-lon2)/2)**2
dist=6371.0*2*np.arcsin(np.sqrt(np.clip(a,0,1)))
sources=json.loads((P.parent/'oi_full_test_replay_20261020_v1/adapted_full/source_manifest.json').read_text(encoding='utf-8'))
ids={s['time']:s['input_ids'] for s in sources}
f=root/'reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1/B_seed2026/real_c100_r00/station_predictions.csv'
d=pd.read_csv(f,usecols=['valid_time','station_id'],dtype={'valid_time':str})
records=[]
for t,g in d.groupby('valid_time',sort=True):
    ii=np.array([lookup[s] for s in ids[t]])
    jj=np.array([hi[s] for s in g.station_id])
    nearest=dist[np.ix_(jj,ii)].min(axis=1)
    records.extend(dict(time=t,station_id=s,distance_km=float(x),relief_group=int(h.loc[s,'Relief3_land_tertiles']),TPI_group=int(h.loc[s,'TPI3_halfSD'])) for s,x in zip(g.station_id,nearest))
records=pd.DataFrame(records);out=[]
for kind,col in [('Relief','relief_group'),('TPI','TPI_group')]:
    for k,g in records.groupby(col):
        station=h.loc[g.station_id.unique()]
        out.append(dict(grouping=kind,group=int(k),stations=len(station),records=len(g),
            elevation_m_median=float(station.elev_m.median()),elevation_m_q25=float(station.elev_m.quantile(.25)),elevation_m_q75=float(station.elev_m.quantile(.75)),
            nearest_input_km_median=float(g.distance_km.median()),nearest_input_km_q25=float(g.distance_km.quantile(.25)),nearest_input_km_q75=float(g.distance_km.quantile(.75))))
pd.DataFrame(out).to_csv(P/'station_group_context.csv',index=False,encoding='utf-8-sig')
records.to_csv(P/'station_input_distances.csv',index=False,encoding='utf-8-sig')
print(json.dumps(out,ensure_ascii=False))
