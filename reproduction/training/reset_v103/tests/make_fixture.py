"""Small synthetic fields using frozen IDs; never a scientific training dataset."""
import json
from pathlib import Path
import numpy as np
from tandem_reset.common import roles, write_csv, write_json


def make_fixture(root):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    dataset=root/'grid';stations=root/'stations';backgrounds=root/'backgrounds'
    dataset.mkdir();stations.mkdir();backgrounds.mkdir()
    lat=np.linspace(32,51,17);lon=np.linspace(-125,-102,19)
    np.save(dataset/'target_lat_1d.npy',lat);np.save(dataset/'target_lon_west_1d.npy',lon)
    selected={k:[] for k in ('development','permanent_holdout')}
    for sid,r in roles().items():
        if 32<float(r['lat'])<51 and -125<float(r['lon'])<-102:
            selected[r['role']].append((sid,float(r['lat']),float(r['lon'])))
    active=selected['development'][:8]+selected['permanent_holdout'][:2]
    ids=np.asarray([r[0] for r in active]);la=np.asarray([r[1] for r in active]);lo=np.asarray([r[2] for r in active])
    xx,yy=np.meshgrid(lon,lat);terrain=np.zeros((8,17,19),np.float32)
    terrain[0]=(yy-40)/10;terrain[1]=(xx+114)/10
    terrain_path=root/'terrain.npy';np.save(terrain_path,terrain)
    stats={'gfs':{'mean':[280+i for i in range(25)],'std':[10]*25},
           'terrain':{'mean':[0]*8,'std':[1]*8}}
    write_json(root/'stats.json',stats);(root/'stage1.pt').write_bytes(b'synthetic only')
    for split,times in {'train':['2023010100','2023010106','2023010112'],
                        'val':['2025010100','2025010106','2025010112']}.items():
        sr=[];br=[]
        for index,t in enumerate(times):
            gfs=np.stack([280+i+.1*(yy-40)+.2*index for i in range(25)]).astype(np.float32)
            bg=gfs[0]+.5;hrrr=bg+.4+.03*(xx+114)
            p={k:dataset/f'{k}-{t}.npy' for k in ('gfs','bg','hrrr')}
            for name,arr in (('gfs',gfs),('bg',bg),('hrrr',hrrr)):np.save(p[name],arr)
            # Extreme held values detect accidental participation in features/statistics.
            obs=(281+.1*(la-40)+.2*index).astype(np.float32);obs[-2:]=9999.
            sp=stations/f'{t}.npz'
            np.savez_compressed(sp,all_station_id=ids,all_lat=la,all_lon=lo,all_obs_t2m_k=obs)
            sr.append({'split':split,'valid_time':t,'realization':0,'sample_npz':str(sp)})
            br.append({'split':split,'valid_time':t,'gfs_npy':str(p['gfs']),
                       'corrected_t2m_npy':str(p['bg']),'hrrr_t2m_npy':str(p['hrrr']),'source_model':'F1'})
        write_csv(stations/f'manifest_stage2_station_contract_{split}.csv',sr)
        write_csv(backgrounds/f'manifest_{split}.csv',br)
    # If server preparation/training accidentally touches test, parsing fails loudly.
    for p in (stations/'manifest_stage2_station_contract_test.csv',backgrounds/'manifest_test.csv'):
        p.write_text('SEALED_TEST_MUST_NOT_BE_OPENED\n',encoding='utf-8')
    cfg={'project_root':str(root),'dataset_root':str(dataset),'station_root':str(stations),
         'background_root':str(backgrounds),'stage1_stats':str(root/'stats.json'),'terrain_npy':str(terrain_path),
         'stage1_best':str(root/'stage1.pt'),'path_map':{},'synthetic_fixture':True}
    write_json(root/'config.json',cfg);return root/'config.json'


def open_synthetic_test(root):
    root=Path(root)
    import csv
    from tandem_reset.common import csv_rows
    sm=csv_rows(root/'stations/manifest_stage2_station_contract_val.csv')
    bm=csv_rows(root/'backgrounds/manifest_val.csv')
    for rows in (sm,bm):
        for r in rows:r['split']='test';r['valid_time']=r['valid_time'].replace('202501','202507')
    write_csv(root/'stations/manifest_stage2_station_contract_test.csv',sm)
    write_csv(root/'backgrounds/manifest_test.csv',bm)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--open-synthetic-test',action='store_true')
    a=p.parse_args()
    if a.open_synthetic_test:open_synthetic_test(a.output)
    else:print(make_fixture(a.output))
