from pathlib import Path
import json,hashlib,shutil,csv
import numpy as np

r=Path(__file__).resolve().parent
archive=r.parent/'chapter45_20261017/fig10_audit'
verified=json.loads((archive/'verified.json').read_text(encoding='utf-8-sig'))
entry=next(e for e in verified['source_manifest'] if e.get('snapshot','').endswith('13_snotel_uv_test.npz'))
src=Path(entry['snapshot']); h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert h(src)==entry['sha256']
terrain=r.parent/'chapter12_terms_revision_20261015/figure01_candidate_input/figure/terrain_plot_data.npz'
assert h(terrain)=='15f5fa4ed3cc695293e67bf97d5d3941b95c324b57c7be74764f1a6f330648e4'
data=r/'source_data';data.mkdir(exist_ok=True)
z=np.load(src,allow_pickle=False)
assert len(z['station_id'])==len(set(z['station_id']))==754
assert dict(zip(*np.unique(z['role'],return_counts=True)))=={'U':528,'V':226}
assert np.array_equal(z['source_mask'],z['role']=='U')
assert np.array_equal(z['validation_mask'],z['role']=='V')
assert not np.any(z['source_mask'] & z['validation_mask'])
t=np.load(terrain,allow_pickle=False)
assert t['elevation_m'].shape==(534,701)
assert np.isfinite(z['lat']).all() and np.isfinite(z['lon']).all()
assert (z['lat']>=t['latitude'].min()).all() and (z['lat']<=t['latitude'].max()).all()
assert (z['lon']>=t['longitude'].min()).all() and (z['lon']<=t['longitude'].max()).all()
roster=r.parent/'reset_parallel_20261007/reset_training_v1/protocol/inputs/snotel_frozen_legacy_roles.csv'
with roster.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
byid={row['external_station_key']:row for row in rows}
assert set(byid)==set(z['station_id'])
obs_count=np.isfinite(z['obs_k']).sum(axis=0)
export=[]
for i,sid in enumerate(z['station_id']):
    row=byid[sid]
    assert row['role']==z['role'][i]
    assert abs(float(row['lat'])-z['lat'][i])<1e-10 and abs(float(row['lon'])-z['lon'][i])<1e-10
    assert int(row['n_valid_times'])==int(obs_count[i])
    export.append({'station_id':sid,'station_name':row['station_name'],'state':row['state'],
        'longitude':float(z['lon'][i]),'latitude':float(z['lat'][i]),'elevation_m':float(z['elevation_m'][i]),
        'role':'input' if z['role'][i]=='U' else 'holdout','n_valid_times':int(obs_count[i])})
with (data/'snotel_stations.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(export[0]));writer.writeheader();writer.writerows(export)
shutil.copyfile(terrain,data/'terrain_plot_data.npz')
audit={'status':'source_data_verified','figure_purpose':'Frozen SNOTEL input and holdout station distribution on the existing GLO-30 target-grid elevation field.',
 'user_layout':'One terrain map with both station groups; standalone figure for review before any manuscript insertion.',
 'single_panel_authorization':'Explicit user choice supersedes the general paper-figures-tables multi-panel default.',
 'original_snotel_npz':entry,'archived_roster':str(roster),'archived_roster_sha256':h(roster),
 'original_terrain':str(terrain),'terrain_sha256':h(terrain),'terrain_source_figure':'Existing accepted Figure 1 GLO-30 target-grid background',
 'station_count':754,'input_count':528,'holdout_count':226,'identities_unique':True,'groups_disjoint':True,
 'station_coordinates_and_roles_match_frozen_npz_and_roster':True,'all_stations_within_target_grid':True,
 'actual_input_each_time':'Only currently valid observations among the fixed 528 input identities are used; this map shows the fixed groups.',
 'test_valid_time_utc':[str(z['valid_time'][0]),str(z['valid_time'][-1])],
 'terrain_grid_shape':[534,701],'terrain_range_m':[float(t['elevation_m'].min()),float(t['elevation_m'].max())],
 'target_grid_extent':[float(t['longitude'].min()),float(t['longitude'].max()),float(t['latitude'].min()),float(t['latitude'].max())],
 'new_training_or_inference':False,'manuscript_edited_for_this_figure':False,
 'exported_data':{str(p.relative_to(r)):h(p) for p in data.iterdir()}}
(r/'source_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
caption='SNOTEL输入站与留出站的空间分布。底图为目标网格上的GLO-30高程，蓝色圆点和橙色三角分别表示固定划分的528个输入站和226个留出站。\n'
(r/'图注.txt').write_text(caption,encoding='utf-8-sig')
print(json.dumps({k:audit[k] for k in ('status','station_count','input_count','holdout_count','terrain_grid_shape')},ensure_ascii=False))
