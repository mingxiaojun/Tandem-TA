"""Metadata-only deterministic selection. Does not open temperatures or model scores."""
from pathlib import Path
import json, hashlib, re, itertools
from collections import deque
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SEED=20261007
FRACTION=.20
ELEV_EDGES=[500.,1500.,2500.]
ELEV_LABELS=['below_500m','500_to_1500m','1500_to_2500m','at_least_2500m']
CELL_DEG=3.0
ORIGIN_LAT=32.0
ORIGIN_LON=-124.0
GUARD_KM=1.0

def distance(lat1,lon1,lat2=None,lon2=None):
    if lat2 is None: lat2,lon2=lat1,lon1
    a=np.deg2rad(np.asarray(lat1))[:,None]; b=np.deg2rad(np.asarray(lat2))[None,:]
    x=np.deg2rad(np.asarray(lon1))[:,None]; y=np.deg2rad(np.asarray(lon2))[None,:]
    return 6371.0088*2*np.arcsin(np.sqrt(np.clip(np.sin((a-b)/2)**2+np.cos(a)*np.cos(b)*np.sin((x-y)/2)**2,0,1)))

def allocate(counts,total):
    raw=np.asarray(counts,dtype=float)*FRACTION
    target=np.floor(raw).astype(int)
    order=sorted(range(len(target)),key=lambda i:(-(raw[i]-target[i]),i))
    for i in order[:total-int(target.sum())]: target[i]+=1
    return target

def transportation(row_need,col_need,capacity,joint_base,joint_target):
    """Exact integer margins by successive shortest augmenting paths."""
    B,C=capacity.shape; source=B+C; sink=source+1; graph=[[] for _ in range(sink+1)]
    def edge(u,v,cap,cost):
        f=[v,int(cap),float(cost),len(graph[v])]; back=[u,0,-float(cost),len(graph[u])]
        graph[u].append(f);graph[v].append(back);return f
    for b in range(B): edge(source,b,row_need[b],0)
    for c in range(C): edge(B+c,sink,col_need[c],0)
    unit_edges={}
    for b in range(B):
        for c in range(C):
            unit_edges[b,c]=[]
            for k in range(int(capacity[b,c])):
                x=joint_base[b,c]+k; t=joint_target[b,c]
                cost=20*((x+1-t)**2-(x-t)**2)/max(t,1)
                unit_edges[b,c].append(edge(b,B+c,1,cost))
    sent=0
    while sent<int(np.sum(row_need)):
        d=[float('inf')]*len(graph); prev=[None]*len(graph); d[source]=0
        q=deque([source]); inq={source}
        while q:
            u=q.popleft();inq.remove(u)
            for ei,e in enumerate(graph[u]):
                if e[1]>0 and d[e[0]]>d[u]+e[2]+1e-9:
                    d[e[0]]=d[u]+e[2];prev[e[0]]=(u,ei)
                    if e[0] not in inq: q.append(e[0]);inq.add(e[0])
        if prev[sink] is None:return None
        v=sink
        while v!=source:
            u,ei=prev[v];e=graph[u][ei];e[1]-=1;graph[v][e[3]][1]+=1;v=u
        sent+=1
    return np.array([[sum(1-e[1] for e in unit_edges[b,c]) for c in range(C)] for b in range(B)])

def main():
    out=ROOT/'stations'; out.mkdir(exist_ok=True)
    a=pd.read_csv(ROOT/'inputs/ghcnh_training_universe.csv',dtype={'station_id':str,'wmo_id':str}).sort_values('station_id').reset_index(drop=True)
    catalog=pd.read_csv(ROOT/'inputs/ghcnh_regional_catalog.csv',dtype={'ghcnh_station_id':str,'wmo_id':str}).sort_values('ghcnh_station_id').reset_index(drop=True)
    n=len(catalog); parent=list(range(n))
    def find(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def join(i,j):
        i,j=find(i),find(j)
        if i!=j: parent[max(i,j)]=min(i,j)
    dist=distance(catalog.lat,catalog.lon)
    ii,jj=np.where(np.triu(dist<GUARD_KM,k=1))
    edges=[]
    for i,j in zip(ii,jj):
        join(int(i),int(j))
        edges.append({'station_a':catalog.ghcnh_station_id.iloc[i],'station_b':catalog.ghcnh_station_id.iloc[j],
                      'distance_km':float(dist[i,j]),'rule':'conservative_1km_same_role_guard_not_proven_alias'})
    group_by_id={row.ghcnh_station_id:'G'+catalog.ghcnh_station_id.iloc[find(i)] for i,row in catalog.iterrows()}
    a['identity_guard_group']=a.station_id.map(group_by_id)
    a['elevation_bin']=np.digitize(a.elev_m,ELEV_EDGES)
    a['elevation_band']=a.elevation_bin.map(dict(enumerate(ELEV_LABELS)))
    a['space_y']=np.floor((a.lat-ORIGIN_LAT)/CELL_DEG).astype(int)
    a['space_x']=np.floor((a.lon-ORIGIN_LON)/CELL_DEG).astype(int)
    a['spatial_cell']=a.space_y.astype(str)+'_'+a.space_x.astype(str)
    a['availability_bin']=np.where(a.train_availability>=.8,2,np.where(a.train_availability>=.5,1,0))
    cells=sorted(a.spatial_cell.unique()); cellmap={v:i for i,v in enumerate(cells)}
    a['cell_index']=a.spatial_cell.map(cellmap)
    groups=[]
    for name,t in a.groupby('identity_guard_group',sort=True):
        if t.elevation_bin.nunique()!=1:
            raise ValueError('A guard group spans elevation bands; resolve explicitly: '+name)
        groups.append({'name':name,'indices':t.index.to_numpy(),'weight':len(t),'band':int(t.elevation_bin.iloc[0]),
                       'lat':float(t.lat.mean()),'lon':float(t.lon.mean())})
    m=len(groups); C=len(cells)
    cell_vectors=np.zeros((m,C)); joint_vectors=np.zeros((m,4*C)); avail_vectors=np.zeros((m,12))
    for k,g in enumerate(groups):
        for i in g['indices']:
            b=int(a.elevation_bin.iloc[i]); c=int(a.cell_index.iloc[i]); v=int(a.availability_bin.iloc[i])
            cell_vectors[k,c]+=1; joint_vectors[k,b*C+c]+=1; avail_vectors[k,b*3+v]+=1
    weights=np.array([g['weight'] for g in groups]); bands=np.array([g['band'] for g in groups])
    cell_n=cell_vectors.sum(0); joint_n=joint_vectors.sum(0); avail_n=avail_vectors.sum(0)
    target_n=int(np.floor(len(a)*FRACTION+.5))
    elevation_counts=np.bincount(a.elevation_bin,minlength=4)
    targets=allocate(elevation_counts,target_n)
    # Cover every occupied spatial cell, including very sparse edge cells.
    cell_targets=np.maximum(np.floor(cell_n*FRACTION).astype(int),1)
    while cell_targets.sum()<target_n:
        delta=(cell_targets+1-.2*cell_n)**2-(cell_targets-.2*cell_n)**2
        cell_targets[int(np.argmin(delta))]+=1
    while cell_targets.sum()>target_n:
        delta=(cell_targets-1-.2*cell_n)**2-(cell_targets-.2*cell_n)**2
        delta[cell_targets<=1]=np.inf
        cell_targets[int(np.argmin(delta))]-=1
    gd=distance([g['lat'] for g in groups],[g['lon'] for g in groups])
    kernel=np.exp(-(gd/50.)**2); np.fill_diagonal(kernel,0.)
    def score(mask):
        ids=np.flatnonzero(mask)
        ct=cell_vectors[ids].sum(0); jt=joint_vectors[ids].sum(0); av=avail_vectors[ids].sum(0)
        return (1000*np.sum((ct-cell_targets)**2)
                +20*np.sum((jt-.2*joint_n)**2/np.maximum(.2*joint_n,1))
                +5*np.sum((av-.2*avail_n)**2/np.maximum(.2*avail_n,1))
                +float(kernel[np.ix_(ids,ids)].sum())*.05)
    def tie(k): return hashlib.sha256(f'{SEED}|{groups[k]["name"]}'.encode()).hexdigest()
    # Only three active groups have two IDs; enumerate whole-group choices.
    multiples=np.flatnonzero(weights>1)
    assert len(multiples)<=12,'Too many composite groups for this frozen method'
    singleton_capacity=np.zeros((4,C),dtype=int)
    group_cell=np.argmax(cell_vectors,axis=1)
    for k in np.flatnonzero(weights==1): singleton_capacity[bands[k],group_cell[k]]+=1
    candidates=[]; feasible_allocations=0
    for bits in itertools.product([False,True],repeat=len(multiples)):
        mask=np.zeros(m,dtype=bool);mask[multiples]=bits
        base_joint=joint_vectors[mask].sum(0).reshape(4,C)
        row_need=targets-base_joint.sum(1).astype(int);col_need=cell_targets-base_joint.sum(0).astype(int)
        if np.any(row_need<0) or np.any(col_need<0):continue
        flow=transportation(row_need,col_need,singleton_capacity,base_joint,.2*joint_n.reshape(4,C))
        if flow is None:continue
        feasible_allocations+=1
        for b in [3,2,1,0]:
            for c in range(C):
                for _ in range(int(flow[b,c])):
                    pool=np.flatnonzero((~mask)&(weights==1)&(bands==b)&(group_cell==c))
                    choices=[]
                    for k in pool:
                        trial=mask.copy();trial[k]=True;choices.append((score(trial),tie(k),int(k)))
                    mask[min(choices)[2]]=True
        # Improve within joint strata; exact space/elevation margins cannot drift.
        rng=np.random.default_rng(SEED);old=score(mask);moves=0
        for _ in range(5000):
            i=int(rng.choice(np.flatnonzero(mask&(weights==1))))
            pool=np.flatnonzero((~mask)&(weights==1)&(bands==bands[i])&(group_cell==group_cell[i]))
            if not len(pool):continue
            j=int(rng.choice(pool));trial=mask.copy();trial[i]=False;trial[j]=True;new=score(trial)
            if new<old-1e-10:mask=trial;old=new;moves+=1
        candidates.append((old,tuple(np.flatnonzero(mask)),mask,moves))
    if not candidates:raise ValueError('No feasible whole-group, elevation and spatial quotas')
    _,_,selected,accepted=min(candidates,key=lambda x:(x[0],x[1]))
    assert np.array_equal(cell_vectors[selected].sum(0),cell_targets)
    chosen=set().union(*[set(groups[i]['indices']) for i in np.flatnonzero(selected)])
    a['role']=['permanent_holdout' if i in chosen else 'development' for i in a.index]
    a['selection_seed']=SEED
    a=a.drop(columns=['space_y','space_x','elevation_bin','availability_bin','cell_index'])
    assert (a.role=='permanent_holdout').sum()==target_n
    assert a.groupby('identity_guard_group').role.nunique().max()==1
    role_by_group=a.set_index('identity_guard_group').role.to_dict()
    catalog['identity_guard_group']=catalog.ghcnh_station_id.map(group_by_id)
    catalog['role']=catalog.identity_guard_group.map(role_by_group).fillna('outside_frozen_training_universe')
    catalog['active_in_training_universe']=catalog.ghcnh_station_id.isin(a.station_id)
    held=a[a.role=='permanent_holdout']; dev=a[a.role=='development']
    assert float(distance(held.lat,held.lon,dev.lat,dev.lon).min())>=GUARD_KM
    a.to_csv(out/'station_roles.csv',index=False,encoding='utf-8-sig')
    held.to_csv(out/'permanent_holdout_20pct.csv',index=False,encoding='utf-8-sig')
    dev.to_csv(out/'development_80pct.csv',index=False,encoding='utf-8-sig')
    catalog.to_csv(out/'regional_catalog_role_guard.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(edges).to_csv(out/'nearby_identity_guard_edges.csv',index=False,encoding='utf-8-sig')
    for name,frame in [('permanent_holdout_ids.txt',held),('development_ids.txt',dev)]:
        (out/name).write_text('\n'.join(frame.station_id)+'\n',encoding='utf-8')
    blocked=catalog[catalog.role=='permanent_holdout']
    (out/'all_catalog_holdout_guard_ids.txt').write_text('\n'.join(blocked.ghcnh_station_id)+'\n',encoding='utf-8')
    balance=[]
    for col in ['elevation_band','spatial_cell']:
        for key,t in a.groupby(col,sort=True):
            nh=int((t.role=='permanent_holdout').sum())
            balance.append({'dimension':col,'stratum':key,'all_stations':len(t),'holdout':nh,'development':len(t)-nh,'holdout_fraction':nh/len(t)})
    pd.DataFrame(balance).to_csv(out/'balance_by_elevation_and_space.csv',index=False,encoding='utf-8-sig')
    # Cross-network checks are additional guards; station selection above never used them.
    external=[]
    s=pd.read_csv(ROOT/'inputs/snotel_frozen_legacy_roles.csv')
    guarded=catalog[catalog.role.isin(['permanent_holdout','development'])].reset_index(drop=True)
    dd=distance(s.latitude,s.longitude,guarded.lat,guarded.lon)
    for i,row in s.iterrows():
        near=np.flatnonzero(dd[i]<GUARD_KM)
        status='eligible_under_existing_audit'
        if len(near): status='exclude_pending_identity_review'
        external.append({'network':'SNOTEL','station_id':row.external_station_key,'legacy_role':row.role,'new_role':row.role if status.startswith('eligible') else 'excluded',
                         'nearest_guarded_ghcnh_id':guarded.ghcnh_station_id.iloc[int(np.argmin(dd[i]))],
                         'nearest_guarded_ghcnh_distance_km':float(dd[i].min()),'status':status})
    mon=pd.read_csv(ROOT/'inputs/montana_station_metadata.csv')
    md=distance(mon.lat,mon.lon,guarded.lat,guarded.lon)
    for i,row in mon.iterrows():
        external.append({'network':'Montana_HydroMet','station_id':row.station_id,'legacy_role':'candidate','new_role':'candidate_requires_own_frozen_split',
                         'nearest_guarded_ghcnh_id':guarded.ghcnh_station_id.iloc[int(np.argmin(md[i]))],
                         'nearest_guarded_ghcnh_distance_km':float(md[i].min()),
                         'status':'exclude_pending_identity_review' if md[i].min()<GUARD_KM else 'candidate_under_existing_audit'})
    pd.DataFrame(external).to_csv(out/'cross_network_role_audit.csv',index=False,encoding='utf-8-sig')
    summary={'version':'grs_holdout20_v1','selection_seed':SEED,'active_station_ids':len(a),'permanent_holdout_ids':len(held),'development_ids':len(dev),
             'active_identity_guard_groups':m,'held_identity_guard_groups':held.identity_guard_group.nunique(),
             'catalog_ids_blocked_from_inputs':len(blocked),'nearby_catalog_pairs':len(edges),'elevation_quotas':dict(zip(ELEV_LABELS,map(int,targets))),
             'spatial_cells':len(cells),'spatial_cell_targets':dict(zip(cells,map(int,cell_targets))),
             'spatial_cells_with_holdout':int(np.sum(cell_vectors[selected].sum(0)>0)),
             'spatial_cell_quota_max_abs_deviation':int(np.max(np.abs(cell_vectors[selected].sum(0)-cell_targets))),
             'cells_with_at_least_5_stations_without_holdout':int(np.sum((cell_n>=5)&(cell_vectors[selected].sum(0)==0))),
             'min_holdout_to_development_km':float(distance(held.lat,held.lon,dev.lat,dev.lon).min()),
             'mean_training_availability_holdout':float(held.train_availability.mean()),'mean_training_availability_development':float(dev.train_availability.mean()),
             'space_grid':{'origin_lat':ORIGIN_LAT,'origin_lon':ORIGIN_LON,'degrees':CELL_DEG},'nearby_group_threshold_km':GUARD_KM,
             'objective':{'cell_quota_weight':1000,'joint_space_elevation_weight':20,'availability_weight':5,'50km_repulsion_weight':.05,'exact_integer_transportation':True,'feasible_group_allocations':feasible_allocations,'within_stratum_swaps_per_allocation':5000,'accepted_swaps_best_allocation':accepted},
             'selection_excluded':['temperature_values','validation_availability','test_availability','model_predictions','model_errors'],
             'external_snotel_role_counts':pd.DataFrame(external).query("network=='SNOTEL'").new_role.value_counts().to_dict(),
             'unknown_future_alias_policy':'do not add a new source until identifier and 1km proximity screening against the complete frozen regional guard catalog has passed; known matching holdout identities always remain blocked',
             'station_roles_sha256':hashlib.sha256((out/'station_roles.csv').read_bytes()).hexdigest()}
    (out/'selection_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__': main()
