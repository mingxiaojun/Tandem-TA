"""Replay U/V assignment on the already frozen eligible SNOTEL roster.
Source: prepare_external_inputs.py in the frozen fig11 input audit, lines 157-165.
Eligibility and stratum membership are frozen inputs here, not newly recomputed QC.
"""
import hashlib
import numpy as np
import pandas as pd

SEED = 20260921

def assign_roles(eligible):
    eligible=eligible.copy()
    group=eligible.groupby('stratum',sort=True).size().rename('n').to_frame()
    group['v_exact']=group.n*.3;group['v_count']=np.floor(group.v_exact).astype(int)
    remain=round(.3*len(eligible))-int(group.v_count.sum())
    order=group.assign(frac=group.v_exact-group.v_count).sort_values(['frac','n'],ascending=[False,False],kind='stable').index
    group.loc[order[:remain],'v_count']+=1
    roles=pd.Series(index=eligible.index,dtype='object')
    for key,frame in eligible.groupby('stratum',sort=True):
        ranked=sorted(frame.index,key=lambda i:hashlib.sha256(f'{SEED}|{eligible.loc[i,"external_station_key"]}'.encode()).hexdigest())
        nv=int(group.loc[key,'v_count'])
        roles.loc[ranked[:nv]]='V';roles.loc[ranked[nv:]]='U'
    return roles

if __name__=='__main__':
    from pathlib import Path
    p=Path(__file__).resolve().parents[1]/'splits/snotel_station_roles.csv'
    a=pd.read_csv(p,dtype={'station_id':str,'external_station_key':str})
    roles=assign_roles(a)
    assert roles.tolist()==a.role.tolist()
    print('PASS: all 754 SNOTEL assignments reproduced (528 U; 226 V).')
