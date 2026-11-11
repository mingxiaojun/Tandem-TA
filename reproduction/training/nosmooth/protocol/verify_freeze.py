from pathlib import Path
from collections import Counter,defaultdict
import json,csv,hashlib,sys
sys.dont_write_bytecode=True
from station_roles import FrozenStationRoles

ROOT=Path(__file__).resolve().parent
def main():
    manifest=json.loads((ROOT/'FROZEN_MANIFEST.json').read_text(encoding='utf-8'))
    for record in manifest['files']:
        p=ROOT/record['path']
        assert p.is_file(),str(p)
        assert p.stat().st_size==record['bytes'],str(p)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256'],str(p)
    roles=FrozenStationRoles(ROOT);assert len(roles.development)==447;assert len(roles.holdout)==112
    assert len(roles.blocked)==120
    bygroup=defaultdict(set);elev=Counter();space=Counter()
    for r in roles.rows:
        bygroup[r['identity_guard_group']].add(r['role'])
        if r['role']=='permanent_holdout':elev[r['elevation_band']]+=1;space[r['spatial_cell']]+=1
    assert all(len(x)==1 for x in bygroup.values())
    assert elev=={'below_500m':43,'500_to_1500m':36,'1500_to_2500m':30,'at_least_2500m':3}
    assert len(space)==40
    assert roles.assert_development_ids(roles.development)
    assert roles.assert_final_holdout_ids(roles.holdout)
    caught=0
    for ids in [[next(iter(roles.holdout))],['unknown_station'],[next(iter(roles.blocked-roles.holdout))]]:
        try:roles.assert_development_ids(ids)
        except ValueError:caught+=1
    assert caught==3
    held=next(r for r in roles.rows if r['role']=='permanent_holdout')
    assert roles.screen_new_source(float(held['lat']),float(held['lon']),[held['station_id']])
    p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    assert p['station_roles_sha256']==hashlib.sha256((ROOT/'stations/station_roles.csv').read_bytes()).hexdigest()
    assert p['loss_C']['coordinate_system']=='physical_K_after_inverse_normalization'
    assert p['checkpoint_selection']['automatic_final_test'] is False
    result={'status':'PASS','files_sha256_verified':len(manifest['files']),'holdout_ids':112,'development_ids':447,
            'held_catalog_guard_ids':120,'spatial_cells_covered':40,'leakage_guard_negative_checks':caught,
            'server_model_training_performed':False,'implementation_status':p['training_implementation_status']}
    (ROOT/'verification_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
