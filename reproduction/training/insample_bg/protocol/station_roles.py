"""Role guards for integration into the server observation and statistics pipeline."""
from pathlib import Path
import csv,json,hashlib,math

class FrozenStationRoles:
    def __init__(self,root=None):
        self.root=Path(root) if root is not None else Path(__file__).resolve().parent
        self.rows=list(csv.DictReader((self.root/'stations/station_roles.csv').open(encoding='utf-8-sig')))
        self.development={r['station_id'] for r in self.rows if r['role']=='development'}
        self.holdout={r['station_id'] for r in self.rows if r['role']=='permanent_holdout'}
        self.catalog=list(csv.DictReader((self.root/'stations/regional_catalog_role_guard.csv').open(encoding='utf-8-sig')))
        self.blocked={r['ghcnh_station_id'] for r in self.catalog if r['role']=='permanent_holdout'}
        expected=json.loads((self.root/'stations/selection_summary.json').read_text(encoding='utf-8'))['station_roles_sha256']
        actual=hashlib.sha256((self.root/'stations/station_roles.csv').read_bytes()).hexdigest()
        if actual!=expected:raise ValueError('Frozen station role checksum mismatch')
        if self.development&self.blocked:raise ValueError('Development/holdout overlap')

    def assert_development_ids(self,station_ids,context='training_or_statistics'):
        ids=set(map(str,station_ids));invalid=ids-self.development
        if invalid:raise ValueError(f'{context}: IDs outside frozen development allowlist: {sorted(invalid)[:20]}')
        return True

    def filter_development_rows(self,rows,id_key='ghcnh_station_id'):
        kept=[r for r in rows if str(r[id_key]) in self.development]
        self.assert_development_ids([r[id_key] for r in kept])
        return kept

    def assert_final_holdout_ids(self,station_ids):
        invalid=set(map(str,station_ids))-self.holdout
        if invalid:raise ValueError(f'Final GHCNh evaluation contains non-holdout IDs: {sorted(invalid)[:20]}')
        return True

    def screen_new_source(self,lat,lon,matched_ghcnh_ids=()):
        """Return reasons to block; absence does not replace an external identity audit."""
        reasons=[]
        if set(map(str,matched_ghcnh_ids))&self.blocked:reasons.append('known_held_out_identity')
        for r in self.catalog:
            if r['role']!='permanent_holdout':continue
            a,b=math.radians(float(lat)),math.radians(float(r['lat']))
            dl=math.radians(float(lon)-float(r['lon']))
            h=math.sin((a-b)/2)**2+math.cos(a)*math.cos(b)*math.sin(dl/2)**2
            km=6371.0088*2*math.asin(math.sqrt(max(0,min(1,h))))
            if km<1.0:reasons.append('within_1km_of_holdout_guard:'+r['ghcnh_station_id'])
        return reasons
