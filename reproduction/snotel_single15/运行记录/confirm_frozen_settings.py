from pathlib import Path
import copy, json
ROOT=Path(__file__).resolve().parent.parent
SOURCE=Path(r'H:\Single15_SNOTEL_20261025\Single15_SNOTEL_5070Ti_20261025_v1')
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def normalized(protocol, root):
    p=copy.deepcopy(protocol)
    p['immutable_sources']={('$RUNROOT/'+str(Path(k).relative_to(root)).replace('\\','/') if Path(k).is_relative_to(root) else k):v for k,v in p['immutable_sources'].items()}
    return p
old,new=read(SOURCE/'PROTOCOL.json'),read(ROOT/'PROTOCOL.json')
assert normalized(old,SOURCE)==normalized(new,ROOT),'Scientific protocol differs beyond relocated support paths'
op,np=read(SOURCE/'PILOT.json'),read(ROOT/'PILOT.json')
assert op['status']==np['status']=='PASS' and len(np['checks'])==36
assert op['runtime']==np['runtime'] and op['stats_sha256']==np['stats_sha256'] and op['code_sha256']==np['code_sha256']
report=dict(status='PASS',scientific_protocol_identical_after_normalizing_new_support_paths=True, runtime_identical=True, normalization_identical=True, code_identical=True, new_directory_pilot_cases=36)
(ROOT/'运行记录/FROZEN_SETTINGS_MATCH.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print('FROZEN_SETTINGS_MATCH_PASS',flush=True)