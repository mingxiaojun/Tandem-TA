"""Check exact source locations/sizes; inference separately validates content."""
from pathlib import Path
import csv,json
from verify_package import verify
R=Path(__file__).resolve().parent
verify();missing=[];mismatched=[];total=0;count=0
with (R/'SOURCE_INVENTORY.csv').open(encoding='utf-8-sig',newline='') as f:
    for row in csv.DictReader(f):
        p=Path(row['path']);size=int(row['bytes']);total+=size;count+=1
        if not p.is_file():missing.append(str(p))
        elif p.stat().st_size!=size:mismatched.append(str(p))
report=dict(status='PASS' if not missing and not mismatched else 'FAIL',files=count,source_bytes=total,
            missing=missing,size_mismatch=mismatched,note='Presence/size audit only; frozen model and per-time source hashes are verified during pilot/full execution.')
(R/'INPUT_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
if report['status']!='PASS':raise SystemExit('Input audit failed; see INPUT_AUDIT.json. Do not change the station split or substitute similarly named files.')
