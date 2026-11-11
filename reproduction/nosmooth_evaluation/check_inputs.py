from pathlib import Path
import csv,json,hashlib
ROOT=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
manifest=json.loads((ROOT/'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'));bad=[]
for row in manifest['files']:
 p=ROOT/row['path']
 if not p.is_file() or sha(p)!=row['sha256']:bad.append(str(p))
missing=[];sizes=[];n=0;total=0
with (ROOT/'SOURCE_INVENTORY.csv').open(encoding='utf-8-sig',newline='') as f:
 for row in csv.DictReader(f):
  p=Path(row['path']);size=int(row['bytes']);n+=1;total+=size
  if not p.is_file():missing.append(str(p))
  elif p.stat().st_size!=size:sizes.append(str(p))
report=dict(status='PASS' if not bad and not missing and not sizes else 'FAIL',package_files_checked=len(manifest['files']),source_files=n,source_bytes=total,changed_package_files=bad,missing_sources=missing,source_size_mismatch=sizes,note='Availability and size check; source hashes, time labels, input identities and numerical invariants are checked during evaluation.')
(ROOT/'INPUT_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if report['status']!='PASS':raise SystemExit('Input or package checks failed. See INPUT_AUDIT.json.')
