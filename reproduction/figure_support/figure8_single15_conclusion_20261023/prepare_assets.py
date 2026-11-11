from pathlib import Path
import hashlib,json,shutil
R=Path(__file__).resolve().parent
src=Path(r'C:\Users\mingx\Desktop\AI资料同化\论文初稿\论文配图_RTMA_Single15_20261022')
rec=[]
folder=R/'asset_sources';folder.mkdir(exist_ok=True)
for name in ['Figure08.png','Figure08.pdf','Figure08.svg','figure_manifest.json','图注与配图说明.txt']:
 p=src/name;q=folder/name;shutil.copy2(p,q)
 rec.append({'source':str(p),'snapshot':str(q),'sha256':hashlib.sha256(q.read_bytes()).hexdigest()})
(R/'asset_source_receipt.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')
print('Snapshotted',len(rec),'current figure assets.')
