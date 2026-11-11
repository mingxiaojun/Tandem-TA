"""Standard-library verification of the distributed code and support files."""
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
def verify():
    manifest=json.loads((R/'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    for row in manifest['files']:
        p=(R/row['path']).resolve()
        assert p.is_relative_to(R.resolve()),row['path']
        assert p.is_file() and p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],f"Package file changed or missing: {row['path']}"
    print(f"PACKAGE_PASS: {len(manifest['files'])} code/support files",flush=True)
    return manifest
if __name__=='__main__':verify()
