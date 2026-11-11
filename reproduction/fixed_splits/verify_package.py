"""Verify this frozen companion without modifying it or running experiments."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
manifest = root / 'MANIFEST.sha256'
if not manifest.is_file():
    raise SystemExit('MANIFEST.sha256 is missing; this staging package is incomplete.')

failures = []
checked = 0
listed = set()
for line in manifest.read_text(encoding='utf-8').splitlines():
    if not line.strip():
        continue
    expected, relative = line.split('  ', 1)
    path = root / relative
    if path.resolve().is_relative_to(root) is False:
        failures.append(relative + ': unsafe path')
        continue
    listed.add(relative)
    if not path.is_file():
        failures.append(relative + ': missing')
        continue
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        failures.append(relative + ': SHA256 mismatch')
    checked += 1

unlisted = sorted(p.relative_to(root).as_posix() for p in root.rglob('*')
                  if p.is_file() and p.name != 'MANIFEST.sha256'
                  and '__pycache__' not in p.parts and p.relative_to(root).as_posix() not in listed)
if failures or unlisted:
    for item in failures: print(item)
    for item in unlisted: print(item + ': not in manifest')
    raise SystemExit('FAIL: package contents differ from the frozen manifest.')
print(f'PASS: {checked} files match MANIFEST.sha256. No files were modified.')
