#!/usr/bin/env python3
"""Data-free release checks. Does not import scientific packages or rewrite hashes."""
from pathlib import Path, PurePosixPath
import argparse
import ast
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {'.pt', '.pth', '.ckpt', '.safetensors', '.npy', '.nc', '.nc4', '.grib',
             '.grib2', '.grb', '.grb2', '.log', '.out', '.err', '.docx', '.doc', '.zip'}
IGNORE_DIRS = {'.git', '__pycache__', '.pytest_cache', 'work', 'external', 'validation', '.idea', '.vscode'}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def check(root=ROOT):
    issues, counts = [], {'source_files': 0, 'python_files': 0, 'protocol_files': 0, 'core_hashes': 0}
    inventory = json.loads((root / 'provenance/source_inventory.json').read_text(encoding='utf-8'))
    seen = set()
    for row in inventory:
        rel = PurePosixPath(row['path'])
        if rel.is_absolute() or '..' in rel.parts or row['path'] in seen:
            issues.append('Invalid or duplicate inventory path: ' + row['path']); continue
        seen.add(row['path'])
        path = root.joinpath(*rel.parts)
        if not path.is_file() or digest(path) != row['sha256']:
            issues.append('Frozen source missing or changed: ' + row['path'])
        counts['source_files'] += 1
    cores = json.loads((root / 'provenance/core_code_hashes.json').read_text(encoding='utf-8'))
    for name, expected in cores.items():
        core = root / 'reproduction/training' / name
        h = hashlib.sha256()
        for p in sorted((core / 'tandem_reset').rglob('*.py')):
            h.update(p.relative_to(core).as_posix().encode()); h.update(p.read_bytes())
        if h.hexdigest() != expected:
            issues.append('Checkpoint code identity changed: ' + name)
        counts['core_hashes'] += 1
        manifest = json.loads((core / 'protocol/FROZEN_MANIFEST.json').read_text(encoding='utf-8-sig'))
        for row in manifest['files']:
            path = core / 'protocol' / row['path']
            if not path.is_file() or digest(path) != row['sha256']:
                issues.append('Frozen protocol changed: ' + name + '/' + row['path'])
            counts['protocol_files'] += 1
    patterns = [rb'AKIA[0-9A-Z]{16}', rb'gh[pousr]_[A-Za-z0-9]{30,}',
                rb'github_pat_[A-Za-z0-9_]{40,}', rb'sk-proj-[A-Za-z0-9_-]{35,}',
                rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----']
    for path in root.rglob('*'):
        rel = path.relative_to(root)
        if not path.is_file() or any(part in IGNORE_DIRS for part in rel.parts):
            continue
        if path.suffix.lower() in FORBIDDEN:
            issues.append('Excluded data/weight/output format present: ' + rel.as_posix())
        if path.name == '.env' or path.name.endswith('.local.json'):
            issues.append('Local configuration should not be distributed: ' + rel.as_posix())
        if path.stat().st_size > 50 * 1024**2:
            issues.append('File exceeds this source-release budget (50 MiB): ' + rel.as_posix())
        raw = path.read_bytes()
        if path.suffix == '.py':
            try:
                ast.parse(raw, filename=str(rel))
                counts['python_files'] += 1
            except (SyntaxError, UnicodeError) as e:
                issues.append('Python syntax error: ' + str(rel) + ': ' + str(e))
        if path.suffix.lower() in {'.py', '.json', '.md', '.sh', '.bat', '.ps1', '.yml', '.yaml', '.txt', '.ipynb'}:
            for pattern in patterns:
                if re.search(pattern, raw):
                    # Never print any matched credential value.
                    issues.append('Possible embedded credential; inspect locally: ' + rel.as_posix())
                    break
    return {'status': 'PASS' if not issues else 'FAIL', 'checks': counts, 'issues': issues,
            'scope': 'source syntax, frozen identities, protocol files, distribution exclusions, high-confidence credential patterns; no GPU/data evaluation'}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--json', action='store_true')
    a = p.parse_args()
    result = check()
    print(json.dumps(result, indent=2) if a.json else
          f"{result['status']}: {result['checks']}" + ''.join('\n- ' + i for i in result['issues']))
    return 0 if result['status'] == 'PASS' else 1

if __name__ == '__main__':
    raise SystemExit(main())
