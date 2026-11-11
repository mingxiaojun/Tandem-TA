from pathlib import Path
import csv
import hashlib
import json
import os
import tempfile

CODE_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ROOT = CODE_ROOT / 'protocol'
ROLE_HASH = 'e427d77fbd98071c86655aac67dd9ab7ad5d3a36b2770a17a25ff9a50cb611e4'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        temp = f.name
    os.replace(temp, path)


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        if not rows:
            raise ValueError('Explicit columns required for an empty table')
        fields = list(rows[0])
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def protocol():
    if sha256(PROTOCOL_ROOT/'stations/station_roles.csv') != ROLE_HASH:
        raise ValueError('Frozen station roles changed')
    manifest = read_json(PROTOCOL_ROOT/'FROZEN_MANIFEST.json')
    for row in manifest['files']:
        if sha256(PROTOCOL_ROOT/row['path']) != row['sha256']:
            raise ValueError(f"Frozen protocol file changed: {row['path']}")
    return read_json(PROTOCOL_ROOT/'protocol.json')


def roles():
    if sha256(PROTOCOL_ROOT/'stations/station_roles.csv') != ROLE_HASH:
        raise ValueError('Frozen role hash mismatch')
    rows = csv_rows(PROTOCOL_ROOT/'stations/station_roles.csv')
    return {r['station_id']: r for r in rows}


def check_development(ids):
    permitted = {sid for sid, r in roles().items() if r['role'] == 'development'}
    invalid = set(map(str, ids)) - permitted
    if invalid:
        raise ValueError(f'Non-development IDs in training inputs/queries: {sorted(invalid)[:8]}')


def load_config(path):
    path = Path(path).resolve()
    cfg = read_json(path)
    cfg['_config_file'] = str(path)
    for key in ('project_root', 'dataset_root', 'station_root', 'background_root',
                'stage1_stats', 'terrain_npy', 'stage1_best'):
        if not cfg.get(key) or 'SET_ME' in str(cfg[key]):
            raise ValueError(f'Configure {key} in {path}')
        p = Path(os.path.expandvars(cfg[key]))
        cfg[key] = str((path.parent/p).resolve()) if not p.is_absolute() else str(p)
    return cfg


def resolve_source(value, cfg):
    """Explicit relocation; no basename-only lookup or ambiguous cache fallback."""
    text = str(value).replace('\\', '/')
    replacements = dict(cfg.get('path_map', {}))
    replacements.update({
        '/online1/linxin_group/wangmingming/AI/TandemDA_ThreeBranch_4Fold': cfg['project_root'],
        '/online1/linxin_group/wangmingming/data/gfs_hrrr_t2m_dataset_common_grid_f012': cfg['dataset_root'],
        'H:/TandemDA_ThreeBranch_4Fold': cfg['project_root'],
    })
    for old, new in sorted(replacements.items(), key=lambda x: -len(x[0])):
        old = old.replace('\\', '/').rstrip('/')
        if text == old or text.startswith(old+'/'):
            p = Path(new)/text[len(old):].lstrip('/')
            if p.is_file():
                return p.resolve()
            raise FileNotFoundError(f'Mapped source missing: {p}')
    p = Path(text)
    if not p.is_absolute():
        p = Path(cfg['project_root'])/p
    if not p.is_file():
        raise FileNotFoundError(p)
    return p.resolve()


def code_hash():
    h = hashlib.sha256()
    for p in sorted((CODE_ROOT/'tandem_reset').rglob('*.py')):
        h.update(p.relative_to(CODE_ROOT).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()


def require_time(split, value):
    bounds = {'train': ('2023010100','2024123123'), 'val': ('2025010100','2025063023'),
              'test': ('2025070100','2026063023')}
    lo, hi = bounds[split]
    if not (len(value)==10 and value.isdigit() and lo <= value <= hi):
        raise ValueError(f'Wrong time split: {split} {value}')
