"""Compare frozen fold CSV contents across explicitly declared data locations."""
import csv
import hashlib
import json
from pathlib import Path
from .common import CODE_ROOT,sha256

FOLD_REFERENCE_ROOT=CODE_ROOT/'provenance/fold_plan'
FOLD_MANIFESTS={f'runs/threebranch4_run01/fold_plan/F{fold}/manifest_{split}.csv'
                for fold in range(1,5) for split in ('train','val','heldout')}
PATH_FIELDS=('gfs_nc','hrrr_nc','gfs_npy','hrrr_t2m_npy','err_npy')
LOCAL_DATA_ROOT='H:/TandemDA_ThreeBranch_4Fold/data'
LEGACY_DATA_ROOT='E:/data'  # Confirmed in the server fold CSV; not a basename fallback.
SERVER_DATA_ROOT='/online1/linxin_group/wangmingming/data'
DATASET_NAME='gfs_hrrr_t2m_dataset_common_grid_f012'


def path_identity(value,field,cfg):
    text=value.replace('\\','/')
    if any(part in ('.','..') for part in text.split('/')):
        raise ValueError(f'{field}: dot/traversal path components are not allowed: {value}')
    if field in ('gfs_nc','hrrr_nc'):
        network='GFS' if field=='gfs_nc' else 'HRRR'
        roots=[root+'/'+network for root in (LOCAL_DATA_ROOT,LEGACY_DATA_ROOT,SERVER_DATA_ROOT)]
        label=network+'_NC'
    else:
        roots=[root+'/'+DATASET_NAME for root in (LOCAL_DATA_ROOT,LEGACY_DATA_ROOT,SERVER_DATA_ROOT)]
        if cfg.get('dataset_root'):roots.append(str(cfg['dataset_root']).replace('\\','/').rstrip('/'))
        label='COMMON_GRID_F012'
    for root in sorted(set(roots),key=len,reverse=True):
        if text.startswith(root+'/'):
            relative=text[len(root)+1:]
            if not relative or any(not part for part in relative.split('/')):
                raise ValueError(f'{field}: invalid relative source path: {value}')
            return label+'/'+relative
    raise ValueError(f'{field}: unrecognized data-root prefix: {value}')


def read_manifest(path):
    try:
        with Path(path).open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f,strict=True);columns=reader.fieldnames
            if not columns or len(columns)!=len(set(columns)):
                raise ValueError('Fold CSV has empty or duplicate column names')
            rows=list(reader)
    except csv.Error as exc:
        raise ValueError(f'Invalid fold CSV syntax: {exc}') from exc
    if not rows:raise ValueError('Fold CSV is empty')
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError('Fold CSV row width differs from its header')
    if not set(PATH_FIELDS)<=set(columns):raise ValueError('Fold CSV lacks required path columns')
    return columns,rows


def fold_manifest_content_evidence(path,record,cfg):
    relative=record['path']
    if relative not in FOLD_MANIFESTS:raise ValueError('Only the twelve frozen fold CSV files are eligible')
    reference=FOLD_REFERENCE_ROOT/Path(relative).parent.name/Path(relative).name
    if sha256(reference)!=record['sha256']:
        raise ValueError('Fold reference does not match the original frozen hash')
    columns,expected=read_manifest(reference);actual_columns,actual=read_manifest(path)
    if set(columns)!=set(actual_columns):
        raise ValueError('Fold CSV columns differ: missing='+str(sorted(set(columns)-set(actual_columns)))+
                         ', extra='+str(sorted(set(actual_columns)-set(columns))))
    if len(expected)!=len(actual):
        raise ValueError(f'Fold CSV row count differs: frozen={len(expected)}, actual={len(actual)}')
    # Keep row order and every non-path value. Only declared roots/separators change.
    canonical=[];changed_path_fields=set()
    for number,(before,after) in enumerate(zip(expected,actual),2):
        normalized={}
        for field in columns:
            if field in PATH_FIELDS:
                old=path_identity(before[field],field,cfg);new=path_identity(after[field],field,cfg)
                if before[field]!=after[field]:changed_path_fields.add(field)
            else:old,new=before[field],after[field]
            if old!=new:
                raise ValueError(f'Fold CSV content differs at CSV row {number}, column {field}: '
                                 f'frozen={old!r}, actual={new!r}')
            normalized[field]=new
        canonical.append(normalized)
    content=json.dumps(canonical,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')
    return {'verification':'exact_csv_rows_with_declared_path_roots',
            'content_sha256':hashlib.sha256(content).hexdigest(),'row_count':len(actual),
            'compared_columns':columns,'row_order_preserved':True,
            'changed_path_fields':sorted(changed_path_fields),'ignored_columns':[]}
