#!/usr/bin/env python3
"""Plan and path-relocate historical research scripts; never launch an experiment.

Materialization changes only Python string-literal path prefixes in a separate
work copy. Frozen training code, original metadata, and input assets are not
rewritten. Existing scientific/identity checks remain the script's authority.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import io
import json
import os
import shutil
import sys
import tokenize

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    'rtma-grid': ('analysis/rtma_grid_comparison_20261022_v1/run_scores.py', ['--phase', 'pilot']),
    'rtma-aggregate': ('analysis/rtma_grid_comparison_20261022_v1/aggregate.py', []),
    'grid-diagnostics': ('analysis/rtma_paper_diagnostics_20261022_v1/recompute.py', ['--phase', 'pilot']),
    'grid-diagnostics-aggregate': ('analysis/rtma_paper_diagnostics_20261022_v1/aggregate.py', []),
    'oi-terrain': ('analysis/adapted_oi_terrain_response_20261020_v1/compute_adapted_oi_terrain.py', []),
    'multisource-summary': ('analysis/terrain_multisource_20261020_v1/summarize_verified_responses.py', []),
    'single15-snotel': ('snotel_single15/run_gpu.py', []),
    'single15-snotel-aggregate': ('snotel_single15/aggregate.py', []),
    'nosmooth': ('nosmooth_evaluation/run_evaluation.py', []),
    'nosmooth-aggregate': ('nosmooth_evaluation/aggregate.py', []),
}
PATH_KEYS = ('project_root', 'rtma_root', 'workspace_assets', 'snotel_evaluation_assets',
             'nosmooth_evaluation_assets', 'figure_inputs', 'work_root')

def resolve(value, base):
    p = Path(os.path.expanduser(os.path.expandvars(value)))
    return (p if p.is_absolute() else base / p).resolve()

def settings(path):
    source = Path(path).resolve()
    raw = json.loads(source.read_text(encoding='utf-8-sig'))
    if set(raw) - {'path_map'} != set(PATH_KEYS):
        raise ValueError('Research paths must contain: ' + ', '.join(PATH_KEYS) + '; optional path_map')
    paths = {k: resolve(raw[k], source.parent) for k in PATH_KEYS}
    work = paths['work_root']
    for key, p in paths.items():
        if key != 'work_root' and (work == p or work.is_relative_to(p)):
            raise ValueError('work_root must be outside input root: ' + key)
    if work == ROOT or work.is_relative_to(ROOT / 'reproduction'):
        raise ValueError('work_root must not replace the repository or frozen source')
    extra = raw.get('path_map', {})
    if not isinstance(extra, dict):
        raise ValueError('path_map must be an object of explicit old-prefix to new-path mappings')
    paths['path_map'] = {key.replace('\\', '/').rstrip('/'): resolve(value, source.parent)
                         for key, value in extra.items()}
    return paths

def relocate(text, mapping):
    """Use tokens, so non-path code, comments, numbers and formulas are intact."""
    tokens, changed = [], 0
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.STRING:
            try:
                value = ast.literal_eval(token.string)
            except (ValueError, SyntaxError):
                value = None
            if isinstance(value, str):
                normalized = value.replace('\\', '/')
                for old, new in sorted(mapping.items(), key=lambda x: -len(x[0])):
                    if normalized == old or normalized.startswith(old + '/'):
                        value = new + normalized[len(old):]
                        token = tokenize.TokenInfo(token.type, repr(value), token.start, token.end, token.line)
                        changed += 1
                        break
        tokens.append(token)
    result = tokenize.untokenize(tokens)
    # Explicitly prove that no non-string AST nodes were changed.
    old, new = ast.parse(text), ast.parse(result)
    for tree in (old, new):
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                node.value = ''
    assert ast.dump(old, include_attributes=False) == ast.dump(new, include_attributes=False)
    return result, changed

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation', choices=['list', 'plan', 'materialize'])
    p.add_argument('--paths')
    p.add_argument('--task', choices=tuple(TASKS))
    a = p.parse_args()
    if a.operation == 'list':
        for name, (entry, _) in TASKS.items():
            print(name + ': reproduction/' + entry)
        return 0
    if not a.paths:
        p.error('--paths is required')
    cfg = settings(a.paths)
    work = cfg['work_root'] / 'legacy_runtime'
    registry = ROOT / 'provenance/relocation_prefixes.json'
    raw_map = json.loads(registry.read_text(encoding='utf-8'))
    mapping = {}
    for prefix, record in raw_map.items():
        if isinstance(record, str):
            target = cfg[record]
        else:
            target = cfg[record['key']] / record.get('suffix', '')
        mapping[prefix] = str(target).replace('\\', '/')
    mapping.update({k: str(v).replace('\\', '/') for k, v in cfg['path_map'].items()})
    report = {'runtime_root': str(work), 'mode': a.operation, 'source_cores_modified': False,
              'inputs_copied': False, 'tasks': {}, 'note':
              'Planning/path relocation is not an execution or an input-contract verification. Supply the documented frozen assets; never bypass a failed identity check.'}
    for name, (entry, options) in TASKS.items():
        if not a.task or name == a.task:
            source = ROOT / 'reproduction' / entry
            report['tasks'][name] = {'archived_source': str(source), 'source_exists': source.is_file(),
                'staged_entry': str(work / entry), 'suggested_command': [sys.executable, str(work / entry), *options]}
    if a.operation == 'materialize':
        if work.exists():
            raise FileExistsError('Choose a new work_root; existing runtime is not overwritten: ' + str(work))
        work.mkdir(parents=True)
        changes = []
        for group in ('analysis', 'project_runtime', 'snotel_single15', 'nosmooth_evaluation', 'figures', 'figure_support'):
            base = ROOT / 'reproduction' / group
            if not base.exists():
                continue
            for source in sorted(base.rglob('*.py')):
                target = work / group / source.relative_to(base)
                target.parent.mkdir(parents=True, exist_ok=True)
                raw = source.read_bytes()
                # Python's own encoding detection respects source coding cookies.
                encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
                text, count = relocate(raw.decode(encoding), mapping)
                if count:
                    target.write_bytes(text.encode(encoding))
                else:
                    shutil.copyfile(source, target)
                changes.append({'file': target.relative_to(work).as_posix(), 'path_literals_changed': count,
                                'source_sha256': hashlib.sha256(raw).hexdigest(),
                                'staged_sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
        report['files'] = changes
        report['external_asset_roots'] = {k: str(v) for k, v in cfg.items() if k not in ('work_root', 'path_map')}
        (work / 'relocation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
