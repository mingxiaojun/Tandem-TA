"""Resolve pre-consolidation local paths through the preserved migration map."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
def resolve_local_path(value):
    text = str(value).replace(chr(92), '/').rstrip('/')
    entries = json.loads((ROOT / 'management/consolidation_20261002/path_map.json').read_text(encoding='utf-8'))
    for e in entries:
        old = e['old'].replace(chr(92), '/').rstrip('/')
        if text.casefold() == old.casefold() or text.casefold().startswith(old.casefold() + '/'):
            return Path(e['new']) / text[len(old):].lstrip('/')
    return Path(value)
