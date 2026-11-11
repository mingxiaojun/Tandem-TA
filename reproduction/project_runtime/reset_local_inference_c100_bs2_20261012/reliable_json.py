"""Atomic metadata writes with unique temporary files for the external exFAT volume."""
import json
import os
from pathlib import Path
import time
import uuid

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.part')
    with temporary.open('xb') as f:
        assert f.write(data) == len(data)
    assert temporary.read_bytes() == data, f'Metadata write verification failed: {temporary}'
    for attempt in range(40):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.1)
