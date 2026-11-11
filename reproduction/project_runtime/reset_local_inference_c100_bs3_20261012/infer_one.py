"""Qualified batched inference entry, retaining the original CLI and output layout."""
import argparse
from pathlib import Path
import json
from batched_inference import configure, run

p = argparse.ArgumentParser()
for key in ('code-root','config','checkpoint','output'):
    p.add_argument('--'+key, required=True)
p.add_argument('--threads', type=int, required=True)
p.add_argument('--device', default='cuda')
p.add_argument('--coverage', type=float, required=True)
p.add_argument('--condition', required=True)
p.add_argument('--replicate', type=int, required=True)
p.add_argument('--save-fields', action='store_true')
p.add_argument('--final-evaluation', action='store_true')
p.add_argument('--max-times', type=int)
p.add_argument('--smoke', action='store_true')
a = p.parse_args()
configure(a.threads)
sizes = json.loads((Path(__file__).parent / 'batch_sizes.json').read_text(encoding='utf-8'))
name = Path(a.checkpoint).parent.name
assert set(sizes['models'].values()) == {3} and sizes['models'][name] == 3
print(f'Inference configuration: model={name}; batch_size=3; device={a.device}; precision=FP32', flush=True)
run(a, sizes['models'][name])
