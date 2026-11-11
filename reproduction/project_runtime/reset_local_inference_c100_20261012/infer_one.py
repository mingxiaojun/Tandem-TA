"""Execute unchanged trained inference code in qualified eager IEEE FP32."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import runpy
import sys
import time

p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
p.add_argument('--code-root', required=True)
p.add_argument('--threads', type=int, required=True)
a, original = p.parse_known_args()
import torch
torch.set_num_threads(a.threads)
torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
sys.path.insert(0, str(Path(a.code_root).resolve()))
sys.argv = ['tandem_reset.infer_local', *original]
started = time.monotonic()
runpy.run_module('tandem_reset.infer_local', run_name='__main__')
output = Path(original[original.index('--output') + 1])
device = original[original.index('--device') + 1]
(output / 'execution_environment.json').write_text(json.dumps({
    'completed_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.executable,
    'torch': str(torch.__version__), 'device': device,
    'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
    'precision': 'FP32', 'tf32': False, 'autocast': False, 'compile': False,
    'cudnn_benchmark': False, 'cudnn_deterministic': True,
    'cpu_threads': a.threads, 'inference_seconds': time.monotonic() - started,
}, indent=2), encoding='utf-8')
