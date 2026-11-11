"""Set CPU resources, then execute the original frozen inference CLI unchanged."""
import argparse
from pathlib import Path
import runpy
import sys

p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
p.add_argument('--code-root', required=True)
p.add_argument('--threads', type=int, required=True)
args, original_args = p.parse_known_args()
if args.threads < 1:
    raise ValueError('threads must be positive')
import torch
torch.set_num_threads(args.threads)
torch.set_num_interop_threads(1)
sys.path.insert(0, str(Path(args.code_root).resolve()))
sys.argv = ['tandem_reset.infer_local', *original_args]
runpy.run_module('tandem_reset.infer_local', run_name='__main__')
