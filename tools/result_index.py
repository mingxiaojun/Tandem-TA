#!/usr/bin/env python3
"""List and inspect the included aggregate result CSVs without scientific packages."""
from pathlib import Path
import argparse
import csv
import json

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--show', help='CSV path relative to paper_results')
    args = p.parse_args()
    base = (ROOT / 'paper_results').resolve()
    if args.show:
        target = (base / args.show).resolve()
        if not target.is_relative_to(base) or target.suffix != '.csv':
            p.error('Select a CSV inside paper_results')
        with target.open(encoding='utf-8-sig', newline='') as f:
            print(json.dumps(list(csv.DictReader(f)), ensure_ascii=False, indent=2))
    else:
        for target in sorted(base.rglob('*.csv')):
            with target.open(encoding='utf-8-sig', newline='') as f:
                rows = list(csv.DictReader(f))
            print(f'{target.relative_to(base).as_posix()}: {len(rows)} aggregate rows')

if __name__ == '__main__':
    main()
