"""Replay one frozen station partition without meteorological observation values."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from partition_rules import station_partition, nested_inputs, training_coverages

PACKAGE = Path(__file__).resolve().parents[1]

def replay(split, valid_time, realization=0, coverage=None, replicate=0):
    with np.load(PACKAGE/f'splits/ghcnh_available_{split}.npz', allow_pickle=False) as z:
        times=z['valid_time'].astype(str)
        matching=np.flatnonzero(times==valid_time)
        if len(matching)!=1:
            raise ValueError('The requested UTC time is not in this fixed split.')
        i=int(matching[0]); ids=z['station_id'].astype(str)
        available=z['available'][i]
        eligible=ids[available & z['candidate_mask']]
        held=sorted(ids[available & z['permanent_holdout_mask']].tolist())
    if split=='train':
        if realization not in range(4) or coverage is not None or replicate!=0:
            raise ValueError('Training uses frozen realizations 0..3, assigned coverage, replicate 0.')
        coverage=training_coverages(times.tolist())[(valid_time,realization)]
    elif split=='val':
        if realization!=0 or coverage not in (None,1.) or replicate!=0:
            raise ValueError('Validation uses realization 0, full candidate pool, replicate 0.')
        coverage=1.
    elif split=='test':
        if realization!=0 or replicate not in range(5):
            raise ValueError('Test uses realization 0; coverage replicate is 0..4.')
        coverage=1. if coverage is None else coverage
        if coverage not in (.25,.5,.75,1.):
            raise ValueError('Published test coverages are .25, .5, .75, and 1.')
        if coverage==1. and replicate!=0:
            raise ValueError('Full coverage has one unique input pool, labelled replicate 0.')
    else:
        raise ValueError('Unknown split.')
    pool,query=station_partition(eligible,valid_time,realization)
    record={'split':split,'time':valid_time,'realization':realization,
            'fraction_of_pool':coverage,'candidate_pool':pool,
            'input_ids':nested_inputs(pool,valid_time,realization,coverage,replicate),
            'query_ids':query}
    digest=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
    return {'partition':record,'partition_sha256':digest,
            'coverage_replicate':replicate,'available_permanent_holdout_ids':held}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['train','val','test'],required=True)
    parser.add_argument('--time',required=True,help='UTC, YYYYMMDDHH')
    parser.add_argument('--realization',type=int,default=0)
    parser.add_argument('--coverage',type=float)
    parser.add_argument('--replicate',type=int,default=0)
    args=parser.parse_args()
    print(json.dumps(replay(args.split,args.time,args.realization,args.coverage,args.replicate),indent=2))

if __name__=='__main__':
    main()
