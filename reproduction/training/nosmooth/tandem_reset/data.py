import math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from .common import ROLE_HASH, code_hash, csv_rows, read_json, resolve_source, roles, sha256
from .features import SCALES
from .time_encoding import spatial_time_features
from .ablation import apply_observation_ablation, check_cache_builder


class AnalysisDataset(Dataset):
    def __init__(self, root, split, cfg, experiment, single_scale=None, stats=None, inference=False,
                 observation_ablation='none'):
        if split not in ('train','val') and not inference:
            raise ValueError('Training data interface cannot open the final test split')
        self.root=Path(root);self.cfg=cfg;self.experiment=experiment;self.split=split
        self.kind='raw' if experiment=='A_eq' else 'hybrid'
        self.contract=read_json(self.root/'dataset_contract.json')
        check_cache_builder(self.root, self.contract)
        if self.contract['role_sha256']!=ROLE_HASH:
            raise ValueError('Wrong cached station roles')
        self.rows=csv_rows(self.root/f'{self.kind}_{split}.csv')
        expected=self.contract['manifests'][f'{self.kind}_{split}']
        if sha256(self.root/f'{self.kind}_{split}.csv')!=expected:
            raise ValueError('Cached time/sample manifest changed')
        self.stats=stats if stats is not None else read_json(self.root/f'{self.kind}_stats.json')
        if self.stats['role_sha256']!=ROLE_HASH or self.stats['fit_split']!='train':
            raise ValueError('Normalization must be fitted using permitted training data')
        if stats is None and sha256(self.root/f'{self.kind}_stats.json')!=self.contract['stats'][self.kind]:
            raise ValueError('Statistics changed after cache generation')
        if sha256(self.root/'static.npz')!=self.contract['static_sha256']:
            raise ValueError('Cached geography changed')
        with np.load(self.root/'static.npz') as z:
            self.static={k:z[k] for k in z.files}
        self.terrain_n=0 if experiment in ('D','F') else 8
        self.obs_indices=[0,1,2,3+SCALES.index(single_scale)] if experiment in ('S','F') else list(range(8))
        self.observation_ablation=observation_ablation
        apply_observation_ablation(np.zeros((len(self.obs_indices),1,1),np.float32),
                                  observation_ablation,experiment,self.obs_indices)
        self.allowed={sid for sid,r in roles().items() if r['role']=='development'}
        self.inference=inference

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        active=index>=0
        row=self.rows[max(index,0)]
        with np.load(self.root/row['sample'],allow_pickle=False) as z:
            sample={k:z[k] for k in z.files}
        if not set(sample['input_ids'].astype(str))<=self.allowed:
            raise ValueError('Forbidden input IDs in cache')
        if not self.inference and not set(sample['query_ids'].astype(str))<=self.allowed:
            raise ValueError('Permanent/unknown query IDs in training cache')
        if set(sample['input_ids']) & set(sample['query_ids']):
            raise ValueError('Input/query overlap')
        return tensor_sample(sample,row,self.static,self.stats,self.cfg,self.experiment,self.obs_indices,self.terrain_n,active,
                             self.observation_ablation)


def normalize(x,stats):
    mean=np.asarray(stats['mean'],np.float32)[:,None,None]
    std=np.maximum(np.asarray(stats['std'],np.float32)[:,None,None],1e-6)
    return np.nan_to_num((np.asarray(x,np.float32)-mean)/std,nan=0,posinf=0,neginf=0).astype(np.float32)


def tensor_sample(sample,row,static,stats,cfg,experiment,obs_indices,terrain_n,active=True,
                  observation_ablation='none'):
    if experiment=='A_eq':
        meteor=normalize(np.load(resolve_source(row['gfs_npy'],cfg),mmap_mode='r'),stats['gfs'])
    else:
        meteor=normalize(sample['background'],stats['background'])
    observations=apply_observation_ablation(normalize(sample['obs_fields'],stats['obs'])[obs_indices],
                                           observation_ablation,experiment,obs_indices)
    output={'meteor':meteor,'observations':observations,
            'terrain':static['terrain'][:terrain_n],'latlon':static['latlon'],
            'time':spatial_time_features(row['valid_time'],static['longitude']),
            'target':sample['target_delta'],'background':sample['background'],
            'input_target':sample['obs_fields'][0:1], 'input_mask':sample['obs_fields'][1:2]>.5,
            'low':sample['low_coverage'].astype(bool), 'active':np.asarray(active,dtype=bool),
            'query_target':sample['query_target_delta']}
    output.update({k:sample['query_'+k] for k in ('y0','y1','x0','x1','wy','wx')})
    output={k:torch.from_numpy(np.asarray(v).copy()) for k,v in output.items()}
    output['meta']={'valid_time':row['valid_time'],'query_ids':sample['query_ids'].astype(str).tolist(),
                    'input_ids':sample['input_ids'].astype(str).tolist()}
    return output


def collate(samples):
    station_keys=('query_target','y0','y1','x0','x1','wy','wx')
    result={k:torch.stack([s[k] for s in samples]) for k in samples[0] if k not in (*station_keys,'meta')}
    result.update({k:torch.cat([s[k] for s in samples]) for k in station_keys})
    result['qi']=torch.cat([torch.full((len(s['query_target']),),i,dtype=torch.long) for i,s in enumerate(samples)])
    result['meta']=[s['meta'] for s in samples]
    return result


class GlobalBatchSampler(Sampler):
    """Every optimizer update uses one shared 12-example batch, for any 1..12 ranks.

    Rank padding uses sentinel -1 and contributes zero to every loss and metric.
    Each rank executes an equal number of microbatches/collectives.
    """
    def __init__(self,n,rank,world,microbatch=1,effective=12,seed=2026):
        if not 1<=world<=effective or microbatch<1:
            raise ValueError('Require 1..12 ranks and positive microbatch size')
        self.n=n;self.rank=rank;self.world=world;self.microbatch=microbatch
        self.effective=effective;self.seed=seed;self.epoch=0
        self.slots=math.ceil(effective/world);self.accum=math.ceil(self.slots/microbatch)
    def set_epoch(self,epoch):
        self.epoch=epoch
    def __len__(self):
        return (self.n//self.effective)*self.accum
    def __iter__(self):
        order=torch.randperm(self.n,generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist()
        for offset in range(0,self.n-self.effective+1,self.effective):
            batch=order[offset:offset+self.effective]
            batch += [-1]*(self.slots*self.world-len(batch))
            local=batch[self.rank*self.slots:(self.rank+1)*self.slots]
            for j in range(0,len(local),self.microbatch):
                yield local[j:j+self.microbatch]


class ValidationSampler(Sampler):
    def __init__(self,n,rank,world):
        self.indices=list(range(rank,n,world))
    def __iter__(self):
        return iter(self.indices)
    def __len__(self):
        return len(self.indices)
