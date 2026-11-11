"""Explicit local final evaluation, using downloaded best weights and frozen statistics."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from .common import ROLE_HASH, code_hash, load_config, roles, sha256, write_json, resolve_source
from .data import collate, tensor_sample
from .features import SCALES, nested_inputs, station_partition, sample_numpy, coordinates
from .model import AnalysisModel
from .prepare import build_sample, load_grid, read_observations, source_tables
from .train import amp_context, forward, move, physical


def infer(a):
    if not a.final_evaluation:
        raise ValueError('Final holdout is sealed. Pass --final-evaluation only after models/rules are locked.')
    if a.condition=='empty' and a.coverage!=0:raise ValueError('Empty condition requires --coverage 0')
    if a.condition!='empty' and a.coverage==0:raise ValueError('Zero coverage requires --condition empty')
    cfg=load_config(a.config);out=Path(a.output)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use a new local analysis directory')
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if ckpt.get('format')!='tandem_reset_v1' or ckpt['run_identity']['role_sha256']!=ROLE_HASH:
        raise ValueError('Checkpoint does not match the frozen reset protocol')
    if ckpt['run_identity']['synthetic_fixture'] and not a.smoke:raise ValueError('Synthetic checkpoint requires --smoke')
    if ckpt['run_identity']['code_sha256']!=code_hash():
        raise ValueError('Use the exact code release archived with training weights')
    stage1=ckpt['stage1_provenance'].get('stage1_best_sha256')
    if stage1 and sha256(cfg['stage1_best'])!=stage1:
        raise ValueError('Local Stage-1 weights differ from the training background provenance')
    table=roles();allowed={sid for sid,r in table.items() if r['role']=='development'}
    held={sid for sid,r in table.items() if r['role']=='permanent_holdout'}
    lat,lon,yy,xx=load_grid(cfg)
    static={k:v.cpu().numpy() for k,v in ckpt['static_features'].items()}
    if not np.array_equal(lat,static['latitude_axis']) or not np.array_equal(lon,static['longitude_axis']):
        raise ValueError('Local inference grid differs from the checkpoint grid')
    experiment=ckpt['run_identity']['experiment'];single=ckpt['run_identity']['single_scale']
    observation_ablation=ckpt['run_identity']['observation_ablation']
    obs_indices=[0,1,2,3+SCALES.index(single)] if experiment in ('S','F') else list(range(8))
    terrain_n=0 if experiment in ('D','F') else 8
    device=torch.device(a.device);model=AnalysisModel(**ckpt['model_spec']).to(device)
    model.load_state_dict(ckpt['model']);model.eval()
    sm,bm=source_tables(cfg,'test')
    out.mkdir(parents=True);fields=out/'fields'
    if a.save_fields:fields.mkdir()
    columns=['valid_time','station_id','observed_K','analysis_K','background_K','coverage','replicate','condition']
    with (out/'station_predictions.csv').open('w',encoding='utf-8',newline='') as f,torch.no_grad():
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for i,t in enumerate(sorted(sm)):
            if a.max_times is not None and i>=a.max_times:break
            br=bm[t];source=resolve_source(sm[t]['sample_npz'],cfg)
            dev=read_observations(source,allowed)
            evaluation=read_observations(source,held)
            pool,_=station_partition(dev['ids'],t,0)
            inputs=nested_inputs(pool,t,0,a.coverage,a.replicate)
            # Evaluation identities and records never depend on coverage or subset realization.
            observations={k:np.concatenate((dev[k],evaluation[k])) for k in dev}
            gfs=np.load(resolve_source(br['gfs_npy'],cfg),mmap_mode='r')
            bg=np.asarray(gfs[0] if experiment=='A_eq' else np.load(resolve_source(br['corrected_t2m_npy'],cfg)),np.float32).squeeze()
            sample=build_sample(observations,inputs,evaluation['ids'].tolist(),bg,np.full_like(bg,np.nan),
                                lat,lon,a.condition=='zero')
            row={'valid_time':t,'gfs_npy':br['gfs_npy']}
            tensors=tensor_sample(sample,row,static,ckpt['stats'],cfg,experiment,obs_indices,terrain_n,
                                  observation_ablation=observation_ablation)
            b=move(collate([tensors]),device)
            # Eager FP32 is portable to local Windows/CPU; no compile dependency in checkpoints.
            analysis=bg+physical(forward(model,b),ckpt['stats'])[0,0].cpu().numpy()
            if not np.all(np.isfinite(analysis)):raise FloatingPointError('Non-finite local analysis')
            c=coordinates(lat,lon,evaluation['lat'],evaluation['lon'])
            pred=sample_numpy(analysis,c);background=sample_numpy(bg,c)
            for j,sid in enumerate(evaluation['ids']):
                writer.writerow(dict(zip(columns,[t,sid,float(evaluation['obs'][j]),float(pred[j]),float(background[j]),
                                                    a.coverage,a.replicate,a.condition])))
            if a.save_fields:np.save(fields/f'analysis-{t}.npy',analysis.astype(np.float32))
            if (i+1)%100==0:print(f'Local inference: {i+1}/{len(sm)}',flush=True)
    write_json(out/'inference_receipt.json',{'checkpoint_sha256':sha256(a.checkpoint),'role_sha256':ROLE_HASH,
        'experiment':experiment,'seed':ckpt['run_identity']['seed'],'condition':a.condition,'coverage':a.coverage,
        'replicate':a.replicate,'maximum_times':a.max_times,'fields_saved':a.save_fields,'evaluation_roles':'permanent_holdout',
        'synthetic_fixture':a.smoke,'training_normalization_reused':True,
        'observation_ablation':observation_ablation,'code_sha256':code_hash()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--coverage',type=float,choices=[0,.25,.5,.75,1.],default=1.)
    p.add_argument('--condition',choices=['real','zero','empty'],default='real');p.add_argument('--replicate',type=int,choices=range(5),default=0)
    p.add_argument('--save-fields',action='store_true');p.add_argument('--max-times',type=int)
    p.add_argument('--final-evaluation',action='store_true');p.add_argument('--smoke',action='store_true')
    infer(p.parse_args())
