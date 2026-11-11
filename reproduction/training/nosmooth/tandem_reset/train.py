"""DDP/compile training. Only train and development-validation data are opened."""
import argparse
import contextlib
import csv
import itertools
import math
import os
from pathlib import Path
import random
import tempfile
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from .common import ROLE_HASH, code_hash, load_config, protocol, read_json, sha256, write_json
from .data import AnalysisDataset, GlobalBatchSampler, ValidationSampler, collate
from .loss import TERMS, counts, masks, physical_loss, sample_stations
from .model import AnalysisModel, experiment_spec
from .ablation import ABLATION


def distributed(device_name):
    world=int(os.environ.get('WORLD_SIZE','1'));rank=int(os.environ.get('RANK','0'));local=int(os.environ.get('LOCAL_RANK','0'))
    device=torch.device(device_name)
    if device.type=='cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:
        dist.init_process_group('nccl' if device.type=='cuda' else 'gloo')
    return device,rank,world


def move(batch,device):
    return {k:v.to(device,non_blocking=True) if torch.is_tensor(v) else v for k,v in batch.items()}


def forward(model,b):
    return model(b['meteor'],b['observations'],b['terrain'],b['latlon'],b['time'])


def physical(output,stats):
    return output.float()*float(stats['delta']['std'][0])+float(stats['delta']['mean'][0])


def reduce(values,world):
    if world>1:
        dist.all_reduce(values,op=dist.ReduceOp.SUM)
    return values


def amp_context(device,precision):
    return torch.autocast(device_type=device.type,dtype=torch.bfloat16 if precision=='bf16' else torch.float16,
                          enabled=device.type=='cuda' and precision!='fp32')


def save_torch(path,payload):
    path=Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temp=f.name
    torch.save(payload,temp);os.replace(temp,path)


def rng_state():
    n=np.random.get_state()
    return {'python':random.getstate(),'numpy':[n[0],n[1].tolist(),n[2],n[3],n[4]],
            'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def restore_rng(s):
    random.setstate(s['python']);n=s['numpy'];np.random.set_state((n[0],np.asarray(n[1],np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(s['torch'])
    if s['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(s['cuda'])


def plot_steps(path,rows):
    # Full values stay in CSV; plotting is bounded in size even for long runs.
    if not rows:
        return
    selected=rows[::max(1,math.ceil(len(rows)/1500))]
    if selected[-1] is not rows[-1]:
        selected.append(rows[-1])
    vals=[float(r['loss_K']) for r in selected];vmax=max(vals);vmin=min(vals);span=max(vmax-vmin,1e-6)
    xmax=max(float(rows[-1]['step']),1)
    pts=' '.join(f"{40+700*float(r['step'])/xmax:.2f},{250-210*(float(r['loss_K'])-vmin)/span:.2f}" for r in selected)
    text=(f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="300" viewBox="0 0 800 300">'
          f'<rect width="800" height="300" fill="white"/><text x="40" y="22">Physical-scale C loss per optimizer step</text>'
          f'<path d="M40 35 V250 H750" fill="none" stroke="black"/><polyline points="{pts}" fill="none" stroke="#1263a0"/>'
          f'<text x="42" y="278">Step {int(xmax)}; latest loss {vals[-1]:.6g} K</text></svg>')
    temp=path.with_suffix('.tmp');temp.write_text(text,encoding='utf-8');os.replace(temp,path)


def append_csv(path,row):
    exists=path.exists()
    with path.open('a',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        if not exists:w.writeheader()
        w.writerow(row)


@torch.no_grad()
def validate(core,loader,device,precision,stats,world,max_batches=None):
    core.eval();total=torch.zeros(7,dtype=torch.float64,device=device)
    # Unwrapped eager module: no per-forward DDP collectives on unequal validation shards.
    for index,b in enumerate(loader):
        if max_batches is not None and index>=max_batches:break
        b=move(b,device)
        with amp_context(device,precision):out=forward(core,b)
        p=physical(out,stats)
        if not bool(torch.isfinite(p).all()):raise FloatingPointError('Non-finite validation prediction')
        q=sample_stations(p,b)-b['query_target'];q=q[masks(b)['query']].double()
        g=(p-b['target'])[masks(b)['grid']].double()
        total+=torch.stack([q.square().sum(),q.abs().sum(),q.sum(),total.new_tensor(q.numel()),
                            g.square().sum(),g.abs().sum(),total.new_tensor(g.numel())])
    reduce(total,world)
    q2,qa,qb,qn,g2,ga,gn=total.cpu().tolist()
    if qn==0:raise ValueError('No development query observations in validation')
    return {'development_query_rmse_K':math.sqrt(q2/qn),'development_query_mae_K':qa/qn,
            'development_query_bias_K':qb/qn,'development_query_records':int(qn),
            'grid_reference_rmse_K':math.sqrt(g2/max(gn,1)),'grid_reference_mae_K':ga/max(gn,1)}


def train(a):
    if a.workers<0:raise ValueError('DataLoader workers must be >= 0')
    cfg=load_config(a.config);frozen=protocol();device,rank,world=distributed(a.device)
    try:
        if a.observation_ablation==ABLATION and not a.smoke:
            if (a.experiment!='S' or a.single_scale!=15 or a.single_scale_candidate
                    or world!=1 or a.microbatch!=1 or a.workers!=6
                    or a.precision!='bf16' or not a.compile or a.compile_mode!='default'
                    or a.no_background or device.type!='cuda'):
                raise ValueError('Production ablation requires S/15 km, one CUDA rank, microbatch=1, '
                                 'workers=6, BF16, compile/default, and unchanged background loss')
        if a.seed not in frozen['training_seeds']:raise ValueError('Seed is outside the frozen set')
        if a.precision=='bf16' and device.type=='cuda' and not torch.cuda.is_bf16_supported():
            raise ValueError('BF16 unsupported; explicitly choose a common precision for all comparisons')
        if device.type=='cuda':
            torch.backends.cudnn.benchmark=True;torch.set_float32_matmul_precision('high')
        random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
        if device.type=='cuda':torch.cuda.manual_seed_all(a.seed)
        if a.no_background and (a.experiment not in ('A_eq','B') or a.seed!=2026):
            raise ValueError('Frozen background sensitivity only permits A_eq/B, seed 2026')
        cache=Path(a.cache);out=Path(a.output)
        cache_audit=read_json(cache/'cache_audit.json')
        if cache_audit.get('status')!='PASS' or cache_audit['cache_contract_sha256']!=sha256(cache/'dataset_contract.json'):
            raise ValueError('Run the cache audit before training')
        if a.observation_ablation==ABLATION and (a.experiment!='S' or a.single_scale!=15 or a.single_scale_candidate):
            raise ValueError('Ablation uses the already selected 15 km S configuration; no scale search')
        datasets={s:AnalysisDataset(cache,s,cfg,a.experiment,a.single_scale,
                  observation_ablation=a.observation_ablation) for s in ('train','val')}
        if datasets['train'].contract['synthetic_fixture']!=bool(a.smoke):
            raise ValueError('Synthetic caches require --smoke and cannot enter production fits')
        if a.smoke and not cfg.get('synthetic_fixture'):raise ValueError('Smoke models require synthetic fixtures')
        if a.single_scale_candidate and not (a.experiment=='S' and a.seed==2026):
            raise ValueError('Scale search is restricted to S seed 2026')
        if a.experiment in ('S','F') and not a.single_scale_candidate and not a.smoke:
            if not a.scale_selection:raise ValueError('S/F require the development-only scale selection receipt')
            selection=read_json(a.scale_selection)
            if selection['scale_km']!=a.single_scale or selection['role_sha256']!=ROLE_HASH:
                raise ValueError('Wrong frozen selected scale')
            if selection['cache_contract_sha256']!=sha256(cache/'dataset_contract.json'):
                raise ValueError('Scale selection belongs to another cache')
        spec,capacity=experiment_spec(a.experiment,a.single_scale,a.smoke)
        core=AnalysisModel(**spec).to(device)
        optimizer=torch.optim.AdamW(core.parameters(),lr=1e-4,betas=(.9,.95),weight_decay=1e-5)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda epoch:.1+.9*(1+math.cos(math.pi*min(epoch,50)/50))/2)
        scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and a.precision=='fp16')
        sampler=GlobalBatchSampler(len(datasets['train']),rank,world,a.microbatch,12,a.seed)
        if len(sampler)==0:raise ValueError('At least 12 training realizations are required')
        common={'num_workers':a.workers,'pin_memory':device.type=='cuda','persistent_workers':a.workers>0,'collate_fn':collate}
        if a.workers>0:common['multiprocessing_context']='spawn'
        # Dataset samples are deterministic. Loader process seeds must not consume
        # the model/dropout RNG, including when persistent workers restart on resume.
        train_generator=torch.Generator().manual_seed(a.seed+1000+rank)
        val_generator=torch.Generator().manual_seed(a.seed+2000+rank)
        train_loader=DataLoader(datasets['train'],batch_sampler=sampler,generator=train_generator,**common)
        val_loader=DataLoader(datasets['val'],batch_size=a.microbatch,
                             sampler=ValidationSampler(len(datasets['val']),rank,world),generator=val_generator,**common)
        if rank==0:
            method='spawn' if a.workers else 'in_process'
            print(f'DataLoader workers={a.workers} per rank; active workers per loader={a.workers*world}; start={method}',flush=True)
        contract_sha=sha256(cache/'dataset_contract.json');code=code_hash()
        run_identity={'experiment':a.experiment,'seed':a.seed,'single_scale':a.single_scale,
                      'no_background':a.no_background,'precision':a.precision,'compile':a.compile,
                      'compile_mode':a.compile_mode,'cache_contract_sha256':contract_sha,'code_sha256':code,
                      'role_sha256':ROLE_HASH,'model_spec':spec,'synthetic_fixture':a.smoke,
                      'observation_ablation':a.observation_ablation,
                      'cache_builder_code_sha256':datasets['train'].contract['builder_code_sha256']}
        start=1;best=math.inf;significant_best=math.inf;bad=0;global_step=0;resume=None
        if a.resume:
            resume=torch.load(a.resume,map_location='cpu',weights_only=True)
            if resume.get('run_identity')!=run_identity or resume['world_size']!=world:
                raise ValueError('Resume must preserve model/data/code/precision and world size')
            core.load_state_dict(resume['model']);optimizer.load_state_dict(resume['optimizer'])
            scheduler.load_state_dict(resume['scheduler']);scaler.load_state_dict(resume['scaler'])
            start=resume['epoch']+1;best=resume['best_rmse_K'];significant_best=resume['significant_best_rmse_K']
            bad=resume['bad_epochs'];global_step=resume['global_step']
            if not (out/'best.pt').exists():raise ValueError('Resume in the existing output directory with best.pt present')
        else:
            # Only rank 0 inspects the output before any rank creates it. A late rank
            # must not mistake this run's newly written config for an earlier run.
            conflict=[bool(out.exists() and any(out.iterdir())) if rank==0 else None]
            if world>1:dist.broadcast_object_list(conflict,src=0)
            if conflict[0]:
                raise FileExistsError('Output is nonempty; use --resume last.pt or a new output directory')
        if rank==0:
            out.mkdir(parents=True,exist_ok=True)
            write_json(out/'run_config.json',{**run_identity,'arguments':vars(a),'world_size':world,
                'effective_batch_size':12,'capacity':capacity,'torch_version':str(torch.__version__),
                'loader_start_method':'spawn' if a.workers else 'in_process','loader_rng':'isolated',
                'cuda_version':torch.version.cuda,'gpu_name':torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
                'automatic_final_test':False})
        if world>1:dist.barrier()
        ddp=DDP(core,device_ids=[device.index] if device.type=='cuda' else None,
                broadcast_buffers=False,gradient_as_bucket_view=True) if world>1 else core
        trained=ddp
        if a.compile:
            if device.type!='cuda':raise ValueError('Production compile requires the server CUDA environment')
            # DDP before compile follows the PyTorch DDPOptimizer integration contract.
            trained=torch.compile(ddp,backend='inductor',mode=a.compile_mode)
        if resume is not None:restore_rng(resume['rng_states'][rank])
        history=[]
        if rank==0 and (out/'step_losses.csv').exists():
            with (out/'step_losses.csv').open(encoding='utf-8',newline='') as f:
                history=[r for r in csv.DictReader(f) if int(r['step'])<=global_step]
            with (out/'step_losses.csv').open('w',encoding='utf-8',newline='') as f:
                if history:
                    w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
        if rank==0 and resume is not None and (out/'epochs.csv').exists():
            with (out/'epochs.csv').open(encoding='utf-8',newline='') as f:
                epochs=[r for r in csv.DictReader(f) if int(r['epoch'])<start]
            with (out/'epochs.csv').open('w',encoding='utf-8',newline='') as f:
                if epochs:
                    w=csv.DictWriter(f,fieldnames=list(epochs[0]));w.writeheader();w.writerows(epochs)
        max_epochs=a.smoke_epochs if a.smoke else 50
        if a.dry_run:max_epochs=start
        for epoch in range(start,max_epochs+1):
            sampler.set_epoch(epoch);trained.train();epoch_started=time.monotonic();iterator=iter(train_loader)
            for update in range(len(sampler)//sampler.accum):
                if a.dry_run and update>=2:break
                group=list(itertools.islice(iterator,sampler.accum))
                denominator=reduce(sum((counts(b) for b in group),torch.zeros(6,dtype=torch.float64)).to(device),world)
                numerator=torch.zeros(6,dtype=torch.float64,device=device)
                optimizer.zero_grad(set_to_none=True)
                for micro,b in enumerate(group):
                    b=move(b,device)
                    sync_context=ddp.no_sync() if world>1 and micro<len(group)-1 else contextlib.nullcontext()
                    with sync_context:
                        with amp_context(device,a.precision):prediction=forward(trained,b)
                        loss,num,_=physical_loss(physical(prediction,datasets['train'].stats),b,denominator,world,
                                                0. if a.no_background else .05)
                        scaler.scale(loss).backward();numerator+=num.double()
                scaler.unscale_(optimizer)
                grad_norm=torch.nn.utils.clip_grad_norm_(core.parameters(),1.,error_if_nonfinite=True)
                scaler.step(optimizer);scaler.update();global_step+=1
                reduce(numerator,world)
                means=(numerator/denominator.clamp_min(1)).cpu().tolist();bw=0. if a.no_background else .05
                total=(.5*means[0]+.25*means[1]+.1*means[2]+.05*(means[3]+means[4])+bw*means[5])/(.95+bw)
                if rank==0:
                    row={'step':global_step,'epoch':epoch,'loss_K':total,'lr':optimizer.param_groups[0]['lr'],
                         'gradient_norm':float(grad_norm),**{k+'_K':v for k,v in zip(TERMS,means)}}
                    append_csv(out/'step_losses.csv',row);history.append(row);plot_steps(out/'loss_curve.svg',history)
                    if update%20==0:print(f'epoch={epoch} step={global_step} C={total:.6f} K',flush=True)
            metrics=validate(core,val_loader,device,a.precision,datasets['val'].stats,world,1 if a.dry_run else None)
            rmse=metrics['development_query_rmse_K'];improved=rmse<best
            best=min(best,rmse)
            if rmse<significant_best-.001:significant_best=rmse;bad=0
            else:bad+=1
            scheduler.step()
            if rank==0:
                append_csv(out/'epochs.csv',{'epoch':epoch,'global_step':global_step,**metrics,
                           'seconds':time.monotonic()-epoch_started})
                print({'epoch':epoch,**metrics,'best_rmse_K':best},flush=True)
            if a.dry_run:
                if rank==0:write_json(out/'dry_run.json',{'status':'PASS','world_size':world,'compile_requested':a.compile,
                             'finite_forward_backward':True,'development_subset_only':True,'test_opened':False,
                             'precision':a.precision,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None})
                break
            states=[None]*world
            if world>1:dist.all_gather_object(states,rng_state())
            else:states=[rng_state()]
            if rank==0:
                portable={'format':'tandem_reset_v1','model':{k:v.detach().cpu() for k,v in core.state_dict().items()},
                    'model_spec':spec,'run_identity':run_identity,'stats':datasets['train'].stats,
                    'static_features':{k:torch.from_numpy(v.copy()) for k,v in datasets['train'].static.items()},
                    'protocol':frozen,'epoch':epoch,'global_step':global_step,'validation':metrics,
                    'stage1_provenance':datasets['train'].contract['upstream'],'capacity':capacity}
                if improved:save_torch(out/'best.pt',portable)
                save_torch(out/'last.pt',{**portable,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                    'scaler':scaler.state_dict(),'rng_states':states,'world_size':world,'best_rmse_K':best,
                    'significant_best_rmse_K':significant_best,'bad_epochs':bad})
            if world>1:dist.barrier()
            if epoch>=10 and bad>=5:break
        if rank==0 and not a.dry_run:
            write_json(out/'training_complete.json',{'status':'complete','best_rmse_K':best,'global_step':global_step,
                       'best_sha256':sha256(out/'best.pt'),'last_sha256':sha256(out/'last.pt'),
                       'test_opened':False,'inference_fields_saved':False,'synthetic_fixture':a.smoke})
    finally:
        if dist.is_initialized():dist.destroy_process_group()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','cache','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--experiment',choices=['A_eq','B','D','S','F'],required=True)
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--single-scale',type=int,choices=[5,15,30,50,100])
    p.add_argument('--scale-selection');p.add_argument('--single-scale-candidate',action='store_true')
    p.add_argument('--no-background',action='store_true');p.add_argument('--resume')
    p.add_argument('--observation-ablation',choices=['none',ABLATION],default='none',
                   help='zero_single15 fixes only the normalized 15 km observation channel to zero')
    p.add_argument('--device',default='cuda');p.add_argument('--precision',choices=['bf16','fp16','fp32'],default='bf16')
    p.add_argument('--compile',action='store_true');p.add_argument('--compile-mode',default='default',choices=['default','reduce-overhead','max-autotune'])
    p.add_argument('--microbatch',type=int,default=1)
    p.add_argument('--workers',type=int,default=6,help='DataLoader workers per DDP rank/GPU')
    p.add_argument('--dry-run',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--smoke-epochs',type=int,choices=[1,2,3],default=2)
    train(p.parse_args())


if __name__=='__main__':main()
