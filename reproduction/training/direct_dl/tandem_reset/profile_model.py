"""Record actual model size and supported-operator FLOPs on the server grid."""
import argparse
from pathlib import Path
import torch
from .common import load_config, write_json
from .data import AnalysisDataset, collate
from .model import AnalysisModel, experiment_spec
from .vendor.models.tandem import Stage1Model
from .train import forward, move


def profile(a):
    cfg=load_config(a.config);results=[]
    for experiment in getattr(a,'experiments',('Stage1','A_eq','B')):
        kind='A_eq' if experiment=='Stage1' else experiment
        data=AnalysisDataset(a.cache,'val',cfg,kind)
        spec,capacity=experiment_spec(kind)
        model=(Stage1Model() if experiment=='Stage1' else AnalysisModel(**spec)).to(a.device).eval()
        batch=move(collate([data[0]]),torch.device(a.device))
        activities=[torch.profiler.ProfilerActivity.CPU]
        if a.device.startswith('cuda'):
            activities.append(torch.profiler.ProfilerActivity.CUDA);torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(),torch.profiler.profile(activities=activities,with_flops=True) as prof:
            output=(model(batch['meteor'],batch['terrain'],batch['latlon'],batch['time'])
                    if experiment=='Stage1' else forward(model,batch))
        results.append({'experiment':experiment,'parameters':sum(p.numel() for p in model.parameters()),
            'profiled_supported_operator_FLOPs':sum(e.flops for e in prof.key_averages()),
            'FLOPs_scope':'one neural network forward; eager FP32, batch=1; profiler-supported operators only',
            'forward_peak_cuda_bytes':torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,
            'grid_shape':list(output.shape[-2:]),'capacity':capacity})
        del model,output,batch
        if a.device.startswith('cuda'):torch.cuda.empty_cache()
    index={r['experiment']:r for r in results}
    pipelines={name:{'parameters':sum(index[k]['parameters'] for k in keys),
        'profiled_supported_operator_FLOPs':sum(index[k]['profiled_supported_operator_FLOPs'] for k in keys)}
        for name,keys in {'A_std':['A_std'],'A_eq':['A_eq'],'B_pipeline':['Stage1','B']}.items()
        if all(k in index for k in keys)}
    result={'networks':results,'pipelines':pipelines,
        'excluded_costs':['observation-field construction','data loading','unsupported profiler operators'],
        'note':'B total includes both network forwards; current training reuses Stage-1 backgrounds. Peaks are per-network, not added.'}
    write_json(a.output,result);print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','cache','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--experiments',nargs='+',choices=['Stage1','A_std','A_eq','B'],default=['Stage1','A_eq','B'])
    profile(p.parse_args())
